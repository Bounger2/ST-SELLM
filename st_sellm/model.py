"""SE-LLM adapted to the traffic protocol.

Faithful port of https://github.com/LH325/SE-LLM (models/SELLM.py + models/TSCC.py)
with the following *documented* changes required to run outside the paper setup:

1. `TimeLayer` output width is taken from the wrapped projection (128 for
   Qwen2.5-0.5B GQA) instead of being hard-coded, so other backbones work too.
2. `CrossModalAttention.QK = Linear(1000, 896)` was never used in `forward`
   and is removed.
3. `GatedFusion` top-k is clamped to `min(32, word_size)`.
4. The backbone is loaded from a local directory instead of the Hub id
   "Qwen/Qwen-0.5B-GRPO".
5. `AlignFusionModel` accepts `d_model` / `word_size` instead of the 896/1500
   constants.

The `softmax(enhanced_text, dim=1)` on a singleton dimension is kept exactly as
released (it evaluates to 1 and makes the structural prior a no-op); this is
recorded in method_fidelity.csv rather than silently "fixed".
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=256, dropout=0.1, activation="tanh"):
        super().__init__()
        act = nn.ReLU() if activation.lower() == "relu" else nn.Tanh()
        self.network = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), act, nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.network(x)


class TimeLayer(nn.Module):
    """LSTM-shaped adapter injected on k_proj / v_proj (paper: Time-Adapter).

    In Qwen2.5-0.5B the attention projections map d_model=896 -> kv_dim=128
    (2 KV heads x head_dim 64), which is why the released code hard-codes 128 in
    ``lora_B``.  We read the output width from the wrapped layer instead.
    """

    def __init__(self, original_layer, d_model, rank=16):
        super().__init__()
        self.original_layer = original_layer
        self.out_dim = int(original_layer.out_features)
        self.lora_A = nn.Linear(d_model, rank)
        self.lora_C = nn.LSTM(rank, d_model, batch_first=True)
        self.lora_D = nn.LSTM(d_model, rank, batch_first=True)
        self.lora_B = nn.Linear(rank, self.out_dim)
        nn.init.normal_(self.lora_A.weight, std=0.02)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        original = self.original_layer(x)
        a = self.lora_A(x)
        c, _ = self.lora_C(a)
        d, _ = self.lora_D(c)
        return original + self.lora_B(d)


def add_time_adapter(model, d_model, rank=16):
    for layer in model.layers:
        layer.self_attn.k_proj = TimeLayer(layer.self_attn.k_proj, d_model, rank)
        layer.self_attn.v_proj = TimeLayer(layer.self_attn.v_proj, d_model, rank)
    return model


class VAE(nn.Module):
    """AM-VAE from the paper (input_dim=896, latent_dim=8 in the release)."""

    def __init__(self, input_dim, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU())
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_var = nn.Linear(32, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 32), nn.ReLU(),
                                     nn.Linear(32, input_dim))

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_var(h)
        z = self.reparameterize(mu, logvar)
        dc = self.decoder(z)
        da = x - dc
        return da, dc, mu, logvar


class CrossModalAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

    def forward(self, time_seq, word):
        text_emb = word.unsqueeze(0)
        q = self.query(time_seq)
        k = self.key(text_emb)
        v = self.value(text_emb)
        attn = torch.matmul(q, k.transpose(1, 2)) / (self.d_model ** 0.5)
        return torch.matmul(F.softmax(attn, dim=-1), v)


class GatedFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.gate_net = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.out_proj = nn.Linear(d_model, d_model)

    @staticmethod
    def l2_normalize(x, dim=-1, eps=1e-8):
        return x / (x.norm(p=2, dim=dim, keepdim=True) + eps)

    def forward(self, time_feat, text_feat, word):
        time_mean = time_feat.mean(dim=1)
        word_norm = self.l2_normalize(word, dim=1)
        time_norm = self.l2_normalize(time_mean, dim=1)
        sim = torch.matmul(time_norm, word_norm.T)

        k = min(32, word.shape[0])
        _, topk_idx = torch.topk(sim, k=k, dim=1)
        enhanced_text = word[topk_idx].mean(dim=1).unsqueeze(1)
        enhanced_text = torch.softmax(enhanced_text, dim=1)  # faithful no-op

        enhanced_align = text_feat * enhanced_text
        combined = torch.cat([time_feat, enhanced_align], dim=-1)
        gate = self.gate_net(combined)
        fused = gate * time_feat + (1 - gate) * text_feat
        return self.out_proj(fused)


class AlignFusionModel(nn.Module):
    def __init__(self, d_model, word_size):
        super().__init__()
        self.attention = CrossModalAttention(d_model)
        self.fusion = GatedFusion(d_model)
        self.noise = VAE(d_model)
        self.word_size = word_size

    def forward(self, time_data, text_emb):
        aligned = self.attention(time_data, text_emb)
        da, _, mu, logvar = self.noise(aligned)
        dc = aligned - da
        return self.fusion(time_data, dc, text_emb) + self.fusion(time_data, da, text_emb)


class SpatialAttnLayer(nn.Module):
    """PDFormer-style dynamic spatial attention with a hop-distance bias."""

    def __init__(self, dim, heads=4, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.hop_bias = nn.Parameter(torch.zeros(heads))
        self.sem_bias = nn.Parameter(torch.zeros(heads))
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, hop, sem=None):
        bsz, nodes, dim = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).reshape(bsz, nodes, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = torch.einsum("bhnd,bhmd->bhnm", q, k) / (dim // self.heads) ** 0.5
        # hop bias: closer neighbours get a positive boost, broadcast over batch and head
        attn = attn - self.hop_bias.view(1, -1, 1, 1) * hop.view(1, 1, nodes, nodes)
        if sem is not None:
            attn = attn + self.sem_bias.view(1, -1, 1, 1) * sem.view(1, 1, nodes, nodes)
        out = torch.einsum("bhnm,bhmd->bhnd", torch.softmax(attn, dim=-1), v)
        out = out.transpose(1, 2).reshape(bsz, nodes, dim)
        h = h + self.drop(self.proj(out))
        return h + self.drop(self.ffn(self.norm2(h)))


class DynamicSpatialEncoder(nn.Module):
    """Temporal conv per node + dynamic spatial attention (PDFormer components)."""

    def __init__(self, num_nodes, hop, lap_pe, dim=64, heads=4, layers=2, dropout=0.1,
                 sem=None, use_tod=False, temporal_pool="attn", use_node_emb=True):
        super().__init__()
        self.num_nodes = num_nodes
        self.temporal_pool = temporal_pool
        self.use_node_emb = bool(use_node_emb)
        self.register_buffer("hop", hop.clone())
        self.register_buffer("lap_pe", lap_pe.clone())
        self.use_sem = sem is not None
        if self.use_sem:
            self.register_buffer("sem", sem.clone())
        self.use_tod = bool(use_tod)
        if self.use_node_emb:
            self.node_emb = nn.Parameter(torch.randn(num_nodes, dim) * 0.1)
        self.temporal = nn.Sequential(
            nn.Conv1d(1, dim, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=3, padding=1), nn.GELU())
        self.time_score = nn.Linear(dim, 1)
        # zero init => uniform softmax => exactly mean pooling at warm start
        nn.init.zeros_(self.time_score.weight)
        nn.init.zeros_(self.time_score.bias)
        if self.use_tod:
            self.tod_emb = nn.Embedding(288, dim)
            nn.init.zeros_(self.tod_emb.weight)   # exact warm start; learns from zero
        self.lap_proj = nn.Linear(lap_pe.shape[1], dim)
        self.layers = nn.ModuleList([SpatialAttnLayer(dim, heads, dropout) for _ in range(layers)])
        self.out = nn.Linear(dim, dim)

    def forward(self, x_norm, node_idx=None, tod=None):
        bsz, length, nodes = x_norm.shape
        idx = torch.arange(nodes, device=x_norm.device) if node_idx is None else node_idx
        t = x_norm.permute(0, 2, 1).reshape(bsz * nodes, 1, length)
        t = self.temporal(t)                                            # [B*N, d, L]
        if self.temporal_pool == "mean":
            t = t.mean(dim=-1).reshape(bsz, nodes, -1)
        else:
            weight = torch.softmax(self.time_score(t.transpose(1, 2)), dim=1)  # [B*N, L, 1]
            t = (t * weight.transpose(1, 2)).sum(dim=-1).reshape(bsz, nodes, -1)
        h = t + self.lap_proj(self.lap_pe[idx]).unsqueeze(0)
        if self.use_node_emb:
            h = h + self.node_emb[idx].unsqueeze(0)
        if self.use_tod and tod is not None:
            h = h + self.tod_emb(tod.reshape(-1) % 288).unsqueeze(1)
        hop = self.hop[idx][:, idx]
        sem = self.sem[idx][:, idx] if self.use_sem else None
        for layer in self.layers:
            h = layer(h, hop, sem)
        return self.out(h)


class NodeContextEncoder(nn.Module):
    """Node-wise temporal encoder used by the CNN-LLM and LSTM-LLM baselines.

    No graph is used: every node is encoded independently, and the resulting
    context C has the same width and role as the spatial context of M1.
    """

    def __init__(self, dim=64, mode="cnn", dropout=0.1, use_tod=False):
        super().__init__()
        self.mode = mode
        self.use_tod = bool(use_tod)
        if mode == "cnn":
            self.temporal = nn.Sequential(
                nn.Conv1d(1, dim, kernel_size=3, padding=1), nn.GELU(),
                nn.Conv1d(dim, dim, kernel_size=3, padding=1), nn.GELU())
            self.pool = nn.Linear(dim, 1)
        else:
            self.lstm = nn.LSTM(input_size=1, hidden_size=dim // 2, num_layers=2,
                                batch_first=True, bidirectional=True, dropout=dropout)
            self.pool = nn.Linear(dim, 1)
        if self.use_tod:
            self.tod_emb = nn.Embedding(288, dim)
            nn.init.zeros_(self.tod_emb.weight)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_norm, node_idx=None, tod=None):
        bsz, length, nodes = x_norm.shape
        seq = x_norm.permute(0, 2, 1).reshape(bsz * nodes, length, 1)
        if self.mode == "cnn":
            feat = self.temporal(seq.transpose(1, 2))                   # [B*N, d, L]
            score = self.pool(feat.transpose(1, 2))                     # [B*N, L, 1]
            weight = torch.softmax(score, dim=1)
            ctx = (feat * weight.transpose(1, 2)).sum(dim=-1)
        else:
            feat, _ = self.lstm(seq)                                   # [B*N, L, d]
            score = self.pool(feat)
            weight = torch.softmax(score, dim=1)
            ctx = (feat * weight).sum(dim=1)
        ctx = ctx.reshape(bsz, nodes, -1)
        if self.use_tod and tod is not None:
            ctx = ctx + self.tod_emb(tod.reshape(-1) % 288).unsqueeze(1)
        return self.out(self.drop(ctx))


class SpatialEncoder(nn.Module):
    """STG: static + adaptive adjacency, 2-layer graph conv, temporal attention pool.

    Input  x_norm: [B, L, N]   (already instance-standardized per node)
    Output C:      [B, N, d]   (one spatial context vector per node)
    """

    def __init__(self, num_nodes, adj, dim=64, adaptive_rank=16, dropout=0.1,
                 hyper_edges=0):
        super().__init__()
        self.num_nodes = num_nodes
        self.dim = dim
        self.register_buffer("adj_static", adj.clone())
        self.node_emb = nn.Parameter(torch.randn(num_nodes, adaptive_rank) * 0.1)
        self.adaptive_scale = nn.Parameter(torch.tensor(0.5))
        self.gc1 = nn.Linear(1, dim)
        self.gc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.time_score = nn.Linear(dim, 1)
        # learnable hyperedges (MSH-LLM / ST-HHOL style): corridor / region level
        self.hyper_edges = int(hyper_edges)
        if self.hyper_edges > 0:
            self.hyper_emb = nn.Parameter(torch.randn(self.hyper_edges, dim) * 0.1)
            self.hyper_alpha = nn.Parameter(torch.zeros(1))

    def _hyper_mix(self, ctx):
        assign = torch.softmax(ctx @ self.hyper_emb.t() / self.dim ** 0.5, dim=-1)  # [B,N,K]
        norm = assign.sum(dim=1).clamp(min=1e-6).unsqueeze(-1)                      # [B,K,1]
        hyper = torch.einsum("bnk,bnd->bkd", assign, ctx) / norm
        back = torch.einsum("bnk,bkd->bnd", assign, hyper)
        return ctx + self.hyper_alpha * back

    def _mixed_adj(self, node_idx=None):
        emb = self.node_emb if node_idx is None else self.node_emb[node_idx]
        static = self.adj_static if node_idx is None else self.adj_static[node_idx][:, node_idx]
        a_ad = F.softmax(F.relu(emb @ emb.t()), dim=-1)
        a = static + self.adaptive_scale * a_ad
        degree = a.sum(dim=1, keepdim=True).clamp(min=1e-6)
        d_inv = degree.pow(-0.5)
        return d_inv * a * d_inv.t()

    def forward(self, x_norm, node_idx=None):
        bsz, length, nodes = x_norm.shape
        adj = self._mixed_adj(node_idx)
        h = x_norm.reshape(bsz * length, nodes, 1)
        h = F.relu(self.gc1(torch.einsum("nm,bmc->bnc", adj, h)))
        h2 = F.relu(self.gc2(torch.einsum("nm,bmc->bnc", adj, h)))
        h = self.drop(h2 + h)
        h = h.reshape(bsz, length, nodes, -1)
        score = self.time_score(h).squeeze(-1)          # [B, L, N]
        weight = torch.softmax(score, dim=1)
        ctx = (weight.unsqueeze(-1) * h).sum(dim=1)     # [B, N, d]
        if self.hyper_edges > 0:
            ctx = self._hyper_mix(ctx)
        return ctx


class SELLM(nn.Module):
    def __init__(self, llm_path, token_len, word_size=1500, token_dim=256,
                 dropout=0.1, activation="relu", adapter_rank=16, dtype=torch.float32,
                 adj=None, spatial_dim=64, pred_len=None, adaptive_rank=16, layer_inject=False,
                 hyper_edges=0, spatial_mode="gcn", hop=None, lap_pe=None,
                 spatial_heads=4, spatial_layers=2, sem=None, use_tod=False, temporal_pool="attn", use_node_emb=True):
        super().__init__()
        self.step = int(token_len)
        self.word_size = int(word_size)
        self.pred_len = int(pred_len) if pred_len else int(token_len)
        # CNN-LLM / LSTM-LLM share the LLM interface without a graph, so the flag
        # cannot depend on adj alone.
        self.use_spatial = (adj is not None) or spatial_mode in ("cnn", "lstm")
        self._adj_supplied = adj is not None

        self.llm = AutoModel.from_pretrained(llm_path, torch_dtype=dtype)
        self.d_model = int(self.llm.config.hidden_size)
        for _, p in self.llm.named_parameters():
            p.requires_grad = False

        self.ts_encoder = MLP(self.step, self.d_model, token_dim, dropout, activation)
        self.ts_decoder = MLP(self.d_model, self.step, token_dim, dropout, activation)

        emb_w = self.llm.get_input_embeddings().weight
        self.vocab_size = int(emb_w.shape[0])
        self.proto_fc = nn.Linear(self.vocab_size, self.word_size)

        self.fuser = AlignFusionModel(self.d_model, self.word_size)
        self.llm = add_time_adapter(self.llm, self.d_model, adapter_rank)

        if self.use_spatial:
            self.spatial_mode = spatial_mode
            if spatial_mode in ("cnn", "lstm"):
                self.spatial = NodeContextEncoder(spatial_dim, mode=spatial_mode,
                                                  dropout=dropout, use_tod=use_tod)
            elif spatial_mode == "dyn":
                if hop is None or lap_pe is None:
                    raise ValueError("dynamic spatial mode needs hop and lap_pe")
                self.spatial = DynamicSpatialEncoder(adj.shape[0], hop, lap_pe, spatial_dim,
                                                     spatial_heads, spatial_layers, dropout,
                                                     sem=sem, use_tod=use_tod, temporal_pool=temporal_pool,
                                                     use_node_emb=use_node_emb)
            else:
                self.spatial = SpatialEncoder(adj.shape[0], adj, spatial_dim, adaptive_rank, dropout,
                                              hyper_edges=hyper_edges)
            self.spatial_proj = nn.Linear(spatial_dim, self.d_model)
            # gate starts at zero: training starts exactly at the SE-LLM function
            self.spatial_gate = nn.Parameter(torch.zeros(self.d_model))
            self.aux_head = nn.Linear(spatial_dim, self.pred_len)
            # per-layer injection (LVICL style): 24 scalar gates, all zero at init
            self.layer_inject = bool(layer_inject)
            self.num_layers = len(self.llm.layers)
            self.layer_proj = nn.ModuleList(
                [nn.Linear(spatial_dim, self.d_model) for _ in range(self.num_layers)])
            self.layer_gate = nn.Parameter(torch.zeros(self.num_layers))
            self._ctx_raw = None
            if self.layer_inject:
                for i, layer in enumerate(self.llm.layers):
                    layer.register_forward_hook(self._make_inject_hook(i))

    def _make_inject_hook(self, idx):
        def hook(module, args, output):
            if self._ctx_raw is None:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            ctx = (self.layer_proj[idx](self._ctx_raw) * self.layer_gate[idx]).unsqueeze(1)
            hidden = hidden + ctx.to(hidden.dtype)
            return (hidden,) + output[1:] if isinstance(output, tuple) else hidden
        return hook

    def _standardize(self, x):
        mu = x.mean(dim=1, keepdim=True).detach()
        xc = x - mu
        sig = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        return xc / sig, mu, sig

    def _destandardize(self, y, mu, sig, total_len):
        y = y * sig[:, 0, :].unsqueeze(1).repeat(1, total_len, 1)
        return y + mu[:, 0, :].unsqueeze(1).repeat(1, total_len, 1)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, node_idx=None, tod=None):
        x_norm, mu, sig = self._standardize(x_enc)
        bsz, _, nvars = x_norm.shape

        flat = x_norm.permute(0, 2, 1).contiguous().reshape(bsz * nvars, -1)
        tokens = flat.unfold(dimension=-1, size=self.step, step=self.step)
        n_tokens = tokens.shape[1]

        ts_emb = self.ts_encoder(tokens)

        spatial_ctx = None
        if self.use_spatial:
            spatial_ctx = self.spatial(x_norm, node_idx, tod)       # [B, n, d]
            proj = self.spatial_proj(spatial_ctx)                    # [B, N, D]
            proj = proj.unsqueeze(2).expand(-1, -1, n_tokens, -1)
            proj = proj.reshape(bsz * nvars, n_tokens, self.d_model)
            ts_emb = ts_emb + self.spatial_gate * proj
            self._ctx_raw = spatial_ctx.reshape(bsz * nvars, -1)     # for layer hooks

        proto = self.proto_fc(self.llm.get_input_embeddings().weight.t()).t()
        fused = self.fuser(ts_emb, proto)
        h = self.llm(inputs_embeds=fused.to(self.llm.dtype)).last_hidden_state
        self._ctx_raw = None
        y_tokens = self.ts_decoder(h)
        y = y_tokens.reshape(bsz, nvars, -1).permute(0, 2, 1).contiguous()
        y = self._destandardize(y, mu, sig, n_tokens * self.step)

        if self.use_spatial:
            return y, self.aux_head(spatial_ctx)
        return y







