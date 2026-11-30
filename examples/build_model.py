"""Assemble graph priors and the ST-SELLM chain, then run one forward pass.

The demo uses random tensors, so it checks the shapes of the released modules
without requiring a dataset. Point `llm_path` to a local Hugging Face snapshot
of Qwen2.5-0.5B (or another decoder-only model) to execute it end to end.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from st_sellm.model import SELLM  # noqa: E402
from st_sellm.graph_priors import (  # noqa: E402
    hop_matrix, laplacian_pe, semantic_adjacency,
)

NODES = 32
HISTORY, HORIZON = 12, 12
LLM_PATH = "Qwen2.5-0.5B"          # local backbone directory


def synthetic_priors():
    """Synthetic adjacency, hop matrix, Laplacian PE, and daily-profile graph."""
    torch.manual_seed(0)
    adj = (torch.rand(NODES, NODES) < 0.08).float()
    adj = ((adj + adj.T) > 0).float()
    hop = torch.full((NODES, NODES), 6, dtype=torch.long)
    hop.fill_diagonal_(0)
    lap = torch.randn(NODES, 12) * 0.05
    sem = torch.zeros(NODES, NODES)
    return adj, hop, lap, sem


def main() -> None:
    adj, hop, lap, sem = synthetic_priors()
    model = SELLM(
        llm_path=LLM_PATH,
        token_len=4, pred_len=HORIZON, word_size=512, token_dim=256,
        adj=torch.eye(NODES), spatial_dim=96,
        spatial_mode="dyn", hop=hop, lap_pe=lap, sem=sem,
        spatial_heads=8, spatial_layers=3,
        layer_inject=True, use_tod=True, temporal_pool="attn",
        use_node_emb=False,
    ).eval()

    x = torch.randn(2, HISTORY, NODES)
    with torch.no_grad():
        y_hat = model(x, tod=torch.zeros(1, dtype=torch.long))
    aux = None
    if isinstance(y_hat, tuple):
        y_hat, aux = y_hat
    print("input  (batch, history, nodes):", tuple(x.shape))
    print("output (batch, horizon, nodes):", tuple(y_hat.shape))
    if aux is not None:
        print("aux    (batch, nodes, horizon):", tuple(aux.shape))


if __name__ == "__main__":
    main()


