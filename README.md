# ST-SELLM: Spatial-Temporal Augmented Large Language Model

Core implementation of **ST-SELLM**, a three-module chain that injects
node-agnostic spatial context into a frozen language model for traffic flow
prediction. This repository releases the model-side code only; the training
pipeline, dataset loaders, and evaluation scripts will be released after the
paper is accepted.

## Architecture

```
Input window X
   │
   ▼
M1  Spatial-Temporal Graph Encoder      -> context C  (one vector per node)
   │   temporal Conv1d x2 + attention pooling
   │   dynamic spatial attention with hop bias and daily-profile semantic bias
   │   Laplacian positional encoding + time-of-day embedding
   ▼
M2  Semantic Alignment Injector         -> token states E, layer states H
   │   patch tokenization (K = 4)
   │   cross-modal alignment with frozen vocabulary anchors
   │   token gate  E <- E + gamma * W_s C
   │   layer gates H^(l) <- H^(l) + g_l * C W_l^T   (g_l initialised to 0)
   ▼
M3  Temporal Adapter Decoder            -> prediction Y_hat
   │   frozen LLM backbone (e.g. Qwen2.5-0.5B)
   │   recurrent Time-Adapter on K/V projections
   │   decoder to the prediction horizon
   │   auxiliary head on C (training only; removed at inference)
```

Pink/trainable and blue/frozen components, the forward-pass pseudocode, and the
full experimental protocol are described in the manuscript.

## Files

| Path | Content |
|---|---|
| `st_sellm/model.py` | `SELLM` (M1–M3 chain), `DynamicSpatialEncoder`, `SpatialAttnLayer`, `SpatialEncoder`, `NodeContextEncoder`, patch tokenizer, vocabulary alignment, recurrent adapter |
| `st_sellm/graph_priors.py` | hop matrix, Laplacian positional encoding, daily-profile semantic graph, adjacency loader |
| `examples/build_model.py` | how to assemble the priors and the model, and run one forward pass |
| `requirements.txt` | minimal dependencies |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`model.py` only needs `torch` and `transformers`. A local backbone directory
(e.g. `Qwen/Qwen2.5-0.5B` downloaded from Hugging Face) is required; the
backbone is frozen and is not part of this repository.

## Quick start

```python
import torch
from st_sellm.model import SELLM
from st_sellm.graph_priors import hop_matrix, laplacian_pe, semantic_adjacency

nodes = 358
hop = hop_matrix("data/PEMS03", nodes)
lap = laplacian_pe("data/PEMS03", nodes, dim=12)
sem = semantic_adjacency(flow_train, train_end, topk=10)   # flow_train: [T, N]

model = SELLM(
    llm_path="Qwen2.5-0.5B",
    token_len=4, pred_len=12, word_size=512, token_dim=256,
    adj=torch.eye(nodes), spatial_dim=96,
    spatial_mode="dyn", hop=hop, lap_pe=lap, sem=sem,
    spatial_heads=8, spatial_layers=3,
    layer_inject=True, use_tod=True, temporal_pool="attn",
    use_node_emb=False,
).eval()

x = torch.randn(2, 12, nodes)          # [batch, history, nodes]
with torch.no_grad():
    y_hat, aux = model(x)              # y: [batch, horizon, nodes]
print(y_hat.shape, aux.shape)          # torch.Size([2, 12, 358]) ...
```

See `examples/build_model.py` for a runnable version with shape checks.

## Notes on scope

- The released code is the core of the method (M1–M3 and the graph priors).
- Training loops, dataset preprocessing, baseline implementations, and the
  reproducibility scripts are intentionally withheld until publication.
- Per-node identity embeddings are disabled by default; the model is designed
  to be applied to a road network with a different number of nodes without
  retraining the backbone.

## Citation

The paper is under review. If you use this code, please cite it once the final
version is available; a BibTeX entry will be added here.

## License

MIT License (see `LICENSE`).

