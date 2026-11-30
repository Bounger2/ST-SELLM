"""Graph structural priors for the dynamic spatial encoder.

Provides, for one dataset:
  * hop:     shortest-path hop count between nodes (capped), used as attention bias
  * lap_pe:  Laplacian positional encoding (smallest non-trivial eigenvectors)
  * sem:     daily-profile semantic adjacency (top-k correlation)

All priors are derived only from the adjacency matrix and the training split of
the dataset; they contain no trainable parameters and no node identity.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch


def load_adjacency(dataset_root: str | Path, num_nodes: int) -> np.ndarray:
    """Load the shipped adjacency of a dataset (pkl / npy)."""
    folder = Path(dataset_root)
    for name in sorted(folder.glob("adj_*.pkl")) + sorted(folder.glob("adj*.npy")):
        path = folder / name
        if path.suffix == ".npy":
            adj = np.load(path, allow_pickle=False)
        else:
            with open(path, "rb") as fh:
                obj = pickle.load(fh)
            adj = obj if isinstance(obj, np.ndarray) else next(
                (x for x in obj if isinstance(x, np.ndarray) and x.ndim == 2), None)
        if adj is not None and adj.shape == (num_nodes, num_nodes):
            return np.asarray(adj, dtype=np.float32)
    raise FileNotFoundError(f"no adjacency of shape ({num_nodes}, {num_nodes}) in {folder}")


def hop_matrix(dataset_root: str | Path, num_nodes: int, max_hop: int = 6) -> torch.Tensor:
    """Shortest-path hop count, capped at max_hop (unreachable -> max_hop)."""
    adj = load_adjacency(dataset_root, num_nodes) > 0
    hop = np.full((num_nodes, num_nodes), max_hop, dtype=np.int64)
    np.fill_diagonal(hop, 0)
    frontier = np.eye(num_nodes, dtype=bool)
    for step in range(1, max_hop + 1):
        frontier = (frontier.astype(np.float32) @ adj.astype(np.float32)) > 0
        hop[(frontier) & (hop == max_hop)] = step
    return torch.from_numpy(hop)


def laplacian_pe(dataset_root: str | Path, num_nodes: int, dim: int = 12) -> torch.Tensor:
    """Eigenvectors of the normalized Laplacian with the smallest non-trivial values."""
    adj = load_adjacency(dataset_root, num_nodes)
    adj = np.maximum(adj, adj.T)
    a_hat = adj + np.eye(num_nodes, dtype=np.float32)
    deg = a_hat.sum(axis=1, keepdims=True)
    d_inv = np.power(deg, -0.5, dtype=np.float32)
    norm = d_inv * a_hat * d_inv.T
    lap = np.eye(num_nodes, dtype=np.float32) - norm
    vals, vecs = np.linalg.eigh(lap)
    order = np.argsort(vals)
    vecs = vecs[:, order][:, 1:dim + 1]
    return torch.from_numpy(vecs.astype(np.float32))


def semantic_adjacency(flow: np.ndarray, train_end: int, topk: int = 10) -> torch.Tensor:
    """Symmetric top-k graph over daily-profile correlation.

    Args:
        flow: [T, N] training series (traffic channel).
        train_end: number of timesteps that belong to training.
        topk: number of neighbours kept per node.
    """
    series = np.asarray(flow[:train_end], dtype=np.float32)
    steps_per_day = 288
    days = series.shape[0] // steps_per_day
    day = series[: days * steps_per_day].reshape(days, steps_per_day, series.shape[1])
    prof = day.mean(axis=1).T
    prof = (prof - prof.mean(axis=0, keepdims=True)) / (prof.std(axis=0, keepdims=True) + 1e-6)
    corr = np.nan_to_num(prof @ prof.T / prof.shape[0])
    np.fill_diagonal(corr, -np.inf)
    k = min(topk, corr.shape[0] - 1)
    idx = np.argpartition(-corr, k, axis=1)[:, :k]
    adj = np.zeros_like(corr, dtype=np.float32)
    rows = np.repeat(np.arange(corr.shape[0]), k)
    adj[rows, idx.ravel()] = 1.0
    adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 0.0)
    return torch.from_numpy(adj)
