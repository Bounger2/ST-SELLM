"""Graph structural priors for the dynamic spatial encoder (PDFormer-style).

Provides, for one dataset directory:
  * hop:     shortest-path hop count between nodes (capped), used as attention bias
  * lap_pe:  Laplacian positional encoding (smallest non-trivial eigenvectors)
  * sem:     daily-profile semantic adjacency (top-k correlation)

All priors are derived only from the adjacency matrix (and, for the semantic
graph, from the training split of the flow series); they contain no trainable
parameters and no node identity.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch


def load_adjacency(dataset_dir: str | Path, num_nodes: int) -> np.ndarray:
    """Load the adjacency shipped with a dataset directory.

    The expected layout is the one used by the released preprocessed datasets:
    ``adj_<name>.pkl`` (preferred, distance variant as a fallback), ``adj*.npy``,
    or ``sz_adj.csv`` for SZ_SPEED.
    """
    folder = Path(dataset_dir)
    candidates = [p for p in sorted(folder.glob("adj_*.pkl")) if "distance" not in p.name]
    candidates += [p for p in sorted(folder.glob("adj_*.pkl")) if "distance" in p.name]
    candidates += sorted(folder.glob("adj*.npy"))
    csv = folder / "sz_adj.csv"
    for path in candidates + ([csv] if csv.exists() else []):
        if path.suffix == ".csv":
            adj = np.loadtxt(path, delimiter=",", dtype=np.float32)
        elif path.suffix == ".npy":
            adj = np.load(path, allow_pickle=False)
        else:
            with open(path, "rb") as fh:
                obj = pickle.load(fh)
            if isinstance(obj, np.ndarray):
                adj = obj
            else:
                adj = next((x for x in obj if isinstance(x, np.ndarray) and x.ndim == 2), None)
        if adj is not None and np.asarray(adj).shape == (num_nodes, num_nodes):
            return np.asarray(adj, dtype=np.float32)
    raise FileNotFoundError(f"no adjacency of shape ({num_nodes}, {num_nodes}) in {folder}")


def _raw_adjacency(dataset_dir: str | Path, num_nodes: int) -> np.ndarray:
    adj = load_adjacency(dataset_dir, num_nodes)
    if adj.shape != (num_nodes, num_nodes):
        raise ValueError(f"adjacency {adj.shape} != ({num_nodes}, {num_nodes})")
    adj = np.maximum(adj, adj.T)
    return np.where(adj > 0, adj, 0.0)


def hop_matrix(dataset_dir: str | Path, num_nodes: int, max_hop: int = 6) -> torch.Tensor:
    """Shortest-path hop count, capped at ``max_hop`` (unreachable -> max_hop)."""
    adj = _raw_adjacency(dataset_dir, num_nodes)
    a = (adj > 0).astype(np.float32)
    np.fill_diagonal(a, 1.0)
    hop = np.full((num_nodes, num_nodes), max_hop, dtype=np.float32)
    frontier = np.eye(num_nodes, dtype=bool)
    reached = frontier.copy()
    hop[reached] = 0.0
    for step in range(1, max_hop + 1):
        frontier = (frontier.astype(np.float32) @ a) > 0
        frontier &= ~reached
        hop[frontier] = float(step)
        reached |= frontier
    return torch.from_numpy(hop)


def laplacian_pe(dataset_dir: str | Path, num_nodes: int, dim: int = 8) -> torch.Tensor:
    """Eigenvectors of the normalized Laplacian with the smallest non-trivial values."""
    adj = _raw_adjacency(dataset_dir, num_nodes)
    a = adj + np.eye(num_nodes, dtype=np.float32)
    d = a.sum(axis=1)
    d_inv = np.power(np.maximum(d, 1e-6), -0.5)
    lap = np.eye(num_nodes, dtype=np.float64) - d_inv[:, None] * a * d_inv[None, :]
    eigval, eigvec = np.linalg.eigh(lap)
    order = np.argsort(eigval)
    eigvec = eigvec[:, order][:, 1:dim + 1]
    if eigvec.shape[1] < dim:
        eigvec = np.pad(eigvec, ((0, 0), (0, dim - eigvec.shape[1])))
    return torch.from_numpy(eigvec.astype(np.float32))


def semantic_adjacency(flow: np.ndarray, train_end: int, topk: int = 10,
                       steps_per_day: int = 288, min_corr: float = 0.5) -> torch.Tensor:
    """Correlation-based semantic graph over node daily profiles.

    Mirrors PDFormer's semantic (pattern) graph without any external data: nodes
    with similar mean daily profiles are linked even if they are far apart on the
    road network.  Returns a symmetric 0/1 tensor [N, N] with a zero diagonal.

    Args:
        flow: [T, N, C] traffic series; the first channel is used.
        train_end: number of timesteps that belong to the training split.
        topk: number of neighbours kept per node.
        steps_per_day: 288 for 5-minute data.
        min_corr: minimum correlation for a neighbour to be kept.
    """
    data = np.asarray(flow[:train_end, :, 0], dtype=np.float64)
    days = data.shape[0] // steps_per_day
    if days < 2:
        return torch.zeros(data.shape[1], data.shape[1])
    profile = data[:days * steps_per_day].reshape(days, steps_per_day, -1).mean(axis=0).T
    profile = profile - profile.mean(axis=1, keepdims=True)
    profile = profile / np.maximum(profile.std(axis=1, keepdims=True), 1e-6)
    corr = profile @ profile.T / profile.shape[1]
    np.fill_diagonal(corr, 0.0)
    adj = np.zeros_like(corr)
    k = min(topk, corr.shape[1] - 1)
    for i in range(corr.shape[0]):
        idx = np.argpartition(-corr[i], k)[:k]
        keep = idx[corr[i, idx] >= min_corr]
        adj[i, keep] = 1.0
    adj = np.maximum(adj, adj.T)
    return torch.from_numpy(adj.astype(np.float32))
