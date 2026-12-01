from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple

import numpy as np
import torch


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def edge_key(i: int, j: int) -> Tuple[int, int]:
    return (int(i), int(j)) if int(i) <= int(j) else (int(j), int(i))


def coalesce_edges(edge_index: torch.Tensor, edge_weight: torch.Tensor | None = None,
                   num_nodes: int | None = None) -> Tuple[torch.Tensor, torch.Tensor | None]:
    """Coalesce duplicate directed edges and sum weights if given."""
    if edge_index.numel() == 0:
        return edge_index.long(), edge_weight
    if num_nodes is None:
        num_nodes = int(edge_index.max().item()) + 1
    edge_index = edge_index.long()
    row, col = edge_index[0], edge_index[1]
    keys = row * int(num_nodes) + col
    order = torch.argsort(keys)
    keys = keys[order]
    row = row[order]
    col = col[order]
    uniq, inverse = torch.unique_consecutive(keys, return_inverse=True)
    out_row = torch.empty_like(uniq)
    out_col = torch.empty_like(uniq)
    # Recover row/col from keys; this also avoids a Python loop for edges.
    out_row = torch.div(uniq, int(num_nodes), rounding_mode="floor")
    out_col = uniq % int(num_nodes)
    out_ei = torch.stack([out_row, out_col], dim=0).long()
    if edge_weight is None:
        return out_ei, None
    ew = edge_weight[order]
    out_w = torch.zeros(uniq.numel(), dtype=ew.dtype, device=ew.device)
    out_w.scatter_add_(0, inverse, ew)
    return out_ei, out_w


def make_undirected(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    rev = edge_index.flip(0)
    out = torch.cat([edge_index, rev], dim=1)
    out, _ = coalesce_edges(out, None, num_nodes)
    return out


def add_undirected_edges(edge_index: torch.Tensor, edges: Sequence[Tuple[int, int]],
                         num_nodes: int) -> torch.Tensor:
    if len(edges) == 0:
        return edge_index
    add = []
    for i, j in edges:
        if int(i) == int(j):
            continue
        add.append([int(i), int(j)])
        add.append([int(j), int(i)])
    if len(add) == 0:
        return edge_index
    add_t = torch.tensor(add, dtype=torch.long, device=edge_index.device).t().contiguous()
    out = torch.cat([edge_index, add_t], dim=1)
    out, _ = coalesce_edges(out, None, num_nodes)
    return out


def remove_target_edges(edge_index: torch.Tensor, v: int, neighbors: Iterable[int]) -> torch.Tensor:
    neighs = {int(j) for j in neighbors}
    if not neighs:
        return edge_index
    src, dst = edge_index[0], edge_index[1]
    mask = torch.ones(src.size(0), dtype=torch.bool, device=edge_index.device)
    for j in neighs:
        mask &= ~(((src == int(v)) & (dst == j)) | ((src == j) & (dst == int(v))))
    return edge_index[:, mask]


def get_neighbors(edge_index: torch.Tensor, v: int) -> List[int]:
    src, dst = edge_index[0], edge_index[1]
    nbr = torch.cat([dst[src == int(v)], src[dst == int(v)]], dim=0)
    return sorted(set(int(x) for x in nbr.detach().cpu().tolist() if int(x) != int(v)))


def build_adj_sets(edge_index: torch.Tensor, num_nodes: int) -> List[Set[int]]:
    adj = [set() for _ in range(int(num_nodes))]
    ei = edge_index.detach().cpu()
    for a, b in ei.t().tolist():
        if int(a) != int(b):
            adj[int(a)].add(int(b))
            adj[int(b)].add(int(a))
    return adj


def random_undirected_edge_dropout(edge_index: torch.Tensor, drop_rate: float, num_nodes: int,
                                   rng: random.Random | None = None) -> torch.Tensor:
    if drop_rate <= 0:
        return edge_index
    rng = rng or random
    ei = edge_index.detach().cpu()
    pairs = sorted(set(edge_key(int(a), int(b)) for a, b in ei.t().tolist() if int(a) != int(b)))
    keep = [p for p in pairs if rng.random() >= drop_rate]
    if len(keep) == len(pairs):
        return edge_index
    if not keep:
        keep = pairs[:1]
    directed = []
    for i, j in keep:
        directed.append([i, j])
        directed.append([j, i])
    out = torch.tensor(directed, dtype=torch.long, device=edge_index.device).t().contiguous()
    out, _ = coalesce_edges(out, None, num_nodes)
    return out


def entropy(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = p.clamp_min(eps)
    return -(p * p.log()).sum(dim=-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    m = 0.5 * (p + q)
    return 0.5 * (p * (p.log() - m.clamp_min(eps).log())).sum() + \
        0.5 * (q * (q.log() - m.clamp_min(eps).log())).sum()


def margin_for_class(logits_v: torch.Tensor, c: int) -> torch.Tensor:
    if logits_v.numel() <= 1:
        return logits_v[c]
    other = torch.cat([logits_v[:c], logits_v[c + 1:]])
    return logits_v[c] - other.max()


def second_best_class(prob_v: torch.Tensor, exclude: int | None = None) -> int:
    order = torch.argsort(prob_v, descending=True).detach().cpu().tolist()
    for c in order:
        if exclude is None or int(c) != int(exclude):
            return int(c)
    return int(order[0])


def accuracy(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    if mask.sum().item() == 0:
        return float("nan")
    pred = logits.argmax(dim=-1)
    return float((pred[mask] == y[mask]).float().mean().item())
