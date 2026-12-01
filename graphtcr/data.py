from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from .utils import coalesce_edges, make_undirected


@dataclass
class GraphData:
    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor | None
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    num_classes: int

    @property
    def num_nodes(self) -> int:
        return int(self.x.size(0))

    @property
    def num_features(self) -> int:
        return int(self.x.size(1))

    def to(self, device: torch.device) -> "GraphData":
        return GraphData(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            y=None if self.y is None else self.y.to(device),
            train_mask=self.train_mask.to(device),
            val_mask=self.val_mask.to(device),
            test_mask=self.test_mask.to(device),
            num_classes=self.num_classes,
        )


def _row_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    denom = x.sum(dim=1, keepdim=True).clamp_min(eps)
    return x / denom


def _get_bool_mask(npz, key: str, n: int) -> torch.Tensor:
    if key in npz:
        arr = np.asarray(npz[key]).astype(bool)
        if arr.shape[0] != n:
            raise ValueError(f"{key} has shape {arr.shape}, expected first dimension {n}")
        return torch.from_numpy(arr).bool()
    return torch.zeros(n, dtype=torch.bool)


def _random_masks(y: torch.Tensor, seed: int = 42,
                  train_ratio: float = 0.6, val_ratio: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(y.numel())
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_train = int(train_ratio * n)
    n_val = int(val_ratio * n)
    train = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    test = torch.zeros(n, dtype=torch.bool)
    train[perm[:n_train]] = True
    val[perm[n_train:n_train + n_val]] = True
    test[perm[n_train + n_val:]] = True
    return train, val, test


def load_npz_graph(path: str | Path, normalize_features: bool = True,
                   make_undirected_graph: bool = True, seed: int = 42) -> GraphData:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Graph file not found: {path}")
    npz = np.load(path, allow_pickle=False)
    if "x" not in npz:
        raise KeyError("The .npz file must contain key 'x'.")
    if "edge_index" not in npz:
        raise KeyError("The .npz file must contain key 'edge_index'.")

    x = torch.as_tensor(np.asarray(npz["x"]), dtype=torch.float32)
    if x.dim() != 2:
        raise ValueError("x must have shape [num_nodes, num_features].")
    if normalize_features:
        x = _row_normalize(x)

    edge_index = torch.as_tensor(np.asarray(npz["edge_index"]), dtype=torch.long)
    if edge_index.dim() != 2:
        raise ValueError("edge_index must be a rank-2 integer array.")
    if edge_index.size(0) != 2 and edge_index.size(1) == 2:
        edge_index = edge_index.t().contiguous()
    if edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, E] or [E, 2].")
    edge_index, _ = coalesce_edges(edge_index, None, int(x.size(0)))
    if make_undirected_graph:
        edge_index = make_undirected(edge_index, int(x.size(0)))

    y = None
    num_classes = 0
    if "y" in npz:
        y = torch.as_tensor(np.asarray(npz["y"]), dtype=torch.long)
        if y.numel() != x.size(0):
            raise ValueError("y must have shape [num_nodes].")
        num_classes = int(y.max().item()) + 1
    elif "num_classes" in npz:
        num_classes = int(np.asarray(npz["num_classes"]).item())
    else:
        raise KeyError("The .npz file must contain 'y' or 'num_classes'.")

    train_mask = _get_bool_mask(npz, "train_mask", int(x.size(0)))
    val_mask = _get_bool_mask(npz, "val_mask", int(x.size(0)))
    test_mask = _get_bool_mask(npz, "test_mask", int(x.size(0)))
    if (train_mask.sum() == 0 or val_mask.sum() == 0 or test_mask.sum() == 0) and y is not None:
        train_mask, val_mask, test_mask = _random_masks(y, seed=seed)

    return GraphData(x=x, edge_index=edge_index, y=y, train_mask=train_mask,
                     val_mask=val_mask, test_mask=test_mask, num_classes=num_classes)


def load_graph_from_config(cfg) -> GraphData:
    return load_npz_graph(
        cfg.data.path,
        normalize_features=bool(getattr(cfg.data, "normalize_features", True)),
        make_undirected_graph=bool(getattr(cfg.data, "make_undirected", True)),
        seed=int(getattr(cfg, "seed", 42)),
    )
