from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import get_neighbors, js_divergence


def gcn_norm(edge_index: torch.Tensor, edge_weight: torch.Tensor | None, num_nodes: int,
             add_self_loops: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    device = edge_index.device
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32, device=device)
    else:
        edge_weight = edge_weight.float()
    if add_self_loops:
        loop = torch.arange(num_nodes, dtype=torch.long, device=device)
        loop_index = torch.stack([loop, loop], dim=0)
        loop_weight = torch.ones(num_nodes, dtype=edge_weight.dtype, device=device)
        edge_index = torch.cat([edge_index, loop_index], dim=1)
        edge_weight = torch.cat([edge_weight, loop_weight], dim=0)
    src, dst = edge_index[0], edge_index[1]
    deg = torch.zeros(num_nodes, dtype=edge_weight.dtype, device=device)
    deg.scatter_add_(0, dst, edge_weight)
    deg_inv_sqrt = deg.clamp_min(1e-12).pow(-0.5)
    norm = edge_weight * deg_inv_sqrt[src] * deg_inv_sqrt[dst]
    return edge_index, norm


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor | None = None) -> torch.Tensor:
        n = x.size(0)
        edge_index, norm = gcn_norm(edge_index, edge_weight, n, add_self_loops=True)
        src, dst = edge_index[0], edge_index[1]
        # Sparse matrix has rows=destination, cols=source, so A_norm @ X aggregates messages.
        adj = torch.sparse_coo_tensor(torch.stack([dst, src], dim=0), norm,
                                      size=(n, n), device=x.device).coalesce()
        out = torch.sparse.mm(adj, x)
        return self.lin(out)


class VictimGCN(nn.Module):
    """Two-layer GCN victim used by the reference pipeline."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNLayer(in_dim, hidden_dim)
        self.conv2 = GCNLayer(hidden_dim, out_dim)
        self.dropout = float(dropout)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor,
               edge_weight: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(x, edge_index, edge_weight=edge_weight)
        return F.relu(h)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor | None = None, return_emb: bool = False):
        h = self.encode(x, edge_index, edge_weight=edge_weight)
        h_drop = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.conv2(h_drop, edge_index, edge_weight=edge_weight)
        if return_emb:
            return logits, h
        return logits


class GraphTCRRectifier(nn.Module):
    """Sparse anchor-conditioned target-incident edge rectifier.

    The reference rectifier uses frozen-victim hidden representations as local node
    states and learns an edge down-weighting head plus a node-level intervention gate.
    """

    def __init__(self, hidden_dim: int, num_classes: int, mlp_hidden: int = 96):
        super().__init__()
        edge_in = hidden_dim * 4 + num_classes + 3  # z_v, z_j, |diff|, z_plus, p_plus, q_cf, q_sup, xi
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in, mlp_hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(mlp_hidden, mlp_hidden), nn.ReLU(),
            nn.Linear(mlp_hidden, 1),
        )
        gate_in = hidden_dim * 3 + num_classes + 1  # z_v, z_plus, suspicious mean, p_plus, xi
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in, mlp_hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(mlp_hidden, max(1, mlp_hidden // 2)), nn.ReLU(),
            nn.Linear(max(1, mlp_hidden // 2), 1),
        )

    def forward(self, v: int, edge_index_obs: torch.Tensor, emb: torch.Tensor, anchor: dict,
                force_alpha: Optional[float] = None) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, torch.Tensor, List[int]]:
        device = emb.device
        neighs = get_neighbors(edge_index_obs, v)
        if len(neighs) == 0:
            alpha = torch.tensor(0.0, device=device)
            return {}, alpha, torch.ones(edge_index_obs.size(1), dtype=torch.float32, device=device), neighs

        z_v = emb[int(v)]
        z_plus = anchor["z_plus"].to(device)
        p_plus = anchor["p_plus"].to(device)
        xi = anchor["xi"].view(1).to(device)
        q_cf = anchor.get("q_cf", {})
        q_sup = anchor.get("q_sup", {})

        if len(anchor.get("U_plus", set())) > 0:
            u_idx = torch.tensor(list(anchor["U_plus"]), dtype=torch.long, device=device)
            z_u = emb[u_idx].mean(dim=0)
        else:
            z_u = torch.zeros_like(z_v)

        gate_in = torch.cat([z_v, z_plus, z_u, p_plus, xi], dim=0)
        alpha = torch.sigmoid(self.gate_mlp(gate_in)).squeeze()
        if force_alpha is not None:
            alpha = torch.tensor(float(force_alpha), dtype=torch.float32, device=device)

        m_by_neighbor: Dict[int, torch.Tensor] = {}
        for j in neighs:
            z_j = emb[int(j)]
            qc = torch.tensor([float(q_cf.get(j, 0.0))], dtype=torch.float32, device=device)
            qs = torch.tensor([float(q_sup.get(j, 0.0))], dtype=torch.float32, device=device)
            edge_in = torch.cat([z_v, z_j, (z_v - z_j).abs(), z_plus, p_plus, qc, qs, xi], dim=0)
            m_by_neighbor[j] = torch.sigmoid(self.edge_mlp(edge_in).squeeze())

        edge_weight = torch.ones(edge_index_obs.size(1), dtype=torch.float32, device=device)
        src, dst = edge_index_obs[0], edge_index_obs[1]
        for j, m in m_by_neighbor.items():
            w = 1.0 - alpha * m
            mask = ((src == int(v)) & (dst == int(j))) | ((src == int(j)) & (dst == int(v)))
            edge_weight[mask] = w
        return m_by_neighbor, alpha, edge_weight, neighs
