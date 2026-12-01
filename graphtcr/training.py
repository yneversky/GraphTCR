from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .anchors import CounterfactualAnchorBuilder
from .data import GraphData
from .models import GraphTCRRectifier, VictimGCN
from .utils import (
    accuracy,
    add_undirected_edges,
    build_adj_sets,
    ensure_dir,
    get_neighbors,
    js_divergence,
    margin_for_class,
    second_best_class,
)


def build_victim_from_config(cfg, data: GraphData) -> VictimGCN:
    return VictimGCN(
        in_dim=data.num_features,
        hidden_dim=int(cfg.victim.hidden_dim),
        out_dim=int(data.num_classes),
        dropout=float(cfg.victim.dropout),
    )


def train_victim(cfg, data: GraphData, device: torch.device) -> Tuple[VictimGCN, Path]:
    if data.y is None:
        raise ValueError("Victim training requires labels y in the .npz graph.")
    ckpt_dir = ensure_dir(cfg.checkpoint_dir)
    out_dir = ensure_dir(cfg.output_dir)
    victim = build_victim_from_config(cfg, data).to(device)
    opt = torch.optim.Adam(victim.parameters(), lr=float(cfg.victim.lr), weight_decay=float(cfg.victim.weight_decay))

    best_state: Dict[str, torch.Tensor] | None = None
    best_val = -1.0
    patience = 0
    history = []
    for epoch in tqdm(range(1, int(cfg.victim.epochs) + 1), desc="train victim"):
        victim.train()
        opt.zero_grad()
        logits = victim(data.x, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        victim.eval()
        with torch.no_grad():
            logits = victim(data.x, data.edge_index)
            train_acc = accuracy(logits, data.y, data.train_mask)
            val_acc = accuracy(logits, data.y, data.val_mask)
            test_acc = accuracy(logits, data.y, data.test_mask)
        history.append({"epoch": epoch, "loss": float(loss.item()), "train_acc": train_acc,
                        "val_acc": val_acc, "test_acc": test_acc})
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in victim.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= int(cfg.victim.patience):
            break

    if best_state is None:
        raise RuntimeError("Victim training failed to produce a checkpoint.")
    victim.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    victim.eval()
    for p in victim.parameters():
        p.requires_grad_(False)

    ckpt_path = ckpt_dir / "victim_gcn.pt"
    torch.save({"state_dict": best_state, "config": cfg.config_path if hasattr(cfg, "config_path") else None}, ckpt_path)
    with (out_dir / "victim_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return victim, ckpt_path


def load_victim(cfg, data: GraphData, device: torch.device) -> VictimGCN:
    victim = build_victim_from_config(cfg, data).to(device)
    ckpt_path = Path(cfg.checkpoint_dir) / "victim_gcn.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Victim checkpoint not found: {ckpt_path}. Run train_victim.py first.")
    payload = torch.load(ckpt_path, map_location=device)
    victim.load_state_dict(payload["state_dict"])
    victim.eval()
    for p in victim.parameters():
        p.requires_grad_(False)
    return victim


@torch.no_grad()
def frozen_outputs(victim: VictimGCN, data: GraphData) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    victim.eval()
    logits, emb = victim(data.x, data.edge_index, return_emb=True)
    prob = logits.softmax(dim=-1)
    pred = logits.argmax(dim=-1)
    return logits, prob, pred, emb


def build_class_pools(clean_prob: torch.Tensor, clean_pred: torch.Tensor, num_classes: int,
                      cap_per_class: int) -> Dict[int, List[int]]:
    conf = clean_prob.max(dim=-1).values.detach().cpu()
    pred = clean_pred.detach().cpu()
    pools: Dict[int, List[int]] = {}
    for c in range(num_classes):
        idx = [i for i in range(pred.numel()) if int(pred[i]) == c]
        idx = sorted(idx, key=lambda i: float(conf[i]), reverse=True)
        pools[c] = idx[:int(cap_per_class)]
    return pools


def synthetic_corrupt(v: int, data: GraphData, base_adj_sets, class_pools: Dict[int, List[int]],
                      clean_prob: torch.Tensor, clean_pred: torch.Tensor, budget: int) -> Tuple[torch.Tensor, List[int]]:
    p_v = clean_prob[int(v)]
    y_hat = int(clean_pred[int(v)])
    target = second_best_class(p_v, exclude=y_hat)
    forbidden = set(base_adj_sets[int(v)]) | {int(v)}
    candidates = [u for u in class_pools[target] if u not in forbidden]
    if len(candidates) == 0:
        return data.edge_index, []
    random.shuffle(candidates)
    chosen = candidates[:int(budget)]
    edge_cor = add_undirected_edges(data.edge_index, [(int(v), int(u)) for u in chosen], data.num_nodes)
    return edge_cor, chosen


def recovery_weight(anchor: dict, rect_cfg, training: bool = False) -> torch.Tensor:
    p_obs, p_plus = anchor["p_obs"], anchor["p_plus"]
    z_obs, z_plus = anchor["z_obs"], anchor["z_plus"]
    d = js_divergence(p_obs, p_plus) + 0.5 * (1.0 - F.cosine_similarity(
        z_obs.view(1, -1), z_plus.view(1, -1)).squeeze())
    w = torch.exp(-anchor["xi"] / float(rect_cfg.tau_xi)) * d / (d + float(rect_cfg.kappa))
    min_w = float(getattr(rect_cfg, "min_train_recovery_w", 0.0)) if training else 0.0
    if min_w > 0 and len(anchor.get("q_cf", {})) > 0:
        w = torch.maximum(w, torch.tensor(min_w, dtype=torch.float32, device=w.device))
    return w.detach().clamp(0.0, 1.0)


def graph_tcr_loss(v: int, edge_index_obs: torch.Tensor, injected_neighbors: List[int],
                   data: GraphData, victim: VictimGCN, rectifier: GraphTCRRectifier,
                   anchor_builder: CounterfactualAnchorBuilder, rect_cfg,
                   force_alpha: Optional[float]) -> Tuple[torch.Tensor, dict]:
    anchor = anchor_builder(int(v), edge_index_obs)
    with torch.no_grad():
        _, emb_obs = victim(data.x, edge_index_obs, return_emb=True)
    m_by_neighbor, alpha, edge_weight, _ = rectifier(int(v), edge_index_obs, emb_obs, anchor, force_alpha=force_alpha)
    logits_rec, emb_rec = victim(data.x, edge_index_obs, edge_weight=edge_weight, return_emb=True)
    p_rec = logits_rec[int(v)].softmax(dim=-1)
    z_rec = emb_rec[int(v)]
    z_plus = anchor["z_plus"].to(data.x.device)
    p_plus = anchor["p_plus"].to(data.x.device)
    y_plus = int(p_plus.argmax())

    wv = recovery_weight(anchor, rect_cfg, training=True)
    pred_loss = F.kl_div(p_rec.clamp_min(1e-12).log(), p_plus, reduction="sum") + \
        F.kl_div(p_plus.clamp_min(1e-12).log(), p_rec, reduction="sum")
    rep_loss = 1.0 - F.cosine_similarity(z_rec.view(1, -1), z_plus.view(1, -1)).squeeze()
    mar = margin_for_class(logits_rec[int(v)], y_plus)
    margin_loss = F.relu(float(rect_cfg.anchor_margin) - mar)
    Lanch = wv * (float(rect_cfg.lambda_pred) * pred_loss +
                  float(rect_cfg.lambda_rep) * rep_loss +
                  float(rect_cfg.lambda_margin) * margin_loss)

    injected = set(int(j) for j in injected_neighbors)
    edge_losses, sparse_terms, preserve_terms = [], [], []
    for j, m in m_by_neighbor.items():
        y_cf = 1.0 if (int(j) in injected or int(j) in anchor.get("U_plus", set())) else 0.0
        y_t = torch.tensor(float(y_cf), dtype=torch.float32, device=data.x.device)
        edge_losses.append(F.binary_cross_entropy(m, y_t))
        sparse_terms.append(m)
        qsup = float(anchor.get("q_sup", {}).get(int(j), 0.0))
        if qsup > 0:
            preserve_terms.append(torch.tensor(qsup, dtype=torch.float32, device=data.x.device) * m)
    if len(edge_losses) == 0:
        Ledit = torch.tensor(0.0, dtype=torch.float32, device=data.x.device)
    else:
        Ledge = torch.stack(edge_losses).mean()
        Lsparse = torch.stack(sparse_terms).mean()
        Lpres = torch.stack(preserve_terms).mean() if preserve_terms else torch.tensor(0.0, device=data.x.device)
        Ledit = float(rect_cfg.lambda_edge) * Ledge + float(rect_cfg.lambda_sparse) * Lsparse + float(rect_cfg.lambda_preserve) * Lpres

    Lgate = (1.0 - wv) * alpha.pow(2)
    loss = Lanch + Ledit + float(rect_cfg.lambda_gate) * Lgate
    stats = {"loss": float(loss.detach().cpu()), "alpha": float(alpha.detach().cpu()), "w": float(wv.detach().cpu())}
    return loss, stats


def train_rectifier(cfg, data: GraphData, victim: VictimGCN, device: torch.device) -> Tuple[GraphTCRRectifier, Path]:
    ckpt_dir = ensure_dir(cfg.checkpoint_dir)
    out_dir = ensure_dir(cfg.output_dir)
    clean_logits, clean_prob, clean_pred, _ = frozen_outputs(victim, data)
    class_pools = build_class_pools(clean_prob, clean_pred, data.num_classes, int(cfg.attack.high_conf_pool_per_class))
    base_adj_sets = build_adj_sets(data.edge_index, data.num_nodes)
    anchor_builder = CounterfactualAnchorBuilder(cfg, victim, data)
    rectifier = GraphTCRRectifier(
        hidden_dim=int(cfg.victim.hidden_dim),
        num_classes=int(data.num_classes),
        mlp_hidden=int(cfg.rectifier.mlp_hidden),
    ).to(device)
    opt = torch.optim.Adam(rectifier.parameters(), lr=float(cfg.rectifier.lr), weight_decay=float(cfg.rectifier.weight_decay))
    train_nodes = torch.where(data.train_mask)[0].detach().cpu().tolist()
    if len(train_nodes) == 0:
        raise ValueError("No training nodes found in train_mask.")

    history = []

    def run_stage(stage_name: str, epochs: int, force_alpha: Optional[float]) -> None:
        rectifier.train()
        for epoch in range(1, int(epochs) + 1):
            losses, alphas, weights = [], [], []
            sample_size = min(int(cfg.rectifier.train_nodes_per_epoch), len(train_nodes))
            nodes = random.sample(train_nodes, sample_size)
            iterator = tqdm(nodes, desc=f"{stage_name} {epoch}/{epochs}", leave=False)
            for v in iterator:
                budget = random.randint(1, max(1, int(cfg.rectifier.synthetic_budget)))
                edge_cor, injected = synthetic_corrupt(v, data, base_adj_sets, class_pools, clean_prob, clean_pred, budget)
                opt.zero_grad()
                loss, st = graph_tcr_loss(v, edge_cor, injected, data, victim, rectifier, anchor_builder,
                                          cfg.rectifier, force_alpha=force_alpha)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rectifier.parameters(), float(cfg.rectifier.grad_clip))
                opt.step()

                if force_alpha is None and random.random() < float(getattr(cfg.rectifier, "identity_calib_prob", 0.0)):
                    # Lightweight clean identity calibration.  It suppresses unnecessary edits on benign views.
                    opt.zero_grad()
                    anchor_clean = anchor_builder(v, data.edge_index)
                    with torch.no_grad():
                        _, emb_clean = victim(data.x, data.edge_index, return_emb=True)
                    m_clean, alpha_clean, ew_clean, _ = rectifier(v, data.edge_index, emb_clean, anchor_clean)
                    logits_clean_rec = victim(data.x, data.edge_index, edge_weight=ew_clean)
                    p_clean_rec = logits_clean_rec[v].softmax(dim=-1)
                    p_ref = clean_prob[v].detach()
                    id_pred = F.kl_div(p_clean_rec.clamp_min(1e-12).log(), p_ref, reduction="sum")
                    id_sparse = torch.stack(list(m_clean.values())).mean() if m_clean else torch.tensor(0.0, device=device)
                    id_loss = id_pred + float(cfg.rectifier.identity_gate_weight) * alpha_clean.pow(2) + \
                        float(cfg.rectifier.identity_sparse_weight) * id_sparse
                    id_loss.backward()
                    torch.nn.utils.clip_grad_norm_(rectifier.parameters(), float(cfg.rectifier.grad_clip))
                    opt.step()

                losses.append(st["loss"])
                alphas.append(st["alpha"])
                weights.append(st["w"])
                iterator.set_postfix(loss=np.mean(losses), alpha=np.mean(alphas), w=np.mean(weights))
            row = {"stage": stage_name, "epoch": epoch, "loss": float(np.mean(losses)),
                   "alpha": float(np.mean(alphas)), "w": float(np.mean(weights))}
            history.append(row)
            print(row)

    run_stage("stage1_forced_recovery", int(cfg.rectifier.stage1_epochs), force_alpha=1.0)
    run_stage("stage2_learned_gate", int(cfg.rectifier.stage2_epochs), force_alpha=None)

    ckpt_path = ckpt_dir / "graphtcr_rectifier.pt"
    torch.save({"state_dict": rectifier.state_dict(),
                "config": cfg.config_path if hasattr(cfg, "config_path") else None}, ckpt_path)
    with (out_dir / "rectifier_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return rectifier, ckpt_path


def load_rectifier(cfg, data: GraphData, device: torch.device) -> GraphTCRRectifier:
    rectifier = GraphTCRRectifier(
        hidden_dim=int(cfg.victim.hidden_dim),
        num_classes=int(data.num_classes),
        mlp_hidden=int(cfg.rectifier.mlp_hidden),
    ).to(device)
    ckpt_path = Path(cfg.checkpoint_dir) / "graphtcr_rectifier.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Rectifier checkpoint not found: {ckpt_path}. Run train_rectifier.py first.")
    payload = torch.load(ckpt_path, map_location=device)
    rectifier.load_state_dict(payload["state_dict"])
    rectifier.eval()
    return rectifier
