from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .anchors import CounterfactualAnchorBuilder
from .data import GraphData
from .models import GraphTCRRectifier, VictimGCN
from .training import build_class_pools, frozen_outputs
from .utils import (
    accuracy,
    add_undirected_edges,
    build_adj_sets,
    ensure_dir,
    get_neighbors,
    second_best_class,
)


@torch.no_grad()
def targeted_edge_insertion_attack(v: int, budget: int, data: GraphData, victim: VictimGCN,
                                   clean_prob: torch.Tensor, clean_pred: torch.Tensor,
                                   class_pools: Dict[int, List[int]], base_adj_sets,
                                   candidate_cap: int = 45) -> Tuple[torch.Tensor, int, List[Tuple[str, int, int]]]:
    """Dataset-independent targeted structural sanity attack.

    The attack greedily adds target-incident edges from high-confidence nodes of
    the victim's second-best class for v.  It is intentionally lightweight and is
    meant for sanity checks; paper-scale benchmark attacks can be injected by
    replacing this function or by loading precomputed attacked graphs.
    """
    clean_class = int(clean_pred[int(v)])
    target = second_best_class(clean_prob[int(v)], exclude=clean_class)
    edge_adv = data.edge_index
    edits: List[Tuple[str, int, int]] = []
    forbidden = set(base_adj_sets[int(v)]) | {int(v)}
    add_pool = [u for u in class_pools[target] if u not in forbidden]
    add_pool = add_pool[:int(candidate_cap)]
    for _ in range(int(budget)):
        current = set(get_neighbors(edge_adv, int(v)))
        candidates = [u for u in add_pool if u not in current and int(u) != int(v)]
        candidates = candidates[:int(candidate_cap)]
        if not candidates:
            break
        best_u, best_score = None, -1e18
        for u in candidates:
            tmp_edge = add_undirected_edges(edge_adv, [(int(v), int(u))], data.num_nodes)
            logits = victim(data.x, tmp_edge)[int(v)]
            score = float((logits[target] - logits[clean_class]).detach().cpu())
            if score > best_score:
                best_score = score
                best_u = int(u)
        if best_u is None:
            break
        edge_adv = add_undirected_edges(edge_adv, [(int(v), best_u)], data.num_nodes)
        edits.append(("add", int(v), best_u))
    return edge_adv, target, edits


@torch.no_grad()
def defend_one(v: int, edge_index_obs: torch.Tensor, data: GraphData, victim: VictimGCN,
               rectifier: GraphTCRRectifier, anchor_builder: CounterfactualAnchorBuilder) -> Tuple[int, float, int]:
    rectifier.eval()
    anchor = anchor_builder(int(v), edge_index_obs)
    _, emb_obs = victim(data.x, edge_index_obs, return_emb=True)
    m_by_neighbor, alpha, edge_weight, _ = rectifier(int(v), edge_index_obs, emb_obs, anchor, force_alpha=None)
    logits_rec = victim(data.x, edge_index_obs, edge_weight=edge_weight)
    pred = int(logits_rec[int(v)].argmax())
    edits = sum(float(m.detach().cpu()) > 0.5 for m in m_by_neighbor.values())
    return pred, float(alpha.detach().cpu()), int(edits)


@torch.no_grad()
def defended_clean_accuracy(nodes: List[int], data: GraphData, victim: VictimGCN,
                            rectifier: GraphTCRRectifier, anchor_builder: CounterfactualAnchorBuilder) -> Tuple[float, float, float]:
    if data.y is None:
        return float("nan"), float("nan"), float("nan")
    correct, alphas, edits = 0, [], []
    for v in tqdm(nodes, desc="clean defense", leave=False):
        pred, alpha, e = defend_one(int(v), data.edge_index, data, victim, rectifier, anchor_builder)
        correct += int(pred == int(data.y[int(v)]))
        alphas.append(alpha)
        edits.append(e)
    return correct / max(1, len(nodes)), float(np.mean(alphas)), float(np.mean(edits))


def evaluate(cfg, data: GraphData, victim: VictimGCN, rectifier: GraphTCRRectifier, device: torch.device) -> pd.DataFrame:
    out_dir = ensure_dir(cfg.output_dir)
    victim.eval()
    rectifier.eval()
    clean_logits, clean_prob, clean_pred, _ = frozen_outputs(victim, data)
    class_pools = build_class_pools(clean_prob, clean_pred, data.num_classes, int(cfg.attack.high_conf_pool_per_class))
    base_adj_sets = build_adj_sets(data.edge_index, data.num_nodes)
    anchor_builder = CounterfactualAnchorBuilder(cfg, victim, data)

    test_nodes = torch.where(data.test_mask)[0].detach().cpu().tolist()
    if data.y is not None:
        clean_correct = [v for v in test_nodes if int(clean_pred[int(v)]) == int(data.y[int(v)])]
    else:
        clean_correct = test_nodes
    if len(clean_correct) == 0:
        raise ValueError("No clean-correct test nodes are available for attack evaluation.")

    clean_victim_acc = accuracy(clean_logits, data.y, data.test_mask) if data.y is not None else float("nan")
    # Use the full test set for clean accuracy if it is small, otherwise sample at attack target count.
    eval_targets = int(cfg.attack.eval_targets)
    rows = []
    for budget in cfg.attack.budgets:
        rng = np.random.default_rng(int(cfg.seed) + int(budget))
        targets = clean_correct.copy()
        rng.shuffle(targets)
        targets = targets[:min(eval_targets, len(targets))]

        victim_asr, victim_rr = [], []
        tcr_asr, tcr_rr, tcr_alpha, tcr_edits, latencies = [], [], [], [], []
        for v in tqdm(targets, desc=f"eval budget={budget}"):
            edge_adv, target_class, _ = targeted_edge_insertion_attack(
                int(v), int(budget), data, victim, clean_prob, clean_pred,
                class_pools, base_adj_sets, candidate_cap=int(cfg.attack.candidate_cap),
            )
            logits_adv = victim(data.x, edge_adv)
            pred_adv = int(logits_adv[int(v)].argmax())
            clean_victim_pred = int(clean_pred[int(v)])
            victim_asr.append(int(pred_adv == target_class))
            victim_rr.append(int(pred_adv == clean_victim_pred))

            t0 = time.time()
            pred_def, alpha, edit_count = defend_one(int(v), edge_adv, data, victim, rectifier, anchor_builder)
            latencies.append((time.time() - t0) * 1000.0)
            tcr_asr.append(int(pred_def == target_class))
            tcr_rr.append(int(pred_def == clean_victim_pred))
            tcr_alpha.append(alpha)
            tcr_edits.append(edit_count)

        clean_sample = test_nodes[:min(len(test_nodes), max(eval_targets, len(targets)))]
        clean_tcr_acc, clean_alpha, clean_edits = defended_clean_accuracy(clean_sample, data, victim, rectifier, anchor_builder)
        rows.append({
            "Budget": int(budget), "Method": "VictimOnly", "CleanAcc": clean_victim_acc,
            "ASR": float(np.mean(victim_asr)), "RR": float(np.mean(victim_rr)),
            "CleanDrop": 0.0, "Gate": np.nan, "Edits": np.nan, "Latency_ms": np.nan,
            "Targets": len(targets),
        })
        rows.append({
            "Budget": int(budget), "Method": "GraphTCR", "CleanAcc": clean_tcr_acc,
            "ASR": float(np.mean(tcr_asr)), "RR": float(np.mean(tcr_rr)),
            "CleanDrop": max(0.0, clean_victim_acc - clean_tcr_acc) if not np.isnan(clean_victim_acc) else float("nan"),
            "Gate": float(np.mean(tcr_alpha)), "Edits": float(np.mean(tcr_edits)),
            "Latency_ms": float(np.mean(latencies)), "Targets": len(targets),
        })

    df = pd.DataFrame(rows)
    csv_path = out_dir / "evaluation.csv"
    df.to_csv(csv_path, index=False)
    summary = df.groupby("Method", dropna=False).mean(numeric_only=True).reset_index()
    summary.to_csv(out_dir / "evaluation_summary.csv", index=False)
    print("Saved:", csv_path)
    print(summary)
    return df
