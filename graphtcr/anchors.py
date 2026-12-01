from __future__ import annotations

import random
from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F

from .data import GraphData
from .utils import (
    entropy,
    get_neighbors,
    js_divergence,
    margin_for_class,
    random_undirected_edge_dropout,
    remove_target_edges,
)


class CounterfactualAnchorBuilder:
    """Group-level counterfactual anchor construction.

    Given an observed graph and a queried target node, this builder removes
    influential groups of target-incident neighbors, scores the resulting
    counterfactual views, aggregates reliable views, and returns an anchor plus
    edge-level deletion/preservation priors.
    """

    def __init__(self, cfg, victim: torch.nn.Module, data: GraphData):
        self.cfg = cfg
        self.victim = victim
        self.data = data
        self.num_nodes = data.num_nodes

    @torch.no_grad()
    def __call__(self, v: int, edge_index_obs: torch.Tensor) -> dict:
        cfg = self.cfg.anchor
        victim = self.victim
        x = self.data.x
        device = x.device

        logits_obs, emb_obs = victim(x, edge_index_obs, return_emb=True)
        p_obs = logits_obs[int(v)].softmax(dim=-1)
        z_obs = emb_obs[int(v)]
        y_obs = int(p_obs.argmax())
        m_obs = margin_for_class(logits_obs[int(v)], y_obs)
        neighs = get_neighbors(edge_index_obs, int(v))
        candidates: List[dict] = []

        def eval_group(group) -> dict:
            U = set(int(j) for j in group)
            ei_u = remove_target_edges(edge_index_obs, int(v), U)
            logits_u, emb_u = victim(x, ei_u, return_emb=True)
            p_u = logits_u[int(v)].softmax(dim=-1)
            z_u = emb_u[int(v)]
            m_u = margin_for_class(logits_u[int(v)], y_obs)
            infl = js_divergence(p_obs, p_u)
            infl = infl + cfg.lambda_z_influence * (1.0 - F.cosine_similarity(
                z_obs.view(1, -1), z_u.view(1, -1)).squeeze())
            infl = infl + cfg.lambda_margin_influence * F.relu(m_obs - m_u)
            return {
                "kind": "cf",
                "U": U,
                "edge_index": ei_u,
                "logits_all": logits_u,
                "logits": logits_u[int(v)],
                "z": z_u,
                "p": p_u,
                "influence": infl,
            }

        singleton_records: List[Tuple[int, float]] = []
        for j in neighs:
            cand = eval_group({j})
            candidates.append(cand)
            singleton_records.append((j, float(cand["influence"].detach().cpu())))

        # Small beam over high-influence groups.  This keeps the code simple while
        # allowing multiple injected/perturbed target-incident messages to be exposed jointly.
        singleton_records = sorted(singleton_records, key=lambda x: x[1], reverse=True)
        top_js = [j for j, _ in singleton_records[:min(cfg.cf_top_singletons, len(singleton_records))]]
        seen_groups = {tuple([j]) for j in top_js}
        group_list: List[Tuple[int, ...]] = []
        for ksz in range(2, min(cfg.cf_max_group_size, len(top_js)) + 1):
            group_list.append(tuple(top_js[:ksz]))
        for start in range(max(0, len(top_js) - 1)):
            for ksz in range(2, min(cfg.cf_max_group_size, len(top_js) - start) + 1):
                group_list.append(tuple(top_js[start:start + ksz]))
        rng = random.Random(int(getattr(self.cfg, "seed", 42)) + int(v))
        for _ in range(cfg.cf_group_views):
            if len(top_js) >= 2:
                ksz = rng.randint(2, min(cfg.cf_max_group_size, len(top_js)))
                group_list.append(tuple(sorted(rng.sample(top_js, ksz))))

        added = 0
        for g in group_list:
            g = tuple(sorted(set(g)))
            if len(g) < 2 or g in seen_groups:
                continue
            candidates.append(eval_group(set(g)))
            seen_groups.add(g)
            added += 1
            if added >= cfg.cf_group_views:
                break

        # Weak semantic-preserving views stabilize aggregation but never create q_cf.
        for k in range(int(getattr(cfg, "semantic_views", 0))):
            ei_s = random_undirected_edge_dropout(
                edge_index_obs,
                float(getattr(cfg, "view_edge_drop", 0.0)),
                self.num_nodes,
                rng=random.Random(int(getattr(self.cfg, "seed", 42)) + 7919 * k + int(v)),
            )
            logits_s, emb_s = victim(x, ei_s, return_emb=True)
            p_s = logits_s[int(v)].softmax(dim=-1)
            z_s = emb_s[int(v)]
            candidates.append({
                "kind": "sem",
                "U": set(),
                "edge_index": ei_s,
                "logits_all": logits_s,
                "logits": logits_s[int(v)],
                "z": z_s,
                "p": p_s,
                "influence": torch.tensor(0.0, device=device),
            })

        if len(candidates) == 0:
            xi = entropy(p_obs).detach()
            return {
                "z_plus": z_obs.detach(), "p_plus": p_obs.detach(), "xi": xi,
                "U_plus": set(), "q_cf": {}, "q_sup": {},
                "p_obs": p_obs.detach(), "z_obs": z_obs.detach(),
            }

        Z = torch.stack([c["z"] for c in candidates], dim=0)
        z_mean = Z.mean(dim=0)
        cf_infs = [c["influence"] for c in candidates if c["kind"] == "cf"]
        max_inf = torch.stack(cf_infs).max().clamp_min(1e-8) if cf_infs else torch.tensor(1.0, device=device)

        scores = []
        concentrations = []
        for c in candidates:
            inf_term = c["influence"] / max_inf if c["kind"] == "cf" else torch.tensor(0.0, device=device)
            remaining = get_neighbors(c["edge_index"], int(v))
            if len(remaining) == 0:
                conc = torch.tensor(0.0, device=device)
            else:
                pred_all = c["logits_all"].argmax(dim=-1)
                idx = torch.tensor(remaining, dtype=torch.long, device=device)
                conc = (pred_all[idx] == y_obs).float().mean()
            concentrations.append(conc)
            rel = -cfg.lambda_entropy * entropy(c["p"])
            rel = rel - cfg.lambda_consensus * torch.norm(c["z"] - z_mean, p=2).pow(2)
            rel = rel + cfg.lambda_influence * inf_term
            rel = rel - cfg.lambda_concentration * conc
            scores.append(rel)
        scores = torch.stack(scores)
        concentrations_t = torch.stack(concentrations)

        k = min(int(cfg.retain_views), len(candidates))
        top_idx = torch.topk(scores, k=k).indices.detach().cpu().tolist()
        pi = torch.softmax(scores[top_idx] / float(cfg.anchor_tau), dim=0)

        z_stack = torch.stack([candidates[i]["z"] for i in top_idx], dim=0)
        z_plus = self._huber_aggregate(z_stack, pi, float(cfg.huber_delta))
        logits_stack = torch.stack([candidates[i]["logits"] for i in top_idx], dim=0)
        p_plus = (pi.view(-1, 1) * logits_stack).sum(dim=0).softmax(dim=-1)

        disp = torch.stack([torch.norm(candidates[i]["z"] - z_plus, p=2).pow(2) for i in top_idx])
        inf_ret = torch.stack([
            candidates[i]["influence"] / max_inf if candidates[i]["kind"] == "cf" else torch.tensor(0.0, device=device)
            for i in top_idx
        ])
        conc_ret = concentrations_t[top_idx]
        xi = cfg.xi_disp_w * (pi * disp).sum() + cfg.xi_entropy_w * entropy(p_plus)
        xi = xi + cfg.xi_influence_w * (pi * inf_ret).sum() + cfg.xi_concentration_w * (pi * conc_ret).sum()

        suspicion: Dict[int, torch.Tensor] = {}
        for local_i, cand_i in enumerate(top_idx):
            c = candidates[cand_i]
            if c["kind"] != "cf":
                continue
            for j in c["U"]:
                inf_norm = (c["influence"] / max_inf).detach()
                suspicion[j] = suspicion.get(j, torch.tensor(0.0, device=device)) + pi[local_i].detach() * (1.0 + inf_norm)

        # If reliable retained views are all semantic, keep the anchor but use top CF groups as edge priors.
        if len(suspicion) == 0 and len(cf_infs) > 0:
            cf_rank = sorted([i for i, c in enumerate(candidates) if c["kind"] == "cf"],
                             key=lambda i: float(candidates[i]["influence"].detach().cpu()), reverse=True)
            for i in cf_rank[:int(cfg.max_suspicious)]:
                for j in candidates[i]["U"]:
                    inf_norm = (candidates[i]["influence"] / max_inf).detach()
                    suspicion[j] = torch.tensor(1.0, device=device) * (1.0 + inf_norm)

        sorted_susp = sorted(suspicion.items(), key=lambda kv: float(kv[1]), reverse=True)
        U_plus: Set[int] = set([j for j, _ in sorted_susp[:int(cfg.max_suspicious)]])
        q_cf = {int(j): float(val.detach().cpu()) for j, val in sorted_susp}
        max_q = max(q_cf.values()) if len(q_cf) else 1.0
        q_cf = {j: q / max_q for j, q in q_cf.items()}

        y_plus = int(p_plus.argmax())
        m_anchor_obs = margin_for_class(logits_obs[int(v)], y_plus)
        q_sup_raw: Dict[int, float] = {}
        for j in neighs:
            ei_j = remove_target_edges(edge_index_obs, int(v), {j})
            logits_j = victim(x, ei_j)[int(v)]
            drop = F.relu(m_anchor_obs - margin_for_class(logits_j, y_plus)).item()
            q_sup_raw[int(j)] = float(drop)
        denom = max(q_sup_raw.values()) + 1e-8 if len(q_sup_raw) else 1.0
        q_sup = {j: q / denom for j, q in q_sup_raw.items()}

        return {
            "z_plus": z_plus.detach(),
            "p_plus": p_plus.detach(),
            "xi": xi.detach(),
            "U_plus": U_plus,
            "q_cf": q_cf,
            "q_sup": q_sup,
            "p_obs": p_obs.detach(),
            "z_obs": z_obs.detach(),
        }

    @staticmethod
    def _huber_aggregate(z_stack: torch.Tensor, weights: torch.Tensor, delta: float, steps: int = 4) -> torch.Tensor:
        z = (weights.view(-1, 1) * z_stack).sum(dim=0)
        for _ in range(steps):
            d = torch.norm(z_stack - z.view(1, -1), dim=1).clamp_min(1e-12)
            huber_w = torch.where(d <= delta, torch.ones_like(d), delta / d)
            w = weights * huber_w
            z = (w.view(-1, 1) * z_stack).sum(dim=0) / w.sum().clamp_min(1e-12)
        return z
