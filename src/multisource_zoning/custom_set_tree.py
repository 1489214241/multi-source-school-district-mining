"""Custom-Engineered Candidate-Set & Spatial-Arena Boosted Trees (`custom_set_tree.py`).

Implements:
1. Fair, full-equipment off-the-shelf strong tree benchmarks (`Fair_LGBM_Binary`, `Fair_XGBoost`,
   `Fair_CatBoost`, `Fair_LambdaMART`) receiving the exact same `[h_self, z_pos, z_neg, agg7, comp8]`
   features, 30% reference-censoring augmentation, `ref_attn`, and Module-03 `AutoRegime` set decoder
   as `Set-TabM`.
2. Custom-modified Set-Tree (`SA-SetGBDT`: Spatial-Arena Coupled Non-Cannibalizing Set-Boosted Trees):
   - Scale-invariant campus ratios/ranks & 2nd-rival dual-school margin features (`+12D`)
   - Exact 2nd-order GPU-accelerated Newton objective coupling Calibrated BCE + Non-Cannibalizing
     Multi-Positive Set Softmax + Across-Boundary Contrastive Margin (`bnd_pairs`)
   - Smoothed randomized split ensembles (`extra_trees=True`, `path_smooth`) + verified physical
     monotonic constraints
   - Two-stage out-of-fold Top-8 Arena + Co-Zoning Partner + Barrier-Consistent Same-Side Spatial
     Neighbor residual boosting.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import torch

try:
    from catboost import CatBoostClassifier, Pool
    import lightgbm as lgb
    import xgboost as xgb

    _TREE_IMPORT_ERROR: ImportError | None = None
except ImportError as _exc:  # pragma: no cover - exercised in core-only envs
    CatBoostClassifier = None  # type: ignore[assignment,misc]
    Pool = None  # type: ignore[assignment,misc]
    lgb = None  # type: ignore[assignment]
    xgb = None  # type: ignore[assignment]
    _TREE_IMPORT_ERROR = _exc


def _require_tree_deps() -> None:
    if _TREE_IMPORT_ERROR is not None:
        raise ImportError(
            "Optional boosted-tree dependencies (`catboost`, `lightgbm`, `xgboost`) are required "
            "for the supplementary `SA-SetTree` study. Install via: pip install -e '.[experiments]'"
        ) from _TREE_IMPORT_ERROR

from .set_tabm import (
    DEFAULT_W_NEG_PRIOR,
    DEFAULT_W_POS_PRIOR,
    build_gpu_task,
    compute_rival_competition_torch,
    extract_agg7_and_attn_torch,
    quick_val_jaccard,
    slice_task_fast,
)


@torch.no_grad()
def extract_base_and_geo_features(
    task: dict[str, Any],
    u_pack: dict[str, Any],
    query_indices: np.ndarray,
    device: torch.device,
    *,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(x_base, x_geo12, ref_attn)` of shapes `(N, S, D_base)`, `(N, S, 12)`, `(N, R)`.

    `x_base` is bit-for-bit identical to `SetTabMNet`'s `[h_self, z_pos, z_neg, agg7, comp8]`.
    `x_geo12` adds scale-invariant campus ratios/ranks, 2nd-rival dual-school margins, and explicit
    co-zoning partner signals without touching any `rule_known` training shortcuts.
    """
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)

    q_idx = np.asarray(query_indices, dtype=int)
    dist_all = u_pack["dist_qs"][q_idx].astype(np.float32)
    blk_all = u_pack["blk_neg"][q_idx].astype(np.float32)
    adj_exp = torch.as_tensor(u_pack["adj_explicit"].astype(np.float32), dtype=torch.float32, device=device)
    adj_cmp = torch.as_tensor(u_pack["adj_compat"].astype(np.float32), dtype=torch.float32, device=device)
    s_len = dist_all.shape[1]
    eye_mask = torch.eye(s_len, dtype=torch.bool, device=device)
    exp_mask = (adj_exp > 0.5) & (~eye_mask)
    cmp_mask = (adj_cmp > 0.5) & (~eye_mask)
    has_exp_part = exp_mask.any(dim=1).float()  # (S,)

    base_parts, geo_parts, attn_parts = [], [], []
    tot_w_list = []

    # First pass over chunks
    raw_chunks = []
    for lo in range(0, task["n"], 256):
        hi = min(lo + 256, task["n"])
        b = slice_task_fast(
            task, np.arange(lo, hi), device,
            censor_rng=censor_rng, censor_prob=censor_prob,
        )
        ag, at = extract_agg7_and_attn_torch(b, log_count_for_neural=True)
        cp, _, elig = compute_rival_competition_torch(
            b["h_self"], b["z_pos"], b["z_neg"], b["ood_flags"], ag, w_pos_t, w_neg_t
        )
        gb_exp = b["gb"].exp()
        w_near = (b["px"][:, :, 4].clamp_min(0.0) * gb_exp[None, :]) * b["valid"].float()
        tot_w = torch.log1p(w_near.sum(dim=1).clamp_min(0.0))  # (B,)
        tot_w_list.append(tot_w)
        raw_chunks.append((lo, hi, b["h_self"], b["z_pos"], b["z_neg"], ag, cp, at, elig, tot_w))

    all_tot_w = torch.cat(tot_w_list, dim=0)
    med_tot_w = float(torch.median(all_tot_w).item()) if len(all_tot_w) > 0 else 1.0
    denom_tot_w = max(med_tot_w, 0.25)

    for lo, hi, hs, zp, zn, ag, cp, at, elig, tot_w in raw_chunks:
        bsz = hi - lo
        x_b = torch.cat([hs, zp, zn, ag, cp], dim=-1)

        d_qs = torch.as_tensor(dist_all[lo:hi], dtype=torch.float32, device=device)
        blk_b = torch.as_tensor(blk_all[lo:hi], dtype=torch.float32, device=device)

        # Eligible campus distances
        d_elig = torch.where(elig, d_qs, torch.full_like(d_qs, 1e6))
        d_min = d_elig.amin(dim=1, keepdim=True).clamp_min(0.0)
        dist_log_ratio = torch.log((d_qs + 50.0) / (d_min + 50.0)).clamp(0.0, 5.0)

        # Within-query eligible distance reciprocal rank: 1 / (1 + rank)
        order = torch.argsort(d_elig, dim=1)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(s_len, device=device)[None, :].expand(bsz, s_len))
        dist_recip_rank = 1.0 / (1.0 + ranks.float()) * elig.float()

        # Rival 1st & 2nd closest campus distances & v0 / agg1 2nd-rival margins
        v0 = torch.matmul(zp, w_pos_t) - torch.matmul(zn, w_neg_t)
        agg1 = ag[:, :, 1]

        if s_len >= 3:
            # Distance top-3 smallest
            neg_d = torch.where(elig, -d_qs, torch.full_like(d_qs, -1e6))
            td_v, td_i = neg_d.topk(3, dim=1)
            s_ar = torch.arange(s_len, device=device)[None, :]
            r1_d = -torch.where(s_ar == td_i[:, 0:1], td_v[:, 1:2], td_v[:, 0:1])
            r2_d = -torch.where(
                (s_ar == td_i[:, 0:1]) | (s_ar == td_i[:, 1:2]),
                td_v[:, 2:3],
                td_v[:, 1:2],
            )
            r1_d = torch.where(r1_d > 5e5, d_qs, r1_d)
            r2_d = torch.where(r2_d > 5e5, r1_d, r2_d)
            dist_gap_top1 = ((d_qs - r1_d) / 1000.0).clamp(-5.0, 5.0)
            dist_gap_top2 = ((d_qs - r2_d) / 1000.0).clamp(-5.0, 5.0)

            # v0 & agg1 top-3 largest
            v0_m = torch.where(elig, v0, torch.full_like(v0, -1e4))
            tv_v, tv_i = v0_m.topk(3, dim=1)
            r2_v0 = torch.where(
                (s_ar == tv_i[:, 0:1]) | (s_ar == tv_i[:, 1:2]),
                tv_v[:, 2:3],
                tv_v[:, 1:2],
            )
            r2_v0 = torch.where(r2_v0 < -5e3, torch.zeros_like(r2_v0), r2_v0)
            v0_gap_top2 = (v0 - r2_v0).clamp(-6.0, 6.0)

            ag_m = torch.where(elig, agg1, torch.full_like(agg1, -1e4))
            ta_v, ta_i = ag_m.topk(3, dim=1)
            r1_ag = torch.where(s_ar == ta_i[:, 0:1], ta_v[:, 1:2], ta_v[:, 0:1])
            r2_ag = torch.where(
                (s_ar == ta_i[:, 0:1]) | (s_ar == ta_i[:, 1:2]),
                ta_v[:, 2:3],
                ta_v[:, 1:2],
            )
            r1_ag = torch.where(r1_ag < -5e3, torch.zeros_like(r1_ag), r1_ag)
            r2_ag = torch.where(r2_ag < -5e3, torch.zeros_like(r2_ag), r2_ag)
            agg1_gap_top1 = (agg1 - r1_ag).clamp(-1.0, 1.0)
            agg1_gap_top2 = (agg1 - r2_ag).clamp(-1.0, 1.0)
        else:
            dist_gap_top1 = torch.zeros_like(d_qs)
            dist_gap_top2 = torch.zeros_like(d_qs)
            v0_gap_top2 = torch.zeros_like(v0)
            agg1_gap_top1 = torch.zeros_like(agg1)
            agg1_gap_top2 = torch.zeros_like(agg1)

        # Explicit & compatible partner best v0
        v0_exp_mat = v0[:, None, :].expand(bsz, s_len, s_len).masked_fill(~exp_mask[None, :, :], -3.0)
        partner_best_v0 = v0_exp_mat.amax(dim=-1).clamp(-3.0, 6.0)

        v0_cmp_mat = v0[:, None, :].expand(bsz, s_len, s_len).masked_fill(~cmp_mask[None, :, :], -3.0)
        compat_best_v0 = v0_cmp_mat.amax(dim=-1).clamp(-3.0, 6.0)

        has_exp_b = has_exp_part[None, :].expand(bsz, s_len)
        ref_dens_norm = (tot_w[:, None] / denom_tot_w).clamp(0.0, 4.0).expand(bsz, s_len)
        barrier_free_prox = torch.exp(-d_qs.clamp_min(0.0) / 800.0) * (1.0 - blk_b.clamp(0.0, 1.0))

        x_g = torch.stack(
            [
                dist_log_ratio,
                dist_recip_rank,
                dist_gap_top1,
                dist_gap_top2,
                v0_gap_top2,
                agg1_gap_top1,
                agg1_gap_top2,
                partner_best_v0,
                compat_best_v0,
                has_exp_b,
                ref_dens_norm,
                barrier_free_prox,
            ],
            dim=-1,
        )
        base_parts.append(x_b.detach().cpu().numpy().astype(np.float32))
        geo_parts.append(x_g.detach().cpu().numpy().astype(np.float32))
        attn_parts.append(at.detach().cpu().numpy().astype(np.float32))

    return (
        np.concatenate(base_parts, axis=0),
        np.concatenate(geo_parts, axis=0),
        np.concatenate(attn_parts, axis=0),
    )


def build_verified_monotone_constraints(d_self: int, include_geo12: bool = False, include_stage2: bool = False) -> list[int]:
    """Construct verified physical monotone sign constraints (+1 / -1 / 0)."""
    c = [0] * int(d_self)
    # z_pos (10): cols 3, 6, 7, 9 strictly positive across all 3 cities
    z_p = [0, 0, 0, 1, 0, 0, 1, 1, 0, 1]
    # z_neg (10): cols 5, 6 strictly negative across all 3 cities
    z_n = [0, 0, 0, 0, 0, -1, -1, 0, 0, 0]
    # agg7 (7): [log_w_sum, vote_share, max_near_w, min_ref_dist, log_cnt, has_ref, rel_vote_dom]
    ag = [1, 1, 1, -1, 0, 0, 1]
    # comp8 (8): [gap0..gap5, p_dom, log_n_comp]
    cp = [1, 1, 1, 1, 0, 1, 1, 0]
    c.extend(z_p + z_n + ag + cp)
    if include_geo12:
        # [dist_log_ratio, dist_recip_rank, dist_gap_top1, dist_gap_top2, v0_gap_top2,
        #  agg1_gap_top1, agg1_gap_top2, partner_best_v0, compat_best_v0, has_exp, ref_dens, barrier_free_prox]
        c.extend([-1, 1, -1, -1, 1, 1, 1, 0, 0, 0, 0, 1])
    if include_stage2:
        # 14 stage-2 arena + spatial neighbor context features
        # [s1_lg, s1_p, gap1, gap2, arena_sh, arena_ent, sum_p, part_lg, cmp_lg, r_rank,
        #  nbr_p, nbr_diff, nbr_gap1, nbr_sup_w]
        c.extend([1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0])
    return c


class CoupledSetBoundaryNewtonObjective:
    """GPU-accelerated exact 2nd-order Newton objective for Set-Competitive & Boundary-Aware GBDT."""

    def __init__(
        self,
        labels_list: list[np.ndarray],
        query_weights: list[float],
        bnd_pairs_global: list[tuple[int, int]],
        device: torch.device,
        *,
        w_bce: float = 1.0,
        w_nc: float = 1.0,
        w_bnd: float = 0.35,
        margin: float = 1.35,
    ) -> None:
        self.device = device
        self.w_bce = float(w_bce)
        self.w_nc = float(w_nc)
        self.w_bnd = float(w_bnd)
        self.margin = float(margin)

        m_q = len(labels_list)
        s_lens = [int(y.shape[0]) for y in labels_list]
        s_max = max(s_lens)
        self.m_q = m_q
        self.s_max = s_max

        y_pad = np.zeros((m_q, s_max), dtype=np.float32)
        val_pad = np.zeros((m_q, s_max), dtype=bool)
        for i, y in enumerate(labels_list):
            sl = len(y)
            y_pad[i, :sl] = (y > 0.5).astype(np.float32)
            val_pad[i, :sl] = True

        self.valid_t = torch.as_tensor(val_pad, dtype=torch.bool, device=device)
        self.vf_t = self.valid_t.double()
        self.y_t = torch.as_tensor(y_pad, dtype=torch.float64, device=device)
        self.qw_t = torch.as_tensor(np.asarray(query_weights, dtype=np.float64)[:, None], dtype=torch.float64, device=device)

        self.pos_mask = (self.y_t > 0.5) & self.valid_t
        self.neg_mask = (~self.pos_mask) & self.valid_t
        pos_cnt = self.pos_mask.double().sum(dim=1, keepdim=True)
        has_pos = (pos_cnt.squeeze(1) > 0.5).double()
        self.inv_k = (1.0 / pos_cnt.clamp_min(1.0)) * has_pos.unsqueeze(1)
        self.pos_f = self.pos_mask.double()
        self.neg_f = self.neg_mask.double()

        # Flat scatter/gather index mapping 1D preds <-> (m_q, s_max)
        flat_idx = np.flatnonzero(val_pad.reshape(-1))
        self.flat_idx_t = torch.as_tensor(flat_idx, dtype=torch.long, device=device)
        self.n_flat = int(len(flat_idx))

        if bnd_pairs_global:
            ba = np.array([p[0] for p in bnd_pairs_global], dtype=np.int64)
            bb = np.array([p[1] for p in bnd_pairs_global], dtype=np.int64)
            self.bnd_a = torch.as_tensor(ba, dtype=torch.long, device=device)
            self.bnd_b = torch.as_tensor(bb, dtype=torch.long, device=device)
            ya, yb = self.y_t[self.bnd_a], self.y_t[self.bnd_b]
            vab = self.valid_t[self.bnd_a] & self.valid_t[self.bnd_b]
            self.fab = ((ya > 0.5) & (yb < 0.5) & vab).double()
            self.fba = ((yb > 0.5) & (ya < 0.5) & vab).double()
            self.has_bnd = True
        else:
            self.has_bnd = False

        # Prior log-odds for init_score
        pos_rate = float(np.clip(y_pad[val_pad].mean(), 1e-4, 0.5))
        self.init_logit = float(np.log(pos_rate / (1.0 - pos_rate)))

    @torch.no_grad()
    def compute_grad_hess(self, flat_preds: np.ndarray, *, add_init_logit: bool = False) -> tuple[np.ndarray, np.ndarray]:
        pr_t = torch.as_tensor(flat_preds, dtype=torch.float64, device=self.device)
        if add_init_logit:
            pr_t = pr_t + self.init_logit

        lg = torch.zeros((self.m_q * self.s_max,), dtype=torch.float64, device=self.device)
        lg.scatter_(0, self.flat_idx_t, pr_t)
        lg = lg.view(self.m_q, self.s_max).clamp(-25.0, 25.0)

        p = torch.sigmoid(lg)
        g = self.w_bce * (p - self.y_t) * self.vf_t
        h = self.w_bce * p * (1.0 - p) * self.vf_t

        if self.w_nc > 0.0:
            neg_lg = lg.masked_fill(~self.neg_mask, -1e30)
            lse_neg = torch.logsumexp(neg_lg, dim=1, keepdim=True)
            q_pos = torch.sigmoid(lg - lse_neg)
            g_pos = self.w_nc * self.inv_k * (q_pos - 1.0) * self.pos_f
            h_pos = self.w_nc * self.inv_k * q_pos * (1.0 - q_pos) * self.pos_f

            p_neg = torch.softmax(neg_lg, dim=1) * self.neg_f
            c1 = (self.inv_k * (1.0 - q_pos) * self.pos_f).sum(dim=1, keepdim=True)
            c2 = (self.inv_k * ((1.0 - q_pos) ** 2) * self.pos_f).sum(dim=1, keepdim=True)
            g_neg = self.w_nc * p_neg * c1
            h_neg = self.w_nc * (p_neg * c1 - (p_neg ** 2) * c2).clamp_min(0.0)

            g = g + g_pos + g_neg
            h = h + h_pos + h_neg

        g = g * self.qw_t
        h = h * self.qw_t

        if self.has_bnd and self.w_bnd > 0.0:
            la, lb = lg[self.bnd_a], lg[self.bnd_b]
            sig_ab = torch.sigmoid(self.margin - (la - lb)) * self.fab
            sig_ba = torch.sigmoid(self.margin - (lb - la)) * self.fba
            hab = self.w_bnd * sig_ab * (1.0 - sig_ab)
            hba = self.w_bnd * sig_ba * (1.0 - sig_ba)
            g.index_add_(0, self.bnd_a, -self.w_bnd * sig_ab + self.w_bnd * sig_ba)
            g.index_add_(0, self.bnd_b, +self.w_bnd * sig_ab - self.w_bnd * sig_ba)
            h.index_add_(0, self.bnd_a, hab + hba)
            h.index_add_(0, self.bnd_b, hab + hba)

        g_flat = g.reshape(-1)[self.flat_idx_t].cpu().numpy().astype(np.float32)
        h_flat = np.maximum(h.reshape(-1)[self.flat_idx_t].cpu().numpy().astype(np.float32), 1e-6)
        return g_flat, h_flat

    def lgb_obj(self, preds: np.ndarray, train_data: Any) -> tuple[np.ndarray, np.ndarray]:
        # Note: LightGBM passes `preds` INCLUDING `init_score` during training!
        return self.compute_grad_hess(preds, add_init_logit=False)

    def xgb_obj(self, preds: np.ndarray, dmat: Any) -> tuple[np.ndarray, np.ndarray]:
        # XGBoost passes `preds` INCLUDING `base_margin` during training!
        return self.compute_grad_hess(preds, add_init_logit=False)


def compute_stage2_arena_spatial_features(
    stage1_logits_full_district: np.ndarray,
    u_pack: dict[str, Any],
    ood_flags_full: np.ndarray,
    h_self_last_col_full: np.ndarray,
    query_indices: np.ndarray,
) -> np.ndarray:
    """Compute 14D Arena + Co-Zoning Partner + Barrier-Consistent Spatial Neighbor features from Stage-1 logits.

    Uses ZERO ground-truth labels: `stage1_logits_full_district` (`N_all, S`) contains ONLY Stage-1
    model predictions across all public estates of `u_pack`, with strict cross-group isolation
    (`groups[u] != groups[q]`) and road/barrier-consistency gating!
    """
    lg_all = np.clip(stage1_logits_full_district.astype(np.float64), -25.0, 25.0)
    p_all = 1.0 / (1.0 + np.exp(-lg_all))
    n_all, s_len = lg_all.shape

    not_forb = h_self_last_col_full > 0.05
    not_carved = ood_flags_full[:, :, 3] < 0.85
    elig_all = not_forb & not_carved
    too_few = elig_all.sum(axis=1, keepdims=True) < 2
    elig_all = np.where(too_few, True, elig_all)

    # Precompute barrier-consistent spatial neighbor consensus for `query_indices`
    coords = u_pack["coords"].astype(np.float64)
    groups = u_pack["groups"]
    blk = u_pack["blk_neg"].astype(np.float64)
    soft_neg = u_pack["pol_mat"][:, :, 3].astype(np.float64) if u_pack["pol_mat"].shape[-1] > 3 else np.zeros_like(blk)
    adj_exp = u_pack["adj_explicit"] > 0.5
    adj_cmp = u_pack["adj_compat"] > 0.5
    np.fill_diagonal(adj_exp, False)
    np.fill_diagonal(adj_cmp, False)

    q_idx = np.asarray(query_indices, dtype=int)
    d_mat = cdist(coords[q_idx], coords)  # (len(q_idx), n_all)

    out = np.zeros((len(q_idx), s_len, 14), dtype=np.float32)

    for ri, q in enumerate(q_idx):
        q = int(q)
        lg_q = lg_all[q]
        p_q = p_all[q]
        el_q = elig_all[q]

        # Within-query Top-8 Arena features
        lg_el = np.where(el_q, lg_q, -1e4)
        ord_s = np.argsort(-lg_el, kind="stable")
        ranks = np.empty(s_len, dtype=np.int32)
        ranks[ord_s] = np.arange(s_len, dtype=np.int32)
        rank_recip = (1.0 / (1.0 + ranks.astype(np.float64))) * el_q.astype(np.float64)

        if s_len >= 3:
            i0, i1, i2 = int(ord_s[0]), int(ord_s[1]), int(ord_s[2])
            v0, v1, v2 = lg_el[i0], lg_el[i1], lg_el[i2]
            s_ar = np.arange(s_len)
            r1 = np.where(s_ar == i0, v1, v0)
            r2 = np.where((s_ar == i0) | (s_ar == i1), v2, v1)
            r1 = np.where(r1 < -5e3, 0.0, r1)
            r2 = np.where(r2 < -5e3, r1, r2)
            gap1 = np.clip(lg_q - r1, -10.0, 10.0)
            gap2 = np.clip(lg_q - r2, -10.0, 10.0)
        else:
            gap1 = np.zeros(s_len)
            gap2 = np.zeros(s_len)

        ka = min(8, int(el_q.sum()))
        top_ka = ord_s[:max(ka, 1)]
        mx_a = lg_q[top_ka[0]]
        exp_a = np.zeros(s_len, dtype=np.float64)
        exp_a[top_ka] = np.exp(np.clip(lg_q[top_ka] - mx_a, -25.0, 0.0))
        arena_sh = exp_a / max(exp_a.sum(), 1e-12)
        p_nz = arena_sh[top_ka]
        arena_ent = float(-np.sum(p_nz * np.log(np.maximum(p_nz, 1e-12))))
        sum_elig_p = float(np.sum(p_q * el_q))

        # Co-zoned partner Stage-1 logits (combining site_edges_list[q] + adj_explicit)
        part_lg = np.full(s_len, -5.0, dtype=np.float64)
        site_adj = adj_exp.copy()
        for a_e, b_e in u_pack["site_edges_list"][q]:
            if 0 <= a_e < s_len and 0 <= b_e < s_len and a_e != b_e:
                site_adj[b_e, a_e] = True
                site_adj[a_e, b_e] = True
        for s in range(s_len):
            ps = np.flatnonzero(site_adj[s])
            if len(ps) > 0:
                part_lg[s] = float(np.max(lg_q[ps]))
        cmp_lg = np.full(s_len, -5.0, dtype=np.float64)
        for s in range(s_len):
            cs = np.flatnonzero(adj_cmp[s])
            if len(cs) > 0:
                cmp_lg[s] = float(np.max(lg_q[cs]))

        # Barrier-consistent same-side spatial neighbor consensus (strictly group[u] != group[q], d <= 650m)
        cand_u = np.flatnonzero((groups != groups[q]) & (d_mat[ri] <= 650.0))
        if len(cand_u) > 0:
            if len(cand_u) > 16:
                cand_u = cand_u[np.argsort(d_mat[ri, cand_u], kind="stable")[:16]]
            w_dist = np.exp(-d_mat[ri, cand_u] / 240.0)[:, None]  # (K, 1)
            diff_blk = np.abs(blk[cand_u] - blk[q : q + 1])  # (K, S)
            diff_sneg = np.abs(soft_neg[cand_u] - soft_neg[q : q + 1])  # (K, S)
            w_bar = w_dist * np.exp(-4.0 * diff_blk - 4.0 * diff_sneg)  # (K, S)
            w_sum = w_bar.sum(axis=0)  # (S,)
            nbr_p = np.where(w_sum > 1e-6, (w_bar * p_all[cand_u]).sum(axis=0) / np.maximum(w_sum, 1e-6), p_q)
            nbr_sup_w = np.log1p(w_sum)
        else:
            nbr_p = p_q.copy()
            nbr_sup_w = np.zeros(s_len, dtype=np.float64)

        nbr_p_c = np.clip(nbr_p, 1e-4, 1.0 - 1e-4)
        nbr_lg = np.log(nbr_p_c / (1.0 - nbr_p_c))
        nbr_diff = np.clip(nbr_lg - lg_q, -6.0, 6.0)

        nbr_el = np.where(el_q, nbr_p, -1.0)
        if s_len >= 2:
            ni0, ni1 = np.argsort(-nbr_el, kind="stable")[:2]
            nr1 = np.where(np.arange(s_len) == ni0, nbr_el[ni1], nbr_el[ni0])
            nr1 = np.where(nr1 < 0.0, 0.0, nr1)
            nbr_gap1 = nbr_p - nr1
        else:
            nbr_gap1 = np.zeros(s_len)

        out[ri, :, 0] = lg_q
        out[ri, :, 1] = p_q
        out[ri, :, 2] = gap1
        out[ri, :, 3] = gap2
        out[ri, :, 4] = arena_sh
        out[ri, :, 5] = arena_ent
        out[ri, :, 6] = sum_elig_p
        out[ri, :, 7] = part_lg
        out[ri, :, 8] = cmp_lg
        out[ri, :, 9] = rank_recip
        out[ri, :, 10] = nbr_p
        out[ri, :, 11] = nbr_diff
        out[ri, :, 12] = nbr_gap1
        out[ri, :, 13] = nbr_sup_w

    return out


def calibrate_ranker_logits_on_val(
    sources: list[str],
    src_sup: dict[str, dict[str, Any]],
    raw_va_scores: dict[str, np.ndarray],
) -> tuple[float, float]:
    """Fit 2-parameter temperature + bias `(a > 0, b)` on source validation so ranker scores become calibrated logits."""
    xs, ys = [], []
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        sc = raw_va_scores[sd][:, sm]
        # Center per query first so shift-invariant ranker scores align across queries!
        sc_rel = sc - sc.max(axis=1, keepdims=True)
        yb = (sup["labels"][sup["va_idx"]][:, sm] > 0.5).astype(np.float64)
        xs.append(sc_rel.reshape(-1))
        ys.append(yb.reshape(-1))
    x_cat = np.concatenate(xs).astype(np.float64)
    y_cat = np.concatenate(ys).astype(np.float64)

    def _nll(params: np.ndarray) -> float:
        a = max(float(params[0]), 0.05)
        b = float(params[1])
        lg = np.clip(a * x_cat + b, -25.0, 25.0)
        return float(np.mean(np.logaddexp(0.0, lg) - y_cat * lg))

    res = minimize(_nll, x0=np.array([1.2, 0.5]), method="Nelder-Mead")
    return max(float(res.x[0]), 0.05), float(res.x[1])


def _prepare_fold_tree_data(
    seeds: list[int],
    sources: list[str],
    neural_by_d: dict[str, dict[str, Any]],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    target_neural: dict[str, Any],
    target_pack: dict[str, Any],
    tgt_queries: np.ndarray,
    device: torch.device,
    *,
    include_full_district: bool = True,
) -> dict[str, Any]:
    """Extract clean, censored, val, full-district, and target features cleanly under `fit_source`."""
    tr_tasks, va_tasks, full_tasks = {}, {}, {}
    tr_clean, va_clean, full_clean = {}, {}, {}

    for sd in sources:
        sup = src_sup[sd]
        pk = packs_by_sd[sd]
        n_all = len(pk["coords"])
        tr_tasks[sd] = build_gpu_task(
            neural_by_d[sd], sup["tr_idx"], device,
            labels=sup["labels"], scope_mask=sup["scope_mask"], rk_or_ref_rows=sup["rk_or_ref"],
        )
        va_tasks[sd] = build_gpu_task(neural_by_d[sd], sup["va_idx"], device, scope_mask=sup["scope_mask"])
        # Full district public features (with rk_or_ref masked on rk_or_ref rows so spatial smoothing has zero self-rule leak)
        if include_full_district:
            full_tasks[sd] = build_gpu_task(
                neural_by_d[sd], np.arange(n_all), device,
                scope_mask=sup["scope_mask"], rk_or_ref_rows=sup["rk_or_ref"],
            )

        tr_clean[sd] = extract_base_and_geo_features(tr_tasks[sd], pk, sup["tr_idx"], device)
        va_clean[sd] = extract_base_and_geo_features(va_tasks[sd], pk, sup["va_idx"], device)
        if include_full_district:
            full_clean[sd] = extract_base_and_geo_features(full_tasks[sd], pk, np.arange(n_all), device)

    # Censored views per seed for source training
    tr_censored: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for seed in seeds:
        rng_s = np.random.default_rng(int(seed) + 303)
        tr_censored[int(seed)] = {}
        for sd in sources:
            sup = src_sup[sd]
            pk = packs_by_sd[sd]
            xb_c, xg_c, _ = extract_base_and_geo_features(
                tr_tasks[sd], pk, sup["tr_idx"], device, censor_rng=rng_s, censor_prob=0.30
            )
            tr_censored[int(seed)][sd] = (xb_c, xg_c)

    # Target features (both target_candidate_queries and full target district for spatial neighbor context)
    n_tgt_all = len(target_pack["coords"])
    tgt_task_q = build_gpu_task(target_neural, tgt_queries, device)
    tgt_clean_q = extract_base_and_geo_features(tgt_task_q, target_pack, tgt_queries, device)

    tgt_clean_full = None
    if include_full_district:
        tgt_task_full = build_gpu_task(target_neural, np.arange(n_tgt_all), device)
        tgt_clean_full = extract_base_and_geo_features(tgt_task_full, target_pack, np.arange(n_tgt_all), device)

    return {
        "tr_clean": tr_clean,
        "tr_censored": tr_censored,
        "va_clean": va_clean,
        "full_clean": full_clean,
        "tgt_clean_q": tgt_clean_q,
        "tgt_clean_full": tgt_clean_full,
        "d_self": int(target_neural["h_self"].shape[-1]),
    }


def _assemble_seed_dataset(
    seed: int,
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    fold_data: dict[str, Any],
    *,
    include_geo12: bool,
    censor_weight: float = 0.65,
    extra_tr_clean: dict[str, np.ndarray] | None = None,
    extra_tr_cens: dict[str, np.ndarray] | None = None,
    init_tr_clean: dict[str, np.ndarray] | None = None,
    init_tr_cens: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Flatten clean + censored source queries for one seed, preserving exact query slices & `bnd_pairs`."""
    x_rows, y_rows, w_rows, group_sizes = [], [], [], []
    labels_by_q: list[np.ndarray] = []
    q_weights: list[float] = []
    bnd_global: list[tuple[int, int]] = []
    init_rows: list[np.ndarray] = []

    q_cursor = 0
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        tr_idx = sup["tr_idx"]
        tr_pos_map = {int(orig_q): q_cursor + li for li, orig_q in enumerate(tr_idx)}

        xb, xg, _ = fold_data["tr_clean"][sd]
        feats = [xb[:, sm, :]]
        if include_geo12:
            feats.append(xg[:, sm, :])
        if extra_tr_clean is not None:
            feats.append(extra_tr_clean[sd][:, sm, :])
        x_sd = np.concatenate(feats, axis=-1)
        y_sd = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)

        n_q, n_s, d_f = x_sd.shape
        x_rows.append(x_sd.reshape(-1, d_f))
        y_rows.append(y_sd.reshape(-1))
        w_rows.append(np.where(y_sd.reshape(-1) > 0.5, 4.5, 1.0).astype(np.float32))
        group_sizes.extend([n_s] * n_q)
        for li in range(n_q):
            labels_by_q.append(y_sd[li])
            q_weights.append(1.0)
        if init_tr_clean is not None:
            init_rows.append(init_tr_clean[sd][:, sm].reshape(-1).astype(np.float64))

        for qa, qb in sup["bnd_pairs"]:
            if int(qa) in tr_pos_map and int(qb) in tr_pos_map:
                bnd_global.append((tr_pos_map[int(qa)], tr_pos_map[int(qb)]))
        q_cursor += n_q

    # Censored pass
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        tr_idx = sup["tr_idx"]
        xb_c, xg_c = fold_data["tr_censored"][int(seed)][sd]
        feats_c = [xb_c[:, sm, :]]
        if include_geo12:
            feats_c.append(xg_c[:, sm, :])
        if extra_tr_cens is not None:
            feats_c.append(extra_tr_cens[sd][:, sm, :])
        x_sdc = np.concatenate(feats_c, axis=-1)
        y_sd = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)

        n_q, n_s, d_f = x_sdc.shape
        x_rows.append(x_sdc.reshape(-1, d_f))
        y_rows.append(y_sd.reshape(-1))
        w_rows.append((np.where(y_sd.reshape(-1) > 0.5, 4.5, 1.0) * censor_weight).astype(np.float32))
        group_sizes.extend([n_s] * n_q)
        for li in range(n_q):
            labels_by_q.append(y_sd[li])
            q_weights.append(float(censor_weight))
        if init_tr_cens is not None:
            init_rows.append(init_tr_cens[sd][:, sm].reshape(-1).astype(np.float64))
        q_cursor += n_q

    return {
        "X": np.concatenate(x_rows, axis=0),
        "y": np.concatenate(y_rows, axis=0),
        "sample_weight": np.concatenate(w_rows, axis=0),
        "group_sizes": group_sizes,
        "labels_by_q": labels_by_q,
        "q_weights": q_weights,
        "bnd_global": bnd_global,
        "init_flat": np.concatenate(init_rows, axis=0) if init_rows else None,
    }


def fit_off_the_shelf_trees(
    model_kind: str,
    seeds: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    fold_data: dict[str, Any],
) -> dict[str, Any]:
    """Fit fair full-feature off-the-shelf strong trees (`lgbm_bin`, `xgboost`, `catboost`, `lambdamart`)."""
    _require_tree_deps()
    va_x = {sd: fold_data["va_clean"][sd][0] for sd in sources}
    va_at = {sd: fold_data["va_clean"][sd][2] for sd in sources}
    tgt_x, _, tgt_at = fold_data["tgt_clean_q"]

    va_lgs_seeds = {sd: [] for sd in sources}
    tgt_lgs_seeds = []

    for seed in seeds:
        ds = _assemble_seed_dataset(seed, sources, packs_by_sd, src_sup, fold_data, include_geo12=False)
        X_tr, y_tr, w_tr = ds["X"], ds["y"], ds["sample_weight"]

        if model_kind == "lgbm_bin":
            dtr = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, free_raw_data=False)
            bst = lgb.train(
                {
                    "objective": "binary",
                    "learning_rate": 0.05,
                    "num_leaves": 31,
                    "min_data_in_leaf": 25,
                    "feature_fraction": 0.80,
                    "bagging_fraction": 0.85,
                    "bagging_freq": 1,
                    "lambda_l2": 3.0,
                    "verbose": -1,
                    "seed": int(seed),
                    "num_threads": 8,
                },
                dtr,
                num_boost_round=320,
            )
            best_it, best_key = 320, None
            for it in (100, 160, 220, 270, 320):
                cur_va = {}
                for sd in sources:
                    xv = va_x[sd]
                    b, s, d = xv.shape
                    lg_v = bst.predict(xv.reshape(-1, d), num_iteration=it, raw_score=True).reshape(b, s)
                    # Undo pos_weight=4.5 log-odds shift: -log(4.5)
                    cur_va[sd] = (lg_v - np.log(4.5)).astype(np.float32)
                jv, prv = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_va)
                rk = (round(jv, 6), round(prv, 6), -it)
                if best_key is None or rk > best_key:
                    best_key = rk
                    best_it = it
            for sd in sources:
                xv = va_x[sd]
                b, s, d = xv.shape
                lg_v = bst.predict(xv.reshape(-1, d), num_iteration=best_it, raw_score=True).reshape(b, s) - np.log(4.5)
                va_lgs_seeds[sd].append(lg_v.astype(np.float32))
            bt, st, dt = tgt_x.shape
            lg_t = bst.predict(tgt_x.reshape(-1, dt), num_iteration=best_it, raw_score=True).reshape(bt, st) - np.log(4.5)
            tgt_lgs_seeds.append(lg_t.astype(np.float32))

        elif model_kind == "xgboost":
            dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
            bst = xgb.train(
                {
                    "objective": "binary:logistic",
                    "tree_method": "hist",
                    "max_depth": 5,
                    "learning_rate": 0.05,
                    "min_child_weight": 8.0,
                    "colsample_bytree": 0.80,
                    "subsample": 0.85,
                    "reg_lambda": 3.0,
                    "seed": int(seed),
                    "nthread": 8,
                },
                dtr,
                num_boost_round=320,
            )
            va_dmats = {sd: xgb.DMatrix(va_x[sd].reshape(-1, va_x[sd].shape[-1])) for sd in sources}
            best_it, best_key = 320, None
            for it in (100, 160, 220, 270, 320):
                cur_va = {}
                for sd in sources:
                    b, s, _ = va_x[sd].shape
                    lg_v = bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(b, s) - np.log(4.5)
                    cur_va[sd] = lg_v.astype(np.float32)
                jv, prv = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_va)
                rk = (round(jv, 6), round(prv, 6), -it)
                if best_key is None or rk > best_key:
                    best_key = rk
                    best_it = it
            for sd in sources:
                b, s, _ = va_x[sd].shape
                lg_v = bst.predict(va_dmats[sd], iteration_range=(0, best_it), output_margin=True).reshape(b, s) - np.log(4.5)
                va_lgs_seeds[sd].append(lg_v.astype(np.float32))
            bt, st, dt = tgt_x.shape
            lg_t = bst.predict(xgb.DMatrix(tgt_x.reshape(-1, dt)), iteration_range=(0, best_it), output_margin=True).reshape(bt, st) - np.log(4.5)
            tgt_lgs_seeds.append(lg_t.astype(np.float32))

        elif model_kind == "catboost":
            cb = CatBoostClassifier(
                iterations=450,
                depth=6,
                learning_rate=0.06,
                l2_leaf_reg=5.0,
                random_seed=int(seed),
                thread_count=8,
                verbose=0,
            )
            cb.fit(Pool(X_tr, y_tr.astype(int), weight=w_tr))
            best_it, best_key = 450, None
            for it in (150, 250, 350, 450):
                cur_va = {}
                for sd in sources:
                    b, s, d = va_x[sd].shape
                    lg_v = cb.predict(va_x[sd].reshape(-1, d), prediction_type="RawFormulaVal", ntree_end=it).reshape(b, s) - np.log(4.5)
                    cur_va[sd] = lg_v.astype(np.float32)
                jv, prv = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_va)
                rk = (round(jv, 6), round(prv, 6), -it)
                if best_key is None or rk > best_key:
                    best_key = rk
                    best_it = it
            for sd in sources:
                b, s, d = va_x[sd].shape
                lg_v = cb.predict(va_x[sd].reshape(-1, d), prediction_type="RawFormulaVal", ntree_end=best_it).reshape(b, s) - np.log(4.5)
                va_lgs_seeds[sd].append(lg_v.astype(np.float32))
            bt, st, dt = tgt_x.shape
            lg_t = cb.predict(tgt_x.reshape(-1, dt), prediction_type="RawFormulaVal", ntree_end=best_it).reshape(bt, st) - np.log(4.5)
            tgt_lgs_seeds.append(lg_t.astype(np.float32))

        elif model_kind == "lambdamart":
            dtr = lgb.Dataset(X_tr, label=y_tr.astype(np.int32), group=ds["group_sizes"], free_raw_data=False)
            bst = lgb.train(
                {
                    "objective": "lambdarank",
                    "ndcg_eval_at": [1, 2, 3],
                    "learning_rate": 0.05,
                    "num_leaves": 31,
                    "min_data_in_leaf": 25,
                    "feature_fraction": 0.80,
                    "bagging_fraction": 0.85,
                    "bagging_freq": 1,
                    "lambda_l2": 3.0,
                    "verbose": -1,
                    "seed": int(seed),
                    "num_threads": 8,
                },
                dtr,
                num_boost_round=280,
            )
            raw_va = {}
            for sd in sources:
                b, s, d = va_x[sd].shape
                raw_va[sd] = bst.predict(va_x[sd].reshape(-1, d)).reshape(b, s)
            a_cal, b_cal = calibrate_ranker_logits_on_val(sources, src_sup, raw_va)
            for sd in sources:
                sc = raw_va[sd]
                sc_rel = sc - sc.max(axis=1, keepdims=True)
                va_lgs_seeds[sd].append((a_cal * sc_rel + b_cal).astype(np.float32))
            bt, st, dt = tgt_x.shape
            sc_t = bst.predict(tgt_x.reshape(-1, dt)).reshape(bt, st)
            sc_t_rel = sc_t - sc_t.max(axis=1, keepdims=True)
            tgt_lgs_seeds.append((a_cal * sc_t_rel + b_cal).astype(np.float32))
        else:
            raise ValueError(f"Unknown model_kind: {model_kind}")

    mean_va_lg = {sd: np.mean(va_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources}
    mean_tgt_lg = np.mean(tgt_lgs_seeds, axis=0).astype(np.float32)
    jv, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, mean_va_lg)
    return {
        "va_lg": mean_va_lg,
        "va_at": va_at,
        "tgt_lg": mean_tgt_lg,
        "tgt_at": tgt_at,
        "quick_val_jaccard": jv,
    }


def _predict_coupled_booster(
    bst: Any,
    engine_kind: str,
    x_3d: np.ndarray,
    base_init: float | np.ndarray,
    num_iteration: int,
) -> np.ndarray:
    _require_tree_deps()
    b, s, d = x_3d.shape
    x_2d = x_3d.reshape(-1, d)
    if engine_kind == "lgbm_smooth":
        delta = bst.predict(x_2d, num_iteration=int(num_iteration), raw_score=True).reshape(b, s)
        return (base_init + delta).astype(np.float32)
    elif engine_kind == "xgb_hist":
        if np.ndim(base_init) == 0:
            bm = np.full(b * s, float(base_init), dtype=np.float32)
        else:
            bm = np.asarray(base_init, dtype=np.float32).reshape(-1)
        dm = xgb.DMatrix(x_2d, base_margin=bm)
        return bst.predict(dm, iteration_range=(0, int(num_iteration)), output_margin=True).reshape(b, s).astype(np.float32)
    raise ValueError(engine_kind)


DUAL6_GEO_COLS: tuple[int, ...] = (4, 5, 6, 7, 8, 11)


def fit_sa_set_tree_suite_3seeds(
    seeds: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    neural_by_d: dict[str, dict[str, Any]],
    target_pack: dict[str, Any],
    target_neural: dict[str, Any],
    tgt_queries: np.ndarray,
    fold_data: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Train and return all 3 progressive `SA-SetTree` 3-seed models in one clean pass:
      - `s1_dual_mono_odt` : Stage-1 3-seed Ordered Monotonic Symmetric Oblivious Trees (`Dual6` + Verified Mono)
      - `s1_coupled_ncset` : Stage-1 3-seed Coupled Non-Cannibalizing Set + Boundary Smooth Monotone Trees
      - `sa_set_tree_full` : Full Two-Stage `SA-SetTree` (`va_idx`-adaptive Stage-1 + 3-Fold Group-OOF
                             `Arena14Only` Coupled Set-Boundary Newton Residual Stage-2).
    """
    _require_tree_deps()
    d_self = fold_data["d_self"]
    va_at = {sd: fold_data["va_clean"][sd][2] for sd in sources}
    tgt_at = fold_data["tgt_clean_q"][2]

    mono_base = build_verified_monotone_constraints(d_self, include_geo12=False, include_stage2=False)
    mono_d6 = mono_base + [1, 1, 1, 0, 0, 1]
    mono_arena14 = [1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    def _cat_d6(xb: np.ndarray, xg: np.ndarray) -> np.ndarray:
        return np.concatenate([xb, xg[:, :, DUAL6_GEO_COLS]], axis=-1)

    va_xd = {sd: _cat_d6(fold_data["va_clean"][sd][0], fold_data["va_clean"][sd][1]) for sd in sources}
    full_xd = {sd: _cat_d6(fold_data["full_clean"][sd][0], fold_data["full_clean"][sd][1]) for sd in sources}
    tgt_xd_q = _cat_d6(fold_data["tgt_clean_q"][0], fold_data["tgt_clean_q"][1])
    tgt_xd_f = _cat_d6(fold_data["tgt_clean_full"][0], fold_data["tgt_clean_full"][1])

    cb_va_s, cb_full_s, cb_tq_s, cb_tf_s = {sd: [] for sd in sources}, {sd: [] for sd in sources}, [], []
    nc_va_s, nc_full_s, nc_tq_s, nc_tf_s = {sd: [] for sd in sources}, {sd: [] for sd in sources}, [], []

    for seed in seeds:
        xs, ys, ws, l_q, qw_q, bnd_g = [], [], [], [], [], []
        q_cur = 0
        for pass_i in (0, 1):
            cw = 1.0 if pass_i == 0 else 0.65
            for sd in sources:
                sup = src_sup[sd]
                sm = sup["scope_mask"]
                tr_idx = sup["tr_idx"]
                if pass_i == 0:
                    xb, xg, _ = fold_data["tr_clean"][sd]
                else:
                    xb, xg = fold_data["tr_censored"][int(seed)][sd]
                xm = _cat_d6(xb, xg)[:, sm, :]
                ym = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)
                nq, ns, df = xm.shape
                xs.append(xm.reshape(-1, df))
                ys.append(ym.reshape(-1))
                ws.append((np.where(ym.reshape(-1) > 0.5, 4.5, 1.0) * cw).astype(np.float32))
                for li in range(nq):
                    l_q.append(ym[li])
                    qw_q.append(cw)
                if pass_i == 0:
                    mp = {int(oq): q_cur + li for li, oq in enumerate(tr_idx)}
                    for qa, qb in sup["bnd_pairs"]:
                        if int(qa) in mp and int(qb) in mp:
                            bnd_g.append((mp[int(qa)], mp[int(qb)]))
                q_cur += nq

        X_tr = np.concatenate(xs, axis=0)
        y_tr = np.concatenate(ys, axis=0)
        w_tr = np.concatenate(ws, axis=0)

        # 1. Stage-1A: Ordered Monotonic Symmetric Oblivious Tree (`DualMonoODT`)
        cb = CatBoostClassifier(
            iterations=420,
            depth=6,
            learning_rate=0.06,
            l2_leaf_reg=5.0,
            monotone_constraints=mono_d6,
            random_seed=int(seed),
            thread_count=8,
            verbose=0,
        )
        cb.fit(Pool(X_tr, y_tr.astype(int), weight=w_tr))
        best_it_cb, best_k_cb = 420, None
        for it_c in (180, 260, 340, 420):
            cur_v = {}
            for sd in sources:
                b, s, d = va_xd[sd].shape
                cur_v[sd] = (
                    cb.predict(va_xd[sd].reshape(-1, d), prediction_type="RawFormulaVal", ntree_end=it_c).reshape(b, s)
                    - np.log(4.5)
                ).astype(np.float32)
            jv_c, prv_c = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_v)
            rk_c = (round(jv_c, 6), round(prv_c, 6), -it_c)
            if best_k_cb is None or rk_c > best_k_cb:
                best_k_cb = rk_c
                best_it_cb = it_c

        for sd in sources:
            xv, xf = va_xd[sd], full_xd[sd]
            cb_va_s[sd].append(
                (cb.predict(xv.reshape(-1, xv.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cb).reshape(xv.shape[:2]) - np.log(4.5)).astype(np.float32)
            )
            cb_full_s[sd].append(
                (cb.predict(xf.reshape(-1, xf.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cb).reshape(xf.shape[:2]) - np.log(4.5)).astype(np.float32)
            )
        cb_tq_s.append(
            (cb.predict(tgt_xd_q.reshape(-1, tgt_xd_q.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cb).reshape(tgt_xd_q.shape[:2]) - np.log(4.5)).astype(np.float32)
        )
        cb_tf_s.append(
            (cb.predict(tgt_xd_f.reshape(-1, tgt_xd_f.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cb).reshape(tgt_xd_f.shape[:2]) - np.log(4.5)).astype(np.float32)
        )

        # 2. Stage-1B: Coupled Non-Cannibalizing Set + Boundary Smooth Monotone Tree (`CoupledNCSet`)
        obj_nc = CoupledSetBoundaryNewtonObjective(l_q, qw_q, bnd_g, device, w_bce=1.0, w_nc=1.25, w_bnd=0.40)
        init_nc = np.full(len(y_tr), obj_nc.init_logit, dtype=np.float64)
        bst_nc = lgb.train(
            {
                "objective": obj_nc.lgb_obj,
                "learning_rate": 0.045,
                "num_leaves": 31,
                "min_data_in_leaf": 25,
                "min_sum_hessian_in_leaf": 1.0,
                "feature_fraction": 0.75,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "lambda_l2": 4.0,
                "extra_trees": True,
                "path_smooth": 6.0,
                "monotone_constraints": mono_d6,
                "verbose": -1,
                "seed": int(seed),
                "num_threads": 8,
            },
            lgb.Dataset(X_tr, label=y_tr, init_score=init_nc),
            num_boost_round=320,
        )
        best_it_nc, best_k_nc = 320, None
        for it_n in (140, 200, 260, 320):
            cur_vn = {sd: _predict_coupled_booster(bst_nc, "lgbm_smooth", va_xd[sd], obj_nc.init_logit, it_n) for sd in sources}
            jv_n, prv_n = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_vn)
            rk_n = (round(jv_n, 6), round(prv_n, 6), -it_n)
            if best_k_nc is None or rk_n > best_k_nc:
                best_k_nc = rk_n
                best_it_nc = it_n

        for sd in sources:
            nc_va_s[sd].append(_predict_coupled_booster(bst_nc, "lgbm_smooth", va_xd[sd], obj_nc.init_logit, best_it_nc))
            nc_full_s[sd].append(_predict_coupled_booster(bst_nc, "lgbm_smooth", full_xd[sd], obj_nc.init_logit, best_it_nc))
        nc_tq_s.append(_predict_coupled_booster(bst_nc, "lgbm_smooth", tgt_xd_q, obj_nc.init_logit, best_it_nc))
        nc_tf_s.append(_predict_coupled_booster(bst_nc, "lgbm_smooth", tgt_xd_f, obj_nc.init_logit, best_it_nc))

    va_cb = {sd: np.mean(cb_va_s[sd], axis=0).astype(np.float32) for sd in sources}
    full_cb = {sd: np.mean(cb_full_s[sd], axis=0).astype(np.float32) for sd in sources}
    tq_cb = np.mean(cb_tq_s, axis=0).astype(np.float32)
    tf_cb = np.mean(cb_tf_s, axis=0).astype(np.float32)

    va_nc = {sd: np.mean(nc_va_s[sd], axis=0).astype(np.float32) for sd in sources}
    full_nc = {sd: np.mean(nc_full_s[sd], axis=0).astype(np.float32) for sd in sources}
    tq_nc = np.mean(nc_tq_s, axis=0).astype(np.float32)
    tf_nc = np.mean(nc_tf_s, axis=0).astype(np.float32)

    # Zero-switch source-adaptive selection of Stage-1 NCSet mixing weight `alpha_nc in {0.0, 0.25, 0.45}` on `va_idx`
    best_alpha_nc, best_s1_key = 0.0, None
    for a_nc in (0.0, 0.25, 0.45):
        cand_v = {sd: ((1.0 - a_nc) * va_cb[sd] + a_nc * va_nc[sd]).astype(np.float32) for sd in sources}
        jv_a, prv_a = quick_val_jaccard(sources, packs_by_sd, src_sup, cand_v)
        rk_a = (round(jv_a, 6), round(prv_a, 6), -a_nc)
        if best_s1_key is None or rk_a > best_s1_key:
            best_s1_key = rk_a
            best_alpha_nc = a_nc

    va_s1 = {sd: ((1.0 - best_alpha_nc) * va_cb[sd] + best_alpha_nc * va_nc[sd]).astype(np.float32) for sd in sources}
    full_s1 = {sd: ((1.0 - best_alpha_nc) * full_cb[sd] + best_alpha_nc * full_nc[sd]).astype(np.float32) for sd in sources}
    tq_s1 = ((1.0 - best_alpha_nc) * tq_cb + best_alpha_nc * tq_nc).astype(np.float32)
    tf_s1 = ((1.0 - best_alpha_nc) * tf_cb + best_alpha_nc * tf_nc).astype(np.float32)

    # 3-Fold Group-OOF of Stage-1 on `tr_idx` (exact matching `best_alpha_nc`!) for leak-free Stage-2 `Arena14Only`
    n_oof = 3
    f_masks: dict[str, list[np.ndarray]] = {}
    oof_clean: dict[str, np.ndarray] = {}
    oof_cens: dict[int, dict[str, np.ndarray]] = {int(s): {} for s in seeds}

    for sd in sources:
        tr_idx = src_sup[sd]["tr_idx"]
        grps = packs_by_sd[sd]["groups"][tr_idx]
        ug = sorted(set(str(g) for g in grps))
        g2f = {g: (i % n_oof) for i, g in enumerate(ug)}
        fa = np.array([g2f[str(g)] for g in grps], dtype=int)
        f_masks[sd] = [fa == kf for kf in range(n_oof)]
        ns_sd = len(packs_by_sd[sd]["school_ids"])
        oof_clean[sd] = np.zeros((len(tr_idx), ns_sd), dtype=np.float32)
        for s_seed in seeds:
            oof_cens[int(s_seed)][sd] = np.zeros((len(tr_idx), ns_sd), dtype=np.float32)

    s0 = int(seeds[0])
    for kf in range(n_oof):
        xk_l, yk_l, wk_l, lqk, qwk, bndk = [], [], [], [], [], []
        qc = 0
        for pass_i in (0, 1):
            cw = 1.0 if pass_i == 0 else 0.65
            for sd in sources:
                sup = src_sup[sd]
                sm = sup["scope_mask"]
                keep = ~f_masks[sd][kf]
                sub_idx = sup["tr_idx"][keep]
                if pass_i == 0:
                    xb, xg, _ = fold_data["tr_clean"][sd]
                else:
                    xb, xg = fold_data["tr_censored"][s0][sd]
                x_s = _cat_d6(xb[keep], xg[keep])[:, sm, :]
                y_s = (sup["labels"][sub_idx][:, sm] > 0.5).astype(np.float32)
                nq, ns, df = x_s.shape
                xk_l.append(x_s.reshape(-1, df))
                yk_l.append(y_s.reshape(-1))
                wk_l.append((np.where(y_s.reshape(-1) > 0.5, 4.5, 1.0) * cw).astype(np.float32))
                for li in range(nq):
                    lqk.append(y_s[li])
                    qwk.append(cw)
                if pass_i == 0:
                    mp = {int(oq): qc + li for li, oq in enumerate(sub_idx)}
                    for qa, qb in sup["bnd_pairs"]:
                        if int(qa) in mp and int(qb) in mp:
                            bndk.append((mp[int(qa)], mp[int(qb)]))
                qc += nq

        Xk = np.concatenate(xk_l, axis=0)
        yk = np.concatenate(yk_l, axis=0)
        wk = np.concatenate(wk_l, axis=0)
        cb_k = CatBoostClassifier(
            iterations=320, depth=6, learning_rate=0.06, l2_leaf_reg=5.0,
            monotone_constraints=mono_d6, random_seed=s0 + 100 + kf, thread_count=8, verbose=0,
        )
        cb_k.fit(Pool(Xk, yk.astype(int), weight=wk))

        lgb_k = None
        ik_0 = 0.0
        if best_alpha_nc > 1e-6:
            obj_k = CoupledSetBoundaryNewtonObjective(lqk, qwk, bndk, device, w_bce=1.0, w_nc=1.25, w_bnd=0.40)
            ik_0 = obj_k.init_logit
            lgb_k = lgb.train(
                {
                    "objective": obj_k.lgb_obj, "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 25,
                    "min_sum_hessian_in_leaf": 1.0, "feature_fraction": 0.75, "bagging_fraction": 0.85,
                    "bagging_freq": 1, "lambda_l2": 4.0, "extra_trees": True, "path_smooth": 6.0,
                    "monotone_constraints": mono_d6, "verbose": -1, "seed": s0 + 100 + kf, "num_threads": 8,
                },
                lgb.Dataset(Xk, label=yk, init_score=np.full(len(yk), ik_0, dtype=np.float64)),
                num_boost_round=240,
            )

        for sd in sources:
            vm = f_masks[sd][kf]
            if not np.any(vm):
                continue
            xb_v, xg_v, _ = fold_data["tr_clean"][sd]
            x_ho = _cat_d6(xb_v[vm], xg_v[vm])
            b0, s0_n, d0 = x_ho.shape
            p_cb = (cb_k.predict(x_ho.reshape(-1, d0), prediction_type="RawFormulaVal").reshape(b0, s0_n) - np.log(4.5)).astype(np.float32)
            if lgb_k is not None:
                p_nc = _predict_coupled_booster(lgb_k, "lgbm_smooth", x_ho, ik_0, 240)
                oof_clean[sd][vm] = ((1.0 - best_alpha_nc) * p_cb + best_alpha_nc * p_nc).astype(np.float32)
            else:
                oof_clean[sd][vm] = p_cb

            for s_seed in seeds:
                xbc, xgc = fold_data["tr_censored"][int(s_seed)][sd]
                x_hoc = _cat_d6(xbc[vm], xgc[vm])
                p_cbc = (cb_k.predict(x_hoc.reshape(-1, d0), prediction_type="RawFormulaVal").reshape(b0, s0_n) - np.log(4.5)).astype(np.float32)
                if lgb_k is not None:
                    p_ncc = _predict_coupled_booster(lgb_k, "lgbm_smooth", x_hoc, ik_0, 240)
                    oof_cens[int(s_seed)][sd][vm] = ((1.0 - best_alpha_nc) * p_cbc + best_alpha_nc * p_ncc).astype(np.float32)
                else:
                    oof_cens[int(s_seed)][sd][vm] = p_cbc

    # Extract 14D Domain-Invariant Spatial-Arena & Same-Side Neighbor features (`Arena14Only`)
    s2_tr_clean, s2_va_clean = {}, {}
    for sd in sources:
        pk = packs_by_sd[sd]
        nd = neural_by_d[sd]
        sup = src_sup[sd]
        full_map_oof = full_s1[sd].copy()
        full_map_oof[sup["tr_idx"]] = oof_clean[sd]
        s2_tr_clean[sd] = compute_stage2_arena_spatial_features(
            full_map_oof, pk, nd["ood_flags"], nd["h_self"][:, :, -1], sup["tr_idx"]
        )
        s2_va_clean[sd] = compute_stage2_arena_spatial_features(
            full_map_oof, pk, nd["ood_flags"], nd["h_self"][:, :, -1], sup["va_idx"]
        )

    s2_tgt_q = compute_stage2_arena_spatial_features(
        tf_s1, target_pack, target_neural["ood_flags"], target_neural["h_self"][:, :, -1], tgt_queries
    )

    # Fit 3-seed Stage-2 Coupled Set-Boundary Newton Residual Set-Trees purely on `Arena14Only`!
    va_s2_seeds = {sd: [] for sd in sources}
    tq_s2_seeds = []
    eval_grid_s2 = (0, 50, 90, 130)
    chosen_s2_iters: list[int] = []

    for seed in seeds:
        xs2, ys2, lq2, qw2, bnd2, init2 = [], [], [], [], [], []
        qc2 = 0
        for pass_i in (0, 1):
            cw = 1.0 if pass_i == 0 else 0.65
            for sd in sources:
                pk = packs_by_sd[sd]
                nd = neural_by_d[sd]
                sup = src_sup[sd]
                sm = sup["scope_mask"]
                tr_idx = sup["tr_idx"]
                if pass_i == 0:
                    s2_f = s2_tr_clean[sd]
                    oof_cur = oof_clean[sd]
                else:
                    full_map_c = full_s1[sd].copy()
                    oof_cur = oof_cens[int(seed)][sd]
                    full_map_c[tr_idx] = oof_cur
                    s2_f = compute_stage2_arena_spatial_features(
                        full_map_c, pk, nd["ood_flags"], nd["h_self"][:, :, -1], tr_idx
                    )
                x_ar = s2_f[:, sm, :]
                y_s = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)
                nq, ns, _ = x_ar.shape
                xs2.append(x_ar.reshape(-1, 14))
                ys2.append(y_s.reshape(-1))
                init2.append(oof_cur[:, sm].reshape(-1).astype(np.float64))
                for li in range(nq):
                    lq2.append(y_s[li])
                    qw2.append(cw)
                if pass_i == 0:
                    mp = {int(oq): qc2 + li for li, oq in enumerate(tr_idx)}
                    for qa, qb in sup["bnd_pairs"]:
                        if int(qa) in mp and int(qb) in mp:
                            bnd2.append((mp[int(qa)], mp[int(qb)]))
                qc2 += nq

        X_ar_tr = np.concatenate(xs2, axis=0)
        y_ar_tr = np.concatenate(ys2, axis=0)
        init_ar_tr = np.concatenate(init2, axis=0)
        obj_s2 = CoupledSetBoundaryNewtonObjective(lq2, qw2, bnd2, device, w_bce=1.0, w_nc=1.40, w_bnd=0.45)

        bst_s2 = lgb.train(
            {
                "objective": obj_s2.lgb_obj,
                "learning_rate": 0.025,
                "num_leaves": 11,
                "max_depth": 4,
                "min_data_in_leaf": 40,
                "min_sum_hessian_in_leaf": 2.0,
                "feature_fraction": 0.85,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "lambda_l2": 10.0,
                "extra_trees": True,
                "path_smooth": 15.0,
                "monotone_constraints": mono_arena14,
                "verbose": -1,
                "seed": int(seed) + 777,
                "num_threads": 8,
            },
            lgb.Dataset(X_ar_tr, label=y_ar_tr, init_score=init_ar_tr),
            num_boost_round=max(eval_grid_s2),
        )

        best_it2, best_k2 = 90, None
        for it2 in eval_grid_s2:
            if it2 == 0:
                cur_v2 = va_s1
            else:
                cur_v2 = {
                    sd: _predict_coupled_booster(bst_s2, "lgbm_smooth", s2_va_clean[sd], va_s1[sd], it2)
                    for sd in sources
                }
            jv2, prv2 = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_v2)
            rk2 = (round(jv2, 6), round(prv2, 6), 1 if it2 > 0 else 0, -it2)
            if best_k2 is None or rk2 > best_k2:
                best_k2 = rk2
                best_it2 = it2

        chosen_s2_iters.append(int(best_it2))
        if best_it2 == 0:
            for sd in sources:
                va_s2_seeds[sd].append(va_s1[sd])
            tq_s2_seeds.append(tq_s1)
        else:
            for sd in sources:
                va_s2_seeds[sd].append(_predict_coupled_booster(bst_s2, "lgbm_smooth", s2_va_clean[sd], va_s1[sd], best_it2))
            tq_s2_seeds.append(_predict_coupled_booster(bst_s2, "lgbm_smooth", s2_tgt_q, tq_s1, best_it2))

    va_final = {sd: np.mean(va_s2_seeds[sd], axis=0).astype(np.float32) for sd in sources}
    tq_final = np.mean(tq_s2_seeds, axis=0).astype(np.float32)

    jv_cb, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, va_cb)
    jv_nc, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, va_nc)
    jv_sa, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, va_final)

    return {
        "s1_dual_mono_odt": {
            "va_lg": va_cb, "va_at": va_at, "tgt_lg": tq_cb, "tgt_at": tgt_at, "quick_val_jaccard": jv_cb,
        },
        "s1_coupled_ncset": {
            "va_lg": va_nc, "va_at": va_at, "tgt_lg": tq_nc, "tgt_at": tgt_at, "quick_val_jaccard": jv_nc,
        },
        "sa_set_tree_full": {
            "va_lg": va_final,
            "va_at": va_at,
            "tgt_lg": tq_final,
            "tgt_at": tgt_at,
            "quick_val_jaccard": jv_sa,
            "selected_alpha_nc": best_alpha_nc,
            "selected_s2_iters": chosen_s2_iters,
        },
    }
