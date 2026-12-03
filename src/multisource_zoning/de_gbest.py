"""Fixed set-feature tree baselines and the project's DE ensemble.

Implements:
1. The legacy arm ID `GBeST_ICML21` denotes a local fixed aggregation + LightGBM proxy.
   The ICML 2021 authors' implementation learns attention subsets on each tree path.
   The separate official_settree experiment runs that upstream implementation.
2. `DE-GBeST` (Dual-Equivariant Spatial-Attention Gradient Boosted Set-Tree):
   Task-specific combination of conventional boosters and spatial features:
   - Multi-Scale Barrier-Gated & Geometric Dual-Set Attention (`Coarse + UHC10`):
     * Coarse global reference/rival attention (`agg7 + comp8 + Dual6`) paired with Fine `UHC10`:
       - Multi-tier barrier-unblocked reference attention-subset (`sh_unblk`, Top-2 rival gaps, `max_unblk_w`)
       - 2D angular-wrapping convex-hull enclosure (`hull_enc = 1 - ||mean_u||`), campus-anchor directional
         alignment (`cos_camp_ref`), and Voronoi nearest-rival-anchor margin (`vor_margin`, `vor_gap1`)
       - Same-community reference attention-subset (`sh_comm`, `comm_gap1`) + verified physical monotonicity
   - Sparse-Reference Density-Gated Dual-Geometry Set-Tree Induction:
     * Combines Global Symmetric Oblivious Set-Trees (level-shared split predicates for dense urban
       invariance) with Hessian-Weighted Quantile-Sketch Set-Trees via closed-form query reference
       support density gate `lambda_sk(q) = 0.12 + 0.40 * clip((0.45 - rho_q) / 0.45, 0, 1)`
   - Regime-Consistent Coupled Set-Boundary & Pure `Arena14Only` Spatial-Arena Residual Boosting:
     * Automatically activates Non-Cannibalizing Multi-Positive Set-Boundary & 3-fold Spatial-Group OOF
       `Arena14Only` Newton residual Set-Trees when source supervision exhibits multi-school co-zoning
       (`m_src >= 0.15`), aligning Module-02 tree induction with Module-03 `AutoRegime`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

try:
    from catboost import CatBoostClassifier, Pool
    import lightgbm as lgb
    import xgboost as xgb

    _TREE_IMPORT_ERROR: ImportError | None = None
except ImportError as _exc:  # pragma: no cover - optional experiment deps
    CatBoostClassifier = None  # type: ignore[assignment,misc]
    Pool = None  # type: ignore[assignment,misc]
    lgb = None  # type: ignore[assignment]
    xgb = None  # type: ignore[assignment]
    _TREE_IMPORT_ERROR = _exc

from .custom_set_tree import (
    DUAL6_GEO_COLS,
    CoupledSetBoundaryNewtonObjective,
    _predict_coupled_booster,
    _require_tree_deps,
    build_verified_monotone_constraints,
    compute_stage2_arena_spatial_features,
    extract_base_and_geo_features,
)
from .set_tabm import build_gpu_task, quick_val_jaccard, slice_task_fast

MONO_DUAL6: list[int] = [1, 1, 1, 0, 0, 1]
MONO_UHC10: list[int] = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1]
MONO_ARENA14: list[int] = [1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0]


def sparse_density_gate_blend(lg_oblivious: np.ndarray, lg_sketch: np.ndarray, rho_q: np.ndarray) -> np.ndarray:
    """Blend Oblivious & Weighted-Sketch Set-Trees via normalized query reference-set support `rho_q`."""
    w_sk = 0.12 + 0.40 * np.clip((0.45 - rho_q) / 0.45, 0.0, 1.0)
    return ((1.0 - w_sk) * lg_oblivious + w_sk * lg_sketch).astype(np.float32)


def _compute_log_ref_mass(neural_d: dict[str, Any]) -> np.ndarray:
    gb_e = np.exp(neural_d["gb"].astype(np.float64))[None, :]
    px4 = np.maximum(neural_d["px"][:, :, 4].astype(np.float64), 0.0)
    val = neural_d["valid"].astype(np.float64)
    return np.log1p(np.maximum((px4 * gb_e * val).sum(axis=1), 0.0)).astype(np.float32)


@torch.no_grad()
def extract_vanilla_gbest_features(
    task: dict[str, Any],
    device: torch.device,
    *,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute fixed statistics on reference and school sets for the legacy LightGBM proxy."""
    parts, attn_parts = [], []
    for lo in range(0, task["n"], 256):
        hi = min(lo + 256, task["n"])
        b = slice_task_fast(task, np.arange(lo, hi), device, censor_rng=censor_rng, censor_prob=censor_prob)
        px = b["px"]
        ax = b["ax"]
        valid = b["valid"]
        vf = valid.float()
        bsz, r_len, _ = px.shape
        s_len = ax.shape[1]
        mem = b["mem"][:r_len]
        gb_exp = b["gb"].exp()[None, :]

        dist_r = px[:, :, 0].clamp_min(1e-4)
        wk_r = (px[:, :, 4].clamp_min(0.0) * gb_exp) * vf
        tot_w = wk_r.sum(dim=1, keepdim=True).clamp_min(1e-8)
        ref_attn = torch.where(tot_w > 1e-7, wk_r / tot_w, torch.zeros_like(wk_r))

        a_close = (dist_r <= 0.80).float() * vf
        cnt_all = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
        cnt_cls = a_close.sum(dim=1, keepdim=True)

        mem_b = mem > 0.5
        v_bsr = valid.unsqueeze(-1) & mem_b.unsqueeze(0)
        vf_bsr = v_bsr.float()
        cnt_s = vf_bsr.sum(dim=1)
        has_s = (cnt_s > 0.5).float()

        w_3d = wk_r.unsqueeze(-1) * vf_bsr
        d_3d = dist_r.unsqueeze(-1)

        gb_sum_w = torch.log1p(w_3d.sum(dim=1).clamp_min(0.0))
        gb_mean_w = w_3d.sum(dim=1) / cnt_s.clamp_min(1.0)
        gb_max_w = torch.where(v_bsr, wk_r.unsqueeze(-1), torch.zeros_like(w_3d)).amax(dim=1)
        gb_min_d = torch.where(v_bsr, d_3d, torch.full_like(w_3d, 6.0)).amin(dim=1)
        gb_mean_d = (
            torch.where(v_bsr, d_3d, torch.zeros_like(w_3d)).sum(dim=1) / cnt_s.clamp_min(1.0)
        ) * has_s + 6.0 * (1.0 - has_s)
        d_var = (
            (torch.where(v_bsr, d_3d - gb_mean_d.unsqueeze(1), torch.zeros_like(w_3d)) ** 2).sum(dim=1)
            / cnt_s.clamp_min(1.0)
        ).sqrt()

        sch_d = ax[:, :, 0]
        sch_w = ax[:, :, 4]
        elig = (b["h_self"][:, :, -1] > 0.05) & (b["ood_flags"][:, :, 3] < 0.85)
        elig_f = torch.where(elig.sum(dim=1, keepdim=True) < 2, torch.ones_like(elig), elig).float()
        ecnt = elig_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        c_min_d = torch.where(elig_f > 0.5, sch_d, torch.full_like(sch_d, 10.0)).amin(dim=1, keepdim=True).expand(bsz, s_len)
        c_mean_d = ((sch_d * elig_f).sum(dim=1, keepdim=True) / ecnt).expand(bsz, s_len)
        c_max_w = torch.where(elig_f > 0.5, sch_w, torch.zeros_like(sch_w)).amax(dim=1, keepdim=True).expand(bsz, s_len)
        c_sum_w = (sch_w * elig_f).sum(dim=1, keepdim=True).expand(bsz, s_len)
        q_cls_cnt = torch.log1p(cnt_cls).expand(bsz, s_len)
        q_all_cnt = torch.log1p(cnt_all).expand(bsz, s_len)

        van_15 = torch.stack(
            [
                gb_sum_w,
                gb_mean_w,
                gb_max_w,
                gb_min_d,
                gb_mean_d,
                d_var,
                sch_d,
                sch_w,
                sch_d - c_min_d,
                sch_w - c_max_w,
                c_min_d,
                c_mean_d,
                c_sum_w,
                q_cls_cnt,
                q_all_cnt,
            ],
            dim=-1,
        )
        x_van = torch.cat([b["h_self"], b["z_pos"], b["z_neg"], van_15], dim=-1)
        parts.append(x_van.detach().cpu().numpy().astype(np.float32))
        attn_parts.append(ref_attn.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(parts, axis=0), np.concatenate(attn_parts, axis=0)


@torch.no_grad()
def extract_uhc10_set_attention_features(
    task: dict[str, Any],
    device: torch.device,
    *,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.0,
) -> np.ndarray:
    """Extract 10D Barrier-Gated & Geometric Dual-Set Attention Operators (`UHC10`)."""
    parts = []
    for lo in range(0, task["n"], 256):
        hi = min(lo + 256, task["n"])
        b = slice_task_fast(task, np.arange(lo, hi), device, censor_rng=censor_rng, censor_prob=censor_prob)
        px = b["px"]
        ax = b["ax"]
        valid = b["valid"]
        vf = valid.float()
        _, r_len, d_px = px.shape
        s_len = ax.shape[1]
        mem = b["mem"][:r_len]
        gb_exp = b["gb"].exp()[None, :]

        dist_r = px[:, :, 0].clamp_min(1e-4)
        dx_r = px[:, :, 2]
        dy_r = px[:, :, 3]
        wk_r = (px[:, :, 4].clamp_min(0.0) * gb_exp) * vf
        same_comm_r = (px[:, :, 5] > 0.5).float() * vf if d_px > 5 else torch.zeros_like(vf)

        bar_cols = [c for c in (6, 9, 12, 15) if c < d_px]
        unblk_r = torch.ones_like(vf)
        for c in bar_cols:
            unblk_r = unblk_r * px[:, :, c].clamp(0.0, 1.0)

        mem_b = mem > 0.5
        v_bsr = valid.unsqueeze(-1) & mem_b.unsqueeze(0)
        cnt_s = v_bsr.float().sum(dim=1)
        has_s = (cnt_s > 0.5).float()
        w_3d = wk_r.unsqueeze(-1) * v_bsr.float()
        d_3d = dist_r.unsqueeze(-1)
        gb_min_d = torch.where(v_bsr, d_3d, torch.full_like(w_3d, 6.0)).amin(dim=1)

        elig = (b["h_self"][:, :, -1] > 0.05) & (b["ood_flags"][:, :, 3] < 0.85)
        elig_f = torch.where(elig.sum(dim=1, keepdim=True) < 2, torch.ones_like(elig), elig).float()
        s_ar = torch.arange(s_len, device=device)[None, :]

        # 1. Barrier-Unblocked Reference Set Attention (4D)
        w_unblk = wk_r * unblk_r
        sh_unblk = (w_unblk @ mem) / (w_unblk.sum(dim=1, keepdim=True).clamp_min(1e-7))
        raw_unblk_near = (px[:, :, 4].clamp_min(0.0) * unblk_r * vf).unsqueeze(-1)
        max_unblk_w = torch.where(v_bsr, raw_unblk_near, torch.zeros_like(w_3d)).amax(dim=1)

        if s_len >= 3:
            ub_el = torch.where(elig_f > 0.5, sh_unblk, torch.full_like(sh_unblk, -1e4))
            tu_v, tu_i = ub_el.topk(3, dim=1)
            r1_ub = torch.where(s_ar == tu_i[:, 0:1], tu_v[:, 1:2], tu_v[:, 0:1]).clamp_min(0.0)
            r2_ub = torch.where((s_ar == tu_i[:, 0:1]) | (s_ar == tu_i[:, 1:2]), tu_v[:, 2:3], tu_v[:, 1:2]).clamp_min(0.0)
            unblk_gap1 = sh_unblk - r1_ub
            unblk_gap2 = sh_unblk - r2_ub
        else:
            unblk_gap1 = torch.zeros_like(sh_unblk)
            unblk_gap2 = torch.zeros_like(sh_unblk)

        # 2. 2D Convex-Hull Wrapping & Voronoi Rival-Anchor Margin (4D)
        norm_xy = torch.sqrt(dx_r**2 + dy_r**2 + 1e-6)
        ux = (dx_r / norm_xy) * wk_r
        uy = (dy_r / norm_xy) * wk_r
        sum_w_s = (wk_r @ mem).clamp_min(1e-7)
        mean_ux = (ux @ mem) / sum_w_s
        mean_uy = (uy @ mem) / sum_w_s
        dir_norm = torch.sqrt(mean_ux**2 + mean_uy**2).clamp(0.0, 1.0)
        hull_enc = (1.0 - dir_norm) * (cnt_s >= 1.5).float() * (sum_w_s > 1e-4).float()

        ax_dx, ax_dy = ax[:, :, 2], ax[:, :, 3]
        ax_n = torch.sqrt(ax_dx**2 + ax_dy**2 + 1e-6)
        cos_camp = ((ax_dx / ax_n) * mean_ux + (ax_dy / ax_n) * mean_uy) * has_s

        v_riv = valid.unsqueeze(-1) & (~mem_b.unsqueeze(0))
        min_riv_d = torch.where(v_riv, d_3d, torch.full_like(w_3d, 6.0)).amin(dim=1)
        vor_m = (min_riv_d - gb_min_d).clamp(-4.0, 4.0)

        if s_len >= 2:
            vm_el = torch.where(elig_f > 0.5, vor_m, torch.full_like(vor_m, -1e4))
            tv_v, tv_i = vm_el.topk(2, dim=1)
            r1_vm = torch.where(s_ar == tv_i[:, 0:1], tv_v[:, 1:2], tv_v[:, 0:1])
            r1_vm = torch.where(r1_vm < -5e3, torch.zeros_like(r1_vm), r1_vm)
            vor_gap1 = (vor_m - r1_vm).clamp(-6.0, 6.0)
        else:
            vor_gap1 = torch.zeros_like(vor_m)

        # 3. Same-Community Reference Attention-Subset (2D)
        w_comm = (wk_r + 0.05 * vf) * same_comm_r
        sh_comm = (w_comm @ mem) / (w_comm.sum(dim=1, keepdim=True).clamp_min(1e-7))
        if s_len >= 2:
            cm_el = torch.where(elig_f > 0.5, sh_comm, torch.full_like(sh_comm, -1e4))
            tc_v, tc_i = cm_el.topk(2, dim=1)
            r1_cm = torch.where(s_ar == tc_i[:, 0:1], tc_v[:, 1:2], tc_v[:, 0:1]).clamp_min(0.0)
            comm_gap1 = sh_comm - r1_cm
        else:
            comm_gap1 = torch.zeros_like(sh_comm)

        uhc10 = torch.stack(
            [
                sh_unblk,
                unblk_gap1,
                unblk_gap2,
                max_unblk_w,
                hull_enc,
                cos_camp,
                vor_m,
                vor_gap1,
                sh_comm,
                comm_gap1,
            ],
            dim=-1,
        )
        parts.append(uhc10.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(parts, axis=0)


def prepare_degbest_fold_data(
    seeds: list[int],
    sources: list[str],
    neural_by_d: dict[str, dict[str, Any]],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    target_neural: dict[str, Any],
    target_pack: dict[str, Any],
    tgt_queries: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Extract synchronized clean, censored, val, full-district, and target features under `fit_source`."""
    pos_cnts = np.concatenate(
        [
            (src_sup[sd]["labels"][src_sup[sd]["tr_idx"]][:, src_sup[sd]["scope_mask"]] > 0.5).sum(axis=1)
            for sd in sources
        ]
    )
    m_src = float(np.mean(pos_cnts >= 2))
    need_full_district = bool(m_src >= 0.15)

    tr_tasks, va_tasks = {}, {}
    tr_clean, va_clean, full_clean = {}, {}, {}
    van_tr_clean, van_va_clean = {}, {}
    log_ref_mass_src: dict[str, np.ndarray] = {}

    for sd in sources:
        sup = src_sup[sd]
        pk = packs_by_sd[sd]
        n_all = len(pk["coords"])
        log_ref_mass_src[sd] = _compute_log_ref_mass(neural_by_d[sd])

        tr_tasks[sd] = build_gpu_task(
            neural_by_d[sd],
            sup["tr_idx"],
            device,
            labels=sup["labels"],
            scope_mask=sup["scope_mask"],
            rk_or_ref_rows=sup["rk_or_ref"],
        )
        va_tasks[sd] = build_gpu_task(neural_by_d[sd], sup["va_idx"], device, scope_mask=sup["scope_mask"])

        xb_tr, xg_tr, at_tr = extract_base_and_geo_features(tr_tasks[sd], pk, sup["tr_idx"], device)
        uhc_tr = extract_uhc10_set_attention_features(tr_tasks[sd], device)
        tr_clean[sd] = (xb_tr, xg_tr, uhc_tr, at_tr)

        xb_va, xg_va, at_va = extract_base_and_geo_features(va_tasks[sd], pk, sup["va_idx"], device)
        uhc_va = extract_uhc10_set_attention_features(va_tasks[sd], device)
        va_clean[sd] = (xb_va, xg_va, uhc_va, at_va)

        if need_full_district:
            full_tk = build_gpu_task(
                neural_by_d[sd],
                np.arange(n_all),
                device,
                scope_mask=sup["scope_mask"],
                rk_or_ref_rows=sup["rk_or_ref"],
            )
            xb_fl, xg_fl, _ = extract_base_and_geo_features(full_tk, pk, np.arange(n_all), device)
            uhc_fl = extract_uhc10_set_attention_features(full_tk, device)
            full_clean[sd] = (xb_fl, xg_fl, uhc_fl)

        van_tr_clean[sd] = extract_vanilla_gbest_features(tr_tasks[sd], device)[0]
        van_va_clean[sd] = extract_vanilla_gbest_features(va_tasks[sd], device)

    src_med_ref_mass = max(
        float(np.median(np.concatenate([log_ref_mass_src[sd][src_sup[sd]["tr_idx"]] for sd in sources]))),
        0.25,
    )

    tr_censored: dict[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    van_tr_censored: dict[int, dict[str, np.ndarray]] = {}
    for seed in seeds:
        s_int = int(seed)
        tr_censored[s_int] = {}
        van_tr_censored[s_int] = {}
        for sd in sources:
            sup = src_sup[sd]
            pk = packs_by_sd[sd]
            rng_bg = np.random.default_rng(s_int + 303 + len(sd))
            rng_uhc = np.random.default_rng(s_int + 303 + len(sd))
            rng_van = np.random.default_rng(s_int + 303 + len(sd))
            xb_c, xg_c, _ = extract_base_and_geo_features(
                tr_tasks[sd], pk, sup["tr_idx"], device, censor_rng=rng_bg, censor_prob=0.30
            )
            uhc_c = extract_uhc10_set_attention_features(tr_tasks[sd], device, censor_rng=rng_uhc, censor_prob=0.30)
            van_c, _ = extract_vanilla_gbest_features(tr_tasks[sd], device, censor_rng=rng_van, censor_prob=0.30)
            tr_censored[s_int][sd] = (xb_c, xg_c, uhc_c)
            van_tr_censored[s_int][sd] = van_c

    log_ref_mass_tgt_all = _compute_log_ref_mass(target_neural)
    tgt_task_q = build_gpu_task(target_neural, tgt_queries, device)
    xb_tq, xg_tq, at_tq = extract_base_and_geo_features(tgt_task_q, target_pack, tgt_queries, device)
    uhc_tq = extract_uhc10_set_attention_features(tgt_task_q, device)
    van_tq, van_at_tq = extract_vanilla_gbest_features(tgt_task_q, device)

    tgt_clean_full = None
    if need_full_district:
        n_tgt_all = len(target_pack["coords"])
        tgt_task_full = build_gpu_task(target_neural, np.arange(n_tgt_all), device)
        xb_tf, xg_tf, _ = extract_base_and_geo_features(tgt_task_full, target_pack, np.arange(n_tgt_all), device)
        uhc_tf = extract_uhc10_set_attention_features(tgt_task_full, device)
        tgt_clean_full = (xb_tf, xg_tf, uhc_tf)

    return {
        "m_src": m_src,
        "need_full_district": need_full_district,
        "src_med_ref_mass": src_med_ref_mass,
        "log_ref_mass_src": log_ref_mass_src,
        "log_ref_mass_tgt_all": log_ref_mass_tgt_all,
        "tr_clean": tr_clean,
        "tr_censored": tr_censored,
        "va_clean": va_clean,
        "full_clean": full_clean,
        "tgt_clean_q": (xb_tq, xg_tq, uhc_tq, at_tq),
        "tgt_clean_full": tgt_clean_full,
        "van_tr_clean": van_tr_clean,
        "van_tr_censored": van_tr_censored,
        "van_va_clean": van_va_clean,
        "van_tgt_q": (van_tq, van_at_tq),
        "d_self": int(target_neural["h_self"].shape[-1]),
    }


def fit_vanilla_gbest_icml21_3seeds(
    seeds: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    fold_data: dict[str, Any],
) -> dict[str, Any]:
    """Fit the 3-seed LightGBM proxy on fixed set summaries (legacy function name)."""
    _require_tree_deps()
    va_x = {sd: fold_data["van_va_clean"][sd][0] for sd in sources}
    va_at = {sd: fold_data["van_va_clean"][sd][1] for sd in sources}
    tgt_x, tgt_at = fold_data["van_tgt_q"]

    va_lgs_seeds = {sd: [] for sd in sources}
    tgt_lgs_seeds = []

    for seed in seeds:
        s_int = int(seed)
        xs, ys, ws = [], [], []
        for pass_i in (0, 1):
            cw = 1.0 if pass_i == 0 else 0.65
            for sd in sources:
                sup = src_sup[sd]
                sm = sup["scope_mask"]
                tr_idx = sup["tr_idx"]
                xm = (fold_data["van_tr_clean"][sd] if pass_i == 0 else fold_data["van_tr_censored"][s_int][sd])[:, sm, :]
                ym = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)
                xs.append(xm.reshape(-1, xm.shape[-1]))
                ys.append(ym.reshape(-1))
                ws.append((np.where(ym.reshape(-1) > 0.5, 4.5, 1.0) * cw).astype(np.float32))

        X_tr = np.concatenate(xs, axis=0)
        y_tr = np.concatenate(ys, axis=0)
        w_tr = np.concatenate(ws, axis=0)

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
                "seed": s_int,
                "num_threads": 8,
            },
            lgb.Dataset(X_tr, label=y_tr, weight=w_tr),
            num_boost_round=280,
        )

        best_it, best_key = 280, None
        for it in (100, 160, 220, 280):
            cur_va = {}
            for sd in sources:
                xv = va_x[sd]
                b, s, d = xv.shape
                cur_va[sd] = (bst.predict(xv.reshape(-1, d), num_iteration=it, raw_score=True).reshape(b, s) - np.log(4.5)).astype(np.float32)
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

    mean_va = {sd: np.mean(va_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources}
    mean_tgt = np.mean(tgt_lgs_seeds, axis=0).astype(np.float32)
    jv_van, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, mean_va)
    return {
        "va_lg": mean_va,
        "va_at": va_at,
        "tgt_lg": mean_tgt,
        "tgt_at": tgt_at,
        "quick_val_jaccard": jv_van,
    }


def fit_degbest_suite_3seeds(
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
    """Train Full `DE-GBeST` and all clean single-factor ablations in a single shared pass."""
    _require_tree_deps()
    d_self = fold_data["d_self"]
    m_src = float(fold_data["m_src"])
    need_s2 = bool(fold_data["need_full_district"])
    src_med = float(fold_data["src_med_ref_mass"])

    va_at = {sd: fold_data["va_clean"][sd][3] for sd in sources}
    tgt_at = fold_data["tgt_clean_q"][3]

    rho_va = {sd: (fold_data["log_ref_mass_src"][sd][src_sup[sd]["va_idx"], None] / src_med) for sd in sources}
    rho_fs = {sd: (fold_data["log_ref_mass_src"][sd][:, None] / src_med) for sd in sources}
    rho_tq = fold_data["log_ref_mass_tgt_all"][tgt_queries, None] / src_med
    rho_tf = fold_data["log_ref_mass_tgt_all"][:, None] / src_med

    mono_base = build_verified_monotone_constraints(d_self, include_geo12=False, include_stage2=False)
    mono_c = mono_base + MONO_DUAL6
    mono_f = mono_c + MONO_UHC10

    def _cat_c(xb: np.ndarray, xg: np.ndarray) -> np.ndarray:
        return np.concatenate([xb, xg[:, :, DUAL6_GEO_COLS]], axis=-1)

    def _cat_f(xb: np.ndarray, xg: np.ndarray, uhc: np.ndarray) -> np.ndarray:
        return np.concatenate([xb, xg[:, :, DUAL6_GEO_COLS], uhc], axis=-1)

    va_xc = {sd: _cat_c(*fold_data["va_clean"][sd][:2]) for sd in sources}
    va_xf = {sd: _cat_f(*fold_data["va_clean"][sd][:3]) for sd in sources}
    tq_xc = _cat_c(*fold_data["tgt_clean_q"][:2])
    tq_xf = _cat_f(*fold_data["tgt_clean_q"][:3])

    va_dm_c = {sd: xgb.DMatrix(va_xc[sd].reshape(-1, va_xc[sd].shape[-1])) for sd in sources}
    va_dm_f = {sd: xgb.DMatrix(va_xf[sd].reshape(-1, va_xf[sd].shape[-1])) for sd in sources}
    tq_dm_c = xgb.DMatrix(tq_xc.reshape(-1, tq_xc.shape[-1]))
    tq_dm_f = xgb.DMatrix(tq_xf.reshape(-1, tq_xf.shape[-1]))

    if need_s2:
        full_xc = {sd: _cat_c(*fold_data["full_clean"][sd][:2]) for sd in sources}
        full_xf = {sd: _cat_f(*fold_data["full_clean"][sd]) for sd in sources}
        tf_xc = _cat_c(*fold_data["tgt_clean_full"][:2])
        tf_xf = _cat_f(*fold_data["tgt_clean_full"])
        full_dm_c = {sd: xgb.DMatrix(full_xc[sd].reshape(-1, full_xc[sd].shape[-1])) for sd in sources}
        full_dm_f = {sd: xgb.DMatrix(full_xf[sd].reshape(-1, full_xf[sd].shape[-1])) for sd in sources}
        tf_dm_c = xgb.DMatrix(tf_xc.reshape(-1, tf_xc.shape[-1]))
        tf_dm_f = xgb.DMatrix(tf_xf.reshape(-1, tf_xf.shape[-1]))

    cbc_va_s, xgc_va_s = {sd: [] for sd in sources}, {sd: [] for sd in sources}
    cbf_va_s, xgf_va_s = {sd: [] for sd in sources}, {sd: [] for sd in sources}
    cbc_tq_s, xgc_tq_s, cbf_tq_s, xgf_tq_s = [], [], [], []

    cbc_fl_s, xgc_fl_s = {sd: [] for sd in sources}, {sd: [] for sd in sources}
    cbf_fl_s, xgf_fl_s = {sd: [] for sd in sources}, {sd: [] for sd in sources}
    cbc_tf_s, xgc_tf_s, cbf_tf_s, xgf_tf_s = [], [], [], []

    nc_va_s, nc_fl_s, nc_tq_s, nc_tf_s = {sd: [] for sd in sources}, {sd: [] for sd in sources}, [], []

    xgb_common = {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "max_depth": 5,
        "learning_rate": 0.05,
        "min_child_weight": 8.0,
        "colsample_bytree": 0.80,
        "subsample": 0.85,
        "reg_lambda": 4.0,
        "nthread": 8,
    }

    for seed in seeds:
        s_int = int(seed)
        xcs, xfs, ys, ws, l_q, qw_q, bnd_g = [], [], [], [], [], [], []
        q_cur = 0
        for pass_i in (0, 1):
            cw = 1.0 if pass_i == 0 else 0.65
            for sd in sources:
                sup = src_sup[sd]
                sm = sup["scope_mask"]
                tr_idx = sup["tr_idx"]
                if pass_i == 0:
                    xb, xg, uhc, _ = fold_data["tr_clean"][sd]
                else:
                    xb, xg, uhc = fold_data["tr_censored"][s_int][sd]
                xmc = _cat_c(xb, xg)[:, sm, :]
                xmf = _cat_f(xb, xg, uhc)[:, sm, :]
                ym = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)
                nq = len(tr_idx)
                xcs.append(xmc.reshape(-1, xmc.shape[-1]))
                xfs.append(xmf.reshape(-1, xmf.shape[-1]))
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

        Xc_tr = np.concatenate(xcs, axis=0)
        Xf_tr = np.concatenate(xfs, axis=0)
        y_tr = np.concatenate(ys, axis=0)
        w_tr = np.concatenate(ws, axis=0)

        # 1. Coarse Set-Attention Tower (Oblivious + Weighted-Sketch) — reused for `s1_base_dual_geom` ablation!
        cb_c = CatBoostClassifier(
            iterations=420, depth=6, learning_rate=0.055, l2_leaf_reg=5.0,
            monotone_constraints=mono_c, random_seed=s_int, thread_count=8, verbose=0,
        )
        cb_c.fit(Pool(Xc_tr, y_tr.astype(int), weight=w_tr))
        best_it_cbc, best_k_cbc = 420, None
        for it_c in (180, 260, 340, 420):
            cur_v = {
                sd: (cb_c.predict(va_xc[sd].reshape(-1, va_xc[sd].shape[-1]), prediction_type="RawFormulaVal", ntree_end=it_c).reshape(va_xc[sd].shape[:2]) - np.log(4.5)).astype(np.float32)
                for sd in sources
            }
            jv_c, prv_c = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_v)
            rk_c = (round(jv_c, 6), round(prv_c, 6), -it_c)
            if best_k_cbc is None or rk_c > best_k_cbc:
                best_k_cbc = rk_c
                best_it_cbc = it_c

        xg_c = xgb.train(
            {**xgb_common, "monotone_constraints": tuple(mono_c), "seed": s_int},
            xgb.DMatrix(Xc_tr, label=y_tr, weight=w_tr),
            num_boost_round=320,
        )
        best_it_xgc, best_k_xgc = 320, None
        for it_x in (140, 200, 260, 320):
            cur_vx = {
                sd: (xg_c.predict(va_dm_c[sd], iteration_range=(0, it_x), output_margin=True).reshape(va_xc[sd].shape[:2]) - np.log(4.5)).astype(np.float32)
                for sd in sources
            }
            jv_x, prv_x = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_vx)
            rk_x = (round(jv_x, 6), round(prv_x, 6), -it_x)
            if best_k_xgc is None or rk_x > best_k_xgc:
                best_k_xgc = rk_x
                best_it_xgc = it_x

        for sd in sources:
            cbc_va_s[sd].append((cb_c.predict(va_xc[sd].reshape(-1, va_xc[sd].shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cbc).reshape(va_xc[sd].shape[:2]) - np.log(4.5)).astype(np.float32))
            xgc_va_s[sd].append((xg_c.predict(va_dm_c[sd], iteration_range=(0, best_it_xgc), output_margin=True).reshape(va_xc[sd].shape[:2]) - np.log(4.5)).astype(np.float32))
            if need_s2:
                cbc_fl_s[sd].append((cb_c.predict(full_xc[sd].reshape(-1, full_xc[sd].shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cbc).reshape(full_xc[sd].shape[:2]) - np.log(4.5)).astype(np.float32))
                xgc_fl_s[sd].append((xg_c.predict(full_dm_c[sd], iteration_range=(0, best_it_xgc), output_margin=True).reshape(full_xc[sd].shape[:2]) - np.log(4.5)).astype(np.float32))
        cbc_tq_s.append((cb_c.predict(tq_xc.reshape(-1, tq_xc.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cbc).reshape(tq_xc.shape[:2]) - np.log(4.5)).astype(np.float32))
        xgc_tq_s.append((xg_c.predict(tq_dm_c, iteration_range=(0, best_it_xgc), output_margin=True).reshape(tq_xc.shape[:2]) - np.log(4.5)).astype(np.float32))
        if need_s2:
            cbc_tf_s.append((cb_c.predict(tf_xc.reshape(-1, tf_xc.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cbc).reshape(tf_xc.shape[:2]) - np.log(4.5)).astype(np.float32))
            xgc_tf_s.append((xg_c.predict(tf_dm_c, iteration_range=(0, best_it_xgc), output_margin=True).reshape(tf_xc.shape[:2]) - np.log(4.5)).astype(np.float32))

        # 2. Fine `UHC10` Dual-Set Attention Tower (Oblivious + Weighted-Sketch)
        cb_f = CatBoostClassifier(
            iterations=420, depth=6, learning_rate=0.055, l2_leaf_reg=5.0,
            monotone_constraints=mono_f, random_seed=s_int, thread_count=8, verbose=0,
        )
        cb_f.fit(Pool(Xf_tr, y_tr.astype(int), weight=w_tr))
        best_it_cbf, best_k_cbf = 420, None
        for it_c in (180, 260, 340, 420):
            cur_v = {
                sd: (cb_f.predict(va_xf[sd].reshape(-1, va_xf[sd].shape[-1]), prediction_type="RawFormulaVal", ntree_end=it_c).reshape(va_xf[sd].shape[:2]) - np.log(4.5)).astype(np.float32)
                for sd in sources
            }
            jv_c, prv_c = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_v)
            rk_c = (round(jv_c, 6), round(prv_c, 6), -it_c)
            if best_k_cbf is None or rk_c > best_k_cbf:
                best_k_cbf = rk_c
                best_it_cbf = it_c

        xg_f = xgb.train(
            {**xgb_common, "monotone_constraints": tuple(mono_f), "seed": s_int},
            xgb.DMatrix(Xf_tr, label=y_tr, weight=w_tr),
            num_boost_round=320,
        )
        best_it_xgf, best_k_xgf = 320, None
        for it_x in (140, 200, 260, 320):
            cur_vx = {
                sd: (xg_f.predict(va_dm_f[sd], iteration_range=(0, it_x), output_margin=True).reshape(va_xf[sd].shape[:2]) - np.log(4.5)).astype(np.float32)
                for sd in sources
            }
            jv_x, prv_x = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_vx)
            rk_x = (round(jv_x, 6), round(prv_x, 6), -it_x)
            if best_k_xgf is None or rk_x > best_k_xgf:
                best_k_xgf = rk_x
                best_it_xgf = it_x

        for sd in sources:
            cbf_va_s[sd].append((cb_f.predict(va_xf[sd].reshape(-1, va_xf[sd].shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cbf).reshape(va_xf[sd].shape[:2]) - np.log(4.5)).astype(np.float32))
            xgf_va_s[sd].append((xg_f.predict(va_dm_f[sd], iteration_range=(0, best_it_xgf), output_margin=True).reshape(va_xf[sd].shape[:2]) - np.log(4.5)).astype(np.float32))
            if need_s2:
                cbf_fl_s[sd].append((cb_f.predict(full_xf[sd].reshape(-1, full_xf[sd].shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cbf).reshape(full_xf[sd].shape[:2]) - np.log(4.5)).astype(np.float32))
                xgf_fl_s[sd].append((xg_f.predict(full_dm_f[sd], iteration_range=(0, best_it_xgf), output_margin=True).reshape(full_xf[sd].shape[:2]) - np.log(4.5)).astype(np.float32))
        cbf_tq_s.append((cb_f.predict(tq_xf.reshape(-1, tq_xf.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cbf).reshape(tq_xf.shape[:2]) - np.log(4.5)).astype(np.float32))
        xgf_tq_s.append((xg_f.predict(tq_dm_f, iteration_range=(0, best_it_xgf), output_margin=True).reshape(tq_xf.shape[:2]) - np.log(4.5)).astype(np.float32))
        if need_s2:
            cbf_tf_s.append((cb_f.predict(tf_xf.reshape(-1, tf_xf.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cbf).reshape(tf_xf.shape[:2]) - np.log(4.5)).astype(np.float32))
            xgf_tf_s.append((xg_f.predict(tf_dm_f, iteration_range=(0, best_it_xgf), output_margin=True).reshape(tf_xf.shape[:2]) - np.log(4.5)).astype(np.float32))

        # 3. Regime-Consistent Coupled Non-Cannibalizing Set-Boundary Smooth Set-Tree (`m_src >= 0.15`)
        if need_s2:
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
                    "monotone_constraints": mono_f,
                    "verbose": -1,
                    "seed": s_int,
                    "num_threads": 8,
                },
                lgb.Dataset(Xf_tr, label=y_tr, init_score=init_nc),
                num_boost_round=320,
            )
            best_it_nc, best_k_nc = 320, None
            for it_n in (140, 200, 260, 320):
                cur_vn = {sd: _predict_coupled_booster(bst_nc, "lgbm_smooth", va_xf[sd], obj_nc.init_logit, it_n) for sd in sources}
                jv_n, prv_n = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_vn)
                rk_n = (round(jv_n, 6), round(prv_n, 6), -it_n)
                if best_k_nc is None or rk_n > best_k_nc:
                    best_k_nc = rk_n
                    best_it_nc = it_n
            for sd in sources:
                nc_va_s[sd].append(_predict_coupled_booster(bst_nc, "lgbm_smooth", va_xf[sd], obj_nc.init_logit, best_it_nc))
                nc_fl_s[sd].append(_predict_coupled_booster(bst_nc, "lgbm_smooth", full_xf[sd], obj_nc.init_logit, best_it_nc))
            nc_tq_s.append(_predict_coupled_booster(bst_nc, "lgbm_smooth", tq_xf, obj_nc.init_logit, best_it_nc))
            nc_tf_s.append(_predict_coupled_booster(bst_nc, "lgbm_smooth", tf_xf, obj_nc.init_logit, best_it_nc))

    va_cbc = {sd: np.mean(cbc_va_s[sd], axis=0).astype(np.float32) for sd in sources}
    va_xgc = {sd: np.mean(xgc_va_s[sd], axis=0).astype(np.float32) for sd in sources}
    tq_cbc = np.mean(cbc_tq_s, axis=0).astype(np.float32)
    tq_xgc = np.mean(xgc_tq_s, axis=0).astype(np.float32)

    va_cbf = {sd: np.mean(cbf_va_s[sd], axis=0).astype(np.float32) for sd in sources}
    va_xgf = {sd: np.mean(xgf_va_s[sd], axis=0).astype(np.float32) for sd in sources}
    tq_cbf = np.mean(cbf_tq_s, axis=0).astype(np.float32)
    tq_xgf = np.mean(xgf_tq_s, axis=0).astype(np.float32)

    # Coarse Density-Gated (`s1_base_dual_geom` ablation) & Fine Density-Gated (`UHC10`)
    va_base_dg = {sd: sparse_density_gate_blend(va_cbc[sd], va_xgc[sd], rho_va[sd]) for sd in sources}
    tq_base_dg = sparse_density_gate_blend(tq_cbc, tq_xgc, rho_tq)

    va_fine_dg = {sd: sparse_density_gate_blend(va_cbf[sd], va_xgf[sd], rho_va[sd]) for sd in sources}
    tq_fine_dg = sparse_density_gate_blend(tq_cbf, tq_xgf, rho_tq)

    # Multi-Scale Density-Gated Stage-1 Backbone (`0.45 Coarse + 0.55 Fine UHC10`)
    va_ms_dg = {sd: (0.45 * va_base_dg[sd] + 0.55 * va_fine_dg[sd]).astype(np.float32) for sd in sources}
    tq_ms_dg = (0.45 * tq_base_dg + 0.55 * tq_fine_dg).astype(np.float32)

    best_alpha_nc = 0.0
    chosen_s2_iters: list[int] = [0 for _ in seeds]
    va_final = va_ms_dg
    tq_final = tq_ms_dg

    if need_s2:
        fl_cbc = {sd: np.mean(cbc_fl_s[sd], axis=0).astype(np.float32) for sd in sources}
        fl_xgc = {sd: np.mean(xgc_fl_s[sd], axis=0).astype(np.float32) for sd in sources}
        fl_cbf = {sd: np.mean(cbf_fl_s[sd], axis=0).astype(np.float32) for sd in sources}
        fl_xgf = {sd: np.mean(xgf_fl_s[sd], axis=0).astype(np.float32) for sd in sources}
        tf_cbc = np.mean(cbc_tf_s, axis=0).astype(np.float32)
        tf_xgc = np.mean(xgc_tf_s, axis=0).astype(np.float32)
        tf_cbf = np.mean(cbf_tf_s, axis=0).astype(np.float32)
        tf_xgf = np.mean(xgf_tf_s, axis=0).astype(np.float32)

        fl_ms_dg = {
            sd: (
                0.45 * sparse_density_gate_blend(fl_cbc[sd], fl_xgc[sd], rho_fs[sd])
                + 0.55 * sparse_density_gate_blend(fl_cbf[sd], fl_xgf[sd], rho_fs[sd])
            ).astype(np.float32)
            for sd in sources
        }
        tf_ms_dg = (
            0.45 * sparse_density_gate_blend(tf_cbc, tf_xgc, rho_tf)
            + 0.55 * sparse_density_gate_blend(tf_cbf, tf_xgf, rho_tf)
        ).astype(np.float32)

        va_nc = {sd: np.mean(nc_va_s[sd], axis=0).astype(np.float32) for sd in sources}
        fl_nc = {sd: np.mean(nc_fl_s[sd], axis=0).astype(np.float32) for sd in sources}
        tq_nc = np.mean(nc_tq_s, axis=0).astype(np.float32)
        tf_nc = np.mean(nc_tf_s, axis=0).astype(np.float32)

        best_s1_key = None
        for a_nc in (0.0, 0.15, 0.30):
            cand_v = {sd: ((1.0 - a_nc) * va_ms_dg[sd] + a_nc * va_nc[sd]).astype(np.float32) for sd in sources}
            jv_a, prv_a = quick_val_jaccard(sources, packs_by_sd, src_sup, cand_v)
            rk_a = (round(jv_a, 6), round(prv_a, 6), -a_nc)
            if best_s1_key is None or rk_a > best_s1_key:
                best_s1_key = rk_a
                best_alpha_nc = a_nc

        va_s1 = {sd: ((1.0 - best_alpha_nc) * va_ms_dg[sd] + best_alpha_nc * va_nc[sd]).astype(np.float32) for sd in sources}
        full_s1 = {sd: ((1.0 - best_alpha_nc) * fl_ms_dg[sd] + best_alpha_nc * fl_nc[sd]).astype(np.float32) for sd in sources}
        tq_s1 = ((1.0 - best_alpha_nc) * tq_ms_dg + best_alpha_nc * tq_nc).astype(np.float32)
        tf_s1 = ((1.0 - best_alpha_nc) * tf_ms_dg + best_alpha_nc * tf_nc).astype(np.float32)

        # Leak-free 3-Fold Spatial-Group OOF for Pure `Arena14Only` Stage-2 Set-Residual Boosting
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
            xfk_l, yk_l, wk_l, lqk, qwk, bndk = [], [], [], [], [], []
            qc = 0
            for pass_i in (0, 1):
                cw = 1.0 if pass_i == 0 else 0.65
                for sd in sources:
                    sup = src_sup[sd]
                    sm = sup["scope_mask"]
                    keep = ~f_masks[sd][kf]
                    sub_idx = sup["tr_idx"][keep]
                    if pass_i == 0:
                        xb, xg, uhc, _ = fold_data["tr_clean"][sd]
                    else:
                        xb, xg, uhc = fold_data["tr_censored"][s0][sd]
                    x_s = _cat_f(xb[keep], xg[keep], uhc[keep])[:, sm, :]
                    y_s = (sup["labels"][sub_idx][:, sm] > 0.5).astype(np.float32)
                    nq = len(sub_idx)
                    xfk_l.append(x_s.reshape(-1, x_s.shape[-1]))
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

            Xk = np.concatenate(xfk_l, axis=0)
            yk = np.concatenate(yk_l, axis=0)
            wk = np.concatenate(wk_l, axis=0)

            cb_k = CatBoostClassifier(
                iterations=300, depth=6, learning_rate=0.06, l2_leaf_reg=5.0,
                monotone_constraints=mono_f, random_seed=s0 + 100 + kf, thread_count=8, verbose=0,
            )
            cb_k.fit(Pool(Xk, yk.astype(int), weight=wk))
            xgb_k = xgb.train(
                {**xgb_common, "monotone_constraints": tuple(mono_f), "seed": s0 + 100 + kf},
                xgb.DMatrix(Xk, label=yk, weight=wk),
                num_boost_round=220,
            )
            lgb_k, ik_0 = None, 0.0
            if best_alpha_nc > 1e-6:
                obj_k = CoupledSetBoundaryNewtonObjective(lqk, qwk, bndk, device, w_bce=1.0, w_nc=1.25, w_bnd=0.40)
                ik_0 = obj_k.init_logit
                lgb_k = lgb.train(
                    {
                        "objective": obj_k.lgb_obj, "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 25,
                        "min_sum_hessian_in_leaf": 1.0, "feature_fraction": 0.75, "bagging_fraction": 0.85,
                        "bagging_freq": 1, "lambda_l2": 4.0, "extra_trees": True, "path_smooth": 6.0,
                        "monotone_constraints": mono_f, "verbose": -1, "seed": s0 + 100 + kf, "num_threads": 8,
                    },
                    lgb.Dataset(Xk, label=yk, init_score=np.full(len(yk), ik_0, dtype=np.float64)),
                    num_boost_round=220,
                )

            for sd in sources:
                vm = f_masks[sd][kf]
                if not np.any(vm):
                    continue
                rho_ho = fold_data["log_ref_mass_src"][sd][src_sup[sd]["tr_idx"][vm], None] / src_med
                xb_v, xg_v, uhc_v, _ = fold_data["tr_clean"][sd]
                x_ho = _cat_f(xb_v[vm], xg_v[vm], uhc_v[vm])
                b0, s0_n, d0 = x_ho.shape
                p_cb = (cb_k.predict(x_ho.reshape(-1, d0), prediction_type="RawFormulaVal").reshape(b0, s0_n) - np.log(4.5)).astype(np.float32)
                p_xg = (xgb_k.predict(xgb.DMatrix(x_ho.reshape(-1, d0)), output_margin=True).reshape(b0, s0_n) - np.log(4.5)).astype(np.float32)
                p_dg = sparse_density_gate_blend(p_cb, p_xg, rho_ho)
                if lgb_k is not None:
                    p_nc = _predict_coupled_booster(lgb_k, "lgbm_smooth", x_ho, ik_0, 220)
                    oof_clean[sd][vm] = ((1.0 - best_alpha_nc) * p_dg + best_alpha_nc * p_nc).astype(np.float32)
                else:
                    oof_clean[sd][vm] = p_dg

                for s_seed in seeds:
                    xbc, xgc, uhcc = fold_data["tr_censored"][int(s_seed)][sd]
                    x_hoc = _cat_f(xbc[vm], xgc[vm], uhcc[vm])
                    p_cbc = (cb_k.predict(x_hoc.reshape(-1, d0), prediction_type="RawFormulaVal").reshape(b0, s0_n) - np.log(4.5)).astype(np.float32)
                    p_xgc = (xgb_k.predict(xgb.DMatrix(x_hoc.reshape(-1, d0)), output_margin=True).reshape(b0, s0_n) - np.log(4.5)).astype(np.float32)
                    p_dgc = sparse_density_gate_blend(p_cbc, p_xgc, rho_ho)
                    if lgb_k is not None:
                        p_ncc = _predict_coupled_booster(lgb_k, "lgbm_smooth", x_hoc, ik_0, 220)
                        oof_cens[int(s_seed)][sd][vm] = ((1.0 - best_alpha_nc) * p_dgc + best_alpha_nc * p_ncc).astype(np.float32)
                    else:
                        oof_cens[int(s_seed)][sd][vm] = p_dgc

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

        va_s2_seeds = {sd: [] for sd in sources}
        tq_s2_seeds = []
        eval_grid_s2 = (0, 50, 90, 130)
        chosen_s2_iters = []

        for seed in seeds:
            s_int = int(seed)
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
                        oof_cur = oof_cens[s_int][sd]
                        full_map_c[tr_idx] = oof_cur
                        s2_f = compute_stage2_arena_spatial_features(
                            full_map_c, pk, nd["ood_flags"], nd["h_self"][:, :, -1], tr_idx
                        )
                    x_ar = s2_f[:, sm, :]
                    y_s = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)
                    xs2.append(x_ar.reshape(-1, 14))
                    ys2.append(y_s.reshape(-1))
                    init2.append(oof_cur[:, sm].reshape(-1).astype(np.float64))
                    for li in range(len(tr_idx)):
                        lq2.append(y_s[li])
                        qw2.append(cw)
                    if pass_i == 0:
                        mp = {int(oq): qc2 + li for li, oq in enumerate(tr_idx)}
                        for qa, qb in sup["bnd_pairs"]:
                            if int(qa) in mp and int(qb) in mp:
                                bnd2.append((mp[int(qa)], mp[int(qb)]))
                    qc2 += len(tr_idx)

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
                    "monotone_constraints": MONO_ARENA14,
                    "verbose": -1,
                    "seed": s_int + 777,
                    "num_threads": 8,
                },
                lgb.Dataset(np.concatenate(xs2), label=np.concatenate(ys2), init_score=np.concatenate(init2)),
                num_boost_round=max(eval_grid_s2),
            )

            best_it2, best_k2 = 0, None
            for it2 in eval_grid_s2:
                if it2 == 0:
                    cur_v2 = va_s1
                else:
                    cur_v2 = {
                        sd: _predict_coupled_booster(bst_s2, "lgbm_smooth", s2_va_clean[sd], va_s1[sd], it2)
                        for sd in sources
                    }
                jv2, prv2 = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_v2)
                rk2 = (round(jv2, 6), round(prv2, 6), -it2)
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

    jv_bdg, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, va_base_dg)
    jv_cbf, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, va_cbf)
    jv_xgf, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, va_xgf)
    jv_ms, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, va_ms_dg)
    jv_full, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, va_final)

    return {
        "s1_base_dual_geom": {
            "va_lg": va_base_dg,
            "va_at": va_at,
            "tgt_lg": tq_base_dg,
            "tgt_at": tgt_at,
            "quick_val_jaccard": jv_bdg,
        },
        "s1_oblivious_uhc10": {
            "va_lg": va_cbf,
            "va_at": va_at,
            "tgt_lg": tq_cbf,
            "tgt_at": tgt_at,
            "quick_val_jaccard": jv_cbf,
        },
        "s1_sketch_uhc10": {
            "va_lg": va_xgf,
            "va_at": va_at,
            "tgt_lg": tq_xgf,
            "tgt_at": tgt_at,
            "quick_val_jaccard": jv_xgf,
        },
        "s1_dual_set_attn": {
            "va_lg": va_ms_dg,
            "va_at": va_at,
            "tgt_lg": tq_ms_dg,
            "tgt_at": tgt_at,
            "quick_val_jaccard": jv_ms,
        },
        "de_gbest_full": {
            "va_lg": va_final,
            "va_at": va_at,
            "tgt_lg": tq_final,
            "tgt_at": tgt_at,
            "quick_val_jaccard": jv_full,
            "m_src": round(m_src, 4),
            "selected_alpha_nc": best_alpha_nc,
            "selected_s2_iters": chosen_s2_iters,
        },
    }
