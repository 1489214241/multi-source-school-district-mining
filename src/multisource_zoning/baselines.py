"""Self-Contained Same-Protocol External Baselines & Module Ablations (`baselines.py`).

Implements strictly Gold-blind, cross-group-isolated (`u_grp != q_grp`) baselines & ablations
for the Pure-Policy Two-City (`5,807g`, 8-district) Leave-One-District-Out benchmark:
  - `B0_PolicyOnly`       : Hard policy rules + nearest unexcluded campus fallback
  - `B1_SpatialKNN`       : Barrier-aware spatial reference k-NN voting + campus tie-break
  - `B2_BarrierLabelProp` : True spatial-barrier-penalized estate graph harmonic diffusion (C&S, ICLR 2021)
  - `B3_HistGBDT`         : 3-seed `HistGradientBoostingClassifier` with 7D barrier-ref aggregations
  - `Abl_MarginalDecoder` : Source-calibrated marginal threshold feasible readout (w/o Expected-Jaccard Set Decoder)
"""
from __future__ import annotations

import collections
from functools import lru_cache
import pickle
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

from .audit_guard import REPO_ROOT, _DISTRICT_TOPOLOGY, _GUARD_STATE
from .decoder_core import (
    MARGINAL_THRESH_GRID,
    _decode_marginal_single_site,
    close_set_indices,
    verify_manifest_zero_violations,
)
from .reference_distance import build_line_indexes, reference_distances
from .set_tabm import build_gpu_task, extract_agg7_and_attn_torch, quick_val_jaccard, slice_task_fast


@lru_cache(maxsize=4)
def _load_city_barrier_line_indexes(city_key: str) -> list[Any]:
    """Load public OSM barrier line `STRtree` indexes (filtering `tunnel=True` underground segments)."""
    osm_path = REPO_ROOT / "data" / city_key / "raw" / "map" / "osm_lines.pkl"
    with open(osm_path, "rb") as f:
        raw_lines = pickle.load(f)
    surface_lines = [ln for ln in raw_lines if not bool(ln.get("tunnel", False))]
    return build_line_indexes(surface_lines)


def _compute_estate_barrier_distances(
    u_pack: dict[str, Any],
    line_indexes: list[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute both Euclidean (`d_euc`) and true barrier-penalized (`d_bar`) cross-group estate distances."""
    coords = np.asarray(u_pack["coords"], dtype=np.float64)
    groups = np.asarray(u_pack["groups"])
    n_sites = len(coords)

    cached = u_pack.get("_b2_estate_barrier_cache")
    if (
        isinstance(cached, tuple)
        and len(cached) == 2
        and cached[0].shape == (n_sites, n_sites)
        and line_indexes is None
    ):
        return cached

    if line_indexes is None:
        dist_name = str(u_pack.get("district", ""))
        if dist_name in _DISTRICT_TOPOLOGY:
            city_key = _DISTRICT_TOPOLOGY[dist_name][0]
            osm_p = REPO_ROOT / "data" / city_key / "raw" / "map" / "osm_lines.pkl"
            if osm_p.is_file():
                line_indexes = _load_city_barrier_line_indexes(city_key)

    if line_indexes is not None:
        estate_pack = {
            "coords": coords,
            "unit_xy": coords,
            "groups": groups,
            "unit_grp": groups,
            "unit_mat": np.ones((n_sites, 1), dtype=np.float32),
        }
        d_euc, d_bar, _ = reference_distances(estate_pack, line_indexes)
    else:
        raw_euc = cdist(coords, coords)
        elig = groups[:, None] != groups[None, :]
        d_euc = np.where(elig, raw_euc, np.inf)
        d_bar = d_euc.copy()

    u_pack["_b2_estate_barrier_cache"] = (d_euc, d_bar)
    return d_euc, d_bar


def predict_b0_policy_only(
    u_pack: dict[str, Any], queries: np.ndarray, *, orig_manifest: dict[str, Any] | None = None
) -> tuple[list[list[str]], dict[str, Any]]:
    sch_ids = u_pack["school_ids"]
    by_s = {s: i for i, s in enumerate(sch_ids)}
    vc = u_pack["valid_camp"]
    preds: list[list[str]] = []
    for q in queries:
        q = int(q)
        rr = u_pack["rule_records"][q]
        inc = set(u_pack["inc_sets"][q])
        exc = set(u_pack["exc_sets"][q])
        edges = u_pack["site_edges_list"][q]
        if rr["rule_known"] and rr["rule_school_ids"]:
            ks = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
            cl = list(close_set_indices(ks, inc | ks, exc - ks, edges)) or sorted(ks)
            preds.append([sch_ids[i] for i in cl])
            continue
        if inc:
            cl_i = list(close_set_indices(inc, inc, exc, edges)) or sorted(inc)
            preds.append([sch_ids[i] for i in cl_i])
            continue
        avail = [s for s in range(len(sch_ids)) if s not in exc]
        if not avail:
            avail = list(range(len(sch_ids)))
        best_s = min(avail, key=lambda s: (0 if vc[s] else 1, float(u_pack["dist_qs"][q, s]), s))
        cl1 = list(close_set_indices({best_s}, inc, exc, edges)) or [best_s]
        preds.append([sch_ids[i] for i in cl1])

    aud = verify_manifest_zero_violations(
        u_pack, queries, preds, f"{u_pack['district']}::B0_PolicyOnly", orig_manifest=orig_manifest
    )
    return preds, aud


def decode_pure_threshold_site(probs: np.ndarray, tau: float, allow_multi: bool) -> list[int]:
    selected = np.flatnonzero(probs >= tau).tolist() if allow_multi else []
    return selected or [int(np.argmax(probs))]


def calibrate_marginal_on_sources(
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    va_probs_by_sd: dict[str, np.ndarray],
    *,
    threshold_grid: tuple[float, ...] = MARGINAL_THRESH_GRID,
    policy_rules: bool = True,
) -> tuple[bool, float, float]:
    best_cfg = (False, 0.50)
    best_key = None
    for allow_m in (False, True):
        t_grid = (0.50,) if not allow_m else threshold_grid
        for tau_m in t_grid:
            by_g: dict[str, list[tuple[float, float, float]]] = collections.defaultdict(list)
            for sd in sources:
                pk = packs_by_sd[sd]
                sup = src_sup_by_sd[sd]
                va_idx = sup["va_idx"]
                scope_set = sup.get("scope_set")
                pr_mat = va_probs_by_sd[sd]
                for ri, q in enumerate(va_idx):
                    q = int(q)
                    ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
                    ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
                    if not ys:
                        continue
                    gk = f"{sd}::{pk['groups'][q]}"
                    selected = (
                        _decode_marginal_single_site(pk, q, pr_mat[ri], tau_m, allow_m)
                        if policy_rules
                        else decode_pure_threshold_site(pr_mat[ri], tau_m, allow_m)
                    )
                    raw_set = set(selected)
                    pr = (raw_set & scope_set) if scope_set is not None else raw_set
                    if not pr:
                        by_g[gk].append((0.0, 0.0, 0.0))
                    else:
                        inter = len(pr & ys)
                        by_g[gk].append((inter / len(pr | ys), 1.0 if pr == ys else 0.0, inter / len(pr) + inter / len(ys)))
            arr = np.array([np.mean(v, axis=0) for v in by_g.values()], dtype=np.float64)
            m = arr.mean(axis=0)
            rk = (round(float(m[0]), 6), round(float(m[1]), 6), round(float(m[2]), 6))
            if best_key is None or rk > best_key:
                best_key = rk
                best_cfg = (allow_m, tau_m)
    return bool(best_cfg[0]), float(best_cfg[1]), float(best_key[0]) if best_key else 0.0


def decode_marginal_target(
    pk_t: dict[str, Any],
    tgt_queries: np.ndarray,
    tgt_probs: np.ndarray,
    allow_multi: bool,
    tau_marg: float,
    *,
    arm_label: str,
    orig_manifest: dict[str, Any] | None = None,
) -> tuple[list[list[str]], dict[str, Any]]:
    assert _GUARD_STATE["stage"] != "fit_source", "Target inference forbidden while fit_source active!"
    sch_ids = pk_t["school_ids"]
    preds = [
        [sch_ids[i] for i in _decode_marginal_single_site(pk_t, int(q), tgt_probs[ri], tau_marg, allow_multi)]
        for ri, q in enumerate(tgt_queries)
    ]
    aud = verify_manifest_zero_violations(
        pk_t, tgt_queries, preds, f"{pk_t['district']}::{arm_label}", orig_manifest=orig_manifest
    )
    aud["selected_allow_multi"] = bool(allow_multi)
    aud["selected_tau_marg"] = float(tau_marg)
    return preds, aud


def _spatial_knn_probs(u_pack: dict[str, Any], w_unb: float, w_camp: float) -> np.ndarray:
    ok_v = np.clip(u_pack["ok_votes"].astype(np.float64), 0.0, 1.0)
    unb_v = np.clip(u_pack["unb_pos"].astype(np.float64), 0.0, 1.0)
    camp_prox = np.exp(-np.clip(u_pack["dist_qs"].astype(np.float64), 0.0, 25000.0) / 550.0)
    raw = (1.0 - w_unb) * ok_v + w_unb * unb_v + w_camp * camp_prox
    exc_m = u_pack["pol_mat"][:, :, 1] > 0.5
    raw = np.where(exc_m, 0.0, raw)
    mx = np.maximum(raw.max(axis=1, keepdims=True), 1e-8)
    lk = np.clip(u_pack["local_ref_k"].astype(np.float64), 1.0, 3.0)[:, None]
    probs = np.clip((raw / mx) * np.minimum(1.0, 0.72 * lk), 1e-5, 1.0 - 1e-5)
    return probs.astype(np.float32)


def fit_spatial_knn_on_sources(
    packs_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    sources: list[str],
) -> dict[str, Any]:
    grid = ((0.00, 0.04), (0.25, 0.05), (0.40, 0.06))
    best_cfg = grid[0]
    best_j = -1.0
    for wu, wc in grid:
        va_lgs = {}
        for sd in sources:
            pr = _spatial_knn_probs(packs_by_d[sd], wu, wc)[src_sup[sd]["va_idx"]]
            va_lgs[sd] = np.log(pr / (1.0 - pr)).astype(np.float32)
        jv, _ = quick_val_jaccard(sources, packs_by_d, src_sup, va_lgs)
        if jv > best_j:
            best_j = jv
            best_cfg = (wu, wc)
    wu, wc = best_cfg
    va_probs = {sd: _spatial_knn_probs(packs_by_d[sd], wu, wc)[src_sup[sd]["va_idx"]] for sd in sources}
    allow_m, tau_m, m_jv = calibrate_marginal_on_sources(packs_by_d, src_sup, sources, va_probs)
    return {"w_unb": wu, "w_camp": wc, "allow_multi": allow_m, "tau_marg": tau_m, "source_val_jaccard": round(m_jv, 6)}


def infer_spatial_knn_target(
    pk_t: dict[str, Any],
    tgt_queries: np.ndarray,
    fit_cfg: dict[str, Any],
    *,
    orig_manifest: dict[str, Any] | None = None,
) -> tuple[list[list[str]], dict[str, Any]]:
    tgt_probs = _spatial_knn_probs(pk_t, float(fit_cfg["w_unb"]), float(fit_cfg["w_camp"]))[tgt_queries]
    return decode_marginal_target(
        pk_t, tgt_queries, tgt_probs, bool(fit_cfg["allow_multi"]), float(fit_cfg["tau_marg"]),
        arm_label="B1_SpatialKNN", orig_manifest=orig_manifest,
    )


def _barrier_label_prop_probs(
    u_pack: dict[str, Any],
    alpha_lp: float = 0.65,
    k_nn: int = 12,
    *,
    line_indexes: list[Any] | None = None,
) -> np.ndarray:
    """Harmonic estate-graph label diffusion weighted by true OSM spatial-barrier distance (`reference_distance`)."""
    n_sites = len(u_pack["coords"])

    y0 = 0.92 * u_pack["ok_votes"].astype(np.float64) + 0.08 * np.exp(-u_pack["dist_qs"].astype(np.float64) / 600.0)
    exc_m = u_pack["pol_mat"][:, :, 1] > 0.5
    y0 = np.where(exc_m, 0.0, y0)

    d_euc, d_bar = _compute_estate_barrier_distances(u_pack, line_indexes=line_indexes)
    w_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
    for i in range(n_sites):
        elig = np.flatnonzero(np.isfinite(d_bar[i]) & (d_euc[i] <= 1500.0))
        if len(elig) == 0:
            continue
        ord_k = elig[np.argsort(d_bar[i, elig], kind="stable")[:k_nn]]
        w_mat[i, ord_k] = np.exp(-d_bar[i, ord_k] / 350.0)
    w_sym = 0.5 * (w_mat + w_mat.T)
    deg = w_sym.sum(axis=1)
    inv_sqrt = np.divide(1.0, np.sqrt(np.maximum(deg, 1e-12)), out=np.zeros_like(deg), where=(deg > 1e-12))
    s_norm = (w_sym * inv_sqrt[:, None]) * inv_sqrt[None, :]

    f_cur = y0.copy()
    for _ in range(20):
        f_cur = (1.0 - alpha_lp) * y0 + alpha_lp * (s_norm @ f_cur)
        f_cur = np.where(exc_m, 0.0, f_cur)

    mx = np.maximum(f_cur.max(axis=1, keepdims=True), 1e-8)
    lk = np.clip(u_pack["local_ref_k"].astype(np.float64), 1.0, 3.0)[:, None]
    probs = np.clip((f_cur / mx) * np.minimum(1.0, 0.72 * lk), 1e-5, 1.0 - 1e-5)
    return probs.astype(np.float32)


def fit_barrier_label_prop_on_sources(
    packs_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    sources: list[str],
    *,
    line_indexes: list[Any] | None = None,
) -> dict[str, Any]:
    alphas = (0.45, 0.65, 0.80)
    best_a = alphas[0]
    best_j = -1.0
    cached_src: dict[tuple[str, float], np.ndarray] = {}
    for al in alphas:
        va_lgs = {}
        for sd in sources:
            pr_full = _barrier_label_prop_probs(packs_by_d[sd], alpha_lp=al, line_indexes=line_indexes)
            cached_src[(sd, al)] = pr_full
            pr = pr_full[src_sup[sd]["va_idx"]]
            va_lgs[sd] = np.log(pr / (1.0 - pr)).astype(np.float32)
        jv, _ = quick_val_jaccard(sources, packs_by_d, src_sup, va_lgs)
        if jv > best_j:
            best_j = jv
            best_a = al
    va_probs = {sd: cached_src[(sd, best_a)][src_sup[sd]["va_idx"]] for sd in sources}
    allow_m, tau_m, m_jv = calibrate_marginal_on_sources(packs_by_d, src_sup, sources, va_probs)
    return {"alpha_lp": best_a, "allow_multi": allow_m, "tau_marg": tau_m, "source_val_jaccard": round(m_jv, 6)}


def infer_barrier_label_prop_target(
    pk_t: dict[str, Any],
    tgt_queries: np.ndarray,
    fit_cfg: dict[str, Any],
    *,
    orig_manifest: dict[str, Any] | None = None,
    line_indexes: list[Any] | None = None,
) -> tuple[list[list[str]], dict[str, Any]]:
    tgt_probs = _barrier_label_prop_probs(pk_t, alpha_lp=float(fit_cfg["alpha_lp"]), line_indexes=line_indexes)[tgt_queries]
    return decode_marginal_target(
        pk_t, tgt_queries, tgt_probs, bool(fit_cfg["allow_multi"]), float(fit_cfg["tau_marg"]),
        arm_label="B2_BarrierLabelProp", orig_manifest=orig_manifest,
    )


@torch.no_grad()
def _extract_gbdt_tab_features(task: dict[str, Any], device: torch.device) -> np.ndarray:
    parts = []
    for lo in range(0, task["n"], 256):
        b = slice_task_fast(task, np.arange(lo, min(lo + 256, task["n"])), device)
        agg7, _ = extract_agg7_and_attn_torch(b, log_count_for_neural=False)
        x_tab = torch.cat([b["h_self"], b["z_pos"], b["z_neg"], agg7], dim=-1)
        parts.append(x_tab.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=0)


def fit_hist_gbdt_3seeds_on_sources(
    seeds: list[int],
    sources: list[str],
    neural_by_d: dict[str, dict[str, Any]],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    tr_tasks = {
        sd: build_gpu_task(
            neural_by_d[sd], src_sup[sd]["tr_idx"], device,
            labels=src_sup[sd]["labels"], scope_mask=src_sup[sd]["scope_mask"], rk_or_ref_rows=src_sup[sd]["rk_or_ref"],
        )
        for sd in sources
    }
    va_tasks = {
        sd: build_gpu_task(neural_by_d[sd], src_sup[sd]["va_idx"], device, scope_mask=src_sup[sd]["scope_mask"])
        for sd in sources
    }
    va_x = {sd: _extract_gbdt_tab_features(va_tasks[sd], device) for sd in sources}

    x_clean, y_clean, w_clean = {}, {}, {}
    for sd in sources:
        sm = src_sup[sd]["scope_mask"]
        xc = _extract_gbdt_tab_features(tr_tasks[sd], device)
        yc = tr_tasks[sd]["labels"].detach().cpu().numpy()[:, sm]
        xc_m = xc[:, sm, :].reshape(-1, xc.shape[-1])
        yc_m = (yc.reshape(-1) > 0.5).astype(np.int32)
        wc_m = np.where(yc_m > 0, 5.0, 1.0).astype(np.float32)
        x_clean[sd], y_clean[sd], w_clean[sd] = xc_m, yc_m, wc_m

    models = []
    va_probs_list = {sd: [] for sd in sources}
    for seed in seeds:
        rng_s = np.random.default_rng(int(seed) + 303)
        xs, ys, ws = [], [], []
        for sd in sources:
            xs.append(x_clean[sd])
            ys.append(y_clean[sd])
            ws.append(w_clean[sd])
            sm = src_sup[sd]["scope_mask"]
            tc_s = slice_task_fast(tr_tasks[sd], np.arange(tr_tasks[sd]["n"]), device, censor_rng=rng_s, censor_prob=0.30)
            agg_c, _ = extract_agg7_and_attn_torch(tc_s, log_count_for_neural=False)
            xcs = torch.cat([tc_s["h_self"], tc_s["z_pos"], tc_s["z_neg"], agg_c], dim=-1).detach().cpu().numpy()
            ycs = (tr_tasks[sd]["labels"].detach().cpu().numpy()[:, sm].reshape(-1) > 0.5).astype(np.int32)
            xs.append(xcs[:, sm, :].reshape(-1, xcs.shape[-1]))
            ys.append(ycs)
            ws.append(np.where(ycs > 0, 2.5, 0.5).astype(np.float32))

        clf = HistGradientBoostingClassifier(
            max_iter=200, max_leaf_nodes=31, learning_rate=0.06, l2_regularization=2.0, random_state=int(seed)
        )
        clf.fit(np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), sample_weight=np.concatenate(ws, axis=0))
        models.append(clf)

        for vd in sources:
            xv = va_x[vd]
            bv, sv, dv = xv.shape
            pv = np.clip(clf.predict_proba(xv.reshape(-1, dv))[:, 1].reshape(bv, sv), 1e-5, 1.0 - 1e-5)
            va_probs_list[vd].append(pv.astype(np.float32))

    va_probs = {vd: np.mean(va_probs_list[vd], axis=0).astype(np.float32) for vd in sources}
    allow_m, tau_m, m_jv = calibrate_marginal_on_sources(packs_by_sd, src_sup, sources, va_probs)
    return {"models": models, "allow_multi": allow_m, "tau_marg": tau_m, "source_val_jaccard": round(m_jv, 6)}


def infer_hist_gbdt_3seeds_target(
    pk_t: dict[str, Any],
    target_neural: dict[str, Any],
    tgt_queries: np.ndarray,
    fit_bundle: dict[str, Any],
    device: torch.device,
    *,
    orig_manifest: dict[str, Any] | None = None,
) -> tuple[list[list[str]], dict[str, Any]]:
    tgt_task = build_gpu_task(target_neural, tgt_queries, device)
    x_tgt = _extract_gbdt_tab_features(tgt_task, device)
    bt, st, dt = x_tgt.shape
    tgt_ps = [
        np.clip(clf.predict_proba(x_tgt.reshape(-1, dt))[:, 1].reshape(bt, st), 1e-5, 1.0 - 1e-5).astype(np.float32)
        for clf in fit_bundle["models"]
    ]
    mean_tgt_p = np.mean(tgt_ps, axis=0).astype(np.float32)
    return decode_marginal_target(
        pk_t, tgt_queries, mean_tgt_p, bool(fit_bundle["allow_multi"]), float(fit_bundle["tau_marg"]),
        arm_label="B3_HistGBDT", orig_manifest=orig_manifest,
    )
