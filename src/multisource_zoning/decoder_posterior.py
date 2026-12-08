"""Module 03 Submodule C: Constrained Expected-Jaccard Set Posterior & Source Evaluation (`decoder_posterior.py`)."""
from __future__ import annotations

import collections
from typing import Any

import numpy as np

from .audit_guard import _GUARD_STATE
from .decoder_candidates import (
    _prepare_item_core,
    check_zerosingle_comm_route,
    prepare_partner_comm_item,
)
from .decoder_constraints import (
    COMM_PRIOR_WEIGHT_GRID,
    DEFAULT_REF_K,
    DELTA_TAU_LOGIT_SLOPE,
    EPS0,
    complete_rule_known_superset_canonical,
    get_complete_single_ref_counts,
    is_rule_complete_proved,
    verify_manifest_zero_violations,
)
from .schemas import close_set_indices


def score_canonical_item(
    it: dict[str, Any],
    base_cfg: dict[str, float],
    disc_cfg: tuple,
    theta: np.ndarray | None = None,
    *,
    lambda_prior_scale: float = 1.0,
    delta_tau: float = 0.0,
) -> np.ndarray:
    _, lam_base, gamma_drop, tau_drop, w_sp, w_sn, relax_e, w_min_pen, use_v2 = disc_cfg
    g_scale = float(np.clip(lambda_prior_scale, 0.0, 2.0))
    eps_c = EPS0 * (1.0 + 1.5 * it["any_uncov"])
    dd_map = it["drop_deltas_by_tau"]
    dd_vec = dd_map[tau_drop] if tau_drop in dd_map else next(iter(dd_map.values()))
    hw_eff = np.maximum(0.0, it["hw_exact"] + gamma_drop * dd_vec) if use_v2 else it["hw_exact"]
    min_pen = (
        np.where(
            (hw_eff < 0.05) & (it["sz_vec"] >= 1.5) & (it["min_free_pn"] < 0.25),
            (0.25 - it["min_free_pn"]) / 0.25,
            0.0,
        )
        if use_v2
        else 0.0
    )
    n_excl_eff = np.maximum(0.0, it["n_excl_v2"] - relax_e * it["n_plaus"]) if use_v2 else it["n_excl_base"]
    sum_lo_use = it["sum_lo_v2"] if use_v2 else it["sum_lo_base"]

    tau_shift_term = -base_cfg["tau_lik"] * (DELTA_TAU_LOGIT_SLOPE * float(delta_tau)) * it["free_extra_vec"]
    lik = base_cfg["tau_lik"] * (sum_lo_use - base_cfg["eta_thresh"] * it["sz_vec"]) + tau_shift_term

    kappa_card = float(base_cfg.get("kappa_card", 1.0))
    w_cnf = float(base_cfg.get("w_cnf", 0.5 * float(w_sp)))
    card_prior = kappa_card * float(it["logit_pi_free_gap"]) * it["free_extra_vec"]
    struct = g_scale * (
        -base_cfg["rho_excl"] * n_excl_eff
        + w_cnf * it["sat_ok"]
        + w_sp * it["sum_soft_pos"]
        - w_sn * it["sum_soft_neg"]
        - w_min_pen * min_pen
        + card_prior
    )

    if theta is None or lam_base <= 0.0:
        ell_ref = (g_scale * lam_base) * np.log((hw_eff + eps_c) / EPS0) if lam_base > 0.0 else 0.0
        return ell_ref + lik + struct

    zq_dot = float(np.clip(it["z_q"] @ theta[:5], -20.0, 20.0))
    lam = (g_scale * lam_base) * (1.0 / (1.0 + np.exp(-zq_dot)))
    g_mix, g_unc, b_res = float(theta[5]), float(theta[6]), float(theta[7])
    num = hw_eff + g_mix * (it["mixed_vec"] * it["hw_cov_proj"]) + g_unc * (it["pure_uncov"] * it["uncov_q_sup"]) + eps_c
    ell_pos = np.log(np.maximum(num, 1e-8) / EPS0)
    res_t = base_cfg["tau_lik"] * it["sum_uncov_restore"]
    return lam * ell_pos + lik + (g_scale * b_res) * res_t + struct


def decode_canonical_item(
    it: dict[str, Any],
    base_cfg: dict[str, float],
    disc_cfg: tuple,
    theta: np.ndarray | None,
    *,
    lambda_prior_scale: float = 1.0,
    delta_tau: float = 0.0,
    return_confidence: bool = False,
):
    if it["known"]:
        out = list(it["known_set"])
        return (out, 1.0) if return_confidence else out
    use_new_sub = bool(disc_cfg[8])
    sub = np.flatnonzero(it["in_new"] if use_new_sub else it["in_base"])
    lp = score_canonical_item(
        it, base_cfg, disc_cfg, theta,
        lambda_prior_scale=lambda_prior_scale, delta_tau=delta_tau,
    )[sub]
    lp = lp - np.max(lp)
    p = np.exp(lp)
    p /= p.sum()
    ej = it["j_cc"][np.ix_(sub, sub)] @ p
    best_pos = int(np.argmax(ej))
    chosen = list(it["cand_list"][int(sub[best_pos])])
    if return_confidence:
        return chosen, float(ej[best_pos])
    return chosen


def _exact_bernoulli_expected_jaccard(pred_idxs: list[int], probs: np.ndarray) -> float:
    """Exact `E[|S & Y| / |S | Y| | Y != empty]` under calibrated marginal `Bernoulli(probs)`."""
    if not pred_idxs:
        return 0.0
    s_set = set(pred_idxs)
    p_raw = np.asarray(probs, dtype=np.float64)
    in_p = [float(np.clip(p_raw[i], 1e-6, 1.0 - 1e-6)) for i in range(len(p_raw)) if i in s_set]
    out_p = [
        float(np.clip(p_raw[i], 1e-6, 1.0 - 1e-6))
        for i in range(len(p_raw))
        if i not in s_set and float(p_raw[i]) > 0.0
    ]

    dist_in = np.array([1.0], dtype=np.float64)
    for pi in in_p:
        nxt = np.zeros(len(dist_in) + 1, dtype=np.float64)
        nxt[:-1] += dist_in * (1.0 - pi)
        nxt[1:] += dist_in * pi
        dist_in = nxt

    dist_out = np.array([1.0], dtype=np.float64)
    for po in out_p:
        nxt = np.zeros(len(dist_out) + 1, dtype=np.float64)
        nxt[:-1] += dist_out * (1.0 - po)
        nxt[1:] += dist_out * po
        dist_out = nxt

    k_sz = len(in_p)
    nz_b = np.flatnonzero(dist_out > 1e-12)
    ej = 0.0
    p_empty = float(dist_in[0] * dist_out[0])
    for a in range(1, k_sz + 1):
        pa = float(dist_in[a])
        if pa <= 1e-15:
            continue
        ej += pa * float(np.sum(dist_out[nz_b] * (a / (k_sz + nz_b))))
    return float(np.clip(ej / max(1.0 - p_empty, 1e-12), 0.0, 1.0))


_is_rule_complete_proved = is_rule_complete_proved


def _compute_open_rule_expected_jaccard_conf(
    pk: dict[str, Any],
    lg_q: np.ndarray,
    at_q: np.ndarray | None,
    p_ovr_q: np.ndarray | None,
    q: int,
    dp: dict[str, float],
    idxs: list[int],
    *,
    alpha_sp: float,
    base_cfg: dict[str, float],
    disc_cfg: tuple,
    theta: np.ndarray | None,
    cozoning_prop_cfg: tuple[float, float] | None,
    lambda_prior_scale: float,
    delta_tau: float,
    ref_k: int,
    ablation_regime: str | None,
) -> float:
    """Compute posterior Expected-Jaccard confidence for open (`not complete_proved`) rule-known sets."""
    if not idxs:
        return 0.0
    s_pred = set(idxs)
    p_marg = (
        np.clip(np.asarray(p_ovr_q, dtype=np.float64).copy(), 1e-6, 1.0 - 1e-6)
        if p_ovr_q is not None
        else 1.0 / (1.0 + np.exp(-np.clip(np.asarray(lg_q, dtype=np.float64), -30.0, 30.0)))
    )
    for s_ex in pk["exc_sets"][q]:
        if 0 <= int(s_ex) < len(p_marg) and int(s_ex) not in s_pred:
            p_marg[int(s_ex)] = 0.0
    pub_dir_edges = pk.get("_public_directed_edges_by_q", {}).get(int(q))
    if pub_dir_edges:
        exc_set = {int(s_ex) for s_ex in pk["exc_sets"][q] if 0 <= int(s_ex) < len(p_marg) and int(s_ex) not in s_pred}
        edge_list = [
            (int(a), int(b))
            for a, b in pub_dir_edges
            if 0 <= int(a) < len(p_marg)
            and 0 <= int(b) < len(p_marg)
            and int(a) not in exc_set
            and int(b) not in exc_set
        ]
        changed = True
        while changed:
            changed = False
            for a, b in edge_list:
                if p_marg[a] > p_marg[b] + 1e-9:
                    p_marg[b] = p_marg[a]
                    changed = True
    ej_marg = _exact_bernoulli_expected_jaccard(idxs, p_marg)

    unlocked_pk = pk.get("_unlocked_conf_view")
    if unlocked_pk is None:
        unlocked_pk = {k: v for k, v in pk.items() if k != "_unlocked_conf_view"}
        unlocked_pk["rule_records"] = [{**r_item, "rule_known": False} for r_item in pk["rule_records"]]
        pk["_unlocked_conf_view"] = unlocked_pk

    it_open = _prepare_item_core(
        unlocked_pk,
        lg_q,
        at_q,
        q,
        dp,
        alpha_sp=alpha_sp,
        lambda_prior_scale=lambda_prior_scale,
        ref_k=ref_k,
        cozoning_prop_cfg=cozoning_prop_cfg,
        precomputed_p_net=p_ovr_q,
        ablation_regime=ablation_regime,
    )
    if it_open.get("known", False):
        return ej_marg

    use_new_sub = bool(disc_cfg[8])
    sub = np.flatnonzero(it_open["in_new"] if use_new_sub else it_open["in_base"])
    if len(sub) == 0:
        return ej_marg
    lp = score_canonical_item(
        it_open,
        base_cfg,
        disc_cfg,
        theta,
        lambda_prior_scale=lambda_prior_scale,
        delta_tau=delta_tau,
    )[sub]
    lp = lp - np.max(lp)
    post_p = np.exp(lp)
    post_p /= post_p.sum()
    j_vec = np.array(
        [
            len(s_pred & set(it_open["cand_list"][int(ci)])) / max(1, len(s_pred | set(it_open["cand_list"][int(ci)])))
            for ci in sub
        ],
        dtype=np.float64,
    )
    ej_menu = float(j_vec @ post_p)
    return float(np.clip(0.5 * ej_menu + 0.5 * ej_marg, 0.0, 1.0))


def _decode_site_indices_internal(
    pk: dict[str, Any],
    lg_q: np.ndarray,
    at_q: np.ndarray | None,
    p_ovr_q: np.ndarray | None,
    q: int,
    dp: dict[str, float],
    *,
    alpha_sp: float,
    base_cfg: dict[str, float],
    disc_cfg: tuple,
    theta: np.ndarray | None,
    tau_rc: float | None,
    cozoning_prop_cfg: tuple[float, float] | None,
    comm_prior_weight: float = 0.0,
    lambda_prior_scale: float = 1.0,
    delta_tau: float = 0.0,
    ref_k: int = DEFAULT_REF_K,
    ablation_regime: str | None = None,
    frozen_menu: dict[str, Any] | None = None,
    need_confidence: bool = True,
) -> tuple[list[int], float | None, float]:
    rr = pk["rule_records"][q]
    routed = check_zerosingle_comm_route(pk, q, dp, comm_prior_weight, ablation_regime=ablation_regime)
    if routed:
        it_p = prepare_partner_comm_item(
            pk, lg_q, at_q, q, dp,
            alpha_sp=alpha_sp, comm_prior_weight=comm_prior_weight,
            lambda_prior_scale=lambda_prior_scale, ref_k=ref_k,
            cozoning_prop_cfg=(None if ablation_regime == "forced_single" else cozoning_prop_cfg),
            precomputed_p_net=p_ovr_q, ablation_regime=ablation_regime,
            frozen_menu=frozen_menu,
        )
        idxs, conf = decode_canonical_item(
            it_p, base_cfg, disc_cfg, theta,
            lambda_prior_scale=lambda_prior_scale, delta_tau=delta_tau, return_confidence=True,
        )
        return idxs, it_p.get("pi_free_q"), conf

    if rr["rule_known"] and rr["rule_school_ids"]:
        if frozen_menu is not None:
            raise ValueError("Known-rule branch cannot consume an unknown-query frozen menu")
        idxs = complete_rule_known_superset_canonical(
            pk, lg_q, at_q, q, dp,
            tau_rc=(None if ablation_regime == "forced_single" else tau_rc),
            delta_tau=delta_tau, ref_k=ref_k, precomputed_p_net=p_ovr_q,
        )
        if not need_confidence:
            return idxs, None, 1.0
        is_cp = _is_rule_complete_proved(pk, q, rr)
        p_rule_src = float(base_cfg.get("p_rule_src", 1.0))
        if is_cp and p_rule_src >= 1.0 - 1e-9:
            return idxs, None, 1.0
        conf_open = _compute_open_rule_expected_jaccard_conf(
            pk, lg_q, at_q, p_ovr_q, q, dp, idxs,
            alpha_sp=alpha_sp, base_cfg=base_cfg, disc_cfg=disc_cfg, theta=theta,
            cozoning_prop_cfg=(None if ablation_regime == "forced_single" else cozoning_prop_cfg),
            lambda_prior_scale=lambda_prior_scale, delta_tau=delta_tau,
            ref_k=ref_k, ablation_regime=ablation_regime,
        )
        if is_cp:
            conf_closed = float(np.clip(p_rule_src + (1.0 - p_rule_src) * conf_open, 0.0, 1.0))
            return idxs, None, conf_closed
        return idxs, None, conf_open

    it = _prepare_item_core(
        pk, lg_q, at_q, q, dp,
        alpha_sp=alpha_sp, lambda_prior_scale=lambda_prior_scale, ref_k=ref_k,
        cozoning_prop_cfg=(None if ablation_regime == "forced_single" else cozoning_prop_cfg),
        precomputed_p_net=p_ovr_q, ablation_regime=ablation_regime,
        frozen_menu=frozen_menu,
    )
    idxs, conf = decode_canonical_item(
        it, base_cfg, disc_cfg, theta,
        lambda_prior_scale=lambda_prior_scale, delta_tau=delta_tau, return_confidence=True,
    )
    return idxs, it.get("pi_free_q"), conf


def _masked_pred_and_truth(
    pk: dict[str, Any], sup: dict[str, Any], q: int, raw_pred: set[int]
) -> tuple[set[int], set[int]]:
    ys = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
    scope_set = sup.get("scope_set")
    if scope_set is not None:
        return raw_pred & scope_set, ys & scope_set
    return raw_pred, ys


def _score_pred_map_on_sources(
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    pred_by_sd_ri: dict[tuple[str, int], set[int]],
) -> dict[str, Any]:
    by_g_all: dict[str, list[tuple[float, float, float, float]]] = collections.defaultdict(list)
    by_g_single: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    by_g_multi: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)

    for sd in sources:
        pk = packs_by_sd[sd]
        sup = src_sup_by_sd[sd]
        va_idx = sup["va_idx"]
        for ri, q in enumerate(va_idx):
            q = int(q)
            pr, ys = _masked_pred_and_truth(pk, sup, q, pred_by_sd_ri[(sd, ri)])
            if not ys:
                continue
            gk = f"{sd}::{pk['groups'][q]}"
            if not pr:
                j, prc, rec, ex = 0.0, 0.0, 0.0, 0.0
            else:
                inter = len(pr & ys)
                union = len(pr | ys)
                j = inter / union
                prc = inter / len(pr)
                rec = inter / len(ys)
                ex = 1.0 if pr == ys else 0.0
            by_g_all[gk].append((j, prc, rec, ex))
            if len(ys) == 1:
                by_g_single[gk].append((j, ex))
            else:
                by_g_multi[gk].append((j, ex))

    if not by_g_all:
        return {
            "groups": 0,
            "single_groups": 0,
            "multi_groups": 0,
            "jaccard": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "exact": 0.0,
            "pr_sum": 0.0,
            "single_jaccard": None,
            "single_exact": None,
            "multi_jaccard": None,
        }
    arr = np.array([np.mean(v, axis=0) for v in by_g_all.values()], dtype=np.float64)
    means = arr.mean(axis=0)
    s_j = float(np.mean([np.mean(v, axis=0)[0] for v in by_g_single.values()])) if by_g_single else None
    s_ex = float(np.mean([np.mean(v, axis=0)[1] for v in by_g_single.values()])) if by_g_single else None
    m_j = float(np.mean([np.mean(v, axis=0)[0] for v in by_g_multi.values()])) if by_g_multi else None

    return {
        "groups": len(by_g_all),
        "single_groups": len(by_g_single),
        "multi_groups": len(by_g_multi),
        "jaccard": float(means[0]),
        "precision": float(means[1]),
        "recall": float(means[2]),
        "exact": float(means[3]),
        "pr_sum": float(means[1] + means[2]),
        "single_jaccard": s_j,
        "single_exact": s_ex,
        "multi_jaccard": m_j,
    }


def evaluate_on_source_districts(
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    dist_priors_by_sd: dict[str, dict[str, float]],
    sources: list[str],
    *,
    alpha_sp: float,
    base_cfg: dict[str, float],
    disc_cfg: tuple,
    theta: np.ndarray | None,
    tau_rc: float | None,
    cozoning_prop_cfg: tuple[float, float] | None,
    comm_prior_weight: float = 0.0,
    lambda_prior_scale: float = 1.0,
    delta_tau: float = 0.0,
    ref_k: int = DEFAULT_REF_K,
    ablation_regime: str | None = None,
    frozen_menus_by_sd: dict[str, dict[int, dict]] | None = None,
) -> dict[str, Any]:
    pred_map: dict[tuple[str, int], set[int]] = {}
    for sd in sources:
        pk = packs_by_sd[sd]
        sup = src_sup_by_sd[sd]
        dp = dist_priors_by_sd[sd]
        mlg = sup["mean_lg"]
        mat = sup.get("mean_at")
        mp_override = sup.get("mean_p")
        for ri, q in enumerate(sup["va_idx"]):
            q = int(q)
            at_q = mat[ri] if mat is not None else None
            p_ovr_q = mp_override[ri] if mp_override is not None else None
            pr_list, _, _ = _decode_site_indices_internal(
                pk, mlg[ri], at_q, p_ovr_q, q, dp,
                alpha_sp=alpha_sp, base_cfg=base_cfg, disc_cfg=disc_cfg, theta=theta,
                tau_rc=tau_rc, cozoning_prop_cfg=cozoning_prop_cfg,
                comm_prior_weight=comm_prior_weight, lambda_prior_scale=lambda_prior_scale,
                delta_tau=delta_tau, ref_k=ref_k, ablation_regime=ablation_regime,
                frozen_menu=(frozen_menus_by_sd.get(sd, {}).get(q) if frozen_menus_by_sd is not None else None),
                need_confidence=False,
            )
            pred_map[(sd, ri)] = set(pr_list)
    return _score_pred_map_on_sources(packs_by_sd, src_sup_by_sd, sources, pred_map)


def _select_comm_prior_weight_on_3_sources(
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    dist_priors_src: dict[str, dict[str, float]],
    sources: list[str],
    src_regime: dict[str, Any],
    *,
    alpha_sp: float,
    base_cfg: dict[str, float],
    disc_cfg: tuple,
    theta: np.ndarray | None,
    tau_rc: float | None,
    cozoning_prop_cfg: tuple[float, float] | None,
    ref_k: int,
    ablation_regime: str | None,
    base_preds_w0: dict[tuple[str, int], set[int]] | None = None,
    comm_grid: tuple[float, ...] = COMM_PRIOR_WEIGHT_GRID,
) -> float:
    if ablation_regime == "forced_single" or float(src_regime["pi_src_free_multi"]) < 0.05:
        return 0.0
    has_any_compat = any(
        bool(rr.get("comm_scope_compatible_school_ids"))
        for sd in sources
        for rr in packs_by_sd[sd]["rule_records"]
    )
    if not has_any_compat:
        return 0.0

    routed_keys: list[tuple[str, int, int]] = []
    for sd in sources:
        pk = packs_by_sd[sd]
        dp = dist_priors_src[sd]
        for ri, q in enumerate(src_sup_by_sd[sd]["va_idx"]):
            if check_zerosingle_comm_route(pk, int(q), dp, 1.0, ablation_regime=ablation_regime):
                routed_keys.append((sd, ri, int(q)))

    sim_cases = []
    for sd in sources:
        pk = packs_by_sd[sd]
        sup = src_sup_by_sd[sd]
        va_idx = sup["va_idx"]
        labels = sup["labels"]
        mlg = sup["mean_lg"]
        mat = sup.get("mean_at")
        sref_orig = get_complete_single_ref_counts(pk)
        umat = pk["unit_mat"]
        row_sums = umat.sum(axis=1)
        single_row_mask = (row_sums > 0.5) & (row_sums < 1.5)

        for ri, q in enumerate(va_idx):
            q = int(q)
            ys_l = sorted(np.flatnonzero(labels[q] > 0.5).tolist())
            if not ys_l:
                continue
            exc_q = set(pk["exc_sets"][q])
            if any(s in exc_q for s in ys_l):
                continue
            compat_sids = set(pk["rule_records"][q].get("comm_scope_compatible_school_ids", ()))
            if not compat_sids:
                continue
            at_q = mat[ri] if mat is not None else None
            if len(ys_l) == 1:
                s_only = ys_l[0]
                sref_sim = sref_orig.copy()
                sref_sim[s_only] = 0.0
                umat_sim = umat.copy()
                if single_row_mask.any():
                    umat_sim[single_row_mask & (umat[:, s_only] > 0.5), s_only] = 0.0
                sim_cases.append((sd, q, f"{sd}::sim1::{pk['groups'][q]}", set(ys_l), s_only, mlg[ri], at_q, umat_sim, sref_sim))
            elif len(ys_l) >= 2:
                inc_q = set(pk["inc_sets"][q])
                cand_anc = [s for s in ys_l if s in inc_q] or ys_l
                s_anchor = max(cand_anc, key=lambda s_i: float(mlg[ri, s_i]))
                others = [s_i for s_i in ys_l if s_i != s_anchor]
                s_censor = min(others, key=lambda s_i: float(mlg[ri, s_i]))
                lg_sim = mlg[ri].copy()
                lg_sim[s_censor] = min(float(lg_sim[s_censor]), -3.5)
                sref_sim = sref_orig.copy()
                sref_sim[s_anchor] = 0.0
                umat_sim = umat.copy()
                if single_row_mask.any():
                    umat_sim[single_row_mask & (umat[:, s_anchor] > 0.5), s_anchor] = 0.0
                sim_cases.append((sd, q, f"{sd}::sim2::{pk['groups'][q]}", set(ys_l), s_anchor, lg_sim, at_q, umat_sim, sref_sim))

    ev_w0_cached = (
        _score_pred_map_on_sources(packs_by_sd, src_sup_by_sd, sources, base_preds_w0)
        if base_preds_w0 is not None
        else evaluate_on_source_districts(
            packs_by_sd, src_sup_by_sd, dist_priors_src, sources,
            alpha_sp=alpha_sp, base_cfg=base_cfg, disc_cfg=disc_cfg, theta=theta,
            tau_rc=tau_rc, cozoning_prop_cfg=cozoning_prop_cfg, comm_prior_weight=0.0,
            ref_k=ref_k, ablation_regime=ablation_regime,
        )
    )

    def eval_w(w_cand: float) -> tuple[float, float, float, float]:
        if w_cand <= 1e-8 or (base_preds_w0 is not None and not routed_keys):
            ev_nat = ev_w0_cached
        elif base_preds_w0 is not None:
            pm = dict(base_preds_w0)
            for sd, ri, q in routed_keys:
                sup = src_sup_by_sd[sd]
                at_q = sup["mean_at"][ri] if sup.get("mean_at") is not None else None
                p_ovr_q = sup["mean_p"][ri] if sup.get("mean_p") is not None else None
                pr_l, _, _ = _decode_site_indices_internal(
                    packs_by_sd[sd], sup["mean_lg"][ri], at_q, p_ovr_q, q, dist_priors_src[sd],
                    alpha_sp=alpha_sp, base_cfg=base_cfg, disc_cfg=disc_cfg, theta=theta,
                    tau_rc=tau_rc, cozoning_prop_cfg=cozoning_prop_cfg, comm_prior_weight=w_cand,
                    ref_k=ref_k, ablation_regime=ablation_regime,
                    need_confidence=False,
                )
                pm[(sd, ri)] = set(pr_l)
            ev_nat = _score_pred_map_on_sources(packs_by_sd, src_sup_by_sd, sources, pm)
        else:
            ev_nat = evaluate_on_source_districts(
                packs_by_sd, src_sup_by_sd, dist_priors_src, sources,
                alpha_sp=alpha_sp, base_cfg=base_cfg, disc_cfg=disc_cfg, theta=theta,
                tau_rc=tau_rc, cozoning_prop_cfg=cozoning_prop_cfg, comm_prior_weight=w_cand,
                ref_k=ref_k, ablation_regime=ablation_regime,
            )
        nat_s1_ex = float(ev_nat["single_exact"]) if ev_nat["single_exact"] is not None else 1.0
        if not sim_cases:
            return ev_nat["jaccard"], nat_s1_ex, ev_nat["jaccard"], 1.0

        sim_g_all: dict[str, list[float]] = collections.defaultdict(list)
        sim_g_s1: dict[str, list[float]] = collections.defaultdict(list)
        for sd, q, gk, ys, s_anchor, lg_c, at_c, umat_sim, sref_sim in sim_cases:
            pk = packs_by_sd[sd]
            dp = dist_priors_src[sd]
            if w_cand > 0.0 and check_zerosingle_comm_route(
                pk, q, dp, w_cand, ablation_regime=ablation_regime,
                single_refs_override=sref_sim, rule_inc_override={s_anchor},
            ):
                it_s = prepare_partner_comm_item(
                    pk, lg_c, at_c, q, dp,
                    alpha_sp=alpha_sp, comm_prior_weight=w_cand, ref_k=ref_k,
                    cozoning_prop_cfg=cozoning_prop_cfg, ablation_regime=ablation_regime,
                    unit_mat_override=umat_sim, single_refs_override=sref_sim, rule_inc_override={s_anchor},
                )
                pr_raw = set(decode_canonical_item(it_s, base_cfg, disc_cfg, theta))
            else:
                pr_raw = set(close_set_indices({s_anchor}, set(pk["inc_sets"][q]) | {s_anchor}, set(pk["exc_sets"][q]) - {s_anchor}, pk["site_edges_list"][q]))
            pr, ys_m = _masked_pred_and_truth(pk, src_sup_by_sd[sd], q, pr_raw)
            j_v = len(pr & ys_m) / len(pr | ys_m) if (pr or ys_m) else 0.0
            sim_g_all[gk].append(j_v)
            if len(ys_m) == 1:
                sim_g_s1[gk].append(1.0 if pr == ys_m else 0.0)
        sim_j = float(np.mean([np.mean(v) for v in sim_g_all.values()]))
        sim_s1_ex = float(np.mean([np.mean(v) for v in sim_g_s1.values()])) if sim_g_s1 else 1.0
        return ev_nat["jaccard"], nat_s1_ex, sim_j, sim_s1_ex

    base_nat_j, base_nat_s1_ex, base_sim_j, base_sim_s1_ex = eval_w(0.0)
    best_w = 0.0
    best_score = base_nat_j + 0.25 * base_sim_j
    for w_c in comm_grid[1:]:
        nj, ns1, sj, ss1 = eval_w(w_c)
        if ns1 < base_nat_s1_ex - 1e-9 or ss1 < base_sim_s1_ex - 1e-9 or nj < base_nat_j - 1e-9:
            continue
        comb = nj + 0.25 * sj
        if comb > best_score + 1e-6:
            best_score = comb
            best_w = w_c
    return best_w


def decode_target_unified(
    target_pack: dict[str, Any],
    calibrated: dict[str, Any],
    tgt_queries: np.ndarray,
    tgt_logits: np.ndarray,
    tgt_attn: np.ndarray | None = None,
    tgt_probs_override: np.ndarray | None = None,
    *,
    ablation_regime: str | None = None,
    arm_label: str = "Ours_Full",
    orig_manifest: dict[str, Any] | None = None,
    return_confidences: bool = False,
    frozen_menu_by_query: dict[int, dict] | None = None,
):
    assert _GUARD_STATE["stage"] != "fit_source", "Target inference forbidden while fit_source active!"
    assert "city" not in target_pack and "output_mode" not in target_pack

    if (
        calibrated.get("decoder_version") in ("v9_learned_energy", "v8_clean_unified", "v7_pure_nomination")
        or calibrated.get("learned_weights") is not None
        or len(calibrated.get("disc_cfg", ())) == 4
    ):
        from .decoder import decode_pace_clean_target
        return decode_pace_clean_target(
            target_pack,
            calibrated,
            tgt_queries,
            tgt_logits,
            tgt_probs_override,
            arm_label=arm_label,
            orig_manifest=orig_manifest,
            return_confidences=return_confidences,
            frozen_menu_by_query=frozen_menu_by_query,
        )

    sch_ids = target_pack["school_ids"]
    k_use = int(calibrated["ref_k"])
    alpha_sp = float(calibrated["alpha_sp"])
    base_cfg = calibrated["base_cfg"]
    disc_cfg = tuple(calibrated["disc_cfg"])
    theta = calibrated["theta"]
    if isinstance(theta, list):
        theta = np.asarray(theta, dtype=np.float64)
    tau_rc = calibrated["tau_rc"]
    coz_raw = calibrated["cozoning_prop_cfg"]
    coz_cfg = tuple(coz_raw) if coz_raw is not None else None
    comm_w = float(calibrated.get("comm_prior_weight", 0.0))
    dist_prior_tgt = calibrated["target_pool_regime"]

    preds_out: list[list[str]] = []
    confs_out: list[float] = []
    pi_free_vals: list[float] = []

    for ri, q in enumerate(tgt_queries):
        q = int(q)
        at_q = tgt_attn[ri] if tgt_attn is not None else None
        p_ovr_q = tgt_probs_override[ri] if tgt_probs_override is not None else None
        idxs, pif, conf = _decode_site_indices_internal(
            target_pack, tgt_logits[ri], at_q, p_ovr_q, q, dist_prior_tgt,
            alpha_sp=alpha_sp, base_cfg=base_cfg, disc_cfg=disc_cfg, theta=theta,
            tau_rc=tau_rc, cozoning_prop_cfg=coz_cfg, comm_prior_weight=comm_w,
            ref_k=k_use, ablation_regime=ablation_regime,
            frozen_menu=(frozen_menu_by_query.get(q) if frozen_menu_by_query is not None else None),
            need_confidence=return_confidences,
        )
        if pif is not None:
            pi_free_vals.append(float(pif))
        preds_out.append([sch_ids[i] for i in idxs])
        confs_out.append(float(conf))

    inv_audit = verify_manifest_zero_violations(
        target_pack, tgt_queries, preds_out, f"{target_pack['district']}::{arm_label}", orig_manifest=orig_manifest
    )
    inv_audit["mean_unknown_pi_free_q"] = round(float(np.mean(pi_free_vals)), 6) if pi_free_vals else None
    if return_confidences:
        return preds_out, inv_audit, confs_out
    return preds_out, inv_audit


def _decode_marginal_single_site(
    pk: dict[str, Any], q: int, prob_q: np.ndarray, tau_marg: float, allow_multi: bool
) -> list[int]:
    sch_ids = pk["school_ids"]
    by_s = {s: i for i, s in enumerate(sch_ids)}
    rr = pk["rule_records"][q]
    inc = set(pk["inc_sets"][q])
    exc = set(pk["exc_sets"][q])
    edges = pk["site_edges_list"][q]

    if rr["rule_known"] and rr["rule_school_ids"]:
        ks_raw = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
        cl_k = list(close_set_indices(ks_raw, inc | ks_raw, exc - ks_raw, edges))
        return cl_k if cl_k else sorted(ks_raw)

    avail = [s for s in range(len(sch_ids)) if s not in exc]
    if not avail:
        return [] if pk["policy_mode"] == "official_release" else [0]

    top1 = max(avail, key=lambda s: (float(prob_q[s]), -s))
    if not allow_multi:
        cl1 = list(close_set_indices({top1}, inc, exc, edges))
        return cl1 if cl1 else [top1]

    above = {s for s in avail if float(prob_q[s]) >= tau_marg}
    seed = above if above else {top1}
    cl = list(close_set_indices(seed, inc, exc, edges))
    return cl if cl else [top1]
