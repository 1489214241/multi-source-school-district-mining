"""Module 03: Learned Structured Set-Energy Decoder (`decoder.py`).

    Provides:
1. `calibrate_pace_hard_decoder` + `decode_pace_clean_target` (`v9_learned_energy`):
   Single-pool Learned Structured Energy Minimum-Bayes-Risk (Expected-Jaccard) set decoder.
   Uses only two candidate proposal budget constants (`DEFAULT_BEAM_B = 10`, `DEFAULT_REF_K = 16`)
   with explicit provenance (`neighbor`, `mandatory_base`, `top_b_single`, `top_b_prefix`,
   `top_b_pair`, `cozone_clique`), zero discrete scoring menus, and zero city/multi-school step caps
   (`< 2%` eliminated). Local free-school logits use parameter-free Empirical-Bayes cardinality
   calibration `(1 - pi_free_q) * sh_lk`, and all 8 set-energy weights are learned continuously on the
   3 source districts per fold via `L-BFGS-B` minimizing hybrid Set NLL + Differentiable Expected-Jaccard MBR Risk.
2. `ConstrainedExpectedJaccardDecoder`:
   Plug-and-play `DistrictEvidenceIR` decoder sharing the same `B = 10` candidate nomination and
   continuous `L-BFGS-B` structured energy learning.
3. Backward-compatible re-exports from `decoder_legacy.py` for archived baseline scripts.
"""
from __future__ import annotations

import collections
import math
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import minimize

from . import decoder_core as DEC
from .audit_guard import _GUARD_STATE
from .decoder_constraints import (
    DEFAULT_REF_K,
    EPS0,
    EXACT_PUBLIC_NAMED_HIT_MIN,
    LOGIT_PI_NEUTRAL,
    REF_KERNEL_SCALE_M,
    SPARSE_VOID_CUTOFF_M,
    _check_dom_feasible_cached,
    _get_obs_tuple_cached,
    compute_district_pool_regime_prior,
    compute_source_empirical_regime_stats,
    extract_topk_reference_neighborhood,
    reconcile_packs_with_bundles,
    reconcile_public_named_exclusions,
    resolve_pack_cozoning_matrices,
    solve_shift_for_target_sum,
    verify_manifest_zero_violations,
)
from .decoder_legacy import (
    CLEAN_DISCRETE_MENU,
    COMM_GRID,
    LEAN_DISCRETE_MENU,
    _calibrate_single_channel_regime,
    _finalize_comm_prior_once,
    _select_best_w,
    calibrate_auto_only_standalone,
    calibrate_both_known_and_auto_standalone,
)
from .decoder_posterior import (
    _exact_bernoulli_expected_jaccard,
    _is_rule_complete_proved,
    decode_target_unified,
)
from .schemas import (
    DistrictEvidenceIR,
    FeasibleSpace,
    ScorerOutput,
    SetDecisionResult,
    close_set_indices,
    discretionary_extra_schools,
)

DEFAULT_BEAM_B: int = 10

LEARNED_ENERGY_FEATURE_NAMES: tuple[str, ...] = (
    "sum_lo",
    "sz_vec",
    "neg_n_excl",
    "sat_ok",
    "sum_soft_pos",
    "neg_sum_soft_neg",
    "regime_prior",
    "log_ref",
)


def _prepare_pace_hard_pack_copy(u_pack: dict[str, Any], extra_cozone_pairs: Any = None) -> dict[str, Any]:
    """Attach optional public co-zoning pairs and clear stale far-reference community votes on `no_close` queries."""
    u_pack.setdefault("_feas_cache", {})
    u_pack.setdefault("_obs_tuple_cache", {})
    u_pack.setdefault("_nb_cache", {})
    uw_all = np.asarray(u_pack["unit_weights_all"])
    has_units = len(u_pack.get("unit_xy", ())) > 0
    no_close = has_units & (uw_all.sum(axis=1) <= 1e-6) if has_units else np.zeros(len(uw_all), dtype=bool)
    need_sc_fix = bool(np.any(no_close)) and (
        ("has_same_comm_ref" in u_pack and np.any(np.asarray(u_pack["has_same_comm_ref"])[no_close] > 0.0))
        or ("same_comm_vote" in u_pack and np.any(np.asarray(u_pack["same_comm_vote"])[no_close] > 0.0))
    )
    if extra_cozone_pairs is None and not need_sc_fix:
        return u_pack

    out = dict(u_pack)
    out["_feas_cache"] = u_pack["_feas_cache"]
    out["_obs_tuple_cache"] = u_pack["_obs_tuple_cache"]
    out["_nb_cache"] = u_pack["_nb_cache"]
    if extra_cozone_pairs is not None:
        out["_public_cozone_pairs"] = extra_cozone_pairs
    if need_sc_fix:
        if "has_same_comm_ref" in out:
            sc_ref = np.asarray(out["has_same_comm_ref"], dtype=np.float32).copy()
            sc_ref[no_close] = 0.0
            out["has_same_comm_ref"] = sc_ref
        if "same_comm_vote" in out:
            sc_vote = np.asarray(out["same_comm_vote"], dtype=np.float32).copy()
            sc_vote[no_close] = 0.0
            out["same_comm_vote"] = sc_vote
    return out


def _nominate_clean_candidates(
    ranked: Sequence[int],
    inc: set[int],
    exc: set[int],
    edges: Sequence[tuple[int, int]],
    adj_coz: np.ndarray,
    hyp_keys: Iterable[tuple[int, ...]] = (),
    *,
    beam_b: int = DEFAULT_BEAM_B,
) -> dict[tuple[int, ...], set[str]]:
    """Shared single-pool structured candidate nomination parameterized by single beam budget `beam_b = 10`."""
    b_eff = max(1, int(beam_b))
    prov_sets: dict[tuple[int, ...], set[str]] = collections.defaultdict(set)
    for c_nb in hyp_keys:
        prov_sets[c_nb].add("neighbor")
    if inc:
        cl_inc = close_set_indices(set(inc), inc, exc, edges)
        if cl_inc:
            prov_sets[cl_inc].add("mandatory_base")
    for s in ranked[:b_eff]:
        cl1 = close_set_indices({s}, inc, exc, edges)
        if cl1:
            prov_sets[cl1].add("top_b_single")
    for m_k in range(2, min(b_eff + 1, len(ranked) + 1)):
        cl = close_set_indices(set(ranked[:m_k]), inc, exc, edges)
        if cl:
            prov_sets[cl].add("top_b_prefix")

    # Non-contiguous size-2 pairs within combinatorially budgeted prefix `C(k_pair, 2) <= beam_b`
    k_pair = 1
    while (k_pair + 1) * k_pair // 2 <= b_eff:
        k_pair += 1
    top_p = ranked[: min(k_pair, len(ranked))]
    for i in range(len(top_p)):
        for j in range(i + 1, len(top_p)):
            cl_p2 = close_set_indices({top_p[i], top_p[j]}, inc, exc, edges)
            if cl_p2:
                prov_sets[cl_p2].add("top_b_pair")

    # Greedy maximal co-zoning cliques + explicit co-zoned pairs inside `ranked[:beam_b]`
    tb = ranked[:b_eff]
    for idx_a, sa in enumerate(tb):
        clique = [sa]
        for idx_b, sb in enumerate(tb):
            if idx_b == idx_a or not adj_coz[sa, sb]:
                continue
            if idx_a < idx_b:
                cl_pair_coz = close_set_indices({sa, sb}, inc, exc, edges)
                if cl_pair_coz:
                    prov_sets[cl_pair_coz].add("cozone_clique")
            if all(adj_coz[sb, c] for c in clique):
                clique.append(sb)
                cl_c = close_set_indices(set(clique), inc, exc, edges)
                if cl_c:
                    prov_sets[cl_c].add("cozone_clique")
    return prov_sets


def prepare_pace_clean_item(
    u_pack: dict[str, Any],
    logits_q: np.ndarray,
    q: int,
    dist_prior: dict[str, float],
    *,
    beam_b: int = DEFAULT_BEAM_B,
    ref_k: int = DEFAULT_REF_K,
    precomputed_p_net: np.ndarray | None = None,
    frozen_menu: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build unified single-pool candidate menu & 8-D structured energy feature matrix `phi`."""
    assert "city" not in u_pack and "output_mode" not in u_pack
    sch_ids = u_pack["school_ids"]
    s_len = len(sch_ids)
    by_s = {s: i for i, s in enumerate(sch_ids)}
    pol_mode = u_pack["policy_mode"]
    rr = u_pack["rule_records"][q]

    inc = set(u_pack["inc_sets"][q])
    exc = set(u_pack["exc_sets"][q])
    edges = u_pack["site_edges_list"][q]

    open_rule = False
    if bool(rr["rule_known"] and rr["rule_school_ids"]):
        ks_raw = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
        if _is_rule_complete_proved(u_pack, q, rr):
            ks = list(close_set_indices(ks_raw, inc | ks_raw, exc - ks_raw, edges)) or sorted(ks_raw)
            t_ks = tuple(ks)
            return {
                "known": True,
                "open_rule": False,
                "known_set": ks,
                "cand_list": [t_ks],
                "provenance": {t_ks: ("known_rule",)},
            }
        open_rule = True
        inc = inc | ks_raw
        exc = exc - inc

    avail = [s for s in range(s_len) if s not in exc]
    free = [s for s in avail if s not in inc]
    if not avail:
        ks = [] if pol_mode == "official_release" else [int(np.argmax(logits_q))] if s_len > 0 else []
        t_ks = tuple(ks)
        return {"known": True, "open_rule": open_rule, "known_set": ks, "cand_list": [t_ks], "provenance": {t_ks: ("fallback",)}}
    if not free:
        ks = sorted(inc - exc) or [avail[0]]
        t_ks = tuple(ks)
        return {"known": True, "open_rule": open_rule, "known_set": ks, "cand_list": [t_ks], "provenance": {t_ks: ("mandatory_closed",)}}

    adj_use, _, _ = resolve_pack_cozoning_matrices(u_pack)
    unit_mat = u_pack["unit_mat"]
    nb_k = extract_topk_reference_neighborhood(u_pack, q, unit_mat, ref_k=ref_k)
    elig, w_k, ok_q, lk_raw = nb_k["elig"], nb_k["w_k"], nb_k["ok_votes_k"], float(nb_k["local_ref_k"])
    if u_pack.get("loc_cov_guard", False) and "pool_cov_mask" in u_pack:
        cov_mask = u_pack["pool_cov_mask"] | (ok_q > 0.05)
    else:
        cov_mask = unit_mat.sum(axis=0) > 0.5

    # 1. Scorer marginal probability
    p_net = (
        precomputed_p_net.astype(np.float64).copy()
        if precomputed_p_net is not None
        else 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits_q, dtype=np.float64), -30.0, 30.0)))
    )

    # 2. Pure observed neighbor reference sets (zero `< 2%` step projection)
    pi_dist = float(dist_prior["pi_dist_free_multi"])
    hyp_weights: dict[tuple[int, ...], float] = collections.defaultdict(float)
    for idx_e, ui in enumerate(elig):
        raw_u = set(np.flatnonzero(unit_mat[ui] > 0.5).tolist())
        if not raw_u:
            continue
        cl = close_set_indices(raw_u, inc, exc, edges)
        if cl:
            hyp_weights[cl] += float(w_k[idx_e])

    tot_hw = sum(hyp_weights.values())
    if tot_hw > 1e-8:
        for k_h in list(hyp_weights.keys()):
            hyp_weights[k_h] /= tot_hw

    # 3. Parameter-free conjugate Beta-Bernoulli local Empirical-Bayes regime posterior
    loc_free_multi = sum(w_h for h_c, w_h in hyp_weights.items() if discretionary_extra_schools(h_c, inc, exc, edges) >= 1)
    nu_q = float(nb_k["near_prox"]) if tot_hw > 1e-6 else 0.0
    pi_free_q = float(np.clip((nu_q * loc_free_multi + pi_dist) / (nu_q + 1.0), 1e-4, 0.98))
    logit_pi_free_gap = float(math.log(pi_free_q / (1.0 - pi_free_q)) - LOGIT_PI_NEUTRAL)

    pv = np.clip(p_net.copy(), 1e-5, 1.0 - 1e-5)
    for s in inc:
        pv[s] = 1.0 - 1e-4
    for s in exc:
        pv[s] = 1e-5

    ranked = sorted(avail, key=lambda s: (-float(pv[s]), s))

    # 4. Unified `B = 10` candidate nomination (or strict frozen-menu evaluation)
    if frozen_menu is not None:
        from .scoped_policy import frozen_pools
        route_expect = str(frozen_menu.get("route", "clean"))
        if route_expect not in ("clean", "standard"):
            raise ValueError(f"Unsupported frozen menu route for clean decoder: {route_expect}")
        base_pool, new_pool = frozen_pools(frozen_menu, u_pack, q, route_expect, inc, exc, edges)
        all_cands = sorted(base_pool | new_pool, key=lambda c: (len(c), c))
        provenance = {c: ("frozen_menu",) for c in all_cands}
    else:
        prov_sets = _nominate_clean_candidates(ranked, inc, exc, edges, adj_use, hyp_weights.keys(), beam_b=beam_b)
        all_cands = sorted(prov_sets.keys(), key=lambda c: (len(c), c))
        provenance = {c: tuple(sorted(prov_sets[c])) for c in all_cands}

    m_c = len(all_cands)
    cand_mat = np.zeros((m_c, s_len), dtype=np.float64)
    any_uncov = np.zeros(m_c, dtype=np.float64)
    hw_exact = np.zeros(m_c, dtype=np.float64)
    free_extra_vec = np.zeros(m_c, dtype=np.float64)
    prox_scale = 0.5 * (1.0 + nu_q)

    for ci, c in enumerate(all_cands):
        c_idx = list(c)
        cand_mat[ci, c_idx] = 1.0
        any_uncov[ci] = 0.0 if bool(cov_mask[c_idx].all()) else 1.0
        hw_exact[ci] = prox_scale * hyp_weights.get(c, 0.0)
        free_extra_vec[ci] = float(discretionary_extra_schools(c, inc, exc, edges))

    pol_q = u_pack["pol_mat"][q]
    soft_pos = pol_q[:, 2].astype(np.float64) if pol_mode == "full_pub" else np.zeros(s_len)
    soft_neg = pol_q[:, 3].astype(np.float64) if pol_mode == "full_pub" else np.zeros(s_len)

    obs_q = _get_obs_tuple_cached(u_pack, q)
    if obs_q is not None:
        sat_ok = np.array([1.0 if _check_dom_feasible_cached(u_pack, q, obs_q, c) else 0.0 for c in all_cands], dtype=np.float64)
        if not (sat_ok.any() and not sat_ok.all()):
            sat_ok = np.zeros(m_c, dtype=np.float64)
    else:
        sat_ok = np.zeros(m_c, dtype=np.float64)

    # 5. Parameter-free Empirical-Bayes local cardinality calibration `(1 - pi_free_q) * sh_lk`
    lo_raw = np.log(pv / (1.0 - pv))
    eta_f = lo_raw[free]
    tgt_free = max((1.0 / max(1, len(free))) if inc else 1.0, lk_raw - len(inc))
    sh_lk = solve_shift_for_target_sum(eta_f, tgt_free)
    lo_vec = lo_raw.copy()
    lo_vec[free] = eta_f + (1.0 - pi_free_q) * sh_lk

    excl_mat = (~adj_use).astype(np.float64)
    n_excl = 0.5 * np.sum((cand_mat @ excl_mat) * cand_mat, axis=1)
    sz_vec = cand_mat.sum(1)
    icc = cand_mat @ cand_mat.T
    ucc = sz_vec[:, None] + sz_vec[None, :] - icc
    j_cc = np.divide(icc, ucc, out=np.zeros_like(icc), where=(ucc > 0))

    sum_lo = cand_mat @ lo_vec
    sum_sp = cand_mat @ soft_pos
    sum_sn = cand_mat @ soft_neg
    eps_c = EPS0 * (1.0 + 1.5 * any_uncov)
    log_ref = np.log((hw_exact + eps_c) / EPS0)

    phi = np.column_stack([
        sum_lo,                              # 0: marginal log-odds sum (`w_lo`)
        sz_vec,                              # 1: cardinality inclusion offset (`w_sz = -w_lo * eta_thresh`)
        -n_excl,                             # 2: co-zoning incompatibility (`w_excl`)
        sat_ok,                              # 3: Kleene-CNF consistency (`w_cnf`)
        sum_sp,                              # 4: soft positive policy (`w_sp`)
        -sum_sn,                             # 5: soft negative policy (`w_sn`)
        logit_pi_free_gap * free_extra_vec,  # 6: Empirical-Bayes regime log-odds gap (`w_reg`)
        log_ref,                             # 7: proximity-tempered neighbor set log-likelihood (`w_ref`)
    ])

    return {
        "known": False,
        "open_rule": open_rule,
        "exc_eff": exc,
        "cand_list": all_cands,
        "provenance": provenance,
        "phi": phi,
        "any_uncov": any_uncov,
        "hw_exact": hw_exact,
        "sum_lo": sum_lo,
        "sum_soft_pos": sum_sp,
        "sum_soft_neg": sum_sn,
        "sz_vec": sz_vec,
        "free_extra_vec": free_extra_vec,
        "logit_pi_free_gap": logit_pi_free_gap,
        "n_excl": n_excl,
        "sat_ok": sat_ok,
        "j_cc": j_cc,
        "pi_free_q": pi_free_q,
    }


def _resolve_energy_weight_vector(
    base_cfg_or_weights: dict[str, float] | Sequence[float] | np.ndarray,
    disc_cfg: Sequence[Any] | None = None,
) -> np.ndarray:
    """Resolve an 8-D energy weight vector `w` from either `learned_weights` or `(base_cfg, disc_cfg)`."""
    if not isinstance(base_cfg_or_weights, dict):
        w_arr = np.asarray(base_cfg_or_weights, dtype=np.float64)
        assert w_arr.shape == (8,), f"Expected 8-D learned_weights, got shape {w_arr.shape}"
        return w_arr

    bcfg = base_cfg_or_weights
    tau_lik = float(bcfg["tau_lik"])
    eta_thresh = float(bcfg["eta_thresh"])
    rho_excl = float(bcfg["rho_excl"])
    kappa_card = float(bcfg.get("kappa_card", 1.0))
    if disc_cfg is not None:
        lam_ref = float(disc_cfg[1])
        w_sp = float(disc_cfg[2])
        w_sn = float(disc_cfg[3])
    else:
        lam_ref = float(bcfg.get("lam_ref", 0.0))
        w_sp = float(bcfg.get("w_soft_pos", 0.0))
        w_sn = float(bcfg.get("w_soft_neg", 0.0))
    w_cnf = float(bcfg.get("w_cnf", 0.5 * w_sp))
    return np.array(
        [tau_lik, -tau_lik * eta_thresh, rho_excl, w_cnf, w_sp, w_sn, kappa_card, lam_ref],
        dtype=np.float64,
    )


def score_pace_clean_item(
    it: dict[str, Any],
    base_cfg_or_weights: dict[str, float] | Sequence[float] | np.ndarray,
    disc_cfg: Sequence[Any] | None = None,
) -> np.ndarray:
    """Compute linear structured set energies `phi @ w` where every evidence channel enters once."""
    w = _resolve_energy_weight_vector(base_cfg_or_weights, disc_cfg)
    return it["phi"] @ w


def decode_pace_clean_item(
    it: dict[str, Any],
    base_cfg_or_weights: dict[str, float] | Sequence[float] | np.ndarray,
    disc_cfg: Sequence[Any] | None = None,
    *,
    return_confidence: bool = False,
):
    if it["known"]:
        out = list(it["known_set"])
        return (out, 1.0) if return_confidence else out
    lp = score_pace_clean_item(it, base_cfg_or_weights, disc_cfg)
    lp = lp - float(np.max(lp))
    p = np.exp(lp)
    p /= float(np.sum(p))
    ej = it["j_cc"] @ p
    best_i = int(np.argmax(ej))
    chosen = list(it["cand_list"][best_i])
    if return_confidence:
        return chosen, float(ej[best_i])
    return chosen


def _compute_clean_open_rule_conf(
    pk: dict[str, Any],
    lg_q: np.ndarray,
    p_ovr_q: np.ndarray | None,
    q: int,
    dp: dict[str, float],
    idxs: list[int],
    *,
    w_vec: np.ndarray,
    beam_b: int,
    ref_k: int,
) -> float:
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
            p_marg[int(s_ex)] = 1e-6
    ej_marg = _exact_bernoulli_expected_jaccard(idxs, p_marg)

    unlocked_pk = pk.get("_clean_unlocked_conf_view")
    if unlocked_pk is None:
        pk.setdefault("_feas_cache", {})
        pk.setdefault("_obs_tuple_cache", {})
        unlocked_pk = {k: v for k, v in pk.items() if k != "_clean_unlocked_conf_view"}
        unlocked_pk["rule_records"] = [{**r_it, "rule_known": False} for r_it in pk["rule_records"]]
        pk["_clean_unlocked_conf_view"] = unlocked_pk

    it_op = prepare_pace_clean_item(
        unlocked_pk,
        lg_q,
        q,
        dp,
        beam_b=beam_b,
        ref_k=ref_k,
        precomputed_p_net=p_ovr_q,
    )
    if it_op["known"] or not it_op["cand_list"]:
        return ej_marg

    lp = it_op["phi"] @ w_vec
    lp = lp - float(np.max(lp))
    pp = np.exp(lp)
    pp /= float(np.sum(pp))
    j_vec = np.array(
        [len(s_pred & set(c)) / max(1, len(s_pred | set(c))) for c in it_op["cand_list"]],
        dtype=np.float64,
    )
    ej_menu = float(j_vec @ pp)
    return float(np.clip(0.5 * ej_menu + 0.5 * ej_marg, 0.0, 1.0))


def decode_pace_clean_target(
    target_pack: dict[str, Any],
    calibrated: dict[str, Any],
    tgt_queries: np.ndarray,
    tgt_logits: np.ndarray,
    tgt_probs_override: np.ndarray | None = None,
    *,
    arm_label: str = "PACEZone_XGB",
    orig_manifest: dict[str, Any] | None = None,
    return_confidences: bool = False,
    frozen_menu_by_query: dict[int, dict[str, Any]] | None = None,
):
    assert _GUARD_STATE["stage"] != "fit_source", "Target inference forbidden while fit_source active!"
    assert "city" not in target_pack and "output_mode" not in target_pack

    sch_ids = target_pack["school_ids"]
    b_use = int(calibrated.get("beam_b", DEFAULT_BEAM_B))
    k_use = int(calibrated.get("ref_k", DEFAULT_REF_K))
    base_cfg = calibrated.get("base_cfg", {})
    if "learned_weights" in calibrated and calibrated["learned_weights"] is not None:
        w_vec = np.asarray(calibrated["learned_weights"], dtype=np.float64)
    else:
        w_vec = _resolve_energy_weight_vector(base_cfg, calibrated.get("disc_cfg"))
    p_rule_src = float(base_cfg.get("p_rule_src", 1.0))
    dist_prior_tgt = calibrated["target_pool_regime"]

    preds_out: list[list[str]] = []
    confs_out: list[float] = []
    pi_free_vals: list[float] = []

    for ri, q in enumerate(tgt_queries):
        q_i = int(q)
        p_ovr_q = tgt_probs_override[ri] if tgt_probs_override is not None else None
        f_menu = frozen_menu_by_query.get(q_i) if frozen_menu_by_query is not None else None
        it_t = prepare_pace_clean_item(
            target_pack,
            tgt_logits[ri],
            q_i,
            dist_prior_tgt,
            beam_b=b_use,
            ref_k=k_use,
            precomputed_p_net=p_ovr_q,
            frozen_menu=f_menu,
        )
        idxs, conf_v = decode_pace_clean_item(it_t, w_vec, return_confidence=True)
        rr = target_pack["rule_records"][q_i]
        if return_confidences and it_t.get("open_rule", False) and not it_t["known"]:
            p_marg = (
                np.clip(np.asarray(p_ovr_q, dtype=np.float64).copy(), 1e-6, 1.0 - 1e-6)
                if p_ovr_q is not None
                else 1.0 / (1.0 + np.exp(-np.clip(np.asarray(tgt_logits[ri], dtype=np.float64), -30.0, 30.0)))
            )
            s_pred = set(idxs)
            for s_ex in it_t.get("exc_eff", target_pack["exc_sets"][q_i]):
                if 0 <= int(s_ex) < len(p_marg) and int(s_ex) not in s_pred:
                    p_marg[int(s_ex)] = 1e-6
            ej_marg = _exact_bernoulli_expected_jaccard(idxs, p_marg)
            conf_v = float(np.clip(0.5 * float(conf_v) + 0.5 * ej_marg, 0.0, 1.0))
        elif (
            return_confidences
            and it_t["known"]
            and rr["rule_known"]
            and rr["rule_school_ids"]
        ):
            is_cp = _is_rule_complete_proved(target_pack, q_i, rr)
            if (not is_cp) or (p_rule_src < 1.0 - 1e-9):
                ej_open = _compute_clean_open_rule_conf(
                    target_pack,
                    tgt_logits[ri],
                    p_ovr_q,
                    q_i,
                    dist_prior_tgt,
                    idxs,
                    w_vec=w_vec,
                    beam_b=b_use,
                    ref_k=k_use,
                )
                conf_v = (
                    float(np.clip(p_rule_src + (1.0 - p_rule_src) * ej_open, 0.0, 1.0))
                    if is_cp
                    else ej_open
                )
        if it_t.get("pi_free_q") is not None and not it_t.get("open_rule", False):
            pi_free_vals.append(float(it_t["pi_free_q"]))
        preds_out.append([sch_ids[i] for i in idxs])
        confs_out.append(float(conf_v))

    inv_audit = verify_manifest_zero_violations(
        target_pack,
        tgt_queries,
        preds_out,
        f"{target_pack['district']}::{arm_label}",
        orig_manifest=orig_manifest,
    )
    inv_audit["mean_unknown_pi_free_q"] = round(float(np.mean(pi_free_vals)), 6) if pi_free_vals else None
    if return_confidences:
        return preds_out, inv_audit, confs_out
    return preds_out, inv_audit


def _solve_learned_energy_lbfgs(
    recs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    w_cnf_emp: float,
    l2_reg: float,
    *,
    w_sn_emp: float = 0.0,
    allow_neighbor_ref: bool = True,
) -> np.ndarray:
    """Learn 8-D set-energy weight vector `w` continuously via `L-BFGS-B` on source supervision.

    Minimizes hybrid Set Negative Log-Likelihood + Differentiable Expected-Jaccard MBR Risk + L2:
      `th = [w_lo, offset, w_excl, w_cnf, w_sp, w_sn, w_reg, w_ref]`, with `w[1] = w_lo * offset`.
    """
    th0 = np.array([0.90, 0.25, 2.0, w_cnf_emp, 0.0, w_sn_emp, 0.85, 0.0], dtype=np.float64)
    reg_mask = np.array([1.0, 1.0, 0.5, 1.2, 1.0, 1.0, 0.8, 0.25], dtype=np.float64)
    bounds = [
        (0.25, 1.00),                                       # 0: w_lo (sub-unit correlated log-odds scale)
        (0.00, 0.40),                                       # 1: offset = -eta_thresh (in probability-logit units)
        (0.80, 4.50),                                       # 2: w_excl (co-zoning incompatibility)
        (0.00, 1.50),                                       # 3: w_cnf (Kleene-CNF consistency)
        (0.00, 1.50),                                       # 4: w_sp (soft positive policy)
        (0.00, 2.50),                                       # 5: w_sn (soft negative policy)
        (0.35, 1.60),                                       # 6: w_reg (Empirical-Bayes regime log-odds gap)
        (0.00, 2.00 if allow_neighbor_ref else 0.00),       # 7: w_ref (neighbor set log-likelihood)
    ]
    if not recs:
        w_empty = th0.copy()
        w_empty[1] = th0[0] * th0[1]
        return w_empty

    n_r = len(recs)
    m_max = max(r[0].shape[0] for r in recs)
    phi_b = np.zeros((n_r, m_max, 8), dtype=np.float64)
    mask_b = np.zeros((n_r, m_max), dtype=bool)
    jcc_b = np.zeros((n_r, m_max, m_max), dtype=np.float64)
    jg_b = np.zeros((n_r, m_max), dtype=np.float64)
    qt_b = np.zeros((n_r, m_max), dtype=np.float64)
    wn = np.zeros(n_r, dtype=np.float64)
    for i, (phi, j_cc, j_gold, q_tgt, w_q) in enumerate(recs):
        m = phi.shape[0]
        phi_b[i, :m, :] = phi
        mask_b[i, :m] = True
        jcc_b[i, :m, :m] = j_cc
        jg_b[i, :m] = j_gold
        qt_b[i, :m] = q_tgt
        wn[i] = float(w_q)
    wn /= max(1e-9, float(wn.sum()))

    eps_d = 0.03
    beta_m = 10.0
    ej_w = 0.35

    def obj_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        diff = th - th0
        val = 0.5 * l2_reg * float(np.sum(reg_mask * diff * diff))
        grad_th = l2_reg * reg_mask * diff

        w_lo, off = float(th[0]), float(th[1])
        w = th.copy()
        w[1] = w_lo * off

        s = phi_b @ w
        s = np.where(mask_b, s, -1e30)
        s -= np.max(s, axis=1, keepdims=True)
        es = np.where(mask_b, np.exp(s), 0.0)
        p = es / np.sum(es, axis=1, keepdims=True)

        # 1. Outlier-safe Set Negative Log-Likelihood
        p_hit = np.sum(p * qt_b, axis=1)
        loss_nll = -np.log((p_hit + eps_d) / (1.0 + eps_d))
        gp_nll = -(1.0 / (p_hit + eps_d))[:, None] * qt_b

        # 2. Differentiable Expected-Jaccard MBR Risk through `u_ej = J_cc @ p`
        u_ej = np.einsum("nmk,nk->nm", jcc_b, p)
        u_m = np.where(mask_b, u_ej, -1e30)
        eu = np.where(mask_b, np.exp(beta_m * (u_m - np.max(u_m, axis=1, keepdims=True))), 0.0)
        q_mbr = eu / np.sum(eu, axis=1, keepdims=True)
        ej_val = np.sum(q_mbr * jg_b, axis=1)
        loss_ej = 1.0 - ej_val
        gp_ej = np.einsum("nkm,nk->nm", jcc_b, beta_m * q_mbr * (ej_val[:, None] - jg_b))

        val += float(np.dot(wn, (1.0 - ej_w) * loss_nll + ej_w * 2.0 * loss_ej))
        gp = (1.0 - ej_w) * gp_nll + ej_w * 2.0 * gp_ej
        gs = p * (gp - np.sum(p * gp, axis=1, keepdims=True))
        gw = np.einsum("n,nm,nmd->d", wn, gs, phi_b)

        grad_th[0] += gw[0] + off * gw[1]
        grad_th[1] += w_lo * gw[1]
        grad_th[2:] += gw[2:]
        return val, grad_th

    th_init = np.array([np.clip(th0[i], bounds[i][0], bounds[i][1]) for i in range(8)], dtype=np.float64)
    res = minimize(obj_and_grad, th_init, jac=True, method="L-BFGS-B", bounds=bounds)
    w_hat = res.x.copy()
    w_hat[1] = res.x[0] * res.x[1]
    return w_hat


def _estimate_full_unknown_regime_and_iw(
    packs_src: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: Sequence[str],
) -> tuple[float | None, tuple[float, float]]:
    """Estimate unbiased unknown discretionary multi-school rate across `tr_idx U va_idx` and `va_idx` importance weights."""
    all_unk_g: dict[str, list[float]] = collections.defaultdict(list)
    va_unk_g: dict[str, list[float]] = collections.defaultdict(list)
    for sd in sources:
        pk = packs_src[sd]
        sup = src_sup_by_sd[sd]
        lbl = sup["labels"]
        va_idx = sup["va_idx"]
        tr_idx = sup.get("tr_idx")
        for q in va_idx:
            qi = int(q)
            rr = pk["rule_records"][qi]
            if rr["rule_known"] and rr["rule_school_ids"]:
                continue
            ys = sorted(np.flatnonzero(lbl[qi] > 0.5).tolist())
            if not ys:
                continue
            df = discretionary_extra_schools(ys, set(pk["inc_sets"][qi]), set(pk["exc_sets"][qi]), pk["site_edges_list"][qi])
            va_unk_g[f"{sd}::{pk['groups'][qi]}"].append(1.0 if df >= 1 else 0.0)
        q_all = np.concatenate([tr_idx, va_idx]) if (tr_idx is not None and len(tr_idx) > 0) else va_idx
        for q in q_all:
            qi = int(q)
            rr = pk["rule_records"][qi]
            if rr["rule_known"] and rr["rule_school_ids"]:
                continue
            ys = sorted(np.flatnonzero(lbl[qi] > 0.5).tolist())
            if not ys:
                continue
            df = discretionary_extra_schools(ys, set(pk["inc_sets"][qi]), set(pk["exc_sets"][qi]), pk["site_edges_list"][qi])
            all_unk_g[f"{sd}::{pk['groups'][qi]}"].append(1.0 if df >= 1 else 0.0)

    if not all_unk_g or not va_unk_g:
        return None, (1.0, 1.0)
    pi_all = float(np.mean([np.mean(v) for v in all_unk_g.values()]))
    pi_va = float(np.mean([np.mean(v) for v in va_unk_g.values()]))
    n_va = len(va_unk_g)
    p_va_m = (pi_va * n_va + 1.0) / (n_va + 2.0)
    p_va_s = ((1.0 - pi_va) * n_va + 1.0) / (n_va + 2.0)
    n_all = len(all_unk_g)
    p_all_m = (pi_all * n_all + 1.0) / (n_all + 2.0)
    p_all_s = ((1.0 - pi_all) * n_all + 1.0) / (n_all + 2.0)
    iw_s = float(np.clip(p_all_s / max(p_va_s, 1e-4), 0.4, 4.0))
    iw_m = float(np.clip(p_all_m / max(p_va_m, 1e-4), 0.4, 4.0))
    return pi_all, (iw_s, iw_m)


def calibrate_pace_hard_decoder(
    ph_map: dict[str, dict[str, Any]] | tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
    *,
    extra_cozone_by_d: dict[str, Any] | None = None,
    beam_b: int = DEFAULT_BEAM_B,
    ref_k: int = DEFAULT_REF_K,
    allow_neighbor_ref: bool = True,
    disc_menu: Sequence[tuple[str, float, float, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Learn the `v9_learned_energy` structured set decoder continuously on the 3 source districts."""
    if isinstance(ph_map, tuple) and len(ph_map) == 2:
        ph_map = ph_map[1]
    if disc_menu is not None and len(disc_menu) > 0 and all(float(d[1]) <= 0.0 for d in disc_menu):
        allow_neighbor_ref = False

    packs_hard: dict[str, dict[str, Any]] = {}
    for d in [*sources, target]:
        pk_in = ph_map[d]
        extra_d = extra_cozone_by_d.get(d) if extra_cozone_by_d is not None else pk_in.get("_public_cozone_pairs")
        packs_hard[d] = _prepare_pace_hard_pack_copy(pk_in, extra_d)

    packs_src = {sd: packs_hard[sd] for sd in sources}
    target_pack = packs_hard[target]

    src_regime = dict(compute_source_empirical_regime_stats(packs_src, src_sup_by_sd, sources))
    pi_all_unk, (iw_single, iw_multi) = _estimate_full_unknown_regime_and_iw(packs_src, src_sup_by_sd, sources)
    if pi_all_unk is not None:
        src_regime["pi_src_free_multi"] = round(pi_all_unk, 6)
    dist_priors_src = {sd: compute_district_pool_regime_prior(packs_src[sd], src_regime) for sd in sources}
    dist_prior_tgt = compute_district_pool_regime_prior(target_pack, src_regime)

    all_recs: list[tuple[dict[str, Any], set[int], str, set[int] | None, str, int, tuple[float, dict[str, Any], np.ndarray | None, bool] | None]] = []
    eval_by_group: dict[str, list[tuple[dict[str, Any], set[int], set[int] | None, tuple[float, dict[str, Any], np.ndarray | None, bool] | None, float]]] = collections.defaultdict(list)
    train_by_group: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = collections.defaultdict(list)
    all_train: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

    cp_va_tot = 0
    cp_va_exact = 0
    sat_pos_hit = 0
    sat_pos_tot = 0
    sat_neg_hit = 0
    sat_neg_tot = 0
    sn_pos_hit = 0
    sn_pos_tot = 0
    sn_neg_hit = 0
    sn_neg_tot = 0

    for sd in sources:
        pk = packs_src[sd]
        sup = src_sup_by_sd[sd]
        dp = dist_priors_src[sd]
        va_idx = sup["va_idx"]
        mlg = sup["mean_lg"]
        mp_ovr = sup.get("mean_p")
        scope_set = sup.get("scope_set")

        g_cnt: collections.Counter[str] = collections.Counter()
        sd_tmp = []
        for ri, q in enumerate(va_idx):
            q_i = int(q)
            ys_raw = set(np.flatnonzero(sup["labels"][q_i] > 0.5).tolist())
            ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
            if not ys:
                continue
            gk = f"{sd}::{pk['groups'][q_i]}"
            g_cnt[gk] += 1
            df_ys = discretionary_extra_schools(ys, set(pk["inc_sets"][q_i]), set(pk["exc_sets"][q_i]), pk["site_edges_list"][q_i])
            iw_q = iw_multi if df_ys >= 1 else iw_single
            p_ovr_q = mp_ovr[ri] if mp_ovr is not None else None
            it = prepare_pace_clean_item(
                pk,
                mlg[ri],
                q_i,
                dp,
                beam_b=beam_b,
                ref_k=ref_k,
                precomputed_p_net=p_ovr_q,
            )
            rr = pk["rule_records"][q_i]
            open_cache: tuple[float, dict[str, Any], np.ndarray | None, bool] | None = None
            if it["known"] and rr["rule_known"] and rr["rule_school_ids"]:
                is_cp = _is_rule_complete_proved(pk, q_i, rr)
                idxs_k = list(it["known_set"])
                s_pred = set(idxs_k)
                if is_cp:
                    pr_eff = (s_pred & scope_set) if scope_set is not None else s_pred
                    cp_va_tot += 1
                    if pr_eff == ys:
                        cp_va_exact += 1
                p_marg = (
                    np.clip(np.asarray(p_ovr_q, dtype=np.float64).copy(), 1e-6, 1.0 - 1e-6)
                    if p_ovr_q is not None
                    else 1.0 / (1.0 + np.exp(-np.clip(np.asarray(mlg[ri], dtype=np.float64), -30.0, 30.0)))
                )
                for s_ex in pk["exc_sets"][q_i]:
                    if 0 <= int(s_ex) < len(p_marg) and int(s_ex) not in s_pred:
                        p_marg[int(s_ex)] = 1e-6
                ej_marg = _exact_bernoulli_expected_jaccard(idxs_k, p_marg)
                unlocked_pk = pk.get("_clean_unlocked_conf_view")
                if unlocked_pk is None:
                    pk.setdefault("_feas_cache", {})
                    pk.setdefault("_obs_tuple_cache", {})
                    unlocked_pk = {k: v for k, v in pk.items() if k != "_clean_unlocked_conf_view"}
                    unlocked_pk["rule_records"] = [{**r_it, "rule_known": False} for r_it in pk["rule_records"]]
                    pk["_clean_unlocked_conf_view"] = unlocked_pk
                it_op = prepare_pace_clean_item(
                    unlocked_pk, mlg[ri], q_i, dp, beam_b=beam_b, ref_k=ref_k, precomputed_p_net=p_ovr_q
                )
                j_vec = (
                    np.array(
                        [len(s_pred & set(c)) / max(1, len(s_pred | set(c))) for c in it_op["cand_list"]],
                        dtype=np.float64,
                    )
                    if (not it_op["known"] and it_op["cand_list"])
                    else None
                )
                open_cache = (ej_marg, it_op, j_vec, is_cp)
            elif not it["known"] and it.get("open_rule", False):
                p_marg_o = (
                    np.clip(np.asarray(p_ovr_q, dtype=np.float64).copy(), 1e-6, 1.0 - 1e-6)
                    if p_ovr_q is not None
                    else 1.0 / (1.0 + np.exp(-np.clip(np.asarray(mlg[ri], dtype=np.float64), -30.0, 30.0)))
                )
                open_cache = (p_marg_o, it.get("exc_eff", set(pk["exc_sets"][q_i])), None, False)
            elif not it["known"]:
                if np.any(it["sat_ok"] > 0.0):
                    for ci, c in enumerate(it["cand_list"]):
                        c_eff = (set(c) & scope_set) if scope_set is not None else set(c)
                        is_sat = float(it["sat_ok"][ci]) > 0.5
                        if c_eff == ys:
                            sat_pos_tot += 1
                            if is_sat:
                                sat_pos_hit += 1
                        else:
                            sat_neg_tot += 1
                            if is_sat:
                                sat_neg_hit += 1
                if np.any(it["sum_soft_neg"] > 0.0):
                    for ci, c in enumerate(it["cand_list"]):
                        c_eff = (set(c) & scope_set) if scope_set is not None else set(c)
                        has_sn = float(it["sum_soft_neg"][ci]) >= 0.5
                        if c_eff == ys:
                            sn_pos_tot += 1
                            if has_sn:
                                sn_pos_hit += 1
                        else:
                            sn_neg_tot += 1
                            if has_sn:
                                sn_neg_hit += 1
            sd_tmp.append((it, ys, gk, scope_set, ri, open_cache, iw_q))
            all_recs.append((it, ys, gk, scope_set, sd, ri, open_cache))

        for it, ys, gk, scope_set, _, open_cache, iw_q in sd_tmp:
            w_q = iw_q / g_cnt[gk]
            eval_by_group[gk].append((it, ys, scope_set, open_cache, iw_q))
            if not it["known"] and not it.get("open_rule", False) and len(it["cand_list"]) > 1:
                j_gold = np.array(
                    [
                        (len((set(c) & scope_set if scope_set is not None else set(c)) & ys)
                         / max(1, len((set(c) & scope_set if scope_set is not None else set(c)) | ys)))
                        for c in it["cand_list"]
                    ],
                    dtype=np.float64,
                )
                max_j = float(np.max(j_gold))
                if max_j > 0.0:
                    if max_j >= 0.999:
                        q_tgt = (j_gold >= 0.999).astype(np.float64)
                        q_tgt /= float(np.sum(q_tgt))
                    else:
                        q_raw = np.exp(6.0 * (j_gold - max_j)) * (j_gold >= max_j - 0.15)
                        q_tgt = q_raw / float(np.sum(q_raw))
                    rec_t = (it["phi"], it["j_cc"], j_gold, q_tgt, w_q)
                    train_by_group[gk].append(rec_t)
                    all_train.append(rec_t)

    p_rule_src = float((cp_va_exact + 1.0) / (cp_va_tot + 2.0))
    p_sat_pos = (sat_pos_hit + 1.0) / (sat_pos_tot + 2.0)
    p_sat_neg = (sat_neg_hit + 1.0) / (sat_neg_tot + 2.0)
    w_cnf_emp = round(float(np.clip(math.log(p_sat_pos / max(p_sat_neg, 1e-12)), 0.0, 1.0)), 6)
    if (sn_pos_tot + sn_neg_tot) > 0:
        p_sn_pos = (sn_pos_hit + 1.0) / (sn_pos_tot + 2.0)
        p_sn_neg = (sn_neg_hit + 1.0) / (sn_neg_tot + 2.0)
        w_sn_emp = round(float(np.clip(math.log(p_sn_neg / max(p_sn_pos, 1e-12)), 0.0, 1.50)), 6)
    else:
        w_sn_emp = 0.0

    sorted_gks = sorted(eval_by_group.keys())
    folds_g = [sorted_gks[i::3] for i in range(3)]

    def eval_group_subset(w_vec: np.ndarray, gks_val: list[str]) -> tuple[float, float, float]:
        if not gks_val:
            return 0.0, 0.0, 0.0
        grp_means = []
        grp_w = []
        brier_s, w_tot = 0.0, 0.0
        for gk in gks_val:
            vals = []
            iw_g = 1.0
            for it, ys, scope_set, open_cache, iw_q in eval_by_group[gk]:
                iw_g = iw_q
                pr_list, conf_ej = decode_pace_clean_item(it, w_vec, return_confidence=True)
                if open_cache is not None:
                    ej_marg, it_op, j_vec, is_cp = open_cache
                    if isinstance(ej_marg, np.ndarray):
                        p_m = ej_marg.copy()
                        s_pr = set(pr_list)
                        for s_ex in it_op:
                            if 0 <= int(s_ex) < len(p_m) and int(s_ex) not in s_pr:
                                p_m[int(s_ex)] = 1e-6
                        ej_m = _exact_bernoulli_expected_jaccard(pr_list, p_m)
                        conf_ej = float(np.clip(0.5 * float(conf_ej) + 0.5 * ej_m, 0.0, 1.0))
                    else:
                        if j_vec is None:
                            ej_op = ej_marg
                        else:
                            sop = it_op["phi"] @ w_vec
                            sop -= float(np.max(sop))
                            pp = np.exp(sop) / float(np.sum(np.exp(sop)))
                            ej_op = float(np.clip(0.5 * float(j_vec @ pp) + 0.5 * ej_marg, 0.0, 1.0))
                        conf_ej = float(np.clip(p_rule_src + (1.0 - p_rule_src) * ej_op, 0.0, 1.0)) if is_cp else ej_op
                pr = set(pr_list)
                pr = (pr & scope_set) if scope_set is not None else pr
                aj = (len(pr & ys) / len(pr | ys)) if pr else 0.0
                vals.append((aj, 1.0 if pr == ys else 0.0))
                brier_s += iw_q * ((float(conf_ej) - aj) ** 2)
                w_tot += iw_q
            grp_means.append(np.mean(vals, axis=0))
            grp_w.append(iw_g)
        arr = np.asarray(grp_means, dtype=np.float64)
        gw = np.asarray(grp_w, dtype=np.float64)
        return float(np.average(arr[:, 0], weights=gw)), float(np.average(arr[:, 1], weights=gw)), brier_s / max(1e-9, w_tot)

    best_cv_key = None
    best_l2 = 0.10
    if len(sorted_gks) >= 6 and all_train:
        for l2_c in (0.03, 0.10, 0.30):
            j_cv, ex_cv, br_cv = [], [], []
            for fi in range(3):
                val_set = set(folds_g[fi])
                tr_sub = [r for gk in sorted_gks if gk not in val_set for r in train_by_group[gk]]
                w_cv = _solve_learned_energy_lbfgs(
                    tr_sub, w_cnf_emp, l2_reg=l2_c, w_sn_emp=w_sn_emp, allow_neighbor_ref=allow_neighbor_ref
                )
                mj, mex, mbr = eval_group_subset(w_cv, folds_g[fi])
                j_cv.append(mj)
                ex_cv.append(mex)
                br_cv.append(mbr)
            m_j, m_ex, m_br = float(np.mean(j_cv)), float(np.mean(ex_cv)), float(np.mean(br_cv))
            k_cv = (round(m_j + 0.25 * m_ex - 0.10 * m_br, 5), round(m_j, 5), -round(m_br, 6))
            if best_cv_key is None or k_cv > best_cv_key:
                best_cv_key = k_cv
                best_l2 = l2_c

    w_hat = _solve_learned_energy_lbfgs(
        all_train, w_cnf_emp, l2_reg=best_l2, w_sn_emp=w_sn_emp, allow_neighbor_ref=allow_neighbor_ref
    )

    preds_src: dict[tuple[str, int], set[int]] = {
        (sd, ri): set() for sd in sources for ri in range(len(src_sup_by_sd[sd]["va_idx"]))
    }
    for it, _, _, _, sd, ri, _ in all_recs:
        preds_src[(sd, ri)] = set(decode_pace_clean_item(it, w_hat))

    final_src_metrics = DEC._score_pred_map_on_sources(packs_src, src_sup_by_sd, sources, preds_src)

    w_lo = float(w_hat[0])
    eta_th = -float(w_hat[1]) / max(w_lo, 1e-9)
    base_cfg_eq: dict[str, float] = {
        "tau_lik": w_lo,
        "eta_thresh": eta_th,
        "rho_excl": float(w_hat[2]),
        "w_cnf": float(w_hat[3]),
        "kappa_card": float(w_hat[6]),
        "p_rule_src": round(p_rule_src, 6),
    }
    disc_cfg_eq: tuple[str, float, float, float] = (
        "LearnedEnergy",
        float(w_hat[7]),
        float(w_hat[4]),
        float(w_hat[5]),
    )

    cal: dict[str, Any] = {
        "decoder_version": "v9_learned_energy",
        "declared_city_regime": "auto_zero_decl",
        "ablation_regime": None,
        "chosen_policy_channel": "hard",
        "selected_pubref_weights": [1.0, 0.0],
        "beam_b": int(beam_b),
        "ref_k": int(ref_k),
        "alpha_sp": 0.0,
        "selected_l2_reg": float(best_l2),
        "learned_weights": [float(x) for x in w_hat],
        "learned_feature_names": list(LEARNED_ENERGY_FEATURE_NAMES),
        "base_cfg": base_cfg_eq,
        "disc_cfg": disc_cfg_eq,
        "theta": None,
        "tau_rc": None,
        "cozoning_prop_cfg": None,
        "comm_prior_weight": 0.0,
        "source_regime": src_regime,
        "source_dist_priors": dist_priors_src,
        "target_pool_regime": dist_prior_tgt,
        "source_val_metrics": final_src_metrics,
    }
    return target_pack, cal


# =====================================================================
# PLUG-AND-PLAY `ConstrainedExpectedJaccardDecoder` FOR `DistrictEvidenceIR`
# =====================================================================
class ConstrainedExpectedJaccardDecoder:
    """Zero-switch Learned Structured Energy Set Decoder on `DistrictEvidenceIR`."""

    def __init__(
        self,
        *,
        city_regime: str | None = None,
        beam_b: int = DEFAULT_BEAM_B,
        tau_lik: float = 0.90,
        eta_thresh: float = -0.25,
        rho_excl: float = 2.0,
        kappa_card: float = 0.85,
        alpha_sp: float = 0.0,
        lam_ref: float = 0.25,
        tau_rc: float | None = None,
        eps_ref: float = EPS0,
        cnf_weight: float = 0.0,
        hard_cnf: bool = True,
        void_cutoff_m: float = SPARSE_VOID_CUTOFF_M,
        p_rule_src: float = 1.0,
    ) -> None:
        assert city_regime in (None, "single", "multi"), f"Invalid city_regime: {city_regime}"
        self.city_regime = city_regime
        self.beam_b = int(beam_b)
        self.tau_lik = float(tau_lik)
        self.eta_thresh = float(eta_thresh)
        self.rho_excl = float(rho_excl)
        self.kappa_card = float(kappa_card)
        self.alpha_sp = float(alpha_sp)
        self.lam_ref = float(lam_ref)
        self.tau_rc = None if city_regime == "single" else tau_rc
        self.eps_ref = float(eps_ref)
        self.cnf_weight = float(cnf_weight)
        self.hard_cnf = bool(hard_cnf)
        self.void_cutoff_m = float(void_cutoff_m)
        self.p_rule_src = float(p_rule_src)
        self.pi_src_free_multi: float = 0.10

    def _estimate_source_regime(self, source_districts: Sequence[DistrictEvidenceIR]) -> float:
        by_g: dict[str, list[float]] = collections.defaultdict(list)
        for d in source_districts:
            assert d.labels is not None
            for q in range(len(d.site_ids)):
                ys = sorted(np.flatnonzero(d.labels[q] > 0.5).tolist())
                if not ys:
                    continue
                dfree = d.feasible_spaces[q].discretionary_extra(set(ys))
                by_g[f"{d.district_id}::{d.groups[q]}"].append(1.0 if dfree >= 1 else 0.0)
        return float(np.mean([np.mean(v) for v in by_g.values()])) if by_g else 0.0

    def _resolve_unit_site_index(
        self,
        d: DistrictEvidenceIR,
        u: int,
        group_to_sites: dict[str, list[int]],
        explicit_u0: Sequence[int] | np.ndarray | None,
    ) -> int | None:
        n_sites = len(d.feasible_spaces)
        if explicit_u0 is not None and u < len(explicit_u0):
            q_exp = int(explicit_u0[u])
            if 0 <= q_exp < n_sites:
                return q_exp
        if u < len(d.ref_groups):
            qs = group_to_sites.get(str(d.ref_groups[u]))
            if qs:
                if len(qs) == 1 or u >= len(d.ref_coords):
                    return qs[0]
                ref_xy_u = np.asarray(d.ref_coords[u], dtype=np.float64)
                best_q = min(qs, key=lambda qi: float(np.sum((np.asarray(d.coords[qi], dtype=np.float64) - ref_xy_u) ** 2)))
                return int(best_q)
        return None

    def estimate_district_pool_prior(self, d: DistrictEvidenceIR) -> float:
        if self.city_regime == "single":
            return 1e-4
        n_units = len(d.ref_labels)
        free_multi = 0
        group_to_sites: dict[str, list[int]] = collections.defaultdict(list)
        for qi, g in enumerate(d.groups):
            group_to_sites[str(g)].append(qi)
        explicit_u0 = d.metadata.get("pool_unit_u0")
        if explicit_u0 is None:
            explicit_u0 = d.metadata.get("ref_site_indices")
        global_edges = tuple(d.metadata.get("global_shared_edges", ()))
        fallback_fs = FeasibleSpace(shared_edges=global_edges)

        for u in range(n_units):
            us = set(np.flatnonzero(d.ref_labels[u] > 0.5).tolist())
            if len(us) >= 2:
                q_u = self._resolve_unit_site_index(d, u, group_to_sites, explicit_u0)
                if q_u is not None:
                    fs_u = d.feasible_spaces[q_u]
                    inc_u = set(fs_u.include) | (set(fs_u.rule_schools) if fs_u.rule_known else set())
                    fs_eff = (
                        FeasibleSpace(
                            include=tuple(sorted(inc_u)),
                            exclude=tuple(sorted(set(fs_u.exclude) - inc_u)),
                            shared_edges=fs_u.shared_edges,
                        )
                        if inc_u != set(fs_u.include)
                        else fs_u
                    )
                    df = fs_eff.discretionary_extra(us)
                else:
                    df = fallback_fs.discretionary_extra(us)
                if df >= 1:
                    free_multi += 1

        pi_dist = (free_multi + 12.0 * self.pi_src_free_multi) / max(1.0, n_units + 12.0)
        if self.city_regime == "multi":
            return float(np.clip(max(pi_dist, 0.08), 0.08, 0.98))
        return float(np.clip(pi_dist, 1e-4, 0.98))

    def _is_cnf_feasible(self, d: DistrictEvidenceIR, q: int, cand_indices: Iterable[int]) -> bool:
        if d.policy_cnf is None or d.site_obs_facts is None:
            return True
        obs_t = d.policy_cnf.obs_tuple(d.site_obs_facts[q])
        s_fset = frozenset(d.school_ids[i] for i in cand_indices)
        return bool(d.policy_cnf.feasible(obs_t, s_fset))

    def _prepare_open_menu_ir(
        self, d: DistrictEvidenceIR, q: int, prob_q: np.ndarray, pi_dist: float
    ) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray, np.ndarray]:
        fs = d.feasible_spaces[q]
        s_len = len(d.school_ids)
        exc, inc = set(fs.exclude), set(fs.include)
        avail = [s for s in range(s_len) if s not in exc]
        p_net = np.clip(prob_q.astype(np.float64), 1e-5, 1.0 - 1e-5)
        if not avail:
            return [], np.zeros((0, 8), dtype=np.float64), np.zeros((0, 0), dtype=np.float64), p_net

        ok_q = np.clip(d.ok_votes[q].astype(np.float64), 0.0, 1.0).copy()
        cov_mask = (d.ref_labels.sum(axis=0) > 0.5) if len(d.ref_labels) > 0 else np.zeros(s_len, dtype=bool)

        uw_q = d.unit_weights[q].astype(np.float64).copy()
        if len(d.ref_coords) > 0 and self.void_cutoff_m > 0.0:
            d_all_u = np.linalg.norm(
                np.asarray(d.ref_coords, dtype=np.float64) - np.asarray(d.coords[q], dtype=np.float64),
                axis=1,
            )
            near_mass = float(np.sum(np.where(d_all_u <= self.void_cutoff_m, np.exp(-d_all_u / REF_KERNEL_SCALE_M), 0.0)))
            if near_mass < math.exp(-3.0):
                uw_q[d_all_u > self.void_cutoff_m] = 0.0
                if uw_q.sum() <= 1e-6:
                    ok_q[:] = 0.0

        p_blend = p_net.copy()
        if self.alpha_sp > 0.0 and cov_mask.any():
            p_blend[cov_mask] = np.clip(
                (1.0 - self.alpha_sp) * p_net[cov_mask] + self.alpha_sp * ok_q[cov_mask],
                1e-5,
                1.0 - 1e-5,
            )
        for s in inc:
            p_blend[s] = 1.0 - 1e-4
        for s in exc:
            p_blend[s] = 1e-5

        hyp_weights: dict[tuple[int, ...], float] = collections.defaultdict(float)
        elig_u = np.flatnonzero(uw_q > 1e-6)
        for ui in elig_u:
            raw_u = set(np.flatnonzero(d.ref_labels[ui] > 0.5).tolist())
            cl_u = fs.close(raw_u)
            if cl_u and (not self.hard_cnf or self._is_cnf_feasible(d, q, cl_u)):
                hyp_weights[cl_u] += float(uw_q[ui])
        tot_hw = sum(hyp_weights.values())
        if tot_hw > 1e-8:
            for k in list(hyp_weights):
                hyp_weights[k] /= tot_hw

        if tot_hw > 1e-6 and len(elig_u) > 0 and len(d.ref_coords) > 0:
            wk_norm = uw_q[elig_u].astype(np.float64)
            wk_norm /= max(float(wk_norm.sum()), 1e-12)
            d_qu = np.linalg.norm(
                np.asarray(d.ref_coords[elig_u], dtype=np.float64) - np.asarray(d.coords[q], dtype=np.float64),
                axis=1,
            )
            nu_q = float(np.exp(-float(wk_norm @ d_qu) / REF_KERNEL_SCALE_M))
            lk_raw = float(np.clip(wk_norm @ (d.ref_labels[elig_u] > 0.5).sum(axis=1), 1.0, 5.0))
        else:
            nu_q = 0.0
            lk_raw = 1.0

        loc_multi = sum(w for c, w in hyp_weights.items() if fs.discretionary_extra(c) >= 1)
        pi_free_q = float(np.clip((nu_q * loc_multi + pi_dist) / (nu_q + 1.0), 1e-4, 0.98))
        logit_pi_free_gap = math.log(pi_free_q / (1.0 - pi_free_q)) - LOGIT_PI_NEUTRAL

        ranked = sorted(avail, key=lambda s: (-float(p_blend[s]), s))
        raw_menu = set(
            _nominate_clean_candidates(
                ranked, inc, exc, fs.shared_edges, d.adj_cozoning, hyp_weights.keys(), beam_b=self.beam_b
            ).keys()
        )

        if self.hard_cnf and d.policy_cnf is not None and d.site_obs_facts is not None:
            feas_menu = {c for c in raw_menu if self._is_cnf_feasible(d, q, c)}
            if not feas_menu:
                for s in ranked:
                    cl_fb = fs.close({s}) or (s,)
                    if self._is_cnf_feasible(d, q, cl_fb):
                        feas_menu.add(cl_fb)
                        break
            menu_set = feas_menu if feas_menu else raw_menu
        else:
            menu_set = raw_menu

        if not menu_set:
            for s in ranked:
                cl_fb = fs.close({s}) or (s,)
                menu_set.add(cl_fb)
                break

        cands = sorted(menu_set, key=lambda c: (len(c), c))
        if not cands:
            return [], np.zeros((0, 8), dtype=np.float64), np.zeros((0, 0), dtype=np.float64), p_net

        m_c = len(cands)
        cand_mat = np.zeros((m_c, s_len), dtype=np.float64)
        hw_vec = np.zeros(m_c, dtype=np.float64)
        free_extra = np.zeros(m_c, dtype=np.float64)
        any_uncov = np.zeros(m_c, dtype=np.float64)
        prox_scale = 0.5 * (1.0 + nu_q)
        for i_c, c in enumerate(cands):
            c_l = list(c)
            cand_mat[i_c, c_l] = 1.0
            hw_vec[i_c] = prox_scale * hyp_weights.get(c, 0.0)
            free_extra[i_c] = float(fs.discretionary_extra(c))
            any_uncov[i_c] = 1.0 if not bool(cov_mask[c_l].all()) else 0.0

        if d.policy_cnf is not None and d.site_obs_facts is not None:
            sat_ok = np.array([1.0 if self._is_cnf_feasible(d, q, c) else 0.0 for c in cands], dtype=np.float64)
            if not (sat_ok.any() and not sat_ok.all()):
                sat_ok = np.zeros(m_c, dtype=np.float64)
        else:
            sat_ok = np.zeros(m_c, dtype=np.float64)

        free = [s for s in avail if s not in inc]
        lo_raw = np.log(p_blend / (1.0 - p_blend))
        lo_vec = lo_raw.copy()
        if free:
            eta_f = lo_raw[free]
            tgt_free = max((1.0 / max(1, len(free))) if inc else 1.0, lk_raw - len(inc))
            sh_lk = solve_shift_for_target_sum(eta_f, tgt_free)
            lo_vec[free] = eta_f + (1.0 - pi_free_q) * sh_lk

        sz_vec = cand_mat.sum(axis=1)
        excl_pairs = (~d.adj_cozoning).astype(np.float64)
        n_excl = 0.5 * np.sum((cand_mat @ excl_pairs) * cand_mat, axis=1)
        eps_c = self.eps_ref * (1.0 + 1.5 * any_uncov)
        log_ref = np.log((hw_vec + eps_c) / self.eps_ref)

        phi = np.column_stack([
            cand_mat @ lo_vec,
            sz_vec,
            -n_excl,
            sat_ok,
            np.zeros(m_c, dtype=np.float64),
            np.zeros(m_c, dtype=np.float64),
            logit_pi_free_gap * free_extra,
            log_ref,
        ])
        inter = cand_mat @ cand_mat.T
        union = sz_vec[:, None] + sz_vec[None, :] - inter
        j_cc = np.divide(inter, union, out=np.zeros_like(inter), where=(union > 0))
        return cands, phi, j_cc, p_net

    def _score_open_menu_ir(
        self, d: DistrictEvidenceIR, q: int, prob_q: np.ndarray, pi_dist: float
    ) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray, np.ndarray]:
        cands, phi, j_cc, p_net = self._prepare_open_menu_ir(d, q, prob_q, pi_dist)
        if not cands:
            return [], np.zeros(0, dtype=np.float64), j_cc, p_net
        w_vec = np.array(
            [
                self.tau_lik,
                -self.tau_lik * self.eta_thresh,
                self.rho_excl,
                self.cnf_weight,
                0.0,
                0.0,
                self.kappa_card,
                self.lam_ref,
            ],
            dtype=np.float64,
        )
        energies = phi @ w_vec
        energies -= float(np.max(energies))
        post_p = np.exp(energies)
        post_p /= float(np.sum(post_p))
        return cands, post_p, j_cc, p_net

    def _decode_single_query(
        self, d: DistrictEvidenceIR, q: int, prob_q: np.ndarray, pi_dist: float
    ) -> tuple[list[int], float, float]:
        fs = d.feasible_spaces[q]
        s_len = len(d.school_ids)
        exc, inc = set(fs.exclude), set(fs.include)
        avail = [s for s in range(s_len) if s not in exc]

        if fs.rule_known and fs.rule_schools:
            ks = set(fs.rule_schools)
            fs_k = FeasibleSpace(include=tuple(sorted(inc | ks)), exclude=tuple(sorted(exc - ks)), shared_edges=fs.shared_edges)
            cur = set(fs_k.close(ks)) or ks
            if self.tau_rc is not None and (not fs.closed_proved) and fs.superset_open and pi_dist >= 0.05:
                ok_q = d.ok_votes[q]
                for s_cand in avail:
                    if s_cand in cur:
                        continue
                    coz_ok = all(d.adj_cozoning[k, s_cand] for k in cur)
                    comb = 0.70 * float(prob_q[s_cand]) + 0.30 * float(ok_q[s_cand])
                    if coz_ok and float(prob_q[s_cand]) >= self.tau_rc and comb >= self.tau_rc:
                        cl = fs_k.close(cur | {s_cand})
                        if cl and self._is_cnf_feasible(d, q, cl):
                            cur = set(cl)
            chosen_rk = sorted(cur)
            if fs.closed_proved and self.p_rule_src >= 1.0 - 1e-9:
                return chosen_rk, 1.0, 1.0
            p_rk = np.clip(prob_q.astype(np.float64), 1e-6, 1.0 - 1e-6)
            for s_ex in exc - set(chosen_rk):
                p_rk[s_ex] = 1e-6
            ej_marg = _exact_bernoulli_expected_jaccard(chosen_rk, p_rk)
            cands_op, post_op, _, _ = self._score_open_menu_ir(d, q, prob_q, pi_dist)
            if cands_op:
                s_pred = set(chosen_rk)
                j_vec = np.array(
                    [len(s_pred & set(c)) / max(1, len(s_pred | set(c))) for c in cands_op],
                    dtype=np.float64,
                )
                ej_menu = float(j_vec @ post_op)
                ej_open = float(np.clip(0.5 * ej_menu + 0.5 * ej_marg, 0.0, 1.0))
            else:
                ej_open = ej_marg
            conf_rk = (
                float(np.clip(self.p_rule_src + (1.0 - self.p_rule_src) * ej_open, 0.0, 1.0))
                if fs.closed_proved
                else ej_open
            )
            return chosen_rk, conf_rk, float(np.mean([p_rk[s] for s in chosen_rk]))

        if not avail:
            fb_s = int(np.argmax(prob_q)) if s_len > 0 else 0
            return [fb_s], 0.0, 0.0

        cands, post_p, j_cc, p_net = self._score_open_menu_ir(d, q, prob_q, pi_dist)
        if not cands:
            top1 = max(avail, key=lambda s: (-float(p_net[s]), -s))
            return [top1], float(p_net[top1]), float(p_net[top1])

        exp_j = j_cc @ post_p
        best_i = int(np.argmax(exp_j))
        chosen = list(cands[best_i])
        return chosen, float(exp_j[best_i]), float(np.mean([p_net[s] for s in chosen]))

    def calibrate(
        self,
        source_districts: Sequence[DistrictEvidenceIR],
        source_outputs: Sequence[ScorerOutput],
        *,
        val_indices: Sequence[np.ndarray] | None = None,
    ) -> "ConstrainedExpectedJaccardDecoder":
        self.pi_src_free_multi = self._estimate_source_regime(source_districts)
        src_priors = [self.estimate_district_pool_prior(d) for d in source_districts]
        self.alpha_sp = 0.0

        cp_tot, cp_ex = 0, 0
        sat_pos_hit, sat_pos_tot = 0, 0
        sat_neg_hit, sat_neg_tot = 0, 0
        train_recs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

        for i_d, (d, out, dp) in enumerate(zip(source_districts, source_outputs, src_priors)):
            assert d.labels is not None
            q_iter = (
                [int(x) for x in val_indices[i_d]]
                if (val_indices is not None and len(val_indices[i_d]) > 0)
                else list(range(len(d.site_ids)))
            )
            g_cnt: collections.Counter[str] = collections.Counter()
            q_valid = []
            for q in q_iter:
                ys = set(np.flatnonzero(d.labels[q] > 0.5).tolist())
                if ys:
                    gk = f"{d.district_id}::{d.groups[q]}"
                    g_cnt[gk] += 1
                    q_valid.append((q, ys, gk))

            for q, ys, gk in q_valid:
                fs = d.feasible_spaces[q]
                if fs.rule_known and fs.rule_schools:
                    if fs.closed_proved:
                        ks = set(fs.rule_schools)
                        fs_k = FeasibleSpace(
                            include=tuple(sorted(set(fs.include) | ks)),
                            exclude=tuple(sorted(set(fs.exclude) - ks)),
                            shared_edges=fs.shared_edges,
                        )
                        cur = set(fs_k.close(ks)) or ks
                        cp_tot += 1
                        if cur == ys:
                            cp_ex += 1
                else:
                    cands_q, phi_q, j_cc_q, _ = self._prepare_open_menu_ir(d, q, out.probs[q], dp)
                    if d.policy_cnf is not None and d.site_obs_facts is not None and len(cands_q) > 0:
                        if np.any(phi_q[:, 3] > 0.0):
                            for c, s_flag in zip(cands_q, phi_q[:, 3]):
                                is_s = float(s_flag) > 0.5
                                if set(c) == ys:
                                    sat_pos_tot += 1
                                    sat_pos_hit += int(is_s)
                                else:
                                    sat_neg_tot += 1
                                    sat_neg_hit += int(is_s)
                    if len(cands_q) > 1:
                        j_gold = np.array([len(set(c) & ys) / max(1, len(set(c) | ys)) for c in cands_q], dtype=np.float64)
                        max_j = float(np.max(j_gold))
                        if max_j > 0.0:
                            if max_j >= 0.999:
                                q_tgt = (j_gold >= 0.999).astype(np.float64)
                                q_tgt /= float(np.sum(q_tgt))
                            else:
                                q_raw = np.exp(6.0 * (j_gold - max_j)) * (j_gold >= max_j - 0.15)
                                q_tgt = q_raw / float(np.sum(q_raw))
                            train_recs.append((phi_q, j_cc_q, j_gold, q_tgt, 1.0 / g_cnt[gk]))

        self.p_rule_src = float((cp_ex + 1.0) / (cp_tot + 2.0)) if cp_tot > 0 else 1.0
        p_sat_pos = (sat_pos_hit + 1.0) / (sat_pos_tot + 2.0)
        p_sat_neg = (sat_neg_hit + 1.0) / (sat_neg_tot + 2.0)
        w_cnf_emp = round(float(np.clip(math.log(p_sat_pos / max(p_sat_neg, 1e-12)), 0.0, 1.0)), 6)

        w_hat = _solve_learned_energy_lbfgs(train_recs, w_cnf_emp, l2_reg=0.10, allow_neighbor_ref=True)
        self.tau_lik = float(w_hat[0])
        self.eta_thresh = -float(w_hat[1]) / max(self.tau_lik, 1e-9)
        self.rho_excl = float(w_hat[2])
        self.cnf_weight = float(w_hat[3])
        self.kappa_card = float(w_hat[6])
        self.lam_ref = float(w_hat[7])
        return self

    def decode(self, target_district: DistrictEvidenceIR, scorer_output: ScorerOutput) -> SetDecisionResult:
        pi_dist = self.estimate_district_pool_prior(target_district)
        sch_ids = target_district.school_ids
        preds_sids, ej_confs, mg_confs = [], [], []
        violations, empties = 0, 0

        for q in range(len(target_district.site_ids)):
            idxs, ej_c, mg_c = self._decode_single_query(target_district, q, scorer_output.probs[q], pi_dist)
            fs = target_district.feasible_spaces[q]
            p_set = set(idxs)
            if not p_set:
                empties += 1
                violations += 1
            else:
                if (p_set & set(fs.exclude)) or not (set(fs.include) <= p_set):
                    violations += 1
                for a, b in fs.shared_edges:
                    if a in p_set and b not in set(fs.exclude) and b not in p_set:
                        violations += 1
                if self.hard_cnf and not self._is_cnf_feasible(target_district, q, p_set):
                    violations += 1
            preds_sids.append([sch_ids[i] for i in idxs])
            ej_confs.append(ej_c)
            mg_confs.append(mg_c)

        return SetDecisionResult(
            district_id=target_district.district_id,
            site_ids=list(target_district.site_ids),
            groups=[str(g) for g in target_district.groups],
            predicted_school_ids=preds_sids,
            expected_jaccard_conf=np.asarray(ej_confs, dtype=np.float32),
            marginal_prob_conf=np.asarray(mg_confs, dtype=np.float32),
            pi_dist_free_multi=pi_dist,
            policy_violations=violations,
            empty_predictions=empties,
            diagnostics={
                "beam_b": self.beam_b,
                "tau_lik": self.tau_lik,
                "eta_thresh": self.eta_thresh,
                "rho_excl": self.rho_excl,
                "kappa_card": self.kappa_card,
                "alpha_sp": self.alpha_sp,
                "lam_ref": self.lam_ref,
                "cnf_weight": self.cnf_weight,
                "hard_cnf": self.hard_cnf,
                "void_cutoff_m": self.void_cutoff_m,
                "p_rule_src": self.p_rule_src,
                "pi_src_free_multi": self.pi_src_free_multi,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "city_regime": self.city_regime,
            "beam_b": self.beam_b,
            "tau_lik": self.tau_lik,
            "eta_thresh": self.eta_thresh,
            "rho_excl": self.rho_excl,
            "kappa_card": self.kappa_card,
            "alpha_sp": self.alpha_sp,
            "lam_ref": self.lam_ref,
            "tau_rc": self.tau_rc,
            "eps_ref": self.eps_ref,
            "cnf_weight": self.cnf_weight,
            "hard_cnf": self.hard_cnf,
            "void_cutoff_m": self.void_cutoff_m,
            "p_rule_src": self.p_rule_src,
            "pi_src_free_multi": self.pi_src_free_multi,
        }

    def load_dict(self, cfg: dict[str, Any]) -> "ConstrainedExpectedJaccardDecoder":
        self.city_regime = cfg.get("city_regime")
        self.beam_b = int(cfg.get("beam_b", DEFAULT_BEAM_B))
        self.tau_lik = float(cfg["tau_lik"])
        self.eta_thresh = float(cfg["eta_thresh"])
        self.rho_excl = float(cfg["rho_excl"])
        self.kappa_card = float(cfg["kappa_card"])
        self.alpha_sp = float(cfg["alpha_sp"])
        self.lam_ref = float(cfg["lam_ref"])
        self.tau_rc = cfg.get("tau_rc")
        self.eps_ref = float(cfg["eps_ref"])
        self.cnf_weight = float(cfg.get("cnf_weight", 0.0))
        self.hard_cnf = bool(cfg.get("hard_cnf", True))
        self.void_cutoff_m = float(cfg.get("void_cutoff_m", SPARSE_VOID_CUTOFF_M))
        self.p_rule_src = float(cfg.get("p_rule_src", 1.0))
        self.pi_src_free_multi = float(cfg["pi_src_free_multi"])
        return self


__all__ = [
    "CLEAN_DISCRETE_MENU",
    "COMM_GRID",
    "ConstrainedExpectedJaccardDecoder",
    "DEFAULT_BEAM_B",
    "EXACT_PUBLIC_NAMED_HIT_MIN",
    "LEAN_DISCRETE_MENU",
    "LEARNED_ENERGY_FEATURE_NAMES",
    "REF_KERNEL_SCALE_M",
    "SPARSE_VOID_CUTOFF_M",
    "_calibrate_single_channel_regime",
    "_finalize_comm_prior_once",
    "_nominate_clean_candidates",
    "_prepare_pace_hard_pack_copy",
    "_select_best_w",
    "_solve_learned_energy_lbfgs",
    "calibrate_auto_only_standalone",
    "calibrate_both_known_and_auto_standalone",
    "calibrate_pace_hard_decoder",
    "decode_pace_clean_item",
    "decode_pace_clean_target",
    "decode_target_unified",
    "prepare_pace_clean_item",
    "reconcile_packs_with_bundles",
    "reconcile_public_named_exclusions",
    "score_pace_clean_item",
]
