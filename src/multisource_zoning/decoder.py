"""Module 03: Source-Adaptive Constrained Expected-Jaccard Set Decoder (`decoder.py`).

Provides:
1. `calibrate_both_known_and_auto_standalone` + `decode_target_unified`:
   Exact V1.3 12-fold source-adaptive decoder calibrating BOTH zero-declaration `AutoRegime`
   (primary default) and optional `KnownRegime` without cross-arm weight borrowing.
2. `ConstrainedExpectedJaccardDecoder`:
   Clean `DistrictEvidenceIR` decoder for custom cities/districts via `PolicySpatialPipeline`.
"""
from __future__ import annotations

import collections
import math
from typing import Any, Iterable, Sequence

import numpy as np

from . import decoder_core as DEC
from .decoder_constraints import PACE_PARETO_DISC_MIN_GAIN, PACE_TAU_RC_GRID
from .schemas import DistrictEvidenceIR, FeasibleSpace, ScorerOutput, SetDecisionResult

decode_target_unified = DEC.decode_target_unified

LEAN_DISCRETE_MENU: tuple[tuple, ...] = tuple(
    cfg for cfg in DEC.UNIFIED_DISCRETE_SCORER_GRID if not cfg[0].startswith(("S2_", "S3_", "S4_", "S5_", "S6_"))
)
COMM_GRID: tuple[float, ...] = (0.0, 0.35, 0.55, 0.70)


def _calibrate_single_channel_regime(
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    target_pack: dict[str, Any],
    *,
    ablation_regime: str | None,
    ref_k: int = DEC.DEFAULT_REF_K,
) -> dict[str, Any]:
    src_regime = DEC.compute_source_empirical_regime_stats(packs_by_sd, src_sup_by_sd, sources)
    dist_priors_src = {sd: DEC.compute_district_pool_regime_prior(packs_by_sd[sd], src_regime) for sd in sources}
    dist_prior_tgt = DEC.compute_district_pool_regime_prior(target_pack, src_regime)

    disc_grid = LEAN_DISCRETE_MENU[3:] if ablation_regime == "uncalibrated_multi" else LEAN_DISCRETE_MENU
    base_dummy = {"tau_lik": 0.85, "eta_thresh": -0.30, "rho_excl": 2.0, "kappa_card": 1.0}

    unk_by_alpha: dict[float, dict[tuple[str, int], tuple[dict[str, Any], np.ndarray | None]]] = {
        al: {} for al in DEC.ALPHA_SP_GRID
    }
    for al in DEC.ALPHA_SP_GRID:
        u_map = unk_by_alpha[al]
        for sd in sources:
            pk = packs_by_sd[sd]
            sup = src_sup_by_sd[sd]
            dp = dist_priors_src[sd]
            va_idx = sup["va_idx"]
            mlg = sup["mean_lg"]
            mat = sup.get("mean_at")
            mp_ovr = sup.get("mean_p")
            scope_set = sup.get("scope_set")
            for ri, q in enumerate(va_idx):
                q = int(q)
                ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
                ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
                if not ys:
                    continue
                rr = pk["rule_records"][q]
                if rr["rule_known"] and rr["rule_school_ids"]:
                    continue
                at_q = mat[ri] if mat is not None else None
                p_ovr_q = mp_ovr[ri] if mp_ovr is not None else None
                it = DEC._prepare_item_core(
                    pk, mlg[ri], at_q, q, dp,
                    alpha_sp=al, ref_k=ref_k, cozoning_prop_cfg=None,
                    precomputed_p_net=p_ovr_q, ablation_regime=ablation_regime,
                )
                if not it["known"]:
                    jt_list = []
                    for c in it["cand_list"]:
                        c_m = (set(c) & scope_set) if scope_set is not None else set(c)
                        u_m = len(c_m | ys)
                        jt_list.append(len(c_m & ys) / u_m if u_m > 0 else 0.0)
                    jt = np.array(jt_list, dtype=np.float64)
                else:
                    jt = None
                u_map[(sd, ri)] = (it, jt)

    has_open_rk = any(
        bool(rr["rule_known"] and rr["rule_school_ids"] and not rr.get("complete_proved", False) and rr.get("superset_open", False))
        for sd in sources
        for rr in packs_by_sd[sd]["rule_records"]
    )
    chosen_tau_rc: float | None = None
    allow_open_multi = (
        ablation_regime == "uncalibrated_multi"
        or (ablation_regime != "forced_single" and float(src_regime["pi_src_free_multi"]) >= 0.05)
    )
    if allow_open_multi and has_open_rk:
        def _eval_tau_rc(trc: float | None) -> dict[str, Any]:
            pm: dict[tuple[str, int], set[int]] = {}
            u015 = unk_by_alpha[0.15]
            for sd in sources:
                pk = packs_by_sd[sd]
                sup = src_sup_by_sd[sd]
                dp = dist_priors_src[sd]
                mlg = sup["mean_lg"]
                mat = sup.get("mean_at")
                mp_ovr = sup.get("mean_p")
                for ri, q in enumerate(sup["va_idx"]):
                    q = int(q)
                    rr = pk["rule_records"][q]
                    if rr["rule_known"] and rr["rule_school_ids"]:
                        at_q = mat[ri] if mat is not None else None
                        p_ovr_q = mp_ovr[ri] if mp_ovr is not None else None
                        pm[(sd, ri)] = set(
                            DEC.complete_rule_known_superset_canonical(
                                pk, mlg[ri], at_q, q, dp, tau_rc=trc, ref_k=ref_k, precomputed_p_net=p_ovr_q,
                            )
                        )
                    elif (sd, ri) in u015:
                        pm[(sd, ri)] = set(DEC.decode_canonical_item(u015[(sd, ri)][0], base_dummy, disc_grid[0], None))
                    else:
                        pm[(sd, ri)] = set()
            return DEC._score_pred_map_on_sources(packs_by_sd, src_sup_by_sd, sources, pm)

        ev_off = _eval_tau_rc(None)
        best_tau_rank = (round(ev_off["jaccard"], 6), round(ev_off["exact"], 6))
        for trc_cand in (0.75, 0.70):
            ev_on = _eval_tau_rc(trc_cand)
            rk_on = (round(ev_on["jaccard"], 6), round(ev_on["exact"], 6))
            if ev_on["exact"] >= ev_off["exact"] - 1e-9 and ev_on["jaccard"] > ev_off["jaccard"] + 1e-7 and rk_on > best_tau_rank:
                best_tau_rank = rk_on
                chosen_tau_rc = trc_cand

    def build_nat_cache(alpha_val: float) -> dict[str, list]:
        out_sd: dict[str, list] = {}
        u_map = unk_by_alpha[alpha_val]
        for sd in sources:
            pk = packs_by_sd[sd]
            sup = src_sup_by_sd[sd]
            dp = dist_priors_src[sd]
            va_idx = sup["va_idx"]
            mlg = sup["mean_lg"]
            mat = sup.get("mean_at")
            mp_ovr = sup.get("mean_p")
            scope_set = sup.get("scope_set")
            grp_cnt = collections.Counter(str(pk["groups"][int(q)]) for q in va_idx)

            s_list = []
            for ri, q in enumerate(va_idx):
                q = int(q)
                ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
                ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
                if not ys:
                    continue
                gk = f"{sd}::{pk['groups'][q]}"
                gw = 1.0 / grp_cnt[str(pk["groups"][q])]
                rr = pk["rule_records"][q]
                if rr["rule_known"] and rr["rule_school_ids"]:
                    at_q = mat[ri] if mat is not None else None
                    p_ovr_q = mp_ovr[ri] if mp_ovr is not None else None
                    rk_pred = set(
                        DEC.complete_rule_known_superset_canonical(
                            pk, mlg[ri], at_q, q, dp,
                            tau_rc=chosen_tau_rc, ref_k=ref_k, precomputed_p_net=p_ovr_q,
                        )
                    )
                    s_list.append(({"known": True, "known_set": sorted(rk_pred)}, None, gw, ys, gk, scope_set, ri))
                else:
                    it, jt = u_map[(sd, ri)]
                    s_list.append((it, jt, gw, ys, gk, scope_set, ri))
            out_sd[sd] = s_list
        return out_sd

    def eval_cached_records(recs: list, bcfg: dict[str, float], dcfg: tuple) -> tuple[float, float, float]:
        by_g = collections.defaultdict(list)
        for it, _, _, ys, gk, scope_set, _ in recs:
            pr_raw = set(DEC.decode_canonical_item(it, bcfg, dcfg, None))
            pr = (pr_raw & scope_set) if scope_set is not None else pr_raw
            if not pr:
                by_g[gk].append((0.0, 0.0, 0.0))
            else:
                inter = len(pr & ys)
                by_g[gk].append((inter / len(pr | ys), 1.0 if pr == ys else 0.0, inter / len(pr) + inter / len(ys)))
        arr = np.array([np.mean(v, axis=0) for v in by_g.values()], dtype=np.float64)
        m = arr.mean(axis=0)
        return float(m[0]), float(m[1]), float(m[2])

    anchor_candidates = [d for d in disc_grid if d[0] in ("M0_PureMarginal", "S0_BasePool_AdapOnly")]
    best_alpha = 0.15
    best_anchor_disc = anchor_candidates[0]
    best_anchor_key = None
    nat_cache_by_alpha: dict[float, dict[str, list]] = {}

    for al in DEC.ALPHA_SP_GRID:
        nat_al = build_nat_cache(al)
        nat_cache_by_alpha[al] = nat_al
        flat_al = [r for sd in sources for r in nat_al[sd]]
        for anc_d in anchor_candidates:
            mj, mex, mpr = eval_cached_records(flat_al, base_dummy, anc_d)
            key_a = (round(mj, 6), round(mex, 6), round(mpr, 6))
            if best_anchor_key is None or key_a > best_anchor_key:
                best_anchor_key = key_a
                best_alpha = al
                best_anchor_disc = anc_d

    nat_by_sd = nat_cache_by_alpha[best_alpha]
    all_nat = [r for sd in sources for r in nat_by_sd[sd]]

    kap_grid = DEC.KAPPA_CARD_GRID if ablation_regime is None else (0.0,)
    best_base_cfg = {"tau_lik": 0.85, "eta_thresh": -0.30, "rho_excl": 2.0, "kappa_card": kap_grid[0]}
    best_b_key = None
    for tl, et, re_v in DEC.BASE_LIK_GRID:
        for kp in kap_grid:
            b_cand = {"tau_lik": tl, "eta_thresh": et, "rho_excl": re_v, "kappa_card": kp}
            mj, mex, mpr = eval_cached_records(all_nat, b_cand, best_anchor_disc)
            k_tup = (round(mj, 6), round(mex, 6), round(mpr, 6))
            if best_b_key is None or k_tup > best_b_key:
                best_b_key = k_tup
                best_base_cfg = b_cand

    anc_j, anc_ex, anc_pr = eval_cached_records(all_nat, best_base_cfg, best_anchor_disc)
    best_disc = best_anchor_disc
    best_disc_key = (anc_j, anc_ex, anc_pr)
    for dcfg in disc_grid:
        mj, mex, mpr = eval_cached_records(all_nat, best_base_cfg, dcfg)
        if dcfg[0] != best_anchor_disc[0]:
            if mex < anc_ex - 1e-9 or mj < anc_j + DEC.PARETO_DISC_MIN_GAIN - 1e-9:
                continue
        if (mj, mex, mpr) > best_disc_key:
            best_disc_key = (mj, mex, mpr)
            best_disc = dcfg

    preds_c0: dict[tuple[str, int], set[int]] = {
        (sd, ri): set() for sd in sources for ri in range(len(src_sup_by_sd[sd]["va_idx"]))
    }
    for sd in sources:
        for it, _, _, _, _, _, ri in nat_by_sd[sd]:
            preds_c0[(sd, ri)] = set(DEC.decode_canonical_item(it, best_base_cfg, best_disc, None))

    final_src_metrics = DEC._score_pred_map_on_sources(packs_by_sd, src_sup_by_sd, sources, preds_c0)
    return {
        "ablation_regime": ablation_regime,
        "ref_k": int(ref_k),
        "alpha_sp": best_alpha,
        "base_cfg": best_base_cfg,
        "disc_cfg": best_disc,
        "theta": None,
        "selected_theta_l2": "disabled_lean_decoder",
        "tau_rc": chosen_tau_rc,
        "cozoning_prop_cfg": None,
        "comm_prior_weight": 0.0,
        "source_regime": src_regime,
        "source_dist_priors": dist_priors_src,
        "target_pool_regime": dist_prior_tgt,
        "source_val_metrics": final_src_metrics,
        "_preds_c0": preds_c0,
    }


def _finalize_comm_prior_once(
    ps_or_ph_map: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    cal: dict[str, Any],
) -> dict[str, Any]:
    cal = dict(cal)
    preds_c0 = cal.pop("_preds_c0", None)
    ablation_regime = cal["ablation_regime"]
    src_regime = cal["source_regime"]
    allow_open_multi = (
        ablation_regime == "uncalibrated_multi"
        or (ablation_regime != "forced_single" and float(src_regime["pi_src_free_multi"]) >= 0.05)
    )
    if not allow_open_multi:
        return cal

    chosen_comm_w = DEC._select_comm_prior_weight_on_3_sources(
        {sd: ps_or_ph_map[sd] for sd in sources},
        src_sup_by_sd,
        cal["source_dist_priors"],
        sources,
        src_regime,
        alpha_sp=cal["alpha_sp"],
        base_cfg=cal["base_cfg"],
        disc_cfg=cal["disc_cfg"],
        theta=None,
        tau_rc=cal["tau_rc"],
        cozoning_prop_cfg=None,
        ref_k=cal["ref_k"],
        ablation_regime=ablation_regime,
        base_preds_w0=preds_c0,
        comm_grid=COMM_GRID,
    )

    cal["comm_prior_weight"] = float(chosen_comm_w)
    if chosen_comm_w > 1e-8 and preds_c0 is not None:
        preds_final = dict(preds_c0)
        for sd in sources:
            pk = ps_or_ph_map[sd]
            sup = src_sup_by_sd[sd]
            dp = cal["source_dist_priors"][sd]
            for ri, q in enumerate(sup["va_idx"]):
                q = int(q)
                if DEC.check_zerosingle_comm_route(pk, q, dp, chosen_comm_w, ablation_regime=ablation_regime):
                    at_q = sup["mean_at"][ri] if sup.get("mean_at") is not None else None
                    p_ovr_q = sup["mean_p"][ri] if sup.get("mean_p") is not None else None
                    pr_l, _, _ = DEC._decode_site_indices_internal(
                        pk, sup["mean_lg"][ri], at_q, p_ovr_q, q, dp,
                        alpha_sp=cal["alpha_sp"], base_cfg=cal["base_cfg"], disc_cfg=cal["disc_cfg"],
                        theta=None, tau_rc=cal["tau_rc"], cozoning_prop_cfg=None,
                        comm_prior_weight=chosen_comm_w, ref_k=cal["ref_k"], ablation_regime=ablation_regime,
                    )
                    preds_final[(sd, ri)] = set(pr_l)
        cal["source_val_metrics"] = DEC._score_pred_map_on_sources(ps_or_ph_map, src_sup_by_sd, sources, preds_final)
    return cal


def _select_best_w(
    eval_by_w: dict[tuple[float, float], tuple[dict[str, Any], dict[str, Any]]],
    anchor_weights: tuple[float, float],
) -> tuple[tuple[float, float], dict[str, Any], dict[str, Any]]:
    anc_key = anchor_weights if anchor_weights in eval_by_w else next(iter(eval_by_w.keys()))
    best_tgt_pk, best_cal = eval_by_w[anc_key]
    best_w = anc_key
    anc_m = best_cal["source_val_metrics"]
    best_rank = (round(anc_m["jaccard"], 6), round(anc_m["exact"], 6))

    for w_pair, (tgt_pk_w, cal_w) in eval_by_w.items():
        mw = cal_w["source_val_metrics"]
        if mw["exact"] < anc_m["exact"] - 1e-9:
            continue
        rk = (round(mw["jaccard"], 6), round(mw["exact"], 6))
        if rk > best_rank and mw["jaccard"] > anc_m["jaccard"] + 0.00015:
            best_rank = rk
            best_w = w_pair
            best_tgt_pk = tgt_pk_w
            best_cal = cal_w
    return best_w, best_tgt_pk, best_cal


def calibrate_both_known_and_auto_standalone(
    g2_grid_packs: dict[tuple[float, float], tuple[dict[str, dict], dict[str, dict]]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
    *,
    city_regime: str,
    anchor_weights: tuple[float, float] = (0.75, 0.25),
    ref_k: int = DEC.DEFAULT_REF_K,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    assert city_regime in ("multi", "single")
    reg_cands: tuple[str | None, ...] = ("uncalibrated_multi", None) if city_regime == "multi" else ("forced_single", None)

    known_by_w: dict[tuple[float, float], tuple[dict[str, Any], dict[str, Any]]] = {}
    auto_by_w: dict[tuple[float, float], tuple[dict[str, Any], dict[str, Any]]] = {}

    for w_pair, (ps_map, ph_map) in g2_grid_packs.items():
        same_channel = all(ps_map[d] is ph_map[d] for d in [*sources, target])
        cands: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for reg_cand in reg_cands:
            c_s = _calibrate_single_channel_regime(
                {sd: ps_map[sd] for sd in sources},
                src_sup_by_sd, sources, ps_map[target],
                ablation_regime=reg_cand, ref_k=ref_k,
            )
            c_s["chosen_policy_channel"] = "hard" if same_channel else "soft"
            cands.append(("soft", ps_map[target], c_s))
            if not same_channel:
                c_h = _calibrate_single_channel_regime(
                    {sd: ph_map[sd] for sd in sources},
                    src_sup_by_sd, sources, ph_map[target],
                    ablation_regime=reg_cand, ref_k=ref_k,
                )
                c_h["chosen_policy_channel"] = "hard"
                cands.append(("hard", ph_map[target], c_h))

        def _pick(sub: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> tuple[dict[str, Any], dict[str, Any]]:
            bt, bc, bk = None, None, None
            for ch_n, tpk, cal in sub:
                m = cal["source_val_metrics"]
                rk = (
                    round(m["jaccard"], 6),
                    round(m["exact"], 6),
                    round(m["pr_sum"], 6),
                    1 if ch_n == "hard" else 0,
                    1 if cal["ablation_regime"] is None else 0,
                )
                if bk is None or rk > bk:
                    bk = rk
                    bt = tpk
                    bc = dict(cal)
            assert bt is not None and bc is not None
            return bt, bc

        known_by_w[w_pair] = _pick(cands)
        auto_by_w[w_pair] = _pick([it for it in cands if it[2]["ablation_regime"] is None])

    kw, k_tpk, k_cal = _select_best_w(known_by_w, anchor_weights)
    k_ps, k_ph = g2_grid_packs[kw]
    k_src_map = k_ph if k_cal["chosen_policy_channel"] == "hard" else k_ps
    k_cal = _finalize_comm_prior_once(k_src_map, src_sup_by_sd, sources, k_cal)
    k_cal["selected_pubref_weights"] = [float(kw[0]), float(kw[1])]
    k_cal["declared_city_regime"] = city_regime

    aw, a_tpk, a_cal = _select_best_w(auto_by_w, anchor_weights)
    a_ps, a_ph = g2_grid_packs[aw]
    a_src_map = a_ph if a_cal["chosen_policy_channel"] == "hard" else a_ps
    a_cal = _finalize_comm_prior_once(a_src_map, src_sup_by_sd, sources, a_cal)
    a_cal["selected_pubref_weights"] = [float(aw[0]), float(aw[1])]
    a_cal["declared_city_regime"] = "auto_zero_decl"

    return k_tpk, k_cal, a_tpk, a_cal


def calibrate_auto_only_standalone(
    g2_grid_packs: dict[tuple[float, float], tuple[dict[str, dict], dict[str, dict]]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
    *,
    anchor_weights: tuple[float, float] = (0.75, 0.25),
    ref_k: int = DEC.DEFAULT_REF_K,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calibrate ONLY the zero-declaration `AutoRegime` (`ablation_regime=None`) decoder on 3 sources."""
    auto_by_w: dict[tuple[float, float], tuple[dict[str, Any], dict[str, Any]]] = {}
    for w_pair, (ps_map, ph_map) in g2_grid_packs.items():
        same_channel = all(ps_map[d] is ph_map[d] for d in [*sources, target])
        cands: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        c_s = _calibrate_single_channel_regime(
            {sd: ps_map[sd] for sd in sources}, src_sup_by_sd, sources, ps_map[target],
            ablation_regime=None, ref_k=ref_k,
        )
        c_s["chosen_policy_channel"] = "hard" if same_channel else "soft"
        cands.append(("soft", ps_map[target], c_s))
        if not same_channel:
            c_h = _calibrate_single_channel_regime(
                {sd: ph_map[sd] for sd in sources}, src_sup_by_sd, sources, ph_map[target],
                ablation_regime=None, ref_k=ref_k,
            )
            c_h["chosen_policy_channel"] = "hard"
            cands.append(("hard", ph_map[target], c_h))

        bt, bc, bk = None, None, None
        for ch_n, tpk, cal in cands:
            m = cal["source_val_metrics"]
            rk = (round(m["jaccard"], 6), round(m["exact"], 6), round(m["pr_sum"], 6), 1 if ch_n == "hard" else 0)
            if bk is None or rk > bk:
                bk, bt, bc = rk, tpk, dict(cal)
        assert bt is not None and bc is not None
        auto_by_w[w_pair] = (bt, bc)

    aw, a_tpk, a_cal = _select_best_w(auto_by_w, anchor_weights)
    a_ps, a_ph = g2_grid_packs[aw]
    a_src_map = a_ph if a_cal["chosen_policy_channel"] == "hard" else a_ps
    a_cal = _finalize_comm_prior_once(a_src_map, src_sup_by_sd, sources, a_cal)
    a_cal["selected_pubref_weights"] = [float(aw[0]), float(aw[1])]
    a_cal["declared_city_regime"] = "auto_zero_decl"
    return a_tpk, a_cal


def _prepare_pace_hard_pack_copy(u_pack: dict[str, Any], extra_cozone_pairs: Any = None) -> dict[str, Any]:
    """Attach optional public co-zoning pairs and clear stale `>1850m` community votes on `no_close` queries."""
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


def calibrate_pace_hard_decoder(
    ph_map: dict[str, dict[str, Any]] | tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
    *,
    extra_cozone_by_d: dict[str, Any] | None = None,
    ref_k: int = DEC.DEFAULT_REF_K,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Streamlined `PACE-Zone` Module-03 calibrator on locked `hard` policy channel & `alpha_sp=0.0`.

    Fixes:
    1. Locks `chosen_policy_channel = "hard"` (eliminating `soft` vs `hard` channel-flip bug).
    2. Fixes `alpha_sp = 0.0` (3x faster calibration without dead `ALPHA_SP_GRID` sweep).
    3. Calibrates `tau_rc` over `(0.45, 0.55, 0.65, 0.75)` on source-validation Jaccard gain (`> +0.0002`).
    4. Stabilizes discrete scorer selection against `<0.5`-group source-val noise and breaks `tau_lik`
       ties using validation Expected-Jaccard Brier calibration error `mean((conf_ej - actual_j)^2)`.
    5. Propagates optional `extra_cozone_by_d` (`_public_cozone_pairs`) into source & target packs.
    """
    if isinstance(ph_map, tuple) and len(ph_map) == 2:
        ph_map = ph_map[1]

    packs_hard: dict[str, dict[str, Any]] = {}
    for d in [*sources, target]:
        pk_in = ph_map[d]
        extra_d = extra_cozone_by_d.get(d) if extra_cozone_by_d is not None else pk_in.get("_public_cozone_pairs")
        packs_hard[d] = _prepare_pace_hard_pack_copy(pk_in, extra_d)

    packs_src = {sd: packs_hard[sd] for sd in sources}
    target_pack = packs_hard[target]

    src_regime = DEC.compute_source_empirical_regime_stats(packs_src, src_sup_by_sd, sources)
    dist_priors_src = {sd: DEC.compute_district_pool_regime_prior(packs_src[sd], src_regime) for sd in sources}
    dist_prior_tgt = DEC.compute_district_pool_regime_prior(target_pack, src_regime)

    pi_src_multi = float(src_regime["pi_src_free_multi"])
    disc_grid = (
        tuple(d for d in LEAN_DISCRETE_MENU if not d[0].startswith("S"))
        if pi_src_multi < 0.02
        else LEAN_DISCRETE_MENU
    )
    base_dummy = {"tau_lik": 0.85, "eta_thresh": -0.30, "rho_excl": 2.0, "kappa_card": 1.0}
    fixed_alpha_sp = 0.0

    unk_map: dict[tuple[str, int], tuple[dict[str, Any], np.ndarray | None]] = {}
    for sd in sources:
        pk = packs_src[sd]
        sup = src_sup_by_sd[sd]
        dp = dist_priors_src[sd]
        va_idx = sup["va_idx"]
        mlg = sup["mean_lg"]
        mat = sup.get("mean_at")
        mp_ovr = sup.get("mean_p")
        scope_set = sup.get("scope_set")
        for ri, q in enumerate(va_idx):
            q = int(q)
            ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
            ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
            if not ys:
                continue
            rr = pk["rule_records"][q]
            if rr["rule_known"] and rr["rule_school_ids"]:
                continue
            at_q = mat[ri] if mat is not None else None
            p_ovr_q = mp_ovr[ri] if mp_ovr is not None else None
            it = DEC._prepare_item_core(
                pk, mlg[ri], at_q, q, dp,
                alpha_sp=fixed_alpha_sp, ref_k=ref_k, cozoning_prop_cfg=None,
                precomputed_p_net=p_ovr_q, ablation_regime=None,
            )
            if not it["known"]:
                jt_list = []
                for c in it["cand_list"]:
                    c_m = (set(c) & scope_set) if scope_set is not None else set(c)
                    u_m = len(c_m | ys)
                    jt_list.append(len(c_m & ys) / u_m if u_m > 0 else 0.0)
                jt = np.array(jt_list, dtype=np.float64)
            else:
                jt = None
            unk_map[(sd, ri)] = (it, jt)

    has_open_rk = any(
        bool(rr["rule_known"] and rr["rule_school_ids"] and not rr.get("complete_proved", False) and rr.get("superset_open", False))
        for sd in sources
        for rr in packs_src[sd]["rule_records"]
    )
    chosen_tau_rc: float | None = None
    allow_open_multi = float(src_regime["pi_src_free_multi"]) >= 0.05
    if allow_open_multi and has_open_rk:
        unk_base_preds: dict[tuple[str, int], set[int]] = {}
        rk_queries_va: list[tuple[str, int, int]] = []
        for sd in sources:
            pk = packs_src[sd]
            sup = src_sup_by_sd[sd]
            for ri, q in enumerate(sup["va_idx"]):
                q_i = int(q)
                rr = pk["rule_records"][q_i]
                if rr["rule_known"] and rr["rule_school_ids"]:
                    rk_queries_va.append((sd, ri, q_i))
                elif (sd, ri) in unk_map:
                    unk_base_preds[(sd, ri)] = set(DEC.decode_canonical_item(unk_map[(sd, ri)][0], base_dummy, disc_grid[0], None))
                else:
                    unk_base_preds[(sd, ri)] = set()

        def _eval_tau_rc(trc: float | None) -> dict[str, Any]:
            pm = dict(unk_base_preds)
            for sd, ri, q_i in rk_queries_va:
                pk = packs_src[sd]
                sup = src_sup_by_sd[sd]
                dp = dist_priors_src[sd]
                mlg = sup["mean_lg"]
                mat = sup.get("mean_at")
                mp_ovr = sup.get("mean_p")
                at_q = mat[ri] if mat is not None else None
                p_ovr_q = mp_ovr[ri] if mp_ovr is not None else None
                pm[(sd, ri)] = set(
                    DEC.complete_rule_known_superset_canonical(
                        pk, mlg[ri], at_q, q_i, dp, tau_rc=trc, ref_k=ref_k, precomputed_p_net=p_ovr_q,
                    )
                )
            return DEC._score_pred_map_on_sources(packs_src, src_sup_by_sd, sources, pm)

        ev_off = _eval_tau_rc(None)
        best_tau_rank = (round(ev_off["jaccard"], 6), round(ev_off["exact"], 6), round(ev_off["pr_sum"], 6))
        for trc_cand in PACE_TAU_RC_GRID:
            ev_on = _eval_tau_rc(trc_cand)
            rk_on = (round(ev_on["jaccard"], 6), round(ev_on["exact"], 6), round(ev_on["pr_sum"], 6))
            if (
                ev_on["jaccard"] > ev_off["jaccard"] + 0.0002
                and ev_on["exact"] >= ev_off["exact"] - 0.005 - 1e-9
                and rk_on > best_tau_rank
            ):
                best_tau_rank = rk_on
                chosen_tau_rc = trc_cand

    nat_by_sd: dict[str, list] = {}
    for sd in sources:
        pk = packs_src[sd]
        sup = src_sup_by_sd[sd]
        dp = dist_priors_src[sd]
        va_idx = sup["va_idx"]
        mlg = sup["mean_lg"]
        mat = sup.get("mean_at")
        mp_ovr = sup.get("mean_p")
        scope_set = sup.get("scope_set")
        grp_cnt = collections.Counter(str(pk["groups"][int(q)]) for q in va_idx)

        s_list = []
        for ri, q in enumerate(va_idx):
            q = int(q)
            ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
            ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
            if not ys:
                continue
            gk = f"{sd}::{pk['groups'][q]}"
            gw = 1.0 / grp_cnt[str(pk["groups"][q])]
            rr = pk["rule_records"][q]
            if rr["rule_known"] and rr["rule_school_ids"]:
                at_q = mat[ri] if mat is not None else None
                p_ovr_q = mp_ovr[ri] if mp_ovr is not None else None
                rk_pred = set(
                    DEC.complete_rule_known_superset_canonical(
                        pk, mlg[ri], at_q, q, dp,
                        tau_rc=chosen_tau_rc, ref_k=ref_k, precomputed_p_net=p_ovr_q,
                    )
                )
                s_list.append(({"known": True, "known_set": sorted(rk_pred)}, None, gw, ys, gk, scope_set, ri))
            else:
                it, jt = unk_map[(sd, ri)]
                s_list.append((it, jt, gw, ys, gk, scope_set, ri))
        nat_by_sd[sd] = s_list

    all_nat = [r for sd in sources for r in nat_by_sd[sd]]

    def eval_cached_records_with_brier(
        recs: list, bcfg: dict[str, float], dcfg: tuple
    ) -> tuple[float, float, float, float, int]:
        by_g = collections.defaultdict(list)
        brier_sq_sum = 0.0
        n_recs = 0
        for it, _, _, ys, gk, scope_set, _ in recs:
            pr_list, conf_ej = DEC.decode_canonical_item(it, bcfg, dcfg, None, return_confidence=True)
            pr_raw = set(pr_list)
            pr = (pr_raw & scope_set) if scope_set is not None else pr_raw
            if not pr:
                actual_j = 0.0
                by_g[gk].append((0.0, 0.0, 0.0))
            else:
                inter = len(pr & ys)
                actual_j = inter / len(pr | ys)
                by_g[gk].append((actual_j, 1.0 if pr == ys else 0.0, inter / len(pr) + inter / len(ys)))
            brier_sq_sum += (float(conf_ej) - actual_j) ** 2
            n_recs += 1
        arr = np.array([np.mean(v, axis=0) for v in by_g.values()], dtype=np.float64)
        m = arr.mean(axis=0)
        mean_brier = brier_sq_sum / max(1, n_recs)
        return float(m[0]), float(m[1]), float(m[2]), float(mean_brier), len(by_g)

    anchor_candidates = [d for d in disc_grid if d[0] in ("M0_PureMarginal", "S0_BasePool_AdapOnly")] or [disc_grid[0]]
    best_anchor_disc = anchor_candidates[0]
    best_anchor_key = None
    for anc_d in anchor_candidates:
        mj, mex, mpr, mbrier, _ = eval_cached_records_with_brier(all_nat, base_dummy, anc_d)
        key_a = (round(mj, 6), round(mex, 6), round(mpr, 6), -round(mbrier, 8))
        if best_anchor_key is None or key_a > best_anchor_key:
            best_anchor_key = key_a
            best_anchor_disc = anc_d

    pace_kap_grid: tuple[float, ...] = (1.00, 0.65, 1.35)
    best_base_cfg = {"tau_lik": 0.90, "eta_thresh": -0.25, "rho_excl": 2.2, "kappa_card": 1.00}
    best_b_key = None
    for tl, et, re_v in DEC.BASE_LIK_GRID:
        for kp in pace_kap_grid:
            b_cand = {"tau_lik": tl, "eta_thresh": et, "rho_excl": re_v, "kappa_card": kp}
            mj, mex, mpr, mbrier, _ = eval_cached_records_with_brier(all_nat, b_cand, best_anchor_disc)
            k_tup = (round(mj, 6), round(mex, 6), round(mpr, 6), -round(mbrier, 8))
            if best_b_key is None or k_tup > best_b_key:
                best_b_key = k_tup
                best_base_cfg = b_cand

    anc_j, anc_ex, anc_pr, anc_brier, n_va_groups = eval_cached_records_with_brier(all_nat, best_base_cfg, best_anchor_disc)
    if pi_src_multi < 0.02:
        min_disc_gain = max(0.005, 2.0 / max(1, n_va_groups))
    else:
        min_disc_gain = max(PACE_PARETO_DISC_MIN_GAIN, 1.0 / max(1, n_va_groups))

    best_disc = best_anchor_disc
    best_disc_key = (round(anc_j, 6), round(anc_ex, 6), round(anc_pr, 6), -round(anc_brier, 8))
    for dcfg in disc_grid:
        mj, mex, mpr, mbrier, _ = eval_cached_records_with_brier(all_nat, best_base_cfg, dcfg)
        if dcfg[0] != best_anchor_disc[0]:
            if mex < anc_ex - 1e-9 or mj < anc_j + min_disc_gain - 1e-9:
                continue
        d_key = (round(mj, 6), round(mex, 6), round(mpr, 6), -round(mbrier, 8))
        if d_key > best_disc_key:
            best_disc_key = d_key
            best_disc = dcfg

    preds_c0: dict[tuple[str, int], set[int]] = {
        (sd, ri): set() for sd in sources for ri in range(len(src_sup_by_sd[sd]["va_idx"]))
    }
    for sd in sources:
        for it, _, _, _, _, _, ri in nat_by_sd[sd]:
            preds_c0[(sd, ri)] = set(DEC.decode_canonical_item(it, best_base_cfg, best_disc, None))

    final_src_metrics = DEC._score_pred_map_on_sources(packs_src, src_sup_by_sd, sources, preds_c0)
    cal: dict[str, Any] = {
        "ablation_regime": None,
        "chosen_policy_channel": "hard",
        "ref_k": int(ref_k),
        "alpha_sp": fixed_alpha_sp,
        "base_cfg": best_base_cfg,
        "disc_cfg": best_disc,
        "theta": None,
        "selected_theta_l2": "disabled_lean_decoder",
        "tau_rc": chosen_tau_rc,
        "cozoning_prop_cfg": None,
        "comm_prior_weight": 0.0,
        "source_regime": src_regime,
        "source_dist_priors": dist_priors_src,
        "target_pool_regime": dist_prior_tgt,
        "source_val_metrics": final_src_metrics,
        "_preds_c0": preds_c0,
    }
    cal = _finalize_comm_prior_once(packs_src, src_sup_by_sd, sources, cal)
    cal["chosen_policy_channel"] = "hard"
    cal["selected_pubref_weights"] = [1.0, 0.0]
    cal["declared_city_regime"] = "auto_zero_decl"
    return target_pack, cal


# =====================================================================
# PLUG-AND-PLAY `ConstrainedExpectedJaccardDecoder` FOR `DistrictEvidenceIR`
# =====================================================================
class ConstrainedExpectedJaccardDecoder:
    """Zero-switch Constrained Expected-Jaccard Set Decoder on `DistrictEvidenceIR`."""

    def __init__(
        self,
        *,
        city_regime: str | None = None,
        tau_lik: float = 0.85,
        eta_thresh: float = -0.30,
        rho_excl: float = 2.0,
        kappa_card: float = 1.0,
        alpha_sp: float = 0.0,
        lam_ref: float = 0.35,
        tau_rc: float | None = None,
        eps_ref: float = 0.015,
        cnf_weight: float = 0.24,
        hard_cnf: bool = True,
        void_cutoff_m: float = 1850.0,
    ) -> None:
        assert city_regime in (None, "single", "multi"), f"Invalid city_regime: {city_regime}"
        self.city_regime = city_regime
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
            if fs.closed_proved:
                return chosen_rk, 1.0, 1.0
            p_rk = np.clip(prob_q.astype(np.float64), 1e-6, 1.0 - 1e-6)
            for s_ex in exc - set(chosen_rk):
                p_rk[s_ex] = 1e-6
            from .decoder_posterior import _exact_bernoulli_expected_jaccard
            ej_rk = _exact_bernoulli_expected_jaccard(chosen_rk, p_rk)
            return chosen_rk, ej_rk, float(np.mean([p_rk[s] for s in chosen_rk]))

        if not avail:
            return [0], 0.0, 0.0

        p_net = np.clip(prob_q.astype(np.float64), 1e-5, 1.0 - 1e-5)
        ok_q = np.clip(d.ok_votes[q].astype(np.float64), 0.0, 1.0).copy()
        cov_mask = (d.ref_labels.sum(axis=0) > 0.5) if len(d.ref_labels) > 0 else np.zeros(s_len, dtype=bool)

        uw_q = d.unit_weights[q].astype(np.float64).copy()
        if len(d.ref_coords) > 0 and self.void_cutoff_m > 0.0:
            d_all_u = np.linalg.norm(
                np.asarray(d.ref_coords, dtype=np.float64) - np.asarray(d.coords[q], dtype=np.float64),
                axis=1,
            )
            near_mass = float(np.sum(np.where(d_all_u <= 1350.0, np.exp(-d_all_u / 1050.0), 0.0)))
            if near_mass < 0.12:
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
            if not cl_u:
                continue
            if pi_dist < 0.02 and fs.discretionary_extra(cl_u) >= 1:
                valid_singles = [
                    cs for s in raw_u if s not in exc
                    for cs in (fs.close({s}),)
                    if cs and (not self.hard_cnf or self._is_cnf_feasible(d, q, cs))
                ]
                if valid_singles:
                    share_w = float(uw_q[ui]) / len(valid_singles)
                    for cs in valid_singles:
                        hyp_weights[cs] += share_w
                    continue
            if not self.hard_cnf or self._is_cnf_feasible(d, q, cl_u):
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
            nu_q = float(np.exp(-float(wk_norm @ d_qu) / 600.0))
        else:
            nu_q = 0.0

        loc_multi = sum(w for c, w in hyp_weights.items() if fs.discretionary_extra(c) >= 1)
        w_loc = 0.50 * nu_q * min(1.0, pi_dist / 0.05) if tot_hw > 1e-6 else 0.0
        pi_free_q = float(np.clip((1.0 - w_loc) * pi_dist + w_loc * loc_multi, 1e-4, 0.98))
        logit_pi_gap = min(0.0, math.log(pi_free_q / (1.0 - pi_free_q)) - DEC.LOGIT_PI_NEUTRAL)

        free_s = [s for s in avail if s not in inc]
        if free_s:
            lk_raw = float(np.clip(d.local_ref_k[q], 1.0, 5.0)) if len(d.local_ref_k) > q else 1.0
            lk_eff = 1.0 if pi_dist < 0.02 else lk_raw
            beta_card_q = float(np.clip(1.0 - 0.65 * min(1.0, pi_free_q / DEC.PI_MULTI_NEUTRAL), 0.0, 1.0))
            cur_tot = float(len(inc) + p_blend[free_s].sum())
            tgt_tot = (1.0 - beta_card_q) * cur_tot + beta_card_q * lk_eff
            tgt_free = max(0.10 if inc else 0.85, tgt_tot - len(inc))
            eta_f = np.log(p_blend[free_s] / (1.0 - p_blend[free_s]))
            sh = DEC.solve_shift_for_target_sum(eta_f, tgt_free)
            p_blend[free_s] = 1.0 / (1.0 + np.exp(-np.clip(eta_f + sh, -30.0, 30.0)))

        ranked = sorted(avail, key=lambda s: (-float(p_blend[s]), s))
        raw_menu: set[tuple[int, ...]] = set(hyp_weights.keys())
        for s in ranked[:10]:
            cl1 = fs.close({s})
            if cl1:
                raw_menu.add(cl1)
        for k_top in range(2, min(8, len(ranked) + 1)):
            cl_k = fs.close(set(ranked[:k_top]))
            if cl_k:
                raw_menu.add(cl_k)
        for sa in ranked[:6]:
            partners = [sb for sb in ranked[:6] if sb != sa and d.adj_cozoning[sa, sb] and p_blend[sb] >= 0.18]
            if partners:
                cl_p = fs.close({sa, partners[0]})
                if cl_p:
                    raw_menu.add(cl_p)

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
            top1 = ranked[0]
            return [top1], float(p_net[top1]), float(p_net[top1])

        m_c = len(cands)
        cand_mat = np.zeros((m_c, s_len), dtype=np.float64)
        hw_vec = np.zeros(m_c, dtype=np.float64)
        free_extra = np.zeros(m_c, dtype=np.float64)
        any_uncov = np.zeros(m_c, dtype=np.float64)
        for i_c, c in enumerate(cands):
            c_l = list(c)
            cand_mat[i_c, c_l] = 1.0
            hw_vec[i_c] = hyp_weights.get(c, 0.0)
            free_extra[i_c] = float(fs.discretionary_extra(c))
            any_uncov[i_c] = 1.0 if not bool(cov_mask[c_l].all()) else 0.0

        if d.policy_cnf is not None and d.site_obs_facts is not None:
            sat_ok = np.array([1.0 if self._is_cnf_feasible(d, q, c) else 0.0 for c in cands], dtype=np.float64)
            if not (sat_ok.any() and not sat_ok.all()):
                sat_ok = np.zeros(m_c, dtype=np.float64)
        else:
            sat_ok = np.zeros(m_c, dtype=np.float64)

        lo_vec = np.log(p_blend / (1.0 - p_blend))
        sz_vec = cand_mat.sum(axis=1)
        excl_pairs = (~d.adj_cozoning).astype(np.float64)
        n_excl = 0.5 * np.sum((cand_mat @ excl_pairs) * cand_mat, axis=1)

        eps_c = self.eps_ref * (1.0 + 1.5 * any_uncov)
        lik = self.tau_lik * ((cand_mat @ lo_vec) - self.eta_thresh * sz_vec)
        struct = (
            -self.rho_excl * n_excl
            + self.cnf_weight * sat_ok
            + self.kappa_card * logit_pi_gap * free_extra
        )
        ref_term = self.lam_ref * np.log((hw_vec + eps_c) / self.eps_ref) if self.lam_ref > 0.0 else 0.0
        energies = lik + struct + ref_term
        energies -= np.max(energies)
        post_p = np.exp(energies)
        post_p /= post_p.sum()

        inter = cand_mat @ cand_mat.T
        union = sz_vec[:, None] + sz_vec[None, :] - inter
        j_cc = np.divide(inter, union, out=np.zeros_like(inter), where=(union > 0))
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

        best_score = (-1.0, -1.0, -1e9)
        best_params = (self.tau_lik, self.eta_thresh, self.kappa_card, self.alpha_sp, self.lam_ref)
        for alpha_sp in (0.0, 0.15):
            for lam_ref in (0.0, 0.35, 0.85):
                for tau_lik, eta_th in ((0.80, -0.35), (0.90, -0.25), (1.00, -0.20)):
                    for kap in (1.00, 0.65, 1.35):
                        self.alpha_sp, self.lam_ref = alpha_sp, lam_ref
                        self.tau_lik, self.eta_thresh, self.kappa_card = tau_lik, eta_th, kap
                        by_g: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
                        brier_sum = 0.0
                        n_eval = 0
                        for i_d, (d, out, dp) in enumerate(zip(source_districts, source_outputs, src_priors)):
                            assert d.labels is not None
                            q_iter = (
                                [int(x) for x in val_indices[i_d]]
                                if (val_indices is not None and len(val_indices[i_d]) > 0)
                                else list(range(len(d.site_ids)))
                            )
                            for q in q_iter:
                                ys = set(np.flatnonzero(d.labels[q] > 0.5).tolist())
                                if not ys:
                                    continue
                                pred, conf_ej, _ = self._decode_single_query(d, q, out.probs[q], dp)
                                ps = set(pred)
                                inter = len(ps & ys)
                                actual_j = inter / len(ps | ys)
                                by_g[f"{d.district_id}::{d.groups[q]}"].append(
                                    (actual_j, 1.0 if ps == ys else 0.0)
                                )
                                brier_sum += (float(conf_ej) - actual_j) ** 2
                                n_eval += 1
                        if not by_g:
                            continue
                        arr = np.array([np.mean(v, axis=0) for v in by_g.values()], dtype=np.float64)
                        mean_brier = brier_sum / max(1, n_eval)
                        sc = (round(float(arr[:, 0].mean()), 6), round(float(arr[:, 1].mean()), 6), -round(mean_brier, 8))
                        if sc > best_score:
                            best_score = sc
                            best_params = (tau_lik, eta_th, kap, alpha_sp, lam_ref)

        self.tau_lik, self.eta_thresh, self.kappa_card, self.alpha_sp, self.lam_ref = best_params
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
                "tau_lik": self.tau_lik,
                "eta_thresh": self.eta_thresh,
                "kappa_card": self.kappa_card,
                "alpha_sp": self.alpha_sp,
                "lam_ref": self.lam_ref,
                "cnf_weight": self.cnf_weight,
                "hard_cnf": self.hard_cnf,
                "void_cutoff_m": self.void_cutoff_m,
                "pi_src_free_multi": self.pi_src_free_multi,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "city_regime": self.city_regime,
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
            "pi_src_free_multi": self.pi_src_free_multi,
        }

    def load_dict(self, cfg: dict[str, Any]) -> "ConstrainedExpectedJaccardDecoder":
        self.city_regime = cfg.get("city_regime")
        self.tau_lik = float(cfg["tau_lik"])
        self.eta_thresh = float(cfg["eta_thresh"])
        self.rho_excl = float(cfg["rho_excl"])
        self.kappa_card = float(cfg["kappa_card"])
        self.alpha_sp = float(cfg["alpha_sp"])
        self.lam_ref = float(cfg["lam_ref"])
        self.tau_rc = cfg.get("tau_rc")
        self.eps_ref = float(cfg["eps_ref"])
        self.cnf_weight = float(cfg.get("cnf_weight", 0.24))
        self.hard_cnf = bool(cfg.get("hard_cnf", True))
        self.void_cutoff_m = float(cfg.get("void_cutoff_m", 1850.0))
        self.pi_src_free_multi = float(cfg["pi_src_free_multi"])
        return self
