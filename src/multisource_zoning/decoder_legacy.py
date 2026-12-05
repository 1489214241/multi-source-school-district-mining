"""Legacy V1.3 Standalone Calibrators Retained for Historical Baseline Scripts (`decoder_legacy.py`).

Used by archived baseline scripts (`run_stage1_blind.py`, `run_custom_tree_stage1_blind.py`,
`sparse_ref_methods.py`, etc.) to replay `Set-TabM` and early tree baselines.
Primary `PACE-Zone` decoding lives in `decoder.py`.
"""
from __future__ import annotations

import collections
from typing import Any

import numpy as np

from . import decoder_core as DEC

LEAN_DISCRETE_MENU: tuple[tuple, ...] = tuple(
    cfg for cfg in DEC.UNIFIED_DISCRETE_SCORER_GRID if not cfg[0].startswith(("S2_", "S3_", "S4_", "S5_", "S6_"))
)
CLEAN_DISCRETE_MENU: tuple[tuple[str, float, float, float], ...] = (
    ("C0_Marginal",     0.00, 0.00, 0.00),
    ("C1_Marginal_Pol", 0.00, 0.45, 0.70),
    ("C2_WeakRef",      0.35, 0.00, 0.00),
    ("C3_WeakRef_Pol",  0.35, 0.45, 0.70),
    ("C4_RefSet",       1.00, 0.00, 0.00),
    ("C5_RefSet_Pol",   1.00, 0.45, 0.70),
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
