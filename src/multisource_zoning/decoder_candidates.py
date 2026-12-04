"""Module 03 Submodule B: Feasible Candidate Set Menu Construction (`decoder_candidates.py`)."""
from __future__ import annotations

import collections
from typing import Any

import numpy as np

from .decoder_constraints import (
    DEFAULT_REF_K,
    LOGIT_PI_NEUTRAL,
    PI_MULTI_NEUTRAL,
    _check_dom_feasible_cached,
    _get_obs_tuple_cached,
    extract_topk_reference_neighborhood,
    get_complete_single_ref_counts,
    resolve_pack_cozoning_matrices,
    solve_shift_for_target_sum,
    solve_shift_free,
)
from .schemas import close_set_indices, discretionary_extra_schools


def _build_partner_clusters(
    free_compat: list[int], adj_compat: np.ndarray, p_net: np.ndarray, sp_prior: np.ndarray
) -> list[tuple[list[int], float]]:
    if not free_compat:
        return []
    rem = set(free_compat)
    clusters = []
    while rem:
        seed = min(rem)
        comp = {seed}
        queue = [seed]
        rem.remove(seed)
        while queue:
            cur = queue.pop()
            for nxt in list(rem):
                if adj_compat[cur, nxt]:
                    comp.add(nxt)
                    rem.remove(nxt)
                    queue.append(nxt)
        c_list = sorted(comp)
        w_raw = max(float(p_net[s]) + 0.25 * float(sp_prior[s]) + 0.02 for s in c_list)
        clusters.append((c_list, w_raw))
    tot = sum(w for _, w in clusters)
    return [(c_list, w / max(tot, 1e-8)) for c_list, w in clusters]


def _compute_nca_spatial_prior(
    u_pack: dict[str, Any],
    q: int,
    ref_attn_q: np.ndarray | None,
    ok_q: np.ndarray,
    part_q: np.ndarray,
    ref_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    qg = u_pack["groups"][q]
    comp_sites = u_pack["comp_sites"]
    comp_mat = u_pack["comp_mat"]
    w_nca = np.zeros(len(comp_sites), dtype=np.float64)
    if ref_attn_q is not None and len(comp_sites) > 0 and len(u_pack["ref_to_comp"]) == len(ref_attn_q):
        r2c = u_pack["ref_to_comp"]
        v_mask = r2c >= 0
        if v_mask.any():
            np.add.at(w_nca, r2c[v_mask], ref_attn_q[v_mask])
        w_nca = np.where(u_pack["comp_groups"] != qg, w_nca, 0.0)
        k_eff = max(1, int(ref_k))
        if np.count_nonzero(w_nca > 1e-8) > k_eff:
            keep_c = np.argsort(-w_nca, kind="stable")[:k_eff]
            m_keep = np.zeros_like(w_nca, dtype=bool)
            m_keep[keep_c] = True
            w_nca = np.where(m_keep, w_nca, 0.0)
        if w_nca.sum() > 1e-8:
            w_nca /= w_nca.sum()

    if w_nca.sum() > 1e-8:
        nca_cv = w_nca @ comp_mat
        sp_prior = 0.55 * ok_q + 0.30 * nca_cv + 0.15 * part_q
    else:
        sp_prior = 0.785 * ok_q + 0.215 * part_q
    return w_nca, sp_prior


def _compute_drop_deltas_by_tau(
    all_cands: list[tuple[int, ...]],
    new_pool: set[tuple[int, ...]],
    hyp_weights: dict[tuple[int, ...], float],
    inc: set[int],
    exc: set[int],
    edges: list[tuple[int, int]],
    soft_neg: np.ndarray,
    p_v2: np.ndarray,
    p_net: np.ndarray,
    unb_pos: np.ndarray,
    blk_neg: np.ndarray,
    tau_values: tuple[float, ...] = (0.35,),
) -> dict[float, np.ndarray]:
    drop_deltas_by_tau = {}
    for tau_d in tau_values:
        dd_map: dict[tuple[int, ...], float] = collections.defaultdict(float)
        for h_tup, w_h in hyp_weights.items():
            if len(h_tup) <= 1 or w_h <= 1e-6:
                continue
            weak_drops = [
                s for s in h_tup
                if s not in inc
                and (
                    soft_neg[s] > 0.5
                    or (p_v2[s] < tau_d and p_net[s] < 0.18 and unb_pos[s] < 0.25 and blk_neg[s] > 0.30)
                )
            ]
            if not weak_drops:
                continue
            kept = set(h_tup) - set(weak_drops)
            if not kept:
                continue
            cl_sub = close_set_indices(kept, inc, exc, edges)
            if cl_sub and set(cl_sub) == kept and cl_sub in new_pool:
                urg = max(
                    1.0 if soft_neg[s] > 0.5 else min(1.0, (tau_d - float(p_v2[s])) / max(tau_d, 1e-4))
                    for s in weak_drops
                )
                dd_map[cl_sub] += urg * w_h
                dd_map[h_tup] -= urg * w_h
        drop_deltas_by_tau[tau_d] = np.array([dd_map.get(c, 0.0) for c in all_cands], dtype=np.float64)
    return drop_deltas_by_tau


def check_zerosingle_comm_route(
    u_pack: dict[str, Any],
    q: int,
    dist_prior: dict[str, float],
    comm_prior_weight: float,
    *,
    ablation_regime: str | None = None,
    single_refs_override: np.ndarray | None = None,
    rule_inc_override: set[int] | None = None,
) -> bool:
    if ablation_regime == "forced_single" or comm_prior_weight <= 1e-8:
        return False
    if ablation_regime != "uncalibrated_multi" and float(dist_prior["pi_dist_free_multi"]) < 0.05:
        return False

    rr = u_pack["rule_records"][q]
    sch_ids = u_pack["school_ids"]
    by_s = {s: i for i, s in enumerate(sch_ids)}
    compat_sids = set(rr.get("comm_scope_compatible_school_ids", ()))
    if not compat_sids:
        return False

    if rule_inc_override is not None:
        ks = set(rule_inc_override)
        is_rk = True
        comp_proved = False
        sup_open = True
        d_reason = "one_admitted_school_no_conflict"
    else:
        is_rk = bool(rr["rule_known"] and rr["rule_school_ids"])
        ks = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
        comp_proved = bool(rr.get("complete_proved", False))
        sup_open = bool(rr.get("superset_open", False))
        d_reason = str(rr.get("decision_reason", ""))

    basic_inc = set(u_pack.get("basic_inc_sets", u_pack["inc_sets"])[q])
    anchor_inc = ks if ks else basic_inc
    if len(anchor_inc) != 1:
        return False
    if comp_proved or d_reason != "one_admitted_school_no_conflict":
        return False
    if is_rk and not sup_open:
        return False
    if not is_rk and not bool(u_pack.get("has_release_freeze", False)):
        return False

    srefs = single_refs_override if single_refs_override is not None else get_complete_single_ref_counts(u_pack)
    if min((float(srefs[k]) for k in anchor_inc), default=99.0) > 0.5:
        return False

    exc = set(u_pack["exc_sets"][q]) - anchor_inc
    compat_free = [s for s in range(len(sch_ids)) if s not in anchor_inc and s not in exc and sch_ids[s] in compat_sids]
    return len(compat_free) >= 1


def prepare_partner_comm_item(
    u_pack: dict[str, Any],
    logits_q: np.ndarray,
    ref_attn_q: np.ndarray | None,
    q: int,
    dist_prior: dict[str, float],
    *,
    alpha_sp: float = 0.15,
    comm_prior_weight: float = 0.55,
    lambda_prior_scale: float = 1.0,
    ref_k: int = DEFAULT_REF_K,
    cozoning_prop_cfg: tuple[float, float] | None = None,
    precomputed_p_net: np.ndarray | None = None,
    ablation_regime: str | None = None,
    unit_mat_override: np.ndarray | None = None,
    single_refs_override: np.ndarray | None = None,
    rule_inc_override: set[int] | None = None,
    frozen_menu: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assert "city" not in u_pack and "output_mode" not in u_pack
    sch_ids = u_pack["school_ids"]
    s_len = len(sch_ids)
    by_s = {s: i for i, s in enumerate(sch_ids)}
    pol_mode = u_pack["policy_mode"]
    rr = u_pack["rule_records"][q]

    ks = set(rule_inc_override) if rule_inc_override is not None else {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
    inc = set(u_pack["inc_sets"][q]) | ks
    exc = set(u_pack["exc_sets"][q]) - inc
    edges = u_pack["site_edges_list"][q]
    inc = set(close_set_indices(inc, inc, exc, edges))

    avail = [s for s in range(s_len) if s not in exc]
    free = [s for s in avail if s not in inc]
    if not avail:
        out_k = sorted(ks) if ks else [0]
        return {"known": True, "known_set": out_k, "cand_list": [tuple(out_k)]}
    if not free:
        out_k = sorted(inc)
        return {"known": True, "known_set": out_k, "cand_list": [tuple(out_k)]}

    unit_mat = unit_mat_override if unit_mat_override is not None else u_pack["unit_mat"]
    single_refs = single_refs_override if single_refs_override is not None else get_complete_single_ref_counts(u_pack)
    has_zero_single_inc = bool(inc) and any(float(single_refs[a]) <= 0.5 for a in inc)

    nb_k = extract_topk_reference_neighborhood(u_pack, q, unit_mat, ref_k=ref_k)
    elig, w_k, ok_q, lk_raw = nb_k["elig"], nb_k["w_k"], nb_k["ok_votes_k"], nb_k["local_ref_k"]
    part_q = u_pack["part_prob"][q]
    if u_pack.get("loc_cov_guard", False) and "pool_cov_mask" in u_pack:
        cov_mask = u_pack["pool_cov_mask"] | (ok_q > 0.05)
    else:
        cov_mask = unit_mat.sum(axis=0) > 0.5
    open_mask = u_pack["open_catalog_mask"] | (~cov_mask)

    p_net_raw = (
        precomputed_p_net.astype(np.float64).copy()
        if precomputed_p_net is not None
        else 1.0 / (1.0 + np.exp(-np.clip(logits_q, -30.0, 30.0)))
    )

    comp_mat = u_pack["comp_mat"]
    w_nca, sp_prior = _compute_nca_spatial_prior(u_pack, q, ref_attn_q, ok_q, part_q, ref_k)

    pol_q = u_pack["pol_mat"][q]
    soft_pos = pol_q[:, 2].astype(np.float64).copy() if pol_mode == "full_pub" else np.zeros(s_len)
    soft_neg = pol_q[:, 3].astype(np.float64).copy() if pol_mode == "full_pub" else np.zeros(s_len)
    unb_pos = u_pack["unb_pos"][q].astype(np.float64)
    blk_neg = u_pack["blk_neg"][q].astype(np.float64).copy()

    g_scale = float(np.clip(lambda_prior_scale, 0.0, 2.0))
    eff_comm_w = float(np.clip(comm_prior_weight * g_scale, 0.0, 0.92))
    obs_q = _get_obs_tuple_cached(u_pack, q)
    adj_exp, adj_compat, extra_pairs = resolve_pack_cozoning_matrices(u_pack)
    no_close_ref = len(elig) == 0 and float(np.asarray(u_pack["unit_weights_all"][q]).sum()) <= 1e-6
    has_sc_ref = (
        float(u_pack["has_same_comm_ref"][q])
        if (pol_mode == "full_pub" and not no_close_ref)
        else 0.0
    )

    compat_sids = set(rr.get("comm_scope_compatible_school_ids", ())) if (pol_mode == "full_pub" and eff_comm_w > 0.0) else set()
    free_compat = [
        s for s in free
        if sch_ids[s] in compat_sids
        and soft_neg[s] < 0.5
        and _check_dom_feasible_cached(u_pack, q, obs_q, tuple(sorted(inc | {s})))
    ]
    compat_clusters = _build_partner_clusters(free_compat, adj_compat, p_net_raw, sp_prior) if (has_zero_single_inc and free_compat) else []

    hyp_weights: dict[tuple[int, ...], float] = collections.defaultdict(float)

    def add_ref_hyp(raw_set: set[int], weight_val: float) -> None:
        if not raw_set:
            return
        if compat_clusters and inc and inc <= raw_set and len(raw_set) > len(inc) and (raw_set - inc) <= exc:
            placed = False
            for cl_sids, cw in compat_clusters:
                cl_c = close_set_indices(set(inc) | set(cl_sids), inc, exc, edges)
                if cl_c and _check_dom_feasible_cached(u_pack, q, obs_q, cl_c):
                    hyp_weights[cl_c] += weight_val * cw
                    placed = True
            if placed:
                return
        cl = close_set_indices(raw_set, inc, exc, edges)
        if cl:
            hyp_weights[cl] += weight_val

    for idx_e, ui in enumerate(elig):
        raw_u = set(np.flatnonzero(unit_mat[ui] > 0.5).tolist())
        add_ref_hyp(raw_u, (0.55 if w_nca.sum() > 1e-8 else 1.0) * float(w_k[idx_e]))
    if w_nca.sum() > 1e-8:
        for ci in np.flatnonzero(w_nca > 1e-4):
            raw_c = set(np.flatnonzero(comp_mat[ci] > 0.5).tolist())
            add_ref_hyp(raw_c, 0.45 * float(w_nca[ci]))
    if has_sc_ref > 0.05:
        raw_sc = set(np.flatnonzero(u_pack["same_comm_vote"][q] >= 0.5).tolist())
        if raw_sc:
            add_ref_hyp(raw_sc, 0.35 * has_sc_ref)
    if compat_clusters:
        for cl_sids, cw in compat_clusters:
            cl_c = close_set_indices(set(inc) | set(cl_sids), inc, exc, edges)
            if cl_c and _check_dom_feasible_cached(u_pack, q, obs_q, cl_c):
                hyp_weights[cl_c] += 0.35 * cw

    tot_hw = sum(hyp_weights.values())
    if tot_hw > 1e-8:
        for k_h in list(hyp_weights.keys()):
            hyp_weights[k_h] /= tot_hw

    p_net = p_net_raw.copy()
    decensored_mask = np.zeros(s_len, dtype=bool)
    if cozoning_prop_cfg is not None:
        alpha_lifted, tau_hw = cozoning_prop_cfg
        eff_alpha_lift = alpha_lifted * g_scale
        lifted_q = set(u_pack["lifted_exc_sets"][q])
        for s_l in lifted_q:
            if s_l not in exc and soft_neg[s_l] < 0.5:
                blk_neg[s_l] = 0.0
        if eff_alpha_lift > 0.0 and lifted_q:
            top_raw = max(avail, key=lambda s: float(p_net_raw[s]))
            hw_top = sum(w for h, w in hyp_weights.items() if top_raw in h)
            for s_l in lifted_q:
                if s_l in exc or soft_neg[s_l] > 0.5:
                    continue
                if not (adj_compat[top_raw, s_l] or (s_l, top_raw) in edges or (top_raw, s_l) in edges):
                    continue
                hw_joint = sum(w for h, w in hyp_weights.items() if len(h) >= 2 and s_l in h and top_raw in h)
                if hw_joint >= tau_hw:
                    cond_coz = min(1.0, max(hw_joint, hw_joint / max(hw_top, 1e-6)))
                    p_restored = float(np.clip(eff_alpha_lift * float(p_net_raw[top_raw]) * cond_coz, 0.0, 0.92))
                    if p_restored > float(p_net[s_l]):
                        p_net[s_l] = p_restored
                        decensored_mask[s_l] = True

    adj_exp_open = adj_exp.copy()
    adj_compat_open = adj_compat.copy()
    if compat_clusters:
        for cl_sids, cw in compat_clusters:
            p_comm = float(np.clip(eff_comm_w * cw, 0.0, 0.90))
            for b in cl_sids:
                soft_pos[b] = max(soft_pos[b], 1.0)
                blk_neg[b] = 0.0
                if p_comm > float(p_net[b]):
                    p_net[b] = p_comm
                    decensored_mask[b] = True
                for a in inc:
                    if float(single_refs[a]) <= 0.5:
                        if _check_dom_feasible_cached(u_pack, q, obs_q, tuple(sorted((a, b)))):
                            adj_exp_open[a, b] = adj_exp_open[b, a] = True
                            adj_compat_open[a, b] = adj_compat_open[b, a] = True

    eff_alpha_sp = float(np.clip(alpha_sp * g_scale, 0.0, 0.95))
    raw_p = p_net.copy()
    blend_mask = cov_mask & ~decensored_mask
    if eff_alpha_sp > 0.0 and blend_mask.any():
        raw_p[blend_mask] = (1.0 - eff_alpha_sp) * p_net[blend_mask] + eff_alpha_sp * sp_prior[blend_mask]

    pool_tot_refs = u_pack.get("pool_unit_mat", unit_mat).sum(axis=0)
    for a in inc:
        a_uncov = float(pool_tot_refs[a]) <= 0.5
        for b in free:
            if soft_neg[b] > 0.5 or (adj_exp_open[a, b] and adj_compat_open[a, b]):
                continue
            if float(p_net[b]) >= 0.45 or (a_uncov and float(p_net[b]) >= 0.25):
                if _check_dom_feasible_cached(u_pack, q, obs_q, tuple(sorted((a, b)))):
                    adj_compat_open[a, b] = adj_compat_open[b, a] = True
                    adj_exp_open[a, b] = adj_exp_open[b, a] = True

    loc_free_multi = sum(w_h for h_c, w_h in hyp_weights.items() if len(h_c) > len(inc))
    if ablation_regime == "uncalibrated_multi":
        pi_free_q = 0.50
        logit_pi_gap = 0.0
    else:
        nu_q = float(nb_k["near_prox"]) if tot_hw > 1e-6 else 0.0
        pi_dist = float(dist_prior["pi_dist_free_multi"])
        w_loc = 0.50 * nu_q * min(1.0, pi_dist / 0.05)
        pi_free_q = float(np.clip((1.0 - w_loc) * pi_dist + w_loc * loc_free_multi, 1e-4, 0.98))
        logit_pi_free = float(np.log(pi_free_q / (1.0 - pi_free_q)))
        logit_pi_gap = min(0.0, logit_pi_free - LOGIT_PI_NEUTRAL)

    def make_cal_p_open(rp_v: np.ndarray, adj_m: np.ndarray, allow_net_second: bool) -> np.ndarray:
        max_free_pn = max((float(p_net[s]) for s in free), default=0.0)
        max_free_rp = max((float(rp_v[s]) for s in free), default=0.0)
        has_mh_inc = any(len(h) > len(inc) and w >= 0.28 for h, w in hyp_weights.items())
        has_ptn = any(adj_m[a, b] for a in inc for b in free)
        if not has_ptn or (max_free_rp < 0.14 and not has_mh_inc):
            lk_eff = max(float(len(inc)) + 0.50, lk_raw) if (allow_net_second and max_free_pn >= 0.32) else float(len(inc))
        else:
            lk_eff = max(lk_raw, float(len(inc)) + min(1.0, max_free_pn)) if (max_free_pn >= 0.35 or has_mh_inc) else max(lk_raw, float(len(inc)))
        pv = np.clip(rp_v.astype(np.float64), 1e-5, 1.0 - 1e-5).copy()
        for s in inc:
            pv[s] = 1.0 - 1e-4
        for s in exc:
            pv[s] = 1e-5
        cur_tot = float(len(inc) + pv[free].sum())
        tgt_tot = 0.65 * cur_tot + 0.35 * lk_eff
        tgt_free = max(0.04, tgt_tot - len(inc))
        eta_f = np.log(pv[free] / (1.0 - pv[free]))
        sh = solve_shift_free(eta_f, tgt_free)
        pv[free] = 1.0 / (1.0 + np.exp(-np.clip(eta_f + sh, -30.0, 30.0)))
        return pv

    p_base = make_cal_p_open(raw_p, adj_exp_open, False)
    p_v2 = make_cal_p_open(raw_p, adj_compat_open, True)
    p_pure = make_cal_p_open(p_net, adj_compat_open, True)

    ranked_base = sorted(avail, key=lambda s: (-float(p_base[s]), s))
    ranked_v2 = sorted(avail, key=lambda s: (-float(p_v2[s]), s))

    def build_h0_open(ranked: list[int], p_vec: np.ndarray, adj_m: np.ndarray) -> set[tuple[int, ...]]:
        pool = set(hyp_weights.keys())
        cl_inc = close_set_indices(set(inc), inc, exc, edges)
        if cl_inc:
            pool.add(cl_inc)
        for s in ranked[:12]:
            cl1 = close_set_indices({s}, inc, exc, edges)
            if cl1:
                pool.add(cl1)
        for m_k in range(2, min(14, len(ranked) + 1)):
            cl = close_set_indices(set(ranked[:m_k]), inc, exc, edges)
            if cl:
                pool.add(cl)
        t8 = ranked[:8]
        for sa in t8:
            p_list = [sa] + [sb for sb in t8 if sb != sa and adj_m[sa, sb] and p_vec[sb] >= 0.18]
            if len(p_list) >= 2:
                for m_p in range(2, len(p_list) + 1):
                    sub = p_list[:m_p]
                    if all(adj_m[sub[x_i], sub[x_j]] for x_i in range(len(sub)) for x_j in range(x_i + 1, len(sub))):
                        cl_p = close_set_indices(set(sub), inc, exc, edges)
                        if cl_p:
                            pool.add(cl_p)
        if extra_pairs:
            t8_set = set(t8)
            avail_set = set(avail)
            for sa, sb in sorted(extra_pairs):
                if sa in t8_set and sb in avail_set and soft_neg[sa] < 0.5 and soft_neg[sb] < 0.5:
                    if float(p_vec[sb]) >= 0.10 or float(p_net[sb]) >= 0.16:
                        cl_ep = close_set_indices({sa, sb}, inc, exc, edges)
                        if cl_ep:
                            pool.add(cl_ep)
        th4 = [h for h, _ in sorted(hyp_weights.items(), key=lambda kv: -kv[1])[:4]]
        for i_h in range(len(th4)):
            for j_h in range(i_h + 1, len(th4)):
                for comb in (set(th4[i_h]) | set(th4[j_h]), set(th4[i_h]) & set(th4[j_h])):
                    if comb:
                        cl = close_set_indices(comb, inc, exc, edges)
                        if cl:
                            pool.add(cl)
        return pool

    base_pool = build_h0_open(ranked_base, p_base, adj_exp_open)
    new_pool = build_h0_open(ranked_v2, p_v2, adj_compat_open)

    top_seeds = [h for h, w in sorted(hyp_weights.items(), key=lambda kv: -kv[1]) if w >= 0.15][:3]
    for h in top_seeds:
        if len(h) >= 2:
            for s_rem in h:
                if s_rem not in inc and (
                    soft_neg[s_rem] > 0.5
                    or (p_v2[s_rem] < 0.40 and p_net[s_rem] < 0.22 and unb_pos[s_rem] < 0.28 and blk_neg[s_rem] > 0.30)
                ):
                    cl_d = close_set_indices(set(h) - {s_rem}, inc, exc, edges)
                    if cl_d and set(cl_d) == (set(h) - {s_rem}):
                        new_pool.add(cl_d)
        if len(h) <= 4:
            for s_add in ranked_v2[:6]:
                if s_add not in h and soft_neg[s_add] < 0.5:
                    if p_net[s_add] >= 0.30 or soft_pos[s_add] > 0.5 or (open_mask[s_add] and p_net[s_add] >= 0.16):
                        cl_a = close_set_indices(set(h) | {s_add}, inc, exc, edges)
                        if cl_a:
                            new_pool.add(cl_a)

    if frozen_menu is not None:
        from .scoped_policy import frozen_pools
        base_pool, new_pool = frozen_pools(frozen_menu, u_pack, q, "partner", inc, exc, edges)
    all_cands = sorted(base_pool | new_pool, key=lambda c: (len(c), c))
    m_c = len(all_cands)
    cand_mat = np.zeros((m_c, s_len), dtype=np.float64)
    in_base = np.array([c in base_pool for c in all_cands], dtype=bool)
    in_new = np.array([c in new_pool for c in all_cands], dtype=bool)

    any_uncov = np.zeros(m_c, dtype=np.float64)
    mixed_vec = np.zeros(m_c, dtype=np.float64)
    pure_uncov = np.zeros(m_c, dtype=np.float64)
    hw_exact = np.zeros(m_c, dtype=np.float64)
    hw_cov_proj = np.zeros(m_c, dtype=np.float64)
    uncov_q_sup = np.zeros(m_c, dtype=np.float64)
    min_free_pn = np.ones(m_c, dtype=np.float64)
    free_extra_vec = np.zeros(m_c, dtype=np.float64)

    for ci, c in enumerate(all_cands):
        c_idx = list(c)
        cand_mat[ci, c_idx] = 1.0
        cov_c = cov_mask[c_idx]
        has_u = not bool(cov_c.all())
        any_uncov[ci] = 1.0 if has_u else 0.0
        mixed_vec[ci] = 1.0 if (has_u and cov_c.any()) else 0.0
        pure_uncov[ci] = 1.0 if (not cov_c.any()) else 0.0
        hwe = hyp_weights.get(c, 0.0)
        hw_exact[ci] = hwe
        free_extra_vec[ci] = float(max(0, len(c_idx) - len(inc)))
        if has_u and cov_c.any():
            cl_cov = close_set_indices({s for s in c_idx if cov_mask[s]}, inc, exc, edges)
            if cl_cov:
                hw_cov_proj[ci] = max(0.0, hyp_weights.get(cl_cov, 0.0) - hwe)
        if has_u:
            u_mems = [s for s in c_idx if not cov_mask[s]]
            d_u = max((float(u_pack["dist_qs"][q, s]) if u_pack["valid_camp"][s] else 2500.0) for s in u_mems)
            uncov_q_sup[ci] = min((1.0 if s in inc else float(p_net[s])) for s in u_mems) * float(np.exp(-d_u / 1500.0))
        if len(c_idx) >= 2:
            free_m = [s for s in c_idx if s not in inc]
            if free_m:
                min_free_pn[ci] = min(float(p_net[s]) + 0.35 * float(soft_pos[s]) for s in free_m)

    drop_deltas_by_tau = _compute_drop_deltas_by_tau(
        all_cands, new_pool, hyp_weights, inc, exc, edges, soft_neg, p_v2, p_net, unb_pos, blk_neg
    )

    max_all_p = max((float(p_net[s]) for s in avail), default=1e-4)
    max_uncov_p = max((float(p_net[s]) for s in avail if not cov_mask[s]), default=0.0)
    uncov_comp = min(1.5, max_uncov_p / max(max_all_p, 0.12))
    sc_conf = has_sc_ref
    z_q = np.array([
        1.0,
        nb_k["agr_jac"] * nb_k["near_prox"] + 0.5 * sc_conf,
        -(1.0 - nb_k["agr_jac"]),
        -(1.0 - nb_k["near_prox"]),
        -uncov_comp,
    ], dtype=np.float64)

    lo_base = np.log(p_base / (1.0 - p_base))
    lo_v2 = np.log(p_v2 / (1.0 - p_v2))
    lo_pure = np.log(p_pure / (1.0 - p_pure))
    uncov_restore = np.where(~cov_mask, np.maximum(0.0, lo_pure - lo_v2), 0.0)

    excl_base = (~adj_exp_open).astype(np.float64)
    excl_v2 = (~adj_compat_open).astype(np.float64)
    n_excl_base = 0.5 * np.sum((cand_mat @ excl_base) * cand_mat, axis=1)
    n_excl_v2 = 0.5 * np.sum((cand_mat @ excl_v2) * cand_mat, axis=1)

    eff_pn = np.array([1.0 if s in inc else float(p_net[s]) for s in range(s_len)], dtype=np.float64)
    plaus = np.zeros((s_len, s_len), dtype=np.float64)
    for a in ranked_v2[:10]:
        for b in ranked_v2[:10]:
            if a < b and not adj_compat_open[a, b] and soft_neg[a] < 0.5 and soft_neg[b] < 0.5:
                if min(eff_pn[a], eff_pn[b]) >= 0.22 or ((soft_pos[a] + soft_pos[b] > 0.5) and min(eff_pn[a], eff_pn[b]) >= 0.08):
                    if _check_dom_feasible_cached(u_pack, q, obs_q, (a, b)):
                        plaus[a, b] = plaus[b, a] = 1.0
    n_plaus = 0.5 * np.sum((cand_mat @ plaus) * cand_mat, axis=1)

    if obs_q is not None:
        sat_ok = np.array([1.0 if _check_dom_feasible_cached(u_pack, q, obs_q, c) else 0.0 for c in all_cands], dtype=np.float64)
        if not (sat_ok.any() and not sat_ok.all()):
            sat_ok = np.zeros(m_c, dtype=np.float64)
    else:
        sat_ok = np.zeros(m_c, dtype=np.float64)

    sz_vec = cand_mat.sum(1)
    icc = cand_mat @ cand_mat.T
    ucc = sz_vec[:, None] + sz_vec[None, :] - icc
    j_cc = np.divide(icc, ucc, out=np.zeros_like(icc), where=(ucc > 0))

    return {
        "known": False,
        "cand_list": all_cands,
        "in_base": in_base,
        "in_new": in_new,
        "z_q": z_q,
        "any_uncov": any_uncov,
        "mixed_vec": mixed_vec,
        "pure_uncov": pure_uncov,
        "hw_exact": hw_exact,
        "drop_deltas_by_tau": drop_deltas_by_tau,
        "hw_cov_proj": hw_cov_proj,
        "uncov_q_sup": uncov_q_sup,
        "min_free_pn": min_free_pn,
        "sum_lo_base": cand_mat @ lo_base,
        "sum_lo_v2": cand_mat @ lo_v2,
        "sum_uncov_restore": cand_mat @ uncov_restore,
        "sum_soft_pos": cand_mat @ soft_pos,
        "sum_soft_neg": cand_mat @ soft_neg,
        "sz_vec": sz_vec,
        "free_extra_vec": free_extra_vec,
        "logit_pi_free_gap": logit_pi_gap,
        "n_excl_base": n_excl_base,
        "n_excl_v2": n_excl_v2,
        "n_plaus": n_plaus,
        "sat_ok": sat_ok,
        "j_cc": j_cc,
        "pi_free_q": pi_free_q,
    }


def _prepare_item_core(
    u_pack: dict[str, Any],
    logits_q: np.ndarray,
    ref_attn_q: np.ndarray | None,
    q: int,
    dist_prior: dict[str, float],
    *,
    alpha_sp: float = 0.15,
    lambda_prior_scale: float = 1.0,
    ref_k: int = DEFAULT_REF_K,
    cozoning_prop_cfg: tuple[float, float] | None = None,
    precomputed_p_net: np.ndarray | None = None,
    ablation_regime: str | None = None,
    frozen_menu: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assert "city" not in u_pack and "output_mode" not in u_pack
    sch_ids = u_pack["school_ids"]
    s_len = len(sch_ids)
    by_s = {s: i for i, s in enumerate(sch_ids)}
    pol_mode = u_pack["policy_mode"]

    rr = u_pack["rule_records"][q]
    inc = set(u_pack["inc_sets"][q])
    exc = set(u_pack["exc_sets"][q])
    edges = u_pack["site_edges_list"][q]

    if rr["rule_known"] and rr["rule_school_ids"]:
        ks_raw = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
        ks = list(close_set_indices(ks_raw, inc | ks_raw, exc - ks_raw, edges))
        if not ks:
            ks = sorted(ks_raw)
        return {"known": True, "known_set": ks, "cand_list": [tuple(ks)]}

    avail = [s for s in range(s_len) if s not in exc]
    if not avail:
        ks = [] if pol_mode == "official_release" else [0]
        return {"known": True, "known_set": ks, "cand_list": [tuple(ks)]}

    unit_mat = u_pack["unit_mat"]
    nb_k = extract_topk_reference_neighborhood(u_pack, q, unit_mat, ref_k=ref_k)
    elig, w_k, ok_q, lk_raw = nb_k["elig"], nb_k["w_k"], nb_k["ok_votes_k"], nb_k["local_ref_k"]
    part_q = u_pack["part_prob"][q]
    if u_pack.get("loc_cov_guard", False) and "pool_cov_mask" in u_pack:
        cov_mask = u_pack["pool_cov_mask"] | (ok_q > 0.05)
    else:
        cov_mask = unit_mat.sum(axis=0) > 0.5
    open_mask = u_pack["open_catalog_mask"] | (~cov_mask)

    p_net_raw = (
        precomputed_p_net.astype(np.float64).copy()
        if precomputed_p_net is not None
        else 1.0 / (1.0 + np.exp(-np.clip(logits_q, -30.0, 30.0)))
    )

    comp_mat = u_pack["comp_mat"]
    w_nca, sp_prior = _compute_nca_spatial_prior(u_pack, q, ref_attn_q, ok_q, part_q, ref_k)

    pi_dist_val = 0.50 if ablation_regime == "uncalibrated_multi" else float(dist_prior["pi_dist_free_multi"])
    hyp_weights: dict[tuple[int, ...], float] = collections.defaultdict(float)
    w_scale_u = 0.55 if w_nca.sum() > 1e-8 else 1.0
    for idx_e, ui in enumerate(elig):
        raw_u = set(np.flatnonzero(unit_mat[ui] > 0.5).tolist())
        if not raw_u:
            continue
        cl = close_set_indices(raw_u, inc, exc, edges)
        if not cl:
            continue
        if pi_dist_val < 0.02 and discretionary_extra_schools(cl, inc, exc, edges) >= 1:
            valid_singles = [close_set_indices({s}, inc, exc, edges) for s in raw_u if s not in exc]
            valid_singles = [cs for cs in valid_singles if cs]
            if valid_singles:
                share_w = (w_scale_u * float(w_k[idx_e])) / len(valid_singles)
                for cs in valid_singles:
                    hyp_weights[cs] += share_w
                continue
        hyp_weights[cl] += w_scale_u * float(w_k[idx_e])

    if w_nca.sum() > 1e-8:
        for ci in np.flatnonzero(w_nca > 1e-4):
            raw_c = set(np.flatnonzero(comp_mat[ci] > 0.5).tolist())
            cl = close_set_indices(raw_c, inc, exc, edges)
            if cl:
                hyp_weights[cl] += 0.45 * float(w_nca[ci])

    no_close_ref = len(elig) == 0 and float(np.asarray(u_pack["unit_weights_all"][q]).sum()) <= 1e-6
    has_sc_ref = (
        float(u_pack["has_same_comm_ref"][q])
        if (pol_mode == "full_pub" and not no_close_ref)
        else 0.0
    )
    if has_sc_ref > 0.05:
        raw_sc = set(np.flatnonzero(u_pack["same_comm_vote"][q] >= 0.5).tolist())
        if raw_sc:
            cl_sc = close_set_indices(raw_sc, inc, exc, edges)
            if cl_sc:
                hyp_weights[cl_sc] += 0.35 * has_sc_ref

    tot_hw = sum(hyp_weights.values())
    if tot_hw > 1e-8:
        for k_h in list(hyp_weights.keys()):
            hyp_weights[k_h] /= tot_hw

    pol_q = u_pack["pol_mat"][q]
    soft_pos = pol_q[:, 2].astype(np.float64) if pol_mode == "full_pub" else np.zeros(s_len)
    soft_neg = pol_q[:, 3].astype(np.float64) if pol_mode == "full_pub" else np.zeros(s_len)
    unb_pos = u_pack["unb_pos"][q].astype(np.float64)
    blk_neg = u_pack["blk_neg"][q].astype(np.float64).copy()

    adj_exp, adj_compat, extra_pairs = resolve_pack_cozoning_matrices(u_pack)

    g_scale = float(np.clip(lambda_prior_scale, 0.0, 2.0))
    p_net = p_net_raw.copy()
    decensored_mask = np.zeros(s_len, dtype=bool)
    if cozoning_prop_cfg is not None and ablation_regime != "forced_single":
        alpha_lifted, tau_hw = cozoning_prop_cfg
        eff_alpha_lift = alpha_lifted * g_scale
        lifted_q = set(u_pack["lifted_exc_sets"][q])
        for s_l in lifted_q:
            if s_l not in exc and soft_neg[s_l] < 0.5:
                blk_neg[s_l] = 0.0
        if eff_alpha_lift > 0.0 and lifted_q:
            top_raw = max(avail, key=lambda s: float(p_net_raw[s]))
            hw_top = sum(w for h, w in hyp_weights.items() if top_raw in h)
            for s_l in lifted_q:
                if s_l in exc or soft_neg[s_l] > 0.5:
                    continue
                if not (adj_compat[top_raw, s_l] or (s_l, top_raw) in edges or (top_raw, s_l) in edges):
                    continue
                hw_joint = sum(w for h, w in hyp_weights.items() if len(h) >= 2 and s_l in h and top_raw in h)
                if hw_joint >= tau_hw:
                    cond_coz = min(1.0, max(hw_joint, hw_joint / max(hw_top, 1e-6)))
                    p_restored = float(np.clip(eff_alpha_lift * float(p_net_raw[top_raw]) * cond_coz, 0.0, 0.92))
                    if p_restored > float(p_net[s_l]):
                        p_net[s_l] = p_restored
                        decensored_mask[s_l] = True

    eff_alpha_sp = float(np.clip(alpha_sp * g_scale, 0.0, 0.95))
    raw_p = p_net.copy()
    blend_mask = cov_mask & ~decensored_mask
    if eff_alpha_sp > 0.0 and blend_mask.any():
        raw_p[blend_mask] = (1.0 - eff_alpha_sp) * p_net[blend_mask] + eff_alpha_sp * sp_prior[blend_mask]

    loc_free_multi = sum(
        w_h for h_c, w_h in hyp_weights.items()
        if discretionary_extra_schools(h_c, inc, exc, edges) >= 1
    )
    if ablation_regime == "uncalibrated_multi":
        pi_free_q = 0.50
        logit_pi_gap = 0.0
        beta_card_q = 0.35 * g_scale
    else:
        nu_q = float(nb_k["near_prox"]) if tot_hw > 1e-6 else 0.0
        pi_dist = float(dist_prior["pi_dist_free_multi"])
        w_loc = 0.50 * nu_q * min(1.0, pi_dist / 0.05)
        pi_free_q = float(np.clip((1.0 - w_loc) * pi_dist + w_loc * loc_free_multi, 1e-4, 0.98))
        logit_pi_free = float(np.log(pi_free_q / (1.0 - pi_free_q)))
        logit_pi_gap = min(0.0, logit_pi_free - LOGIT_PI_NEUTRAL)
        beta_card_raw = 1.0 - 0.65 * min(1.0, pi_free_q / PI_MULTI_NEUTRAL)
        beta_card_q = float(np.clip(beta_card_raw * g_scale, 0.0, 1.0))

    lk_anchored = 1.0 if (ablation_regime != "uncalibrated_multi" and float(dist_prior["pi_dist_free_multi"]) < 0.02) else lk_raw

    def make_cal_p(rp_v: np.ndarray, adj_m: np.ndarray, allow_net_second: bool) -> np.ndarray:
        top_s = max(avail, key=lambda s: float(raw_p[s]))
        ptn = [s for s in avail if s != top_s and adj_m[top_s, s]]
        mp_p = max((float(raw_p[s]) for s in ptn), default=0.0)
        sec_pn = max((float(p_net[s]) for s in avail if s != top_s), default=0.0)
        has_mh = any(len(h) >= 2 and top_s in h and w >= 0.28 for h, w in hyp_weights.items())
        ep_sec_pn = (
            max((float(p_net[s]) for s in avail if s != top_s and (top_s, s) in extra_pairs and soft_neg[s] < 0.5), default=0.0)
            if extra_pairs
            else 0.0
        )
        if ep_sec_pn >= 0.35:
            lk_eff = max(lk_anchored, min(2.0, float(len(inc)) + float(raw_p[top_s]) + ep_sec_pn))
        elif len(inc) <= 1 and (not ptn or (mp_p < 0.14 and not has_mh)):
            allow_sec = allow_net_second and sec_pn >= 0.32 and (pi_free_q >= 0.12)
            lk_eff = max(1.35, lk_anchored) if allow_sec else 1.0
        else:
            lk_eff = lk_anchored

        pv = np.clip(rp_v.astype(np.float64), 1e-5, 1.0 - 1e-5).copy()
        free = [s for s in range(s_len) if s not in inc and s not in exc]
        for s in inc:
            pv[s] = 1.0 - 1e-4
        for s in exc:
            pv[s] = 1e-5
        if free and beta_card_q > 1e-8:
            cur_tot = float(len(inc) + pv[free].sum())
            tgt_tot = (1.0 - beta_card_q) * cur_tot + beta_card_q * lk_eff
            tgt_free = max(0.10 if inc else 0.85, tgt_tot - len(inc))
            eta_f = np.log(pv[free] / (1.0 - pv[free]))
            sh = solve_shift_for_target_sum(eta_f, tgt_free)
            pv[free] = 1.0 / (1.0 + np.exp(-np.clip(eta_f + sh, -30.0, 30.0)))
        return pv

    p_base = make_cal_p(raw_p, adj_exp, False)
    p_v2 = make_cal_p(raw_p, adj_compat, True)
    p_pure = make_cal_p(p_net, adj_compat, True)

    ranked_base = sorted(avail, key=lambda s: (-float(p_base[s]), s))
    ranked_v2 = sorted(avail, key=lambda s: (-float(p_v2[s]), s))

    def build_h0(ranked: list[int], p_vec: np.ndarray, adj_m: np.ndarray) -> set[tuple[int, ...]]:
        pool = set(hyp_weights.keys())
        for s in ranked[:12]:
            cl1 = close_set_indices({s}, inc, exc, edges)
            if cl1:
                pool.add(cl1)
        for m_k in range(2, min(14, len(ranked) + 1)):
            cl = close_set_indices(set(ranked[:m_k]), inc, exc, edges)
            if cl:
                pool.add(cl)
        t8 = ranked[:8]
        for sa in t8:
            p_list = [sa] + [sb for sb in t8 if sb != sa and adj_m[sa, sb] and p_vec[sb] >= 0.18]
            if len(p_list) >= 2:
                for m_p in range(2, len(p_list) + 1):
                    sub = p_list[:m_p]
                    if all(adj_m[sub[x_i], sub[x_j]] for x_i in range(len(sub)) for x_j in range(x_i + 1, len(sub))):
                        cl_p = close_set_indices(set(sub), inc, exc, edges)
                        if cl_p:
                            pool.add(cl_p)
        if extra_pairs:
            t8_set = set(t8)
            avail_set = set(avail)
            for sa, sb in sorted(extra_pairs):
                if sa in t8_set and sb in avail_set and soft_neg[sa] < 0.5 and soft_neg[sb] < 0.5:
                    if float(p_vec[sb]) >= 0.10 or float(p_net[sb]) >= 0.16:
                        cl_ep = close_set_indices({sa, sb}, inc, exc, edges)
                        if cl_ep:
                            pool.add(cl_ep)
        th4 = [h for h, _ in sorted(hyp_weights.items(), key=lambda kv: -kv[1])[:4]]
        for i_h in range(len(th4)):
            for j_h in range(i_h + 1, len(th4)):
                for comb in (set(th4[i_h]) | set(th4[j_h]), set(th4[i_h]) & set(th4[j_h])):
                    if comb:
                        cl = close_set_indices(comb, inc, exc, edges)
                        if cl:
                            pool.add(cl)
        return pool

    base_pool = build_h0(ranked_base, p_base, adj_exp)
    new_pool = build_h0(ranked_v2, p_v2, adj_compat)
    obs_q = _get_obs_tuple_cached(u_pack, q)

    top_seeds = [h for h, w in sorted(hyp_weights.items(), key=lambda kv: -kv[1]) if w >= 0.15][:3]
    for h in top_seeds:
        if len(h) >= 2:
            for s_rem in h:
                if s_rem not in inc and (
                    soft_neg[s_rem] > 0.5
                    or (p_v2[s_rem] < 0.40 and p_net[s_rem] < 0.22 and unb_pos[s_rem] < 0.28 and blk_neg[s_rem] > 0.30)
                ):
                    cl_d = close_set_indices(set(h) - {s_rem}, inc, exc, edges)
                    if cl_d and set(cl_d) == (set(h) - {s_rem}):
                        new_pool.add(cl_d)
        if len(h) <= 4:
            for s_add in ranked_v2[:6]:
                if s_add not in h and soft_neg[s_add] < 0.5:
                    if p_net[s_add] >= 0.30 or soft_pos[s_add] > 0.5 or (open_mask[s_add] and p_net[s_add] >= 0.16):
                        cl_a = close_set_indices(set(h) | {s_add}, inc, exc, edges)
                        if cl_a:
                            new_pool.add(cl_a)

    if frozen_menu is not None:
        from .scoped_policy import frozen_pools
        base_pool, new_pool = frozen_pools(frozen_menu, u_pack, q, "standard", inc, exc, edges)
    all_cands = sorted(base_pool | new_pool, key=lambda c: (len(c), c))
    m_c = len(all_cands)
    cand_mat = np.zeros((m_c, s_len), dtype=np.float64)
    in_base = np.array([c in base_pool for c in all_cands], dtype=bool)
    in_new = np.array([c in new_pool for c in all_cands], dtype=bool)

    any_uncov = np.zeros(m_c, dtype=np.float64)
    mixed_vec = np.zeros(m_c, dtype=np.float64)
    pure_uncov = np.zeros(m_c, dtype=np.float64)
    hw_exact = np.zeros(m_c, dtype=np.float64)
    hw_cov_proj = np.zeros(m_c, dtype=np.float64)
    uncov_q_sup = np.zeros(m_c, dtype=np.float64)
    min_free_pn = np.ones(m_c, dtype=np.float64)
    free_extra_vec = np.zeros(m_c, dtype=np.float64)

    for ci, c in enumerate(all_cands):
        c_idx = list(c)
        cand_mat[ci, c_idx] = 1.0
        cov_c = cov_mask[c_idx]
        has_u = not bool(cov_c.all())
        any_uncov[ci] = 1.0 if has_u else 0.0
        mixed_vec[ci] = 1.0 if (has_u and cov_c.any()) else 0.0
        pure_uncov[ci] = 1.0 if (not cov_c.any()) else 0.0
        hwe = hyp_weights.get(c, 0.0)
        hw_exact[ci] = hwe
        df_raw = float(discretionary_extra_schools(c, inc, exc, edges))
        if (
            extra_pairs
            and df_raw > 0.0
            and len(c_idx) >= 2
            and min(float(p_net[s]) for s in c_idx) >= 0.35
            and all((c_idx[i_a], c_idx[i_b]) in extra_pairs for i_a in range(len(c_idx)) for i_b in range(i_a + 1, len(c_idx)))
        ):
            free_extra_vec[ci] = 0.15 * df_raw
        else:
            free_extra_vec[ci] = df_raw

        if has_u and cov_c.any():
            cl_cov = close_set_indices({s for s in c_idx if cov_mask[s]}, inc, exc, edges)
            if cl_cov:
                hw_cov_proj[ci] = max(0.0, hyp_weights.get(cl_cov, 0.0) - hwe)
        if has_u:
            u_mems = [s for s in c_idx if not cov_mask[s]]
            d_u = max((float(u_pack["dist_qs"][q, s]) if u_pack["valid_camp"][s] else 2500.0) for s in u_mems)
            uncov_q_sup[ci] = min(float(p_net[s]) for s in u_mems) * float(np.exp(-d_u / 1500.0))
        if len(c_idx) >= 2:
            free_m = [s for s in c_idx if s not in inc]
            if free_m:
                min_free_pn[ci] = min(float(p_net[s]) + 0.35 * float(soft_pos[s]) for s in free_m)

    drop_deltas_by_tau = _compute_drop_deltas_by_tau(
        all_cands, new_pool, hyp_weights, inc, exc, edges, soft_neg, p_v2, p_net, unb_pos, blk_neg
    )

    max_all_p = max((float(p_net[s]) for s in avail), default=1e-4)
    max_uncov_p = max((float(p_net[s]) for s in avail if not cov_mask[s]), default=0.0)
    uncov_comp = min(1.5, max_uncov_p / max(max_all_p, 0.12))
    sc_conf = has_sc_ref
    z_q = np.array([
        1.0,
        nb_k["agr_jac"] * nb_k["near_prox"] + 0.5 * sc_conf,
        -(1.0 - nb_k["agr_jac"]),
        -(1.0 - nb_k["near_prox"]),
        -uncov_comp,
    ], dtype=np.float64)

    lo_base = np.log(p_base / (1.0 - p_base))
    lo_v2 = np.log(p_v2 / (1.0 - p_v2))
    lo_pure = np.log(p_pure / (1.0 - p_pure))
    uncov_restore = np.where(~cov_mask, np.maximum(0.0, lo_pure - lo_v2), 0.0)

    excl_base = (~adj_exp).astype(np.float64)
    excl_v2 = (~adj_compat).astype(np.float64)
    n_excl_base = 0.5 * np.sum((cand_mat @ excl_base) * cand_mat, axis=1)
    n_excl_v2 = 0.5 * np.sum((cand_mat @ excl_v2) * cand_mat, axis=1)

    plaus = np.zeros((s_len, s_len), dtype=np.float64)
    for a in ranked_v2[:10]:
        for b in ranked_v2[:10]:
            if a < b and not adj_compat[a, b] and soft_neg[a] < 0.5 and soft_neg[b] < 0.5:
                min_pn = min(float(p_net[a]), float(p_net[b]))
                has_open = bool(open_mask[a] or open_mask[b])
                plaus_sup = (
                    min_pn >= 0.22
                    or ((soft_pos[a] + soft_pos[b] > 0.5) and min_pn >= 0.08)
                    or (has_open and min_pn >= 0.15)
                )
                if plaus_sup and _check_dom_feasible_cached(u_pack, q, obs_q, (a, b)):
                    plaus[a, b] = plaus[b, a] = 1.0
    n_plaus = 0.5 * np.sum((cand_mat @ plaus) * cand_mat, axis=1)

    if obs_q is not None:
        sat_ok = np.array([
            1.0 if _check_dom_feasible_cached(u_pack, q, obs_q, c) else 0.0
            for c in all_cands
        ], dtype=np.float64)
        if not (sat_ok.any() and not sat_ok.all()):
            sat_ok = np.zeros(m_c, dtype=np.float64)
    else:
        sat_ok = np.zeros(m_c, dtype=np.float64)

    sz_vec = cand_mat.sum(1)
    icc = cand_mat @ cand_mat.T
    ucc = sz_vec[:, None] + sz_vec[None, :] - icc
    j_cc = np.divide(icc, ucc, out=np.zeros_like(icc), where=(ucc > 0))

    return {
        "known": False,
        "cand_list": all_cands,
        "in_base": in_base,
        "in_new": in_new,
        "z_q": z_q,
        "any_uncov": any_uncov,
        "mixed_vec": mixed_vec,
        "pure_uncov": pure_uncov,
        "hw_exact": hw_exact,
        "drop_deltas_by_tau": drop_deltas_by_tau,
        "hw_cov_proj": hw_cov_proj,
        "uncov_q_sup": uncov_q_sup,
        "min_free_pn": min_free_pn,
        "sum_lo_base": cand_mat @ lo_base,
        "sum_lo_v2": cand_mat @ lo_v2,
        "sum_uncov_restore": cand_mat @ uncov_restore,
        "sum_soft_pos": cand_mat @ soft_pos,
        "sum_soft_neg": cand_mat @ soft_neg,
        "sz_vec": sz_vec,
        "free_extra_vec": free_extra_vec,
        "logit_pi_free_gap": logit_pi_gap,
        "n_excl_base": n_excl_base,
        "n_excl_v2": n_excl_v2,
        "n_plaus": n_plaus,
        "sat_ok": sat_ok,
        "j_cc": j_cc,
        "pi_free_q": pi_free_q,
    }
