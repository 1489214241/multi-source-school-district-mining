"""Module 03 Submodule A: Symbolic Feasibility Auditing, Regime Priors & Reference Neighborhoods (`decoder_constraints.py`)."""
from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np

from .schemas import close_set_indices, discretionary_extra_schools

EPS0 = 0.015
PARETO_DISC_MIN_GAIN = 0.0004
PACE_PARETO_DISC_MIN_GAIN = 0.0015
EMP_BAYES_POOL_PSEUDOCOUNT = 12.0
PI_MULTI_NEUTRAL = 0.25
LOGIT_PI_NEUTRAL = math.log(PI_MULTI_NEUTRAL / (1.0 - PI_MULTI_NEUTRAL))
DELTA_TAU_LOGIT_SLOPE = 4.0
DEFAULT_REF_K = 16
PACE_TAU_RC_GRID: tuple[float, ...] = (0.75, 0.65, 0.55, 0.45)

UNIFIED_DISCRETE_SCORER_GRID: tuple[tuple, ...] = (
    ("M0_PureMarginal",      0.00, 0.00, 0.35, 0.00, 0.00, 0.00, 0.00, False),
    ("M1_PureMarginal_Pol",  0.00, 0.00, 0.35, 0.45, 0.70, 0.00, 0.00, False),
    ("M2_WeakRef_Pol",       0.35, 0.35, 0.35, 0.50, 0.80, 0.35, 0.40, True),
    ("S0_BasePool_AdapOnly", 1.00, 0.00, 0.35, 0.00, 0.00, 0.00, 0.00, False),
    ("S1_V2Pool_Drop35",     1.00, 0.55, 0.35, 0.55, 0.85, 0.45, 0.55, True),
    ("S2_V2Pool_Drop32",     1.00, 0.65, 0.32, 0.65, 1.00, 0.55, 0.75, True),
    ("S3_V2Pool_Sharp",      1.10, 0.75, 0.35, 0.75, 1.15, 0.60, 0.90, True),
    ("S4_V2Pool_Conservative", 0.95, 0.45, 0.30, 0.50, 0.80, 0.35, 0.50, True),
    ("S5_V2Pool_Drop36",     1.05, 0.70, 0.36, 0.70, 1.05, 0.55, 0.85, True),
    ("S6_V2Pool_Balanced",   1.00, 0.60, 0.33, 0.60, 0.95, 0.50, 0.65, True),
)

ALPHA_SP_GRID: tuple[float, ...] = (0.00, 0.15, 0.25)
BASE_LIK_GRID: tuple[tuple[float, float, float], ...] = (
    (0.80, -0.35, 2.0),
    (0.85, -0.30, 2.0),
    (0.90, -0.25, 2.2),
    (1.00, -0.20, 2.5),
)
KAPPA_CARD_GRID: tuple[float, ...] = (0.65, 1.00, 1.35)
COMM_PRIOR_WEIGHT_GRID: tuple[float, ...] = (0.0, 0.35, 0.45, 0.55, 0.65, 0.75)
MARGINAL_THRESH_GRID: tuple[float, ...] = (0.22, 0.28, 0.34, 0.40, 0.46, 0.52, 0.58, 0.65, 0.72)


def solve_shift_for_target_sum(eta: np.ndarray, target_k: float) -> float:
    lo, hi = -12.0, 12.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        s = float((1.0 / (1.0 + np.exp(-np.clip(eta + mid, -30.0, 30.0)))).sum())
        if s < target_k:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_shift_free(eta_free: np.ndarray, target_free: float) -> float:
    if len(eta_free) == 0 or target_free <= 1e-4:
        return -12.0
    return solve_shift_for_target_sum(eta_free, target_free)


def _check_dom_feasible_cached(u_pack: dict[str, Any], q: int, obs_q: Any, idx_tuple: tuple[int, ...]) -> bool:
    dom = u_pack.get("dom")
    if dom is None or obs_q is None:
        return True
    f_cache = u_pack.setdefault("_feas_cache", {})
    key = (int(q), idx_tuple)
    if key not in f_cache:
        sch_ids = u_pack["school_ids"]
        f_cache[key] = bool(dom.feasible(obs_q, frozenset(sch_ids[i] for i in idx_tuple)))
    return f_cache[key]


def _get_obs_tuple_cached(u_pack: dict[str, Any], q: int) -> Any:
    dom = u_pack.get("dom")
    obs_list = u_pack.get("site_obs_facts")
    if dom is None or obs_list is None or u_pack.get("policy_mode") != "full_pub":
        return None
    o_cache = u_pack.setdefault("_obs_tuple_cache", {})
    qi = int(q)
    if qi not in o_cache:
        o_cache[qi] = dom.obs_tuple(obs_list[qi])
    return o_cache[qi]


def compute_single_ref_counts(umat: np.ndarray) -> np.ndarray:
    row_sums = umat.sum(axis=1)
    single_mask = (row_sums > 0.5) & (row_sums < 1.5)
    if single_mask.any():
        return umat[single_mask].sum(axis=0).astype(np.float64)
    return np.zeros(umat.shape[1], dtype=np.float64)


def get_complete_single_ref_counts(u_pack: dict[str, Any]) -> np.ndarray:
    cached = u_pack.get("_complete_single_refs")
    if cached is not None:
        return cached
    ref_mat = u_pack.get("complete_ref_unit_mat")
    if ref_mat is None:
        ref_mat = u_pack.get("pool_unit_mat", u_pack["unit_mat"])
    res = compute_single_ref_counts(ref_mat)
    u_pack["_complete_single_refs"] = res
    return res


def verify_manifest_zero_violations(
    u_pack: dict[str, Any],
    queries: np.ndarray,
    pred_school_lists: list[list[str]],
    arm_label: str,
    *,
    orig_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sch_ids = u_pack["school_ids"]
    by_s = {s: i for i, s in enumerate(sch_ids)}
    pol_mode = u_pack["policy_mode"]
    manifest = orig_manifest if orig_manifest is not None else u_pack.get("decision_manifest")

    empty_cnt = 0
    viol_cnt = 0
    multi_cnt = 0
    known_cnt = 0

    for ri, q in enumerate(queries):
        q = int(q)
        pred_sids = pred_school_lists[ri]
        pred_set = set(pred_sids)
        if len(pred_set) >= 2:
            multi_cnt += 1
        rr = u_pack["rule_records"][q]
        if rr["rule_known"] and rr["rule_school_ids"]:
            known_cnt += 1

        inc = set(u_pack["inc_sets"][q])
        exc = set(u_pack["exc_sets"][q])
        edges = u_pack["site_edges_list"][q]
        avail = [i for i in range(len(sch_ids)) if i not in exc]

        if not pred_set:
            empty_cnt += 1
            if not (pol_mode == "official_release" and len(avail) == 0):
                viol_cnt += 1
                raise AssertionError(f"[{arm_label}] Illegal empty prediction at {u_pack['district']} q={q}")
            continue

        pred_idx = {by_s[s] for s in pred_set}
        if pred_idx & exc:
            viol_cnt += 1
            raise AssertionError(f"[{arm_label}] Excluded school predicted at {u_pack['district']} q={q}")
        if not (inc <= pred_idx):
            viol_cnt += 1
            raise AssertionError(f"[{arm_label}] Missing mandatory include at {u_pack['district']} q={q}")
        for a, b in edges:
            if a in pred_idx and b not in exc and b not in pred_idx:
                viol_cnt += 1
                raise AssertionError(f"[{arm_label}] Broken shared-edge closure at {u_pack['district']} q={q}")

        if manifest is not None and "checked_policy" in manifest:
            sid = manifest["site_ids"][q]
            packet = manifest["checked_policy"]
            facts = packet["sites"].get(sid, {})
            if orig_manifest is not None and "forbidden" in orig_manifest:
                forb_orig = np.asarray(orig_manifest["forbidden"][q], dtype=bool)
                prohibited = {sch_ids[i] for i in np.flatnonzero(forb_orig)} & {sch_ids[i] for i in exc}
            else:
                prohibited = {sch_ids[i] for i in exc}
            m_edges = [*packet["shared"], *facts.get("shared", ())]
            m_excl = set(prohibited) | set(facts.get("exclude", ()))
            while True:
                add_e = {a_s for a_s, b_s in m_edges if b_s in m_excl} - m_excl
                if not add_e:
                    break
                m_excl.update(add_e)
            unresolved = set(facts.get("include", ())) & m_excl
            if (
                (pred_set & m_excl)
                or (set(facts.get("include", ())) - unresolved - pred_set)
                or any(b_s not in pred_set for a_s, b_s in m_edges if a_s in pred_set and b_s not in m_excl)
            ):
                viol_cnt += 1
                raise AssertionError(
                    f"[{arm_label}] Manifest checked_policy violation at {u_pack['district']} q={q} ({sid})"
                )

    return {
        "queries": int(len(queries)),
        "empty_predictions": int(empty_cnt),
        "policy_violations": int(viol_cnt),
        "multischool_predictions": int(multi_cnt),
        "multischool_rate": round(multi_cnt / max(1, len(queries)), 6),
        "rule_known_queries": int(known_cnt),
    }


def compute_source_empirical_regime_stats(
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
) -> dict[str, Any]:
    grp_free_multi: dict[str, list[float]] = collections.defaultdict(list)
    grp_raw_multi: dict[str, list[float]] = collections.defaultdict(list)
    grp_card: dict[str, list[float]] = collections.defaultdict(list)
    implicit_multi_hits = 0
    total_multi_sites = 0

    for sd in sources:
        pk = packs_by_sd[sd]
        sup = src_sup_by_sd[sd]
        va_idx = sup["va_idx"]
        labels = sup["labels"]
        adj_exp = pk["adj_explicit"]

        for q in va_idx:
            q = int(q)
            ys = sorted(np.flatnonzero(labels[q] > 0.5).tolist())
            if not ys:
                continue
            gk = f"{sd}::{pk['groups'][q]}"
            inc = set(pk["inc_sets"][q])
            exc = set(pk["exc_sets"][q])
            edges = pk["site_edges_list"][q]
            dfree = discretionary_extra_schools(ys, inc, exc, edges)
            grp_free_multi[gk].append(1.0 if dfree >= 1 else 0.0)
            grp_raw_multi[gk].append(1.0 if len(ys) >= 2 else 0.0)
            grp_card[gk].append(float(len(ys)))
            if len(ys) >= 2:
                total_multi_sites += 1
                if any(not adj_exp[ys[i], ys[j]] for i in range(len(ys)) for j in range(i + 1, len(ys))):
                    implicit_multi_hits += 1

    pi_src_free_multi = float(np.mean([np.mean(v) for v in grp_free_multi.values()])) if grp_free_multi else 0.0
    pi_src_raw_multi = float(np.mean([np.mean(v) for v in grp_raw_multi.values()])) if grp_raw_multi else 0.0
    mean_src_card = float(np.mean([np.mean(v) for v in grp_card.values()])) if grp_card else 1.0
    psi_implicit = float(implicit_multi_hits / total_multi_sites) if total_multi_sites > 0 else 0.0

    return {
        "source_groups": len(grp_free_multi),
        "pi_src_free_multi": round(pi_src_free_multi, 6),
        "pi_src_raw_multi": round(pi_src_raw_multi, 6),
        "mean_src_cardinality": round(mean_src_card, 6),
        "psi_src_implicit_cozoning": round(psi_implicit, 6),
    }


def normalize_extra_cozone_pairs(u_pack: dict[str, Any], raw_pairs: Any = None) -> set[tuple[int, int]]:
    """Normalize optional public policy co-zoning pairs into symmetric `(i, j)` school index pairs."""
    if raw_pairs is None:
        raw_pairs = u_pack.get("_public_cozone_pairs")
        if raw_pairs is None:
            raw_pairs = u_pack.get("public_cozone_pairs")
    if raw_pairs is None:
        return set()
    if isinstance(raw_pairs, tuple) and len(raw_pairs) == 2 and isinstance(raw_pairs[1], np.ndarray):
        raw_pairs = raw_pairs[0]

    sch_ids = u_pack["school_ids"]
    s_len = len(sch_ids)
    if isinstance(raw_pairs, np.ndarray):
        if raw_pairs.ndim == 2 and raw_pairs.shape == (s_len, s_len):
            ii, jj = np.nonzero(raw_pairs > 0.5)
            return {(int(i), int(j)) for i, j in zip(ii, jj) if int(i) != int(j)}
        return set()

    by_s = {str(s): idx for idx, s in enumerate(sch_ids)}
    out: set[tuple[int, int]] = set()
    for item in raw_pairs:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        a_raw, b_raw = item
        if isinstance(a_raw, (int, np.integer)) and isinstance(b_raw, (int, np.integer)):
            ia, ib = int(a_raw), int(b_raw)
        else:
            sa, sb = str(a_raw), str(b_raw)
            if sa not in by_s or sb not in by_s:
                continue
            ia, ib = by_s[sa], by_s[sb]
        if 0 <= ia < s_len and 0 <= ib < s_len and ia != ib:
            out.add((ia, ib))
            out.add((ib, ia))
    return out


def resolve_pack_cozoning_matrices(u_pack: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, set[tuple[int, int]]]:
    """Return `(adj_explicit, adj_compat, extra_pairs)` augmented with optional public co-zoning pairs."""
    adj_exp = u_pack["adj_explicit"]
    adj_compat = u_pack["adj_compat"]
    extra_pairs = normalize_extra_cozone_pairs(u_pack)
    if not extra_pairs:
        return adj_exp, adj_compat, extra_pairs
    adj_exp_aug = adj_exp.copy()
    adj_compat_aug = adj_compat.copy()
    for ia, ib in extra_pairs:
        adj_exp_aug[ia, ib] = adj_exp_aug[ib, ia] = True
        adj_compat_aug[ia, ib] = adj_compat_aug[ib, ia] = True
    return adj_exp_aug, adj_compat_aug, extra_pairs


def compute_district_pool_regime_prior(
    u_pack: dict[str, Any], src_regime: dict[str, Any]
) -> dict[str, float]:
    assert "city" not in u_pack and "output_mode" not in u_pack, "Zero-switch violation!"
    pool_mat = u_pack.get("pool_unit_mat", u_pack["unit_mat"])
    n_units = int(len(pool_mat))
    shared_global = u_pack.get("global_shared_edges", [])
    pool_u0 = u_pack.get("pool_unit_u0")
    free_multi_units = 0
    for u in range(n_units):
        us = sorted(np.flatnonzero(pool_mat[u] > 0.5).tolist())
        if len(us) >= 2:
            if pool_u0 is not None and u < len(pool_u0) and int(pool_u0[u]) >= 0:
                q_u = int(pool_u0[u])
                df = discretionary_extra_schools(
                    us,
                    set(u_pack["inc_sets"][q_u]),
                    set(u_pack["exc_sets"][q_u]),
                    u_pack["site_edges_list"][q_u],
                )
            else:
                df = discretionary_extra_schools(us, set(), set(), shared_global)
            if df >= 1:
                free_multi_units += 1

    pi_src = float(src_regime["pi_src_free_multi"])
    m0 = EMP_BAYES_POOL_PSEUDOCOUNT
    pi_dist_free = (free_multi_units + m0 * pi_src) / max(1.0, n_units + m0)

    s_len = len(u_pack["school_ids"])
    adj_exp, _, _ = resolve_pack_cozoning_matrices(u_pack)
    n_exp_pairs = int(max(0, (int(adj_exp.sum()) - s_len) // 2))
    pol_share_ratio = min(1.0, n_exp_pairs / max(1, s_len))

    return {
        "pool_units": n_units,
        "pool_free_multi_units": int(free_multi_units),
        "pool_raw_free_multi_rate": round(free_multi_units / max(1, n_units), 6),
        "pi_dist_free_multi": float(np.clip(pi_dist_free, 1e-4, 0.98)),
        "explicit_cozoned_school_pairs": n_exp_pairs,
        "policy_explicit_share_ratio": round(pol_share_ratio, 6),
    }


def extract_topk_reference_neighborhood(
    u_pack: dict[str, Any], q: int, unit_mat: np.ndarray, ref_k: int = DEFAULT_REF_K
) -> dict[str, Any]:
    k_eff = max(1, int(ref_k))
    use_cache = unit_mat is u_pack["unit_mat"]
    if use_cache:
        nb_cache = u_pack.setdefault("_nb_cache", {})
        ck = (int(q), k_eff)
        if ck in nb_cache:
            return nb_cache[ck]

    s_len = len(u_pack["school_ids"])
    qg = u_pack["groups"][q]
    u_xy = u_pack["unit_xy"]
    u_grp = u_pack["unit_grp"]
    uw_by_k = u_pack.get("unit_weights_by_k")
    if uw_by_k is not None and k_eff in uw_by_k and unit_mat.shape[0] == uw_by_k[k_eff].shape[1]:
        u_w = uw_by_k[k_eff][q]
    else:
        u_w = u_pack["unit_weights_all"][q]

    elig_all = np.flatnonzero((u_w > 1e-6) & (u_grp != qg) & (unit_mat.sum(axis=1) > 0.5))
    if len(elig_all) == 0:
        res_empty = {
            "elig": elig_all,
            "w_k": np.zeros(0, dtype=np.float64),
            "ok_votes_k": u_pack["ok_votes"][q].astype(np.float64),
            "local_ref_k": float(u_pack["local_ref_k"][q]),
            "agr_jac": 0.0,
            "near_prox": 0.0,
        }
        if use_cache:
            nb_cache[ck] = res_empty
        return res_empty

    if len(elig_all) > k_eff:
        ord_top = np.argsort(-u_w[elig_all], kind="stable")[:k_eff]
        elig = elig_all[ord_top]
    else:
        elig = elig_all

    w_k = u_w[elig].astype(np.float64)
    w_k /= w_k.sum()

    umat_e = unit_mat[elig].astype(np.float64)
    ok_votes_k = w_k @ umat_e
    if ok_votes_k.shape[0] != s_len:
        ok_votes_k = u_pack["ok_votes"][q].astype(np.float64)
    local_k_val = float(np.clip(w_k @ umat_e.sum(axis=1), 1.0, 5.0))

    d_raw = np.linalg.norm(u_xy[elig] - u_pack["coords"][q], axis=1)
    near_prox = float(np.exp(-float(w_k @ d_raw) / 600.0))

    ord_c = np.argsort(-w_k, kind="stable")[: min(6, len(elig))]
    sub_u = elig[ord_c]
    sub_w = w_k[ord_c].copy()
    sub_w /= sub_w.sum()
    sets_list = [set(np.flatnonzero(unit_mat[ui] > 0.5).tolist()) for ui in sub_u]
    if len(sets_list) >= 2:
        num, den = 0.0, 0.0
        for i in range(len(sets_list)):
            for j in range(i + 1, len(sets_list)):
                wij = float(sub_w[i] * sub_w[j])
                u_len = len(sets_list[i] | sets_list[j])
                num += wij * (len(sets_list[i] & sets_list[j]) / u_len if u_len > 0 else 0.0)
                den += wij
        agr_jac = num / max(den, 1e-8)
    else:
        agr_jac = 1.0

    res = {
        "elig": elig,
        "w_k": w_k,
        "ok_votes_k": ok_votes_k,
        "local_ref_k": local_k_val,
        "agr_jac": agr_jac,
        "near_prox": near_prox,
    }
    if use_cache:
        nb_cache[ck] = res
    return res


def complete_rule_known_superset_canonical(
    u_pack: dict[str, Any],
    logits_q: np.ndarray,
    attn_q: np.ndarray | None,
    q: int,
    dist_prior: dict[str, float],
    tau_rc: float | None,
    *,
    delta_tau: float = 0.0,
    ref_k: int = DEFAULT_REF_K,
    precomputed_p_net: np.ndarray | None = None,
) -> list[int]:
    rr = u_pack["rule_records"][q]
    by_s = {s: i for i, s in enumerate(u_pack["school_ids"])}
    s_len = len(u_pack["school_ids"])
    ks = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
    inc = set(u_pack["inc_sets"][q]) | ks
    exc = set(u_pack["exc_sets"][q]) - inc
    edges = u_pack["site_edges_list"][q]
    base_closed = list(close_set_indices(ks, inc, exc, edges))

    if (
        tau_rc is None
        or not ks
        or bool(rr.get("complete_proved", False))
        or not bool(rr.get("superset_open", False))
        or float(dist_prior["pi_dist_free_multi"]) < 0.05
    ):
        return base_closed if base_closed else sorted(ks)

    tau_eff = float(np.clip(tau_rc + delta_tau, 0.25, 0.98))
    p_net = (
        precomputed_p_net.astype(np.float64).copy()
        if precomputed_p_net is not None
        else 1.0 / (1.0 + np.exp(-np.clip(logits_q, -30.0, 30.0)))
    )

    umat = u_pack["unit_mat"]
    nb_k = extract_topk_reference_neighborhood(u_pack, q, umat, ref_k=ref_k)
    elig = nb_k["elig"]
    w_k = nb_k["w_k"]
    ok_k = nb_k["ok_votes_k"]

    sup_vote = np.zeros(s_len, dtype=np.float64)
    for idx_e, ui in enumerate(elig):
        uset = set(np.flatnonzero(umat[ui] > 0.5).tolist())
        if ks <= uset:
            for s_ex in (uset - ks):
                sup_vote[s_ex] += float(w_k[idx_e])

    qg = u_pack["groups"][q]
    nca_cv = np.zeros(s_len, dtype=np.float64)
    if attn_q is not None and len(u_pack["comp_sites"]) > 0 and len(u_pack["ref_to_comp"]) == len(attn_q):
        r2c = u_pack["ref_to_comp"]
        vm = r2c >= 0
        w_nca = np.zeros(len(u_pack["comp_sites"]), dtype=np.float64)
        if vm.any():
            np.add.at(w_nca, r2c[vm], attn_q[vm])
        w_nca = np.where(u_pack["comp_groups"] != qg, w_nca, 0.0)
        if len(w_nca) > max(1, int(ref_k)):
            keep_idx = np.argsort(-w_nca, kind="stable")[: max(1, int(ref_k))]
            w_mask = np.zeros_like(w_nca, dtype=bool)
            w_mask[keep_idx] = True
            w_nca = np.where(w_mask, w_nca, 0.0)
        if w_nca.sum() > 1e-8:
            w_nca /= w_nca.sum()
            nca_cv = w_nca @ u_pack["comp_mat"]

    _, adj_compat, _ = resolve_pack_cozoning_matrices(u_pack)
    obs_q = _get_obs_tuple_cached(u_pack, q)
    soft_neg = u_pack["pol_mat"][q, :, 3] if u_pack["policy_mode"] == "full_pub" else np.zeros(s_len)

    cur = set(base_closed if base_closed else ks)
    for s_cand in range(s_len):
        if s_cand in cur or s_cand in exc or soft_neg[s_cand] > 0.5:
            continue
        is_open = bool(u_pack["open_catalog_mask"][s_cand])
        coz_ok = (sup_vote[s_cand] >= 0.15) or all(adj_compat[k, s_cand] for k in cur) or (is_open and nca_cv[s_cand] >= 0.55)
        if not coz_ok:
            continue
        comb_sc = 0.65 * float(p_net[s_cand]) + 0.20 * max(sup_vote[s_cand], float(ok_k[s_cand])) + 0.15 * float(nca_cv[s_cand])
        if p_net[s_cand] >= tau_eff and comb_sc >= tau_eff and (sup_vote[s_cand] >= 0.12 or nca_cv[s_cand] >= 0.35 or ok_k[s_cand] >= 0.25):
            cand_set = close_set_indices(cur | {s_cand}, inc, exc, edges)
            if cand_set and _check_dom_feasible_cached(u_pack, q, obs_q, cand_set):
                cur = set(cand_set)
    return sorted(cur)
