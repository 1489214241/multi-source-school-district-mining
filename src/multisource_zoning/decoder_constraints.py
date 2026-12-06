"""Module 03 Submodule A: Symbolic Feasibility Auditing, Regime Priors & Reference Neighborhoods (`decoder_constraints.py`)."""
from __future__ import annotations

import collections
import math
from typing import Any, Iterable

import numpy as np
import pycosat

from .policy_road_resolver import LOCAL_NEIGHBOR_RADIUS_M
from .schemas import close_set_indices, discretionary_extra_schools

EPS0 = 0.015
PARETO_DISC_MIN_GAIN = 0.0004
PACE_PARETO_DISC_MIN_GAIN = 0.0015
EMP_BAYES_POOL_PSEUDOCOUNT = 12.0
PI_MULTI_NEUTRAL = 0.25
LOGIT_PI_NEUTRAL = math.log(PI_MULTI_NEUTRAL / (1.0 - PI_MULTI_NEUTRAL))
DELTA_TAU_LOGIT_SLOPE = 4.0
DEFAULT_REF_K = 16
REF_KERNEL_SCALE_M: float = 600.0
SPARSE_VOID_CUTOFF_M: float = 3.0 * REF_KERNEL_SCALE_M
EXACT_PUBLIC_NAMED_HIT_MIN: float = 0.99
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
        "reconciled_named_exclusions": int(u_pack.get("reconciled_named_exclusions_count", 0)),
        "softened_exclusions": int(u_pack.get("softened_exclusions_count", 0)),
    }


def reconcile_public_named_exclusions(
    u_pack: dict[str, Any],
    direct_net_hit_mat: np.ndarray | None = None,
    *,
    same_admin_mat: np.ndarray | None = None,
    min_net_hit: float = EXACT_PUBLIC_NAMED_HIT_MIN,
    verified_pos_lift_pairs: Iterable[tuple[int, int]] | None = None,
    verified_neg_exc_pairs: Iterable[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Reconcile static `exc_sets` with verified positive inclusions (`verified_pos_lift_pairs`)
    and verified whole-school negative exclusions (`verified_neg_exc_pairs`).

    Zero-leakage reconciliation policy:
    - Never reads any Gold or held-out supervision data.
    - When `verified_pos_lift_pairs is not None` (including an empty list `[]`), lifts ONLY pairs
      in `verified_pos_lift_pairs` (never falling back to `direct_net_hit >= min_net_hit`, so
      Case 3A `(col 21 = +1)` lifts `0` schools).
    - When `verified_neg_exc_pairs is not None`, appends whole-school Case 1 exclusions on
      non-complete-proved queries when mandatory inclusions / shared-edge closures are respected
      and at least `2` in-district candidate schools remain available.
    """
    sch_ids = [str(s) for s in u_pack["school_ids"]]
    by_s = {s: i for i, s in enumerate(sch_ids)}
    n_q = len(u_pack["exc_sets"])
    n_s = len(sch_ids)

    dnh: np.ndarray | None = None
    if direct_net_hit_mat is not None:
        raw_arr = np.asarray(direct_net_hit_mat, dtype=np.float32)
        if raw_arr.ndim == 3 and raw_arr.shape[:2] == (n_q, n_s) and raw_arr.shape[2] >= 22:
            dnh = raw_arr[:, :, 21]
            if same_admin_mat is None:
                same_admin_mat = raw_arr[:, :, 9]
        else:
            if raw_arr.shape != (n_q, n_s):
                raise ValueError(f"Expected direct_net_hit_mat shape {(n_q, n_s)}, got {raw_arr.shape}")
            dnh = raw_arr
    elif verified_pos_lift_pairs is None:
        raise ValueError("Either `direct_net_hit_mat` or `verified_pos_lift_pairs` must be provided")

    if same_admin_mat is not None:
        sa_arr = np.asarray(same_admin_mat, dtype=np.float32)
        in_dist = np.broadcast_to(sa_arr > 0.5, (n_q, n_s)) if sa_arr.ndim == 1 else (sa_arr > 0.5)
    elif "in_district" in u_pack:
        in_dist = np.broadcast_to(np.asarray(u_pack["in_district"], dtype=bool)[None, :], (n_q, n_s))
    else:
        dist_prefix = f"{u_pack.get('district', '')}:"
        if dist_prefix != ":" and any(sid.startswith(dist_prefix) for sid in sch_ids):
            mask_1d = np.array([sid.startswith(dist_prefix) for sid in sch_ids], dtype=bool)
            in_dist = np.broadcast_to(mask_1d[None, :], (n_q, n_s))
        else:
            in_dist = np.ones((n_q, n_s), dtype=bool)

    dm = u_pack.get("decision_manifest")
    new_exc = list(u_pack["exc_sets"])
    lifted_pairs: list[tuple[int, int]] = []
    added_neg_pairs: list[tuple[int, int]] = []
    thresh = float(min_net_hit)

    explicit_pos_by_q: dict[int, set[int]] | None = None
    if verified_pos_lift_pairs is not None:
        explicit_pos_by_q = collections.defaultdict(set)
        for qp, sp in verified_pos_lift_pairs:
            explicit_pos_by_q[int(qp)].add(int(sp))

    def _manifest_excl_sids(q_idx: int) -> tuple[np.ndarray | None, set[str], list[tuple[str, str]]]:
        forb_q_loc: np.ndarray | None = None
        m_excl_loc: set[str] = set()
        m_edges_loc: list[tuple[str, str]] = []
        if dm is not None and isinstance(dm, dict):
            if "forbidden" in dm:
                forb_q_loc = np.asarray(dm["forbidden"][q_idx], dtype=bool)
            if "checked_policy" in dm:
                sid_q = dm["site_ids"][q_idx]
                packet = dm["checked_policy"]
                facts = packet["sites"].get(sid_q, {})
                m_edges_loc = [*packet["shared"], *facts.get("shared", ())]
                m_excl_loc = set(facts.get("exclude", ()))
                if forb_q_loc is not None:
                    m_excl_loc |= {sch_ids[i] for i in np.flatnonzero(forb_q_loc)}
                while True:
                    add_e = {a_s for a_s, b_s in m_edges_loc if b_s in m_excl_loc} - m_excl_loc
                    if not add_e:
                        break
                    m_excl_loc.update(add_e)
        return forb_q_loc, m_excl_loc, m_edges_loc

    def _set_exc_container(q_idx: int, updated_q: set[int]) -> None:
        orig_container = new_exc[q_idx]
        if isinstance(orig_container, frozenset):
            new_exc[q_idx] = frozenset(updated_q)
        elif isinstance(orig_container, tuple):
            new_exc[q_idx] = tuple(sorted(updated_q))
        elif isinstance(orig_container, list):
            new_exc[q_idx] = sorted(updated_q)
        else:
            new_exc[q_idx] = updated_q

    for q in range(n_q):
        exc_q = set(new_exc[q])
        if not exc_q:
            continue
        if explicit_pos_by_q is not None:
            pos_q = explicit_pos_by_q.get(q, set())
            cand_s = [
                int(s) for s in exc_q
                if 0 <= int(s) < n_s and bool(in_dist[q, int(s)]) and int(s) in pos_q
            ]
        else:
            assert dnh is not None
            cand_s = [
                int(s) for s in exc_q
                if 0 <= int(s) < n_s and bool(in_dist[q, int(s)]) and float(dnh[q, int(s)]) >= thresh
            ]
        if not cand_s:
            continue

        forb_q, m_excl_sids, _ = _manifest_excl_sids(q)
        to_lift = {
            s for s in cand_s
            if (forb_q is None or not bool(forb_q[s])) and (sch_ids[s] not in m_excl_sids)
        }
        if to_lift:
            _set_exc_container(q, exc_q - to_lift)
            for s in sorted(to_lift):
                lifted_pairs.append((q, s))

    lifted_set = set(lifted_pairs)
    if verified_neg_exc_pairs is not None:
        neg_by_q: dict[int, set[int]] = collections.defaultdict(set)
        for qn, sn in verified_neg_exc_pairs:
            if 0 <= int(qn) < n_q and 0 <= int(sn) < n_s:
                neg_by_q[int(qn)].add(int(sn))

        rule_recs = u_pack.get("rule_records")
        inc_sets = u_pack.get("inc_sets")
        site_edges_all = u_pack.get("site_edges_list")

        for q in sorted(neg_by_q):
            if rule_recs is not None:
                rr = rule_recs[q]
                is_rk = bool(rr.get("rule_known") and rr.get("rule_school_ids"))
                if is_rk and is_rule_complete_proved(u_pack, q, rr):
                    continue
                ks_raw = {by_s[s] for s in rr.get("rule_school_ids", ()) if s in by_s} if is_rk else set()
            else:
                ks_raw = set()

            inc_q = (set(inc_sets[q]) if inc_sets is not None else set()) | ks_raw
            edges_q = list(site_edges_all[q]) if site_edges_all is not None else []
            forced_inc = set(close_set_indices(inc_q, inc_q, set(), edges_q)) if (inc_q and edges_q) else set(inc_q)
            if dm is not None and isinstance(dm, dict) and "checked_policy" in dm:
                sid_q = dm["site_ids"][q]
                facts_q = dm["checked_policy"]["sites"].get(sid_q, {})
                forced_inc |= {by_s[s] for s in facts_q.get("include", ()) if s in by_s}

            _, _, m_edges_sids = _manifest_excl_sids(q)
            idx_m_edges = [
                (by_s[a_s], by_s[b_s])
                for a_s, b_s in m_edges_sids
                if a_s in by_s and b_s in by_s
            ]
            all_rev_edges = [*edges_q, *idx_m_edges]

            exc_q = set(new_exc[q])
            for si in sorted(neg_by_q[q]):
                if not bool(in_dist[q, si]) or si in exc_q or (q, si) in lifted_set:
                    continue
                # Propagate reverse shared-edge closure so excluding `si` never strands a co-zoned partner `a`
                closure_excl = {si}
                while True:
                    add_rev = {int(a) for a, b in all_rev_edges if int(b) in closure_excl and 0 <= int(a) < n_s} - closure_excl
                    if not add_rev:
                        break
                    closure_excl.update(add_rev)
                if closure_excl & forced_inc:
                    continue
                if any((q, sx) in lifted_set for sx in closure_excl):
                    continue
                cand_updated_exc = exc_q | closure_excl
                avail_after = [i for i in range(n_s) if bool(in_dist[q, i]) and i not in cand_updated_exc]
                if len(avail_after) < 2:
                    continue
                new_added = sorted(closure_excl - exc_q)
                exc_q = cand_updated_exc
                for sx in new_added:
                    added_neg_pairs.append((q, sx))
            if exc_q != set(new_exc[q]):
                _set_exc_container(q, exc_q)

    prev_cnt = int(u_pack.get("reconciled_named_exclusions_count", 0))
    prev_recs = list(u_pack.get("reconciled_named_exclusions", ()))
    prev_neg_cnt = int(u_pack.get("added_named_exclusions_count", 0))
    prev_neg_recs = list(u_pack.get("added_named_exclusions", ()))
    out = dict(u_pack)
    if not lifted_pairs and not added_neg_pairs:
        out["reconciled_named_exclusions_count"] = prev_cnt
        out["reconciled_named_exclusions"] = prev_recs
        out["added_named_exclusions_count"] = prev_neg_cnt
        out["added_named_exclusions"] = prev_neg_recs
        return out

    out["exc_sets"] = new_exc
    out["reconciled_named_exclusions_count"] = prev_cnt + len(lifted_pairs)
    out["reconciled_named_exclusions"] = [
        *prev_recs,
        *((int(q), sch_ids[s]) for q, s in lifted_pairs),
    ]
    out["added_named_exclusions_count"] = prev_neg_cnt + len(added_neg_pairs)
    out["added_named_exclusions"] = [
        *prev_neg_recs,
        *((int(q), sch_ids[s]) for q, s in added_neg_pairs),
    ]
    if "pol_mat" in u_pack:
        pm = np.asarray(u_pack["pol_mat"]).copy()
        for q, s in lifted_pairs:
            pm[q, s, 1] = 0.0
            pm[q, s, 2] = max(float(pm[q, s, 2]), 1.0)
            if pm.shape[2] >= 4:
                pm[q, s, 3] = 0.0
        for q, s in added_neg_pairs:
            pm[q, s, 1] = 1.0
            pm[q, s, 2] = 0.0
            if pm.shape[2] >= 4:
                pm[q, s, 3] = 1.0
        out["pol_mat"] = pm
    if "blk_neg" in u_pack and lifted_pairs:
        bn = np.asarray(u_pack["blk_neg"]).copy()
        for q, s in lifted_pairs:
            bn[q, s] = 0.0
        out["blk_neg"] = bn
    for cache_k in ("_feas_cache", "_obs_tuple_cache", "_nb_cache", "_clean_unlocked_conf_view", "_unlocked_conf_view"):
        out.pop(cache_k, None)
    return out


def _build_existential_cnf_sat_map(u_pack: dict[str, Any]) -> dict[tuple[int, int], bool]:
    """Check per-`(q, s)` existential `PolicyCNF` satisfiability cached over distinct `(obs_tuple, school_id)`."""
    dom = u_pack.get("dom")
    obs_list = u_pack.get("site_obs_facts")
    if dom is None or obs_list is None or u_pack.get("policy_mode") != "full_pub":
        return {}
    sch_ids = [str(s) for s in u_pack["school_ids"]]
    obs_sat_cache: dict[tuple[tuple[tuple[str, int], ...], str], bool] = {}
    out: dict[tuple[int, int], bool] = {}
    for q in range(len(obs_list)):
        obs_t = dom.obs_tuple(obs_list[q])
        ctx = dom._ctx(obs_t)
        for si, sid in enumerate(sch_ids):
            if sid not in dom.schools:
                out[(q, si)] = True
                continue
            ck = (obs_t, sid)
            if ck not in obs_sat_cache:
                v = dom.schools[sid]
                obs_sat_cache[ck] = pycosat.solve(ctx + [[v]], vars=dom.count) != "UNSAT"
            out[(q, si)] = obs_sat_cache[ck]
    return out


def is_rule_complete_proved(pk: dict[str, Any], q: int, rr: dict[str, Any]) -> bool:
    """Check whether a `rule_known` assignment is a closed proved rule (`complete_proved == True`)."""
    if "complete_proved" in rr:
        return bool(rr["complete_proved"])
    if bool(rr.get("superset_open", False)):
        return False
    dm = pk.get("decision_manifest")
    if dm is not None and isinstance(dm, dict) and "known" in dm:
        return str(q) in dm["known"]
    return True


def stratify_public_exclusions(
    u_pack: dict[str, Any],
    geo_prior24: np.ndarray,
    *,
    min_net_hit: float = EXACT_PUBLIC_NAMED_HIT_MIN,
    local_radius_m: float = LOCAL_NEIGHBOR_RADIUS_M,
    extra_cozone_pairs: Any = None,
    verified_pos_lift_pairs: Iterable[tuple[int, int]] | None = None,
    verified_neg_exc_pairs: Iterable[tuple[int, int]] | None = None,
    verified_clause_cov_pairs: Iterable[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Stratify precompiled static `exc_sets` into proved hard exclusions vs soft negative boundaries.

    Zero-leakage stratification policy (zero city switches, zero Gold/target access):
    1. Verified positive inclusions (`verified_pos_lift_pairs`, or legacy `direct_net_hit >= min_net_hit`
       only when `verified_pos_lift_pairs is None`) and whole-school exclusions (`verified_neg_exc_pairs`)
       are reconciled first via `reconcile_public_named_exclusions`.
    2. On policy-unknown queries (`not (rule_known and rule_school_ids)`), an exclusion `(q, s)`
       remains **hard** in `exc_sets[q]` whenever any formal or literal exclusion holds:
       - Cross-district (`same_admin[q, s] <= 0.5`);
       - Marked `forbidden` or `checked_policy` `exclude` (including shared-edge exclusion closure)
         in `decision_manifest`, or marked in `release_forbidden`;
       - Mandatory-closed query (`not free_orig and inc_q`) or shared-edge forced partner of `inc_q`;
       - Literal negative public policy hit (`direct_net_hit[q, s] < 0` or `core_or_block_net_hit[q, s] < 0`);
       - Explicit negative policy/community mismatch (`pol_mat[q, s, 3] >= 0.5`);
       - Existential `PolicyCNF` unsatisfiability under `site_obs_facts[q]`;
       - Campus distance outside unified local enrollment radius (`dist_qs[q, s] > local_radius_m`);
       - Outside a compiled closed multi-road enclosure loop (`in_cited_loop[q, s] < -0.5` and
         `abs(dir_all_sat[q, s]) < 0.5`, unless another independent clause verified coverage);
       - Zero positive public/spatial/reference compatibility when at least two non-excluded candidates
         already compete (`len(hard_avail_orig) >= 2` and none of `same_pol_qs`, `in_cited_loop`,
         `verified_clause_cov_pairs`, `direct_net_hit`, `core_or_block_net_hit`, `osm_corridor`,
         `ok_votes`, or explicit co-zoning compatibility with `hard_avail_orig`).
    3. Remaining unproved static exclusions (caused by closed-world promotion of unresolved boundaries
       or incomplete project lists) are demoted from hard `exc_sets[q]` (`pol_mat[q, s, 1] = 0.0`) to
       soft negative policy evidence (`pol_mat[q, s, 3] = 1.0`) for continuous Module 2/3 scoring.
    """
    sch_ids = [str(s) for s in u_pack["school_ids"]]
    n_q = len(u_pack["exc_sets"])
    n_s = len(sch_ids)
    gp = np.asarray(geo_prior24, dtype=np.float32)
    if gp.ndim != 3 or gp.shape[:2] != (n_q, n_s) or gp.shape[2] < 23:
        raise ValueError(f"Expected geo_prior24 shape ({n_q}, {n_s}, >=23), got {gp.shape}")

    base = reconcile_public_named_exclusions(
        u_pack,
        gp[:, :, 21],
        same_admin_mat=gp[:, :, 9],
        min_net_hit=min_net_hit,
        verified_pos_lift_pairs=verified_pos_lift_pairs,
        verified_neg_exc_pairs=verified_neg_exc_pairs,
    )
    clause_cov_set = (
        {(int(q), int(s)) for q, s in verified_clause_cov_pairs}
        if verified_clause_cov_pairs is not None
        else set()
    )
    hard_neg_set = (
        {(int(q), int(s)) for q, s in verified_neg_exc_pairs}
        if verified_neg_exc_pairs is not None
        else set()
    )

    prev_soft_cnt = int(base.get("softened_exclusions_count", 0))
    prev_soft_recs = list(base.get("softened_exclusions", ()))
    by_s = {s: i for i, s in enumerate(sch_ids)}
    prev_soft_by_q: dict[int, set[int]] = collections.defaultdict(set)
    for q_prev, sid_prev in prev_soft_recs:
        if str(sid_prev) in by_s:
            prev_soft_by_q[int(q_prev)].add(by_s[str(sid_prev)])

    same_pol = gp[:, :, 6] > 0.5
    in_dist = gp[:, :, 9] > 0.5
    in_loop = gp[:, :, 11]
    dir_all = gp[:, :, 13]
    osm_corr = gp[:, :, 20]
    dnh = gp[:, :, 21]
    cbnh = gp[:, :, 22]

    dist_qs = np.asarray(base["dist_qs"], dtype=np.float64) if "dist_qs" in base else None
    valid_c = np.asarray(base["valid_camp"], dtype=bool) if "valid_camp" in base else np.ones(n_s, dtype=bool)
    ok_votes = np.asarray(base["ok_votes"], dtype=np.float64) if "ok_votes" in base else np.zeros((n_q, n_s), dtype=np.float64)
    adj_view = dict(base)
    if extra_cozone_pairs is not None and "_public_cozone_pairs" not in adj_view:
        adj_view["_public_cozone_pairs"] = extra_cozone_pairs
    adj_exp = (
        resolve_pack_cozoning_matrices(adj_view)[0]
        if ("adj_explicit" in adj_view and "adj_compat" in adj_view)
        else np.eye(n_s, dtype=bool)
    )

    dm = base.get("decision_manifest")
    rel_forb = np.asarray(base["release_forbidden"], dtype=bool) if base.get("release_forbidden") is not None else None
    cnf_sat = _build_existential_cnf_sat_map(base)
    pm_orig = (
        np.asarray(base["pol_mat"], dtype=np.float32)
        if "pol_mat" in base
        else np.zeros((n_q, n_s, 6), dtype=np.float32)
    )

    new_exc = list(base["exc_sets"])
    pm_new = pm_orig.copy()
    softened_pairs: list[tuple[int, int]] = []
    rad_lim = float(local_radius_m)

    for q in range(n_q):
        exc_q = set(new_exc[q])
        if not exc_q:
            continue
        rr = base["rule_records"][q]
        is_rk = bool(rr["rule_known"] and rr["rule_school_ids"])
        if is_rk and is_rule_complete_proved(base, q, rr):
            continue

        ks_raw = {by_s[s] for s in rr["rule_school_ids"] if s in by_s} if is_rk else set()
        inc_q = set(base["inc_sets"][q]) | ks_raw
        hard_avail_orig = [i for i in range(n_s) if i not in exc_q and i not in prev_soft_by_q[q]]
        free_orig = [i for i in hard_avail_orig if i not in inc_q]
        if not free_orig and inc_q:
            continue

        edges = base["site_edges_list"][q]
        forced_if_lifted = (
            set(close_set_indices(inc_q, inc_q, set(), edges)) - inc_q
            if (inc_q and edges)
            else set()
        )

        forb_q: np.ndarray | None = None
        m_excl_sids: set[str] = set()
        if dm is not None and isinstance(dm, dict):
            if "forbidden" in dm:
                forb_q = np.asarray(dm["forbidden"][q], dtype=bool)
            if "checked_policy" in dm:
                sid_q = dm["site_ids"][q]
                packet = dm["checked_policy"]
                facts = packet["sites"].get(sid_q, {})
                m_edges = [*packet["shared"], *facts.get("shared", ())]
                m_excl_sids = set(facts.get("exclude", ()))
                if forb_q is not None:
                    m_excl_sids |= {sch_ids[i] for i in np.flatnonzero(forb_q)}
                while True:
                    add_e = {a_s for a_s, b_s in m_edges if b_s in m_excl_sids} - m_excl_sids
                    if not add_e:
                        break
                    m_excl_sids.update(add_e)

        over_constrained = len(hard_avail_orig) < 2
        coz_with_avail = {
            int(s) for s in exc_q
            if 0 <= int(s) < n_s and any(bool(adj_exp[a, int(s)]) for a in hard_avail_orig if a != int(s))
        }

        to_soften: set[int] = set()
        for s in exc_q:
            si = int(s)
            if not (0 <= si < n_s) or not bool(in_dist[q, si]) or si in forced_if_lifted:
                continue
            if (forb_q is not None and bool(forb_q[si])) or (sch_ids[si] in m_excl_sids):
                continue
            if rel_forb is not None and bool(rel_forb[q, si]):
                continue
            if (q, si) in hard_neg_set:
                continue
            if float(dnh[q, si]) < -1e-6 or float(cbnh[q, si]) < -1e-6:
                continue
            if pm_orig.shape[2] >= 4 and float(pm_orig[q, si, 3]) >= 0.5:
                continue
            if (q, si) in cnf_sat and not cnf_sat[(q, si)]:
                continue
            if (
                dist_qs is not None
                and bool(valid_c[si])
                and float(dist_qs[q, si]) > rad_lim
                and (q, si) not in clause_cov_set
                and float(in_loop[q, si]) <= 0.5
            ):
                continue
            if (q, si) not in clause_cov_set and float(in_loop[q, si]) < -0.5 and abs(float(dir_all[q, si])) < 0.5:
                continue

            has_compat_evidence = (
                over_constrained
                or bool(same_pol[q, si])
                or float(in_loop[q, si]) > 0.5
                or ((q, si) in clause_cov_set)
                or float(dnh[q, si]) > 1e-6
                or float(cbnh[q, si]) > 1e-6
                or float(osm_corr[q, si]) > 1e-6
                or float(ok_votes[q, si]) > 1e-6
                or (si in coz_with_avail)
            )
            if not has_compat_evidence:
                continue
            to_soften.add(si)

        if to_soften:
            orig_container = new_exc[q]
            updated_q = exc_q - to_soften
            if isinstance(orig_container, frozenset):
                new_exc[q] = frozenset(updated_q)
            elif isinstance(orig_container, tuple):
                new_exc[q] = tuple(sorted(updated_q))
            elif isinstance(orig_container, list):
                new_exc[q] = sorted(updated_q)
            else:
                new_exc[q] = updated_q
            for si in sorted(to_soften):
                softened_pairs.append((q, si))
                pm_new[q, si, 1] = 0.0
                has_pos_policy_cov = (
                    float(in_loop[q, si]) > 0.5
                    or ((q, si) in clause_cov_set)
                    or float(dnh[q, si]) > 1e-6
                    or float(cbnh[q, si]) > 1e-6
                )
                if pm_new.shape[2] >= 4:
                    pm_new[q, si, 3] = 0.0 if has_pos_policy_cov else 1.0

    out = dict(base)
    out["clause_cov_softened_pairs"] = [
        (int(q), int(si)) for q, si in softened_pairs if (q, si) in clause_cov_set
    ]
    if not softened_pairs:
        out["softened_exclusions_count"] = prev_soft_cnt
        out["softened_exclusions"] = prev_soft_recs
        return out

    out["exc_sets"] = new_exc
    out["softened_exclusions_count"] = prev_soft_cnt + len(softened_pairs)
    out["softened_exclusions"] = [
        *prev_soft_recs,
        *((int(q), sch_ids[si]) for q, si in softened_pairs),
    ]
    if "pol_mat" in base:
        out["pol_mat"] = pm_new
    for cache_k in ("_feas_cache", "_obs_tuple_cache", "_nb_cache", "_clean_unlocked_conf_view", "_unlocked_conf_view"):
        out.pop(cache_k, None)
    return out


def reconcile_packs_with_bundles(
    packs_map: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    *,
    min_net_hit: float = EXACT_PUBLIC_NAMED_HIT_MIN,
    local_radius_m: float = LOCAL_NEIGHBOR_RADIUS_M,
) -> dict[str, int]:
    """Reconcile and stratify `packs_map[d]` in-place from `bundles_by_d` (`geo_prior24` + explicit lift/exc/cov pairs)."""
    counts: dict[str, int] = {}
    for d, bnd in bundles_by_d.items():
        if d in packs_map and "geo_prior24" in bnd:
            gp = np.asarray(bnd["geo_prior24"], dtype=np.float32)
            v_pos = bnd.get("verified_pos_lift_pairs")
            v_neg = bnd.get("verified_neg_exc_pairs")
            v_cov = bnd.get("verified_clause_cov_pairs")
            if gp.ndim == 3 and gp.shape[2] >= 23:
                packs_map[d] = stratify_public_exclusions(
                    packs_map[d],
                    gp,
                    min_net_hit=min_net_hit,
                    local_radius_m=local_radius_m,
                    extra_cozone_pairs=bnd.get("cozone_pairs"),
                    verified_pos_lift_pairs=v_pos,
                    verified_neg_exc_pairs=v_neg,
                    verified_clause_cov_pairs=v_cov,
                )
            else:
                packs_map[d] = reconcile_public_named_exclusions(
                    packs_map[d],
                    gp[:, :, 21],
                    same_admin_mat=gp[:, :, 9],
                    min_net_hit=min_net_hit,
                    verified_pos_lift_pairs=v_pos,
                    verified_neg_exc_pairs=v_neg,
                )
            counts[d] = int(packs_map[d]["reconciled_named_exclusions_count"])
    return counts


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
            if pool_u0 is not None and u < len(pool_u0) and 0 <= int(pool_u0[u]) < len(u_pack["exc_sets"]):
                q_u = int(pool_u0[u])
                inc_u = set(u_pack["inc_sets"][q_u])
                exc_u = set(u_pack["exc_sets"][q_u]) - set(us)
                df = discretionary_extra_schools(
                    us,
                    inc_u,
                    exc_u,
                    u_pack["site_edges_list"][q_u],
                )
            else:
                df = discretionary_extra_schools(us, set(), set(), shared_global)
            if df >= 1:
                free_multi_units += 1

    pi_src = float(src_regime["pi_src_free_multi"])
    m0 = EMP_BAYES_POOL_PSEUDOCOUNT
    pi_dist_free = (free_multi_units + m0 * pi_src) / max(1.0, n_units + m0)
    pi_dist_clipped = float(np.clip(pi_dist_free, 1e-4, 0.98))

    s_len = len(u_pack["school_ids"])
    adj_exp, _, _ = resolve_pack_cozoning_matrices(u_pack)
    n_exp_pairs = int(max(0, (int(adj_exp.sum()) - s_len) // 2))
    pol_share_ratio = min(1.0, n_exp_pairs / max(1, s_len))

    return {
        "pool_units": n_units,
        "pool_free_multi_units": int(free_multi_units),
        "pool_raw_free_multi_rate": round(free_multi_units / max(1, n_units), 6),
        "pi_dist_free_multi": pi_dist_clipped,
        "pi_dist_open_extra": pi_dist_clipped,
        "explicit_cozoned_school_pairs": n_exp_pairs,
        "policy_explicit_share_ratio": round(pol_share_ratio, 6),
    }


def extract_topk_reference_neighborhood(
    u_pack: dict[str, Any],
    q: int,
    unit_mat: np.ndarray,
    ref_k: int = DEFAULT_REF_K,
    *,
    kernel_scale_m: float = REF_KERNEL_SCALE_M,
) -> dict[str, Any]:
    k_eff = max(1, int(ref_k))
    scale_eff = max(float(kernel_scale_m), 1e-6)
    is_default_scale = abs(scale_eff - REF_KERNEL_SCALE_M) <= 1e-9
    use_cache = unit_mat is u_pack["unit_mat"]
    if use_cache:
        nb_cache = u_pack.setdefault("_nb_cache", {})
        ck: tuple[Any, ...] = (int(q), k_eff) if is_default_scale else (int(q), k_eff, round(scale_eff, 6))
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
            "mean_ref_dist_m": float("inf"),
            "kernel_scale_m": scale_eff,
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
    local_k_val = float(max(1.0, float(w_k @ umat_e.sum(axis=1))))

    d_raw = np.linalg.norm(u_xy[elig] - u_pack["coords"][q], axis=1)
    mean_ref_dist_m = float(w_k @ d_raw)
    near_prox = float(np.exp(-mean_ref_dist_m / scale_eff))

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
        "mean_ref_dist_m": mean_ref_dist_m,
        "kernel_scale_m": scale_eff,
        "near_prox": near_prox,
    }
    if use_cache:
        nb_cache[ck] = res
    return res


def compute_open_rule_superset_support(
    p_net: np.ndarray,
    sup_vote: np.ndarray,
    ok_k: np.ndarray,
    nca_cv: np.ndarray | None = None,
    *,
    has_attn: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized continuous `[0, 1]` reference support and combined open-rule superset score.

    Eliminates unnormalized fixed linear weights (`0.65 / 0.20 / 0.15`) that previously capped
    `comb_sc <= 0.85` whenever `attn_q is None`:
      - `loc_ref = max(sup_vote, ok_k)` in `[0, 1]`
      - `ref_sup = 0.5 * (loc_ref + nca_cv)` if `has_attn` else `loc_ref` in `[0, 1]`
      - `comb_sc = 0.5 * (p_net + ref_sup)` in `[0, 1]`
    """
    loc_ref = np.maximum(np.asarray(sup_vote, dtype=np.float64), np.asarray(ok_k, dtype=np.float64))
    if has_attn and nca_cv is not None:
        ref_sup = 0.5 * (loc_ref + np.asarray(nca_cv, dtype=np.float64))
    else:
        ref_sup = loc_ref
    comb_sc = 0.5 * (np.asarray(p_net, dtype=np.float64) + ref_sup)
    return ref_sup, comb_sc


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

    k_eff = max(1, int(ref_k))
    min_unit_sup = 1.0 / float(k_eff)

    if (
        tau_rc is None
        or not ks
        or bool(rr.get("complete_proved", False))
        or not bool(rr.get("superset_open", False))
        or float(dist_prior["pi_dist_free_multi"]) < min_unit_sup
    ):
        return base_closed if base_closed else sorted(ks)

    tau_eff = float(np.clip(tau_rc + delta_tau, min_unit_sup, 1.0 - 1e-4))
    p_net = (
        precomputed_p_net.astype(np.float64).copy()
        if precomputed_p_net is not None
        else 1.0 / (1.0 + np.exp(-np.clip(logits_q, -30.0, 30.0)))
    )

    umat = u_pack["unit_mat"]
    nb_k = extract_topk_reference_neighborhood(u_pack, q, umat, ref_k=k_eff)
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
    has_attn = False
    if attn_q is not None and len(u_pack["comp_sites"]) > 0 and len(u_pack["ref_to_comp"]) == len(attn_q):
        r2c = u_pack["ref_to_comp"]
        vm = r2c >= 0
        w_nca = np.zeros(len(u_pack["comp_sites"]), dtype=np.float64)
        if vm.any():
            np.add.at(w_nca, r2c[vm], attn_q[vm])
        w_nca = np.where(u_pack["comp_groups"] != qg, w_nca, 0.0)
        if len(w_nca) > k_eff:
            keep_idx = np.argsort(-w_nca, kind="stable")[:k_eff]
            w_mask = np.zeros_like(w_nca, dtype=bool)
            w_mask[keep_idx] = True
            w_nca = np.where(w_mask, w_nca, 0.0)
        if w_nca.sum() > 1e-8:
            w_nca /= w_nca.sum()
            nca_cv = w_nca @ u_pack["comp_mat"]
            has_attn = True

    ref_sup, comb_sc = compute_open_rule_superset_support(
        p_net, sup_vote, ok_k, nca_cv, has_attn=has_attn
    )
    _, adj_compat, _ = resolve_pack_cozoning_matrices(u_pack)
    obs_q = _get_obs_tuple_cached(u_pack, q)
    soft_neg = u_pack["pol_mat"][q, :, 3] if u_pack["policy_mode"] == "full_pub" else np.zeros(s_len)

    cur = set(base_closed if base_closed else ks)
    for s_cand in range(s_len):
        if s_cand in cur or s_cand in exc or soft_neg[s_cand] > 0.5:
            continue
        is_open = bool(u_pack["open_catalog_mask"][s_cand])
        coz_ok = (
            all(adj_compat[k, s_cand] for k in cur)
            or (float(sup_vote[s_cand]) >= min_unit_sup)
            or (is_open and float(ref_sup[s_cand]) >= tau_eff)
        )
        if not coz_ok:
            continue
        if (
            float(p_net[s_cand]) >= tau_eff
            and float(comb_sc[s_cand]) >= tau_eff
            and float(ref_sup[s_cand]) >= min_unit_sup
        ):
            cand_set = close_set_indices(cur | {s_cand}, inc, exc, edges)
            if cand_set and _check_dom_feasible_cached(u_pack, q, obs_q, cand_set):
                cur = set(cand_set)
    return sorted(cur)
