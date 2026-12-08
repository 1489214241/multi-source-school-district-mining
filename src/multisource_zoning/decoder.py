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
    PI_MULTI_NEUTRAL,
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


def _build_cross_district_exc_list(u_pack: dict[str, Any]) -> list[frozenset[int]]:
    """Precompute per-query cross-district exclusion sets from `same_admin`, `in_district`, or `{district}:` IDs."""
    sch_ids = [str(s) for s in u_pack["school_ids"]]
    s_len = len(sch_ids)
    n_q = len(u_pack["exc_sets"])
    if s_len == 0 or n_q == 0:
        return [frozenset() for _ in range(n_q)]

    sa_raw = u_pack.get("same_admin")
    if sa_raw is not None:
        sa = np.asarray(sa_raw)
        if sa.ndim == 2 and sa.shape == (n_q, s_len):
            out_2d: list[frozenset[int]] = []
            for q in range(n_q):
                in_q = np.flatnonzero(sa[q] > 0.5)
                if 0 < len(in_q) < s_len:
                    in_set = set(in_q.tolist())
                    out_2d.append(frozenset(i for i in range(s_len) if i not in in_set))
                else:
                    out_2d.append(frozenset())
            return out_2d
        if sa.ndim == 1 and sa.shape[0] == s_len:
            in_1d = set(np.flatnonzero(sa > 0.5).tolist())
            shared = frozenset(i for i in range(s_len) if i not in in_1d) if 0 < len(in_1d) < s_len else frozenset()
            return [shared for _ in range(n_q)]

    ind_raw = u_pack.get("in_district")
    if ind_raw is not None:
        ind = np.asarray(ind_raw)
        ind_b = (ind > 0.5) if ind.dtype.kind == "f" else ind.astype(bool)
        if ind_b.ndim == 2 and ind_b.shape == (n_q, s_len):
            out_ind: list[frozenset[int]] = []
            for q in range(n_q):
                in_q = np.flatnonzero(ind_b[q])
                if 0 < len(in_q) < s_len:
                    in_set = set(in_q.tolist())
                    out_ind.append(frozenset(i for i in range(s_len) if i not in in_set))
                else:
                    out_ind.append(frozenset())
            return out_ind
        if ind_b.ndim == 1 and ind_b.shape[0] == s_len:
            in_1d = set(np.flatnonzero(ind_b).tolist())
            shared = frozenset(i for i in range(s_len) if i not in in_1d) if 0 < len(in_1d) < s_len else frozenset()
            return [shared for _ in range(n_q)]

    sc_raw = u_pack.get("scope_set")
    if sc_raw is not None:
        sc_set = {int(i) for i in sc_raw if 0 <= int(i) < s_len}
        if 0 < len(sc_set) < s_len:
            shared_sc = frozenset(i for i in range(s_len) if i not in sc_set)
            return [shared_sc for _ in range(n_q)]

    dist_name = str(u_pack.get("district", ""))
    dist_pref = f"{dist_name}:"
    if dist_name and any(sid.startswith(dist_pref) for sid in sch_ids) and not all(sid.startswith(dist_pref) for sid in sch_ids):
        pref_to_cross: dict[str, frozenset[int]] = {}
        all_prefs = {sid.split(":", 1)[0] for sid in sch_ids if ":" in sid}
        for pf in all_prefs:
            pf_colon = f"{pf}:"
            c_set = frozenset(i for i, sid in enumerate(sch_ids) if not sid.startswith(pf_colon))
            if len(c_set) < s_len:
                pref_to_cross[pf] = c_set
        base_cross = pref_to_cross.get(dist_name, frozenset())
        by_s = {sid: i for i, sid in enumerate(sch_ids)}
        rule_recs = u_pack.get("rule_records", ())
        inc_sets = u_pack.get("inc_sets", ())
        out_pref: list[frozenset[int]] = []
        for q in range(n_q):
            forced_sids: list[str] = []
            if q < len(inc_sets):
                forced_sids.extend(sch_ids[int(i)] for i in inc_sets[q] if 0 <= int(i) < s_len)
            if q < len(rule_recs):
                rr_q = rule_recs[q]
                if rr_q.get("rule_known") and rr_q.get("rule_school_ids"):
                    forced_sids.extend(str(s) for s in rr_q["rule_school_ids"] if str(s) in by_s)
            forced_prefs = {s.split(":", 1)[0] for s in forced_sids if ":" in s}
            if len(forced_prefs) == 1:
                only_pf = next(iter(forced_prefs))
                out_pref.append(pref_to_cross.get(only_pf, base_cross))
            else:
                out_pref.append(base_cross)
        return out_pref

    return [frozenset() for _ in range(n_q)]


def _get_query_cross_district_exc(u_pack: dict[str, Any], q: int) -> frozenset[int]:
    """Return cached cross-district school indices to exclude for query `q`."""
    sig = (
        id(u_pack.get("same_admin")),
        id(u_pack.get("in_district")),
        id(u_pack.get("scope_set")),
        len(u_pack["school_ids"]),
        len(u_pack["exc_sets"]),
    )
    cached = u_pack.get("_cross_district_exc_cache")
    if cached is None or cached[0] != sig:
        cached = (sig, _build_cross_district_exc_list(u_pack))
        u_pack["_cross_district_exc_cache"] = cached
    exc_list = cached[1]
    return exc_list[int(q)] if 0 <= int(q) < len(exc_list) else frozenset()


def _get_in_district_nb_pack_and_umat(
    u_pack: dict[str, Any], cross_exc: frozenset[int]
) -> tuple[dict[str, Any], np.ndarray]:
    """Return `(nb_pack_view, unit_mat_in)` masking cross-district school columns and cross-district anchor units."""
    if not cross_exc:
        return u_pack, u_pack["unit_mat"]
    nb_map = u_pack.setdefault("_in_dist_nb_cache", {})
    cached_view = nb_map.get(cross_exc)
    if cached_view is not None:
        return cached_view

    umat_orig = np.asarray(u_pack["unit_mat"])
    if umat_orig.size == 0:
        nb_map[cross_exc] = (u_pack, umat_orig)
        return u_pack, umat_orig

    cross_idx = np.asarray(sorted(cross_exc), dtype=int)
    umat_in = umat_orig.copy()
    umat_in[:, cross_idx] = 0
    in_u = umat_in.sum(axis=1) > 0.5
    had_dead_u = bool(np.any((umat_orig.sum(axis=1) > 0.5) & (~in_u)))

    nb_view = dict(u_pack)
    nb_view["unit_mat"] = umat_in
    nb_view["_nb_cache"] = {}
    if had_dead_u and u_pack.get("unit_weights_by_k") is not None:
        uwa = np.asarray(u_pack["unit_weights_all"])
        u_grp = np.asarray(u_pack["unit_grp"])
        q_grp = np.asarray(u_pack["groups"])
        new_uw_by_k: dict[int, np.ndarray] = {}
        for k_val in u_pack["unit_weights_by_k"]:
            k_int = max(1, int(k_val))
            arr_k = np.zeros_like(uwa, dtype=np.float32)
            for qi in range(len(q_grp)):
                elig_q = np.flatnonzero((uwa[qi] > 1e-6) & (u_grp != q_grp[qi]) & in_u)
                if len(elig_q) == 0:
                    continue
                if len(elig_q) > k_int:
                    elig_q = elig_q[np.argsort(-uwa[qi, elig_q], kind="stable")[:k_int]]
                w_sel = uwa[qi, elig_q].astype(np.float32)
                s_sel = float(w_sel.sum())
                if s_sel > 0.0:
                    arr_k[qi, elig_q] = w_sel / np.float32(s_sel)
            new_uw_by_k[int(k_val)] = arr_k
        nb_view["unit_weights_by_k"] = new_uw_by_k
    if "pool_cov_mask" in u_pack and "pool_unit_mat" in u_pack and had_dead_u:
        pmat_in = np.asarray(u_pack["pool_unit_mat"]).copy()
        pmat_in[:, cross_idx] = 0
        nb_view["pool_cov_mask"] = pmat_in.sum(axis=0) > 0.5

    nb_map[cross_exc] = (nb_view, umat_in)
    return nb_view, umat_in


def _compute_free_cardinality_shift(eta_f: np.ndarray, lk_raw: float, n_inc: int) -> float:
    """Solve Empirical-Bayes free-school logit shift `sh_lk` with Jeffreys upper bound `< n_f`.

    Guarantees `min_tf <= max_tf < n_f` smoothly for all `n_f >= 1` and prevents negative shifts
    from crushing a sole (`n_f == 1`) or saturated (`raw_tgt >= n_f`) free candidate pool.
    """
    n_f = float(len(eta_f))
    if n_f <= 0.0:
        return 0.0
    max_tf = max(1e-4, (n_f * (n_f + 0.5)) / (n_f + 1.0))
    desired_min = (1.0 / max(4.0, n_f)) if n_inc > 0 else 1.0
    min_tf = min(desired_min, max_tf)
    raw_tgt = max(desired_min, float(lk_raw) - float(n_inc))
    tgt_free = float(np.clip(raw_tgt, min_tf, max_tf))
    sh_lk = solve_shift_for_target_sum(eta_f, tgt_free)
    if raw_tgt >= n_f - 1e-9:
        sh_lk = max(0.0, sh_lk)
    return float(sh_lk)


def _manifest_prohibited_indices_for_query(
    u_pack: dict[str, Any],
    q: int,
    raw_exc: set[int],
    orig_manifest: dict[str, Any] | None = None,
) -> set[int]:
    """Compute manifest-level prohibited school indices matching `verify_manifest_zero_violations`."""
    manifest = orig_manifest if orig_manifest is not None else u_pack.get("decision_manifest")
    if manifest is None or not isinstance(manifest, dict) or "checked_policy" not in manifest:
        return set()
    sch_ids = [str(s) for s in u_pack["school_ids"]]
    by_s = {s: i for i, s in enumerate(sch_ids)}
    sid = manifest["site_ids"][q]
    packet = manifest["checked_policy"]
    facts = packet["sites"].get(sid, {})
    if orig_manifest is not None and "forbidden" in orig_manifest:
        forb_orig = np.asarray(orig_manifest["forbidden"][q], dtype=bool)
        prohibited = {sch_ids[i] for i in np.flatnonzero(forb_orig)} & {sch_ids[i] for i in raw_exc if 0 <= i < len(sch_ids)}
    elif "forbidden" in manifest:
        forb_m = np.asarray(manifest["forbidden"][q], dtype=bool)
        prohibited = {sch_ids[i] for i in np.flatnonzero(forb_m)} & {sch_ids[i] for i in raw_exc if 0 <= i < len(sch_ids)}
    else:
        prohibited = set()
    m_edges = [*packet["shared"], *facts.get("shared", ())]
    m_excl = set(prohibited) | set(facts.get("exclude", ()))
    while True:
        add_e = {a_s for a_s, b_s in m_edges if b_s in m_excl} - m_excl
        if not add_e:
            break
        m_excl.update(add_e)
    return {by_s[s] for s in m_excl if s in by_s}


def _reconcile_degenerate_query_constraints(
    u_pack: dict[str, Any],
    queries: Iterable[int],
    scores_by_row: np.ndarray | None = None,
    *,
    orig_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve extreme `inc & exc` overlaps or all-excluded `avail == []` conflicts consistently with manifest audit."""
    s_len = len(u_pack["school_ids"])
    if s_len == 0:
        return u_pack
    pol_mode = u_pack.get("policy_mode", "")
    inc_sets = u_pack["inc_sets"]
    exc_sets = u_pack["exc_sets"]
    q_list = [int(q) for q in queries]

    conflict_rows: list[tuple[int, int]] = []
    for ri, q in enumerate(q_list):
        inc_q = {int(s) for s in inc_sets[q] if 0 <= int(s) < s_len}
        exc_q = {int(s) for s in exc_sets[q] if 0 <= int(s) < s_len}
        if (inc_q & exc_q) or (pol_mode != "official_release" and len(exc_q) >= s_len):
            conflict_rows.append((ri, q))
    if not conflict_rows:
        return u_pack

    out = dict(u_pack)
    new_inc = list(inc_sets)
    new_exc = list(exc_sets)
    out["_feas_cache"] = {}
    out["_obs_tuple_cache"] = dict(u_pack.get("_obs_tuple_cache", {}))
    out["_nb_cache"] = dict(u_pack.get("_nb_cache", {}))
    out.pop("_clean_unlocked_conf_view", None)
    out.pop("_cross_district_exc_cache", None)

    def _wrap_like(orig_c: Any, vals: set[int]) -> Any:
        if isinstance(orig_c, frozenset):
            return frozenset(vals)
        if isinstance(orig_c, tuple):
            return tuple(sorted(vals))
        if isinstance(orig_c, list):
            return sorted(vals)
        return vals

    for ri, q in conflict_rows:
        inc_q = {int(s) for s in new_inc[q] if 0 <= int(s) < s_len}
        exc_q = {int(s) for s in new_exc[q] if 0 <= int(s) < s_len}
        m_proh = _manifest_prohibited_indices_for_query(u_pack, q, exc_q, orig_manifest=orig_manifest)
        overlap = inc_q & exc_q
        if overlap:
            drop_from_inc = overlap & m_proh
            lift_from_exc = overlap - m_proh
            inc_q = inc_q - drop_from_inc
            exc_q = exc_q - lift_from_exc
        if pol_mode != "official_release" and len(exc_q) >= s_len:
            cross_q = set(_get_query_cross_district_exc(u_pack, q))
            cands_pool = [s for s in range(s_len) if s not in m_proh and s not in cross_q]
            if not cands_pool:
                cands_pool = [s for s in range(s_len) if s not in m_proh]
            if not cands_pool:
                cands_pool = list(range(s_len))
            if scores_by_row is not None and ri < len(scores_by_row):
                sc_q = np.asarray(scores_by_row[ri], dtype=np.float64)
                best_s = max(cands_pool, key=lambda s: (float(sc_q[s]), -s))
            else:
                best_s = cands_pool[0]
            edges_q = u_pack["site_edges_list"][q]
            closure_lift = set(close_set_indices({best_s}, {best_s}, m_proh, edges_q)) or {best_s}
            exc_q = exc_q - closure_lift
        new_inc[q] = _wrap_like(new_inc[q], inc_q)
        new_exc[q] = _wrap_like(new_exc[q], exc_q)

    out["inc_sets"] = new_inc
    out["exc_sets"] = new_exc
    return out


def _prepare_pace_hard_pack_copy(u_pack: dict[str, Any], extra_cozone_pairs: Any = None) -> dict[str, Any]:
    """Attach optional public co-zoning pairs and clear stale far-reference community votes on `no_close` queries."""
    u_pack = _reconcile_degenerate_query_constraints(u_pack, range(len(u_pack["exc_sets"])))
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


def _enumerate_maximal_cliques_ordered(nodes: Sequence[int], adj_coz: np.ndarray) -> list[list[int]]:
    """Deterministic pivoted Bron-Kerbosch maximal clique enumeration preserving `nodes` rank order."""
    n = len(nodes)
    if n == 0:
        return []
    nbr_masks = [0] * n
    for i in range(n):
        si = nodes[i]
        m = 0
        for j in range(n):
            if i != j and bool(adj_coz[si, nodes[j]]):
                m |= 1 << j
        nbr_masks[i] = m

    cliques: list[list[int]] = []

    def _bk(r_mask: int, p_mask: int, x_mask: int) -> None:
        if p_mask == 0 and x_mask == 0:
            if r_mask != 0:
                cliques.append([nodes[i] for i in range(n) if (r_mask >> i) & 1])
            return
        if p_mask == 0:
            return
        px = p_mask | x_mask
        best_u = -1
        best_deg = -1
        tmp_px = px
        while tmp_px:
            lsb = tmp_px & -tmp_px
            u = lsb.bit_length() - 1
            deg = (p_mask & nbr_masks[u]).bit_count()
            if deg > best_deg:
                best_deg = deg
                best_u = u
            tmp_px ^= lsb

        cand_mask = p_mask & ~nbr_masks[best_u]
        while cand_mask:
            lsb = cand_mask & -cand_mask
            v = lsb.bit_length() - 1
            nv = nbr_masks[v]
            _bk(r_mask | lsb, p_mask & nv, x_mask & nv)
            p_mask ^= lsb
            x_mask |= lsb
            cand_mask ^= lsb

    _bk(0, (1 << n) - 1, 0)
    return cliques


def _connected_components_ordered(nodes: Sequence[int], adj_coz: np.ndarray) -> list[list[int]]:
    """Deterministic public co-zoning connected components (`size >= 2`) over `nodes` preserving rank order."""
    node_set = set(nodes)
    rank_of = {s: idx for idx, s in enumerate(nodes)}
    visited: set[int] = set()
    comps: list[list[int]] = []
    for s in nodes:
        if s in visited:
            continue
        comp: list[int] = []
        queue = collections.deque([s])
        visited.add(s)
        while queue:
            u = queue.popleft()
            comp.append(u)
            nbrs = [v for v in nodes if v not in visited and v in node_set and bool(adj_coz[u, v])]
            for v in nbrs:
                visited.add(v)
                queue.append(v)
        if len(comp) >= 2:
            comp.sort(key=lambda x: rank_of[x])
            comps.append(comp)
    return comps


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
    """Shared single-pool structured candidate nomination (`A2b_CliqueCompPrefix`) with adaptive co-zoning prefix budget."""
    b_base = max(1, int(beam_b))
    free_ranked = [int(s) for s in ranked if int(s) not in inc and int(s) not in exc]
    inc_valid = [int(s) for s in inc if int(s) not in exc]
    rank_all = inc_valid + free_ranked
    pub_comps = _connected_components_ordered(rank_all, adj_coz)
    max_comp_sz = max((len(c) for c in pub_comps), default=0)
    b_adapt = min(16, max(b_base, max_comp_sz))

    prov_sets: dict[tuple[int, ...], set[str]] = collections.defaultdict(set)
    for c_nb in hyp_keys:
        prov_sets[c_nb].add("neighbor")
    if inc:
        cl_inc = close_set_indices(set(inc), inc, exc, edges)
        if cl_inc:
            prov_sets[cl_inc].add("mandatory_base")

    tb = free_ranked[:b_adapt]
    for s in tb[:b_base]:
        cl1 = close_set_indices({s}, inc, exc, edges)
        if cl1:
            prov_sets[cl1].add("top_b_single")
    for m_k in range(2, len(tb) + 1):
        cl = close_set_indices(set(tb[:m_k]), inc, exc, edges)
        if cl:
            prov_sets[cl].add("top_b_prefix")

    # Non-contiguous size-2 pairs within combinatorially budgeted prefix `C(k_pair, 2) <= beam_b`
    k_pair = 1
    while (k_pair + 1) * k_pair // 2 <= b_base:
        k_pair += 1
    top_p = tb[: min(k_pair, len(tb))]
    top_p_set = set(top_p)
    for i in range(len(top_p)):
        for j in range(i + 1, len(top_p)):
            cl_p2 = close_set_indices({top_p[i], top_p[j]}, inc, exc, edges)
            if cl_p2:
                prov_sets[cl_p2].add("top_b_pair")

    # 1. Seed-anchored exact maximal co-zoning cliques (Bron-Kerbosch) inside `tb`
    for clq in _enumerate_maximal_cliques_ordered(tb, adj_coz):
        if len(clq) >= 2 and (clq[0] in top_p_set):
            for m_c in range(2, len(clq) + 1):
                cl_c = close_set_indices(set(clq[:m_c]), inc, exc, edges)
                if cl_c:
                    prov_sets[cl_c].add("cozone_clique")

    # 2. Public co-zoning connected components (`<= 12`) & maximal cliques (`<= 16`) across `avail` anchored in `inc | top_p`
    anchor_seeds = set(inc_valid) | top_p_set
    for comp in pub_comps:
        if len(comp) > 16 or not (set(comp) & anchor_seeds):
            continue
        cand_clusters = list(_enumerate_maximal_cliques_ordered(comp, adj_coz))
        if len(comp) <= 12:
            cand_clusters.append(comp)
        for grp in cand_clusters:
            if len(grp) < 2 or not (set(grp) & anchor_seeds):
                continue
            for m_c in range(2, len(grp) + 1):
                cl_g = close_set_indices(set(grp[:m_c]), inc, exc, edges)
                if cl_g:
                    prov_sets[cl_g].add("cozone_clique")

    if inc_valid:
        avail_compat = [s for s in free_ranked if all(bool(adj_coz[s, a]) for a in inc_valid)][:b_adapt]
        for s_compat in avail_compat:
            cl_sc = close_set_indices({s_compat}, inc, exc, edges)
            if cl_sc:
                prov_sets[cl_sc].add("cozone_clique")
        for clq_inc in _enumerate_maximal_cliques_ordered(avail_compat, adj_coz):
            if len(clq_inc) >= 2:
                for m_c in range(2, len(clq_inc) + 1):
                    cl_ci = close_set_indices(set(clq_inc[:m_c]), inc, exc, edges)
                    if cl_ci:
                        prov_sets[cl_ci].add("cozone_clique")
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

    raw_inc = {int(s) for s in u_pack["inc_sets"][q] if 0 <= int(s) < s_len}
    raw_exc = {int(s) for s in u_pack["exc_sets"][q] if 0 <= int(s) < s_len}
    cross_exc = _get_query_cross_district_exc(u_pack, q)
    inc = raw_inc - raw_exc
    exc_hard = raw_exc - inc
    exc = (exc_hard | set(cross_exc)) - inc
    if s_len > 0 and len(exc) >= s_len and len(exc_hard) < s_len:
        exc = set(exc_hard)
    edges = u_pack["site_edges_list"][q]

    open_rule = False
    if bool(rr["rule_known"] and rr["rule_school_ids"]):
        ks_raw = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
        ks_feas = ks_raw - exc_hard
        if _is_rule_complete_proved(u_pack, q, rr) and ks_feas:
            ks = list(close_set_indices(ks_feas, inc | ks_feas, exc - ks_feas, edges))
            if ks:
                t_ks = tuple(ks)
                return {
                    "known": True,
                    "open_rule": False,
                    "exc_eff": exc - set(ks),
                    "known_set": ks,
                    "cand_list": [t_ks],
                    "provenance": {t_ks: ("known_rule",)},
                }
        if ks_feas:
            open_rule = True
            inc = inc | ks_feas
            exc = exc - ks_feas

    avail = [s for s in range(s_len) if s not in exc]
    free = [s for s in avail if s not in inc]
    if not avail:
        score_fb = np.asarray(precomputed_p_net if precomputed_p_net is not None else logits_q, dtype=np.float64)
        ks = [] if pol_mode == "official_release" else [int(np.argmax(score_fb))] if s_len > 0 else []
        t_ks = tuple(ks)
        return {
            "known": True,
            "open_rule": open_rule,
            "is_fallback": True,
            "exc_eff": exc,
            "known_set": ks,
            "cand_list": [t_ks],
            "provenance": {t_ks: ("fallback",)},
        }
    if not free:
        ks = list(close_set_indices(inc, inc, exc, edges)) or sorted(inc - exc) or [avail[0]]
        t_ks = tuple(ks)
        return {
            "known": True,
            "open_rule": open_rule,
            "exc_eff": exc,
            "known_set": ks,
            "cand_list": [t_ks],
            "provenance": {t_ks: ("mandatory_closed",)},
        }

    adj_use, _, _ = resolve_pack_cozoning_matrices(u_pack)
    eff_cross_for_nb = frozenset(cross_exc - inc)
    nb_pack_view, unit_mat = _get_in_district_nb_pack_and_umat(u_pack, eff_cross_for_nb)
    nb_k = extract_topk_reference_neighborhood(nb_pack_view, q, unit_mat, ref_k=ref_k)
    elig, w_k, ok_q, lk_raw = nb_k["elig"], nb_k["w_k"], nb_k["ok_votes_k"], float(nb_k["local_ref_k"])
    if nb_pack_view.get("loc_cov_guard", False) and "pool_cov_mask" in nb_pack_view:
        cov_mask = nb_pack_view["pool_cov_mask"] | (ok_q > 0.05)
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
    pool_underrep = float(np.clip(dist_prior.get("pool_underrep", 0.0), 0.0, 1.0))
    loc_free_multi = sum(w_h for h_c, w_h in hyp_weights.items() if discretionary_extra_schools(h_c, inc, exc, edges) >= 1)
    nu_q = float(nb_k["near_prox"]) if tot_hw > 1e-6 else 0.0
    nu_eff_multi = nu_q * (1.0 - pool_underrep)
    pi_free_q = float(np.clip((nu_eff_multi * loc_free_multi + pi_dist) / (nu_eff_multi + 1.0), 1e-4, 0.98))
    logit_pi_free_gap = float(math.log(pi_free_q / (1.0 - pi_free_q)) - LOGIT_PI_NEUTRAL)

    pv = np.clip(p_net.copy(), 1e-5, 1.0 - 1e-5)
    for s in inc:
        pv[s] = 1.0 - 1e-4
    for s in exc:
        pv[s] = 1e-5

    ranked_free = sorted(free, key=lambda s: (-float(pv[s]), s))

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
        prov_sets = _nominate_clean_candidates(ranked_free, inc, exc, edges, adj_use, hyp_weights.keys(), beam_b=beam_b)
        all_cands = sorted(prov_sets.keys(), key=lambda c: (len(c), c))
        provenance = {c: tuple(sorted(prov_sets[c])) for c in all_cands}

    hyp_cov_proj: dict[tuple[int, ...], float] = collections.defaultdict(float)
    for h_c, w_h in hyp_weights.items():
        h_cov = tuple(s for s in h_c if bool(cov_mask[s]))
        if h_cov:
            hyp_cov_proj[h_cov] += float(w_h)

    p_uncov_0 = 1.0 / max(2, len(avail))
    m_c = len(all_cands)
    cand_mat = np.zeros((m_c, s_len), dtype=np.float64)
    any_uncov = np.zeros(m_c, dtype=np.float64)
    hw_exact = np.zeros(m_c, dtype=np.float64)
    hw_eff = np.zeros(m_c, dtype=np.float64)
    free_extra_vec = np.zeros(m_c, dtype=np.float64)
    prox_scale = nu_q
    hyp_cov_items = [(set(h_c), float(w_h)) for h_c, w_h in hyp_cov_proj.items()] if pool_underrep > 0.0 else []

    for ci, c in enumerate(all_cands):
        c_idx = list(c)
        cand_mat[ci, c_idx] = 1.0
        c_cov = tuple(s for s in c_idx if bool(cov_mask[s]))
        k_u = len(c_idx) - len(c_cov)
        any_uncov[ci] = 0.0 if k_u == 0 else 1.0
        hw_exact[ci] = prox_scale * hyp_weights.get(c, 0.0)
        if k_u == 0:
            hw_base = hw_exact[ci]
        else:
            base_proj = hyp_cov_proj.get(c_cov, 0.0) if c_cov else 1.0
            hw_base = prox_scale * base_proj * (p_uncov_0 ** k_u)
        if pool_underrep > 0.0 and hyp_cov_items:
            if c_cov:
                c_cov_set = set(c_cov)
                j_ov = sum(
                    w_h * (len(c_cov_set & h_set) / len(c_cov_set | h_set))
                    for h_set, w_h in hyp_cov_items
                    if c_cov_set & h_set
                )
            else:
                j_ov = 1.0
            hw_jacc = prox_scale * j_ov * (p_uncov_0 ** k_u)
            hw_eff[ci] = (1.0 - pool_underrep) * hw_base + pool_underrep * hw_jacc
        else:
            hw_eff[ci] = hw_base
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
    lk_eff = lk_raw if tot_hw > 1e-6 else 1.0
    sh_lk = _compute_free_cardinality_shift(eta_f, lk_eff, len(inc))
    if pool_underrep > 0.0 and sh_lk < 0.0:
        sh_lk = (1.0 - pool_underrep) * sh_lk
    lo_vec = lo_raw.copy()
    lo_vec[free] = eta_f + (1.0 - pi_free_q) * sh_lk

    avail_arr = np.asarray(avail, dtype=int)
    cand_mat_av = cand_mat[:, avail_arr]
    excl_mat_av = (~adj_use[np.ix_(avail_arr, avail_arr)]).astype(np.float64)
    n_excl = 0.5 * np.sum((cand_mat_av @ excl_mat_av) * cand_mat_av, axis=1)
    sz_vec = cand_mat_av.sum(1)
    icc = cand_mat_av @ cand_mat_av.T
    ucc = sz_vec[:, None] + sz_vec[None, :] - icc
    j_cc = np.divide(icc, ucc, out=np.zeros_like(icc), where=(ucc > 0))

    pub_dir_q = u_pack.get("_public_directed_edges_by_q", {}).get(int(q))
    if pub_dir_q:
        adj_pub_dir: dict[int, set[int]] = collections.defaultdict(set)
        for a_e, b_e in pub_dir_q:
            if a_e != b_e and a_e not in exc and b_e not in exc:
                adj_pub_dir[int(a_e)].add(int(b_e))
        sum_lo = np.zeros(m_c, dtype=np.float64)
        eff_sz_vec = np.zeros(m_c, dtype=np.float64)
        for ci, c in enumerate(all_cands):
            c_set = set(c)
            ordered_c = sorted(c, key=lambda s: (-float(lo_vec[s]), s))
            entailed_c: set[int] = set()
            lo_acc = 0.0
            sz_acc = 0.0
            for s_c in ordered_c:
                if s_c not in entailed_c:
                    lo_acc += float(lo_vec[s_c])
                    sz_acc += 1.0
                    stack = [s_c]
                    while stack:
                        u_n = stack.pop()
                        for v_n in adj_pub_dir.get(u_n, ()):
                            if v_n in c_set and v_n not in entailed_c:
                                entailed_c.add(v_n)
                                stack.append(v_n)
            sum_lo[ci] = lo_acc
            eff_sz_vec[ci] = sz_acc
            free_extra_vec[ci] = float(max(0.0, sz_acc - max(1.0, float(len(inc & c_set)))))
    else:
        sum_lo = cand_mat_av @ lo_vec[avail_arr]
        eff_sz_vec = sz_vec

    sum_sp = cand_mat_av @ soft_pos[avail_arr]
    sum_sn = cand_mat_av @ soft_neg[avail_arr]
    log_ref = np.log((hw_eff + EPS0) / EPS0)

    phi = np.column_stack([
        sum_lo,                              # 0: marginal log-odds sum (`w_lo`)
        eff_sz_vec,                          # 1: cardinality inclusion offset (`w_sz = -w_lo * eta_thresh`)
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
        "hw_eff": hw_eff,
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


def _build_marginal_probs(
    lg_q: np.ndarray,
    p_ovr_q: np.ndarray | None,
    exc_iter: Iterable[int],
    s_pred: set[int],
    pub_dir_edges: Iterable[tuple[int, int]] | None = None,
) -> np.ndarray:
    p_marg = (
        np.clip(np.asarray(p_ovr_q, dtype=np.float64).copy(), 1e-6, 1.0 - 1e-6)
        if p_ovr_q is not None
        else 1.0 / (1.0 + np.exp(-np.clip(np.asarray(lg_q, dtype=np.float64), -30.0, 30.0)))
    )
    exc_set = {int(s_ex) for s_ex in exc_iter if 0 <= int(s_ex) < len(p_marg) and int(s_ex) not in s_pred}
    for s_ex in exc_set:
        p_marg[s_ex] = 0.0
    if pub_dir_edges:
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
    return p_marg


def _unconditional_bernoulli_expected_jaccard(idxs: list[int], p_marg: np.ndarray) -> float:
    """Unconditional `E_{Y ~ Bern(p_marg)}[J(S, Y)]` (`J(S, empty) = 0`) for degenerate single-candidate queries."""
    if not idxs:
        return 0.0
    s_set = set(idxs)
    p_empty = 1.0
    for j in range(len(p_marg)):
        pj = float(p_marg[j])
        if j in s_set or pj > 0.0:
            p_empty *= 1.0 - float(np.clip(pj, 1e-6, 1.0 - 1e-6))
    return float(np.clip((1.0 - p_empty) * _exact_bernoulli_expected_jaccard(idxs, p_marg), 0.0, 1.0))


def _get_clean_unlocked_conf_view(pk: dict[str, Any]) -> dict[str, Any]:
    """Build cached unlocked pack view stripping both `rule_known` and rule-derived `inc_sets`."""
    unlocked_pk = pk.get("_clean_unlocked_conf_view")
    if unlocked_pk is not None:
        return unlocked_pk
    if len(pk.get("exc_sets", ())) > 0:
        _get_query_cross_district_exc(pk, 0)
    pk.setdefault("_feas_cache", {})
    pk.setdefault("_obs_tuple_cache", {})
    pk.setdefault("_in_dist_nb_cache", {})
    by_s = {s: i for i, s in enumerate(pk["school_ids"])}
    unlocked_pk = {k: v for k, v in pk.items() if k != "_clean_unlocked_conf_view"}
    new_rr: list[dict[str, Any]] = []
    new_inc: list[Any] = []
    for qi, r_it in enumerate(pk["rule_records"]):
        ks_q = {by_s[s] for s in (r_it.get("rule_school_ids") or ()) if s in by_s}
        new_rr.append({**r_it, "rule_known": False, "rule_school_ids": []})
        inc_orig = pk["inc_sets"][qi]
        if ks_q:
            upd_inc = set(inc_orig) - ks_q
            if isinstance(inc_orig, frozenset):
                new_inc.append(frozenset(upd_inc))
            elif isinstance(inc_orig, tuple):
                new_inc.append(tuple(sorted(upd_inc)))
            elif isinstance(inc_orig, list):
                new_inc.append(sorted(upd_inc))
            else:
                new_inc.append(upd_inc)
        else:
            new_inc.append(inc_orig)
    unlocked_pk["rule_records"] = new_rr
    unlocked_pk["inc_sets"] = new_inc
    pk["_clean_unlocked_conf_view"] = unlocked_pk
    return unlocked_pk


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
    unlocked_pk = _get_clean_unlocked_conf_view(pk)
    it_op = prepare_pace_clean_item(
        unlocked_pk,
        lg_q,
        q,
        dp,
        beam_b=beam_b,
        ref_k=ref_k,
        precomputed_p_net=p_ovr_q,
    )
    exc_marg = it_op.get("exc_eff", set(pk["exc_sets"][q]) | set(_get_query_cross_district_exc(pk, q)))
    p_marg = _build_marginal_probs(
        lg_q,
        p_ovr_q,
        exc_marg,
        s_pred,
        pk.get("_public_directed_edges_by_q", {}).get(int(q)),
    )
    ej_marg = _exact_bernoulli_expected_jaccard(idxs, p_marg)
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

    target_pack = _reconcile_degenerate_query_constraints(
        target_pack,
        tgt_queries,
        tgt_probs_override if tgt_probs_override is not None else tgt_logits,
        orig_manifest=orig_manifest,
    )

    sch_ids = target_pack["school_ids"]
    b_use = int(calibrated.get("beam_b", DEFAULT_BEAM_B))
    k_use = int(calibrated.get("ref_k", DEFAULT_REF_K))
    base_cfg = calibrated.get("base_cfg", {})
    if "learned_weights" in calibrated and calibrated["learned_weights"] is not None:
        w_vec = np.asarray(calibrated["learned_weights"], dtype=np.float64)
    else:
        w_vec = _resolve_energy_weight_vector(base_cfg, calibrated.get("disc_cfg"))
    p_rule_src = float(base_cfg.get("p_rule_src", 1.0))
    p_open_base_src = float(base_cfg["p_open_base_src"]) if "p_open_base_src" in base_cfg else None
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
        is_rk = bool(rr["rule_known"] and rr["rule_school_ids"])
        if return_confidences:
            if is_rk:
                is_cp = _is_rule_complete_proved(target_pack, q_i, rr)
                if is_cp:
                    if p_rule_src < 1.0 - 1e-9:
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
                        conf_v = float(np.clip(p_rule_src + (1.0 - p_rule_src) * ej_open, 0.0, 1.0))
                    else:
                        conf_v = 1.0
                else:
                    if p_open_base_src is not None:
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
                        conf_v = float(np.clip(p_open_base_src * float(conf_v) + (1.0 - p_open_base_src) * ej_open, 0.0, 1.0))
                    elif not it_t["known"]:
                        p_marg = _build_marginal_probs(
                            tgt_logits[ri],
                            p_ovr_q,
                            it_t.get("exc_eff", target_pack["exc_sets"][q_i]),
                            set(idxs),
                            target_pack.get("_public_directed_edges_by_q", {}).get(int(q_i)),
                        )
                        ej_marg = _exact_bernoulli_expected_jaccard(idxs, p_marg)
                        conf_v = float(np.clip(0.5 * float(conf_v) + 0.5 * ej_marg, 0.0, 1.0))
                    else:
                        conf_v = _compute_clean_open_rule_conf(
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
            elif it_t["known"] or len(it_t["cand_list"]) <= 1:
                if not idxs or it_t.get("is_fallback", False):
                    conf_v = 0.0
                else:
                    p_marg = _build_marginal_probs(
                        tgt_logits[ri],
                        p_ovr_q,
                        it_t.get("exc_eff", target_pack["exc_sets"][q_i]),
                        set(idxs),
                        target_pack.get("_public_directed_edges_by_q", {}).get(int(q_i)),
                    )
                    conf_v = _unconditional_bernoulli_expected_jaccard(idxs, p_marg)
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


def _estimate_platt_slope_emp(
    lo_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    w_list: Sequence[float] | None = None,
) -> float:
    """Estimate sub-additive Empirical-Bayes Platt calibration slope `w_lo_emp in [0.15, 1.00]` on source unknown pairs."""
    if not lo_list:
        return 1.0
    x = np.concatenate(lo_list).astype(np.float64)
    y = np.concatenate(y_list).astype(np.float64)
    if len(x) < 10 or float(np.std(x)) < 1e-6:
        return 1.0
    if w_list is not None:
        w = np.concatenate([np.full(len(lo_list[i]), float(w_list[i]), dtype=np.float64) for i in range(len(lo_list))])
        w /= max(1e-12, float(np.sum(w)))
    else:
        w = np.full(len(x), 1.0 / len(x), dtype=np.float64)

    def nll_and_grad(ab: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(ab[0]), float(ab[1])
        z = np.clip(a * x + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.dot(w, y * np.log(np.maximum(p, 1e-15)) + (1.0 - y) * np.log(np.maximum(1.0 - p, 1e-15))))
        loss += 0.5 * 1e-4 * ((a - 1.0) ** 2 + b * b)
        diff = w * (p - y)
        ga = float(np.dot(diff, x)) + 1e-4 * (a - 1.0)
        gb = float(np.sum(diff)) + 1e-4 * b
        return loss, np.array([ga, gb], dtype=np.float64)

    x0 = np.array([1.0, 0.0], dtype=np.float64)
    f0, _ = nll_and_grad(x0)
    res = minimize(nll_and_grad, x0, jac=True, method="L-BFGS-B", bounds=[(0.15, 1.00), (-5.0, 5.0)])
    if np.all(np.isfinite(res.x)) and np.isfinite(res.fun) and float(res.fun) <= float(f0) + 1e-12:
        return round(float(res.x[0]), 6)
    return 1.0


def _estimate_conditional_soft_neg_emp(
    lo_list: Sequence[np.ndarray],
    sn_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    w_list: Sequence[float] | None = None,
) -> float:
    """Estimate conditional `soft_neg` penalty `c_sn in [0.0, 2.0]` given `lo_raw` on source unknown `(q, s)` pairs.

    Controls directly for scorer margin `lo_raw` at the individual `(q, s)` pair level, eliminating the
    candidate-set-size confounding caused by comparing size-2..10 prefix sets against single-school truth.
    """
    if len(lo_list) < 10:
        return 0.0
    x_lo = np.concatenate(lo_list).astype(np.float64)
    x_sn = np.concatenate(sn_list).astype(np.float64)
    y = np.concatenate(y_list).astype(np.float64)
    if len(x_lo) < 10 or not np.any(x_sn > 0.0):
        return 0.0
    if w_list is not None:
        w = np.concatenate([np.full(len(lo_list[i]), float(w_list[i]), dtype=np.float64) for i in range(len(lo_list))])
    else:
        w = np.concatenate([np.full(len(lo_list[i]), 1.0 / max(1, len(lo_list[i])), dtype=np.float64) for i in range(len(lo_list))])
    w /= max(1e-12, float(np.sum(w)))

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b, c_sn = float(params[0]), float(params[1]), float(params[2])
        z = np.clip(a * x_lo + b - c_sn * x_sn, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.dot(w, y * np.log(np.maximum(p, 1e-15)) + (1.0 - y) * np.log(np.maximum(1.0 - p, 1e-15))))
        loss += 0.5 * 1e-3 * ((a - 1.0) ** 2 + b * b + c_sn * c_sn)
        diff = w * (p - y)
        grad = np.array(
            [
                float(np.dot(diff, x_lo)) + 1e-3 * (a - 1.0),
                float(np.sum(diff)) + 1e-3 * b,
                float(np.dot(diff, -x_sn)) + 1e-3 * c_sn,
            ],
            dtype=np.float64,
        )
        return loss, grad

    x0 = np.array([0.8, 0.0, 0.0], dtype=np.float64)
    res = minimize(nll_and_grad, x0, jac=True, method="L-BFGS-B", bounds=[(0.15, 2.00), (-5.0, 5.0), (0.0, 2.00)])
    if np.all(np.isfinite(res.x)) and np.isfinite(res.fun):
        return round(float(res.x[2]), 6)
    return 0.0


def _solve_learned_energy_lbfgs(
    recs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    w_cnf_emp: float,
    l2_reg: float,
    *,
    w_sn_emp: float = 0.0,
    w_lo_emp: float = 1.0,
    allow_neighbor_ref: bool = True,
    pool_underrep: float = 0.0,
    psi_implicit_cozoning: float = 0.0,
) -> np.ndarray:
    """Learn 8-D set-energy weight vector `w` continuously via `L-BFGS-B` on source supervision.

    Minimizes hybrid Set Negative Log-Likelihood + Differentiable Expected-Jaccard MBR Risk
    + data-driven candidate-RMS standardized L2 (`th0[0] = w_lo_emp`, `scale[1] = 1/4` exact logistic derivative at 0):
      `th = [w_lo, offset, w_excl, w_cnf, w_sp, w_sn, w_reg, w_ref]`, with `w[1] = w_lo * offset`.
    """
    u_bias = float(np.clip(pool_underrep, 0.0, 1.0))
    psi_imp = float(np.clip(psi_implicit_cozoning, 0.0, 1.0))
    w_excl_0 = 1.5 * (1.0 - u_bias * psi_imp)
    w_reg_0 = 1.0 - u_bias
    th0 = np.array([float(w_lo_emp), 0.25, w_excl_0, w_cnf_emp, 0.0, w_sn_emp, w_reg_0, 0.0], dtype=np.float64)
    low_off = -2.50 if u_bias > 0.0 else 0.00
    bounds = [
        (0.05, 5.0),                                        # 0: w_lo (log-odds temperature)
        (low_off, 5.0),                                     # 1: offset = -eta_thresh
        (0.00, 10.0),                                       # 2: w_excl (co-zoning incompatibility)
        (0.00, 5.0),                                        # 3: w_cnf (Kleene-CNF consistency)
        (0.00, 5.0),                                        # 4: w_sp (soft positive policy)
        (0.00, 5.0),                                        # 5: w_sn (soft negative policy)
        (0.00, 5.0),                                        # 6: w_reg (Empirical-Bayes regime log-odds gap)
        (0.00, 5.0 * (1.0 - u_bias) if allow_neighbor_ref else 0.00),  # 7: w_ref (attenuated by anchor-pool representativeness)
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

    rms = np.zeros(8, dtype=np.float64)
    for j in range(8):
        v_list = [float(np.var(phi_b[i, mask_b[i], j])) for i in range(n_r)]
        rms[j] = math.sqrt(max(0.0, float(np.dot(wn, v_list))))
    scale = 1.0 / np.maximum(1.0, rms)
    scale[1] = 0.25  # exact logistic derivative d sigmoid(eta)/d eta |_{eta=0} = 1/4
    if u_bias > 0.0:
        # Unfreeze threshold offset, implicit co-zoning exclusion, and regime-prior weights from prefix-set variance inflation,
        # while shrinking neighbor-set vote prior scale in direct proportion to anchor-pool representativeness `1 - u_bias`.
        scale[1] = max(scale[1], 0.50)
        scale[2] = max(scale[2], 1.00)
        scale[6] = max(scale[6], 1.00)
        scale[7] = max(1e-6, scale[7] * (1.0 - u_bias))

    eps_d = 0.03
    beta_m = 10.0
    ej_w = 0.35

    def obj_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        z = (th - th0) / scale
        val = 0.5 * l2_reg * float(np.sum(z * z))
        grad_th = l2_reg * z / scale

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
    f_init, _ = obj_and_grad(th_init)
    res = minimize(obj_and_grad, th_init, jac=True, method="L-BFGS-B", bounds=bounds)
    th_opt = (
        res.x
        if (np.all(np.isfinite(res.x)) and np.isfinite(res.fun) and float(res.fun) <= float(f_init) + 1e-12)
        else th_init
    )
    w_hat = th_opt.copy()
    w_hat[1] = th_opt[0] * th_opt[1]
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
        q_all = np.unique(np.concatenate([tr_idx, va_idx]).astype(int)) if (tr_idx is not None and len(tr_idx) > 0) else va_idx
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
    if abs(pi_all - pi_va) < 1e-6:
        return pi_all, (1.0, 1.0)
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
    has_full_oof = all("cal_idx" in src_sup_by_sd[sd] for sd in sources)
    pi_all_unk, (iw_single, iw_multi) = _estimate_full_unknown_regime_and_iw(packs_src, src_sup_by_sd, sources)
    if has_full_oof:
        iw_single, iw_multi = 1.0, 1.0
    if pi_all_unk is not None:
        src_regime["pi_src_free_multi"] = round(pi_all_unk, 6)

    # Full-source (`tr_idx U va_idx`) group-equal-weighted rule reliability & open-rule extra priors
    cp_by_g: dict[str, list[float]] = collections.defaultdict(list)
    so_extra_by_g: dict[str, list[float]] = collections.defaultdict(list)
    so_base_by_g: dict[str, list[float]] = collections.defaultdict(list)
    for sd in sources:
        pk = packs_src[sd]
        sup = src_sup_by_sd[sd]
        lbl = sup["labels"]
        scope_set = sup.get("scope_set")
        by_s_sd = {s: i for i, s in enumerate(pk["school_ids"])}
        va_idx = sup["va_idx"]
        tr_idx = sup.get("tr_idx")
        q_all = (
            np.unique(np.concatenate([tr_idx, va_idx]).astype(int))
            if (tr_idx is not None and len(tr_idx) > 0)
            else np.asarray(va_idx, dtype=int)
        )
        for q in q_all:
            qi = int(q)
            ys_raw = set(np.flatnonzero(lbl[qi] > 0.5).tolist())
            ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
            if not ys:
                continue
            rr = pk["rule_records"][qi]
            if not (rr["rule_known"] and rr["rule_school_ids"]):
                continue
            ks_raw = {by_s_sd[s] for s in rr["rule_school_ids"] if s in by_s_sd}
            if not ks_raw:
                continue
            gk = f"{sd}::{pk['groups'][qi]}"
            inc_q = set(pk["inc_sets"][qi])
            exc_q = set(pk["exc_sets"][qi])
            ks_feas = ks_raw - exc_q
            if not ks_feas:
                continue
            cross_q = set(_get_query_cross_district_exc(pk, qi))
            exc_eff_q = (exc_q | cross_q) - inc_q - ks_feas
            edges_q = pk["site_edges_list"][qi]
            if _is_rule_complete_proved(pk, qi, rr):
                ks_cl = set(close_set_indices(ks_feas, inc_q | ks_feas, exc_eff_q, edges_q)) or set(ks_feas)
                pr_eff = (ks_cl & scope_set) if scope_set is not None else ks_cl
                cp_by_g[gk].append(1.0 if pr_eff == ys else 0.0)
            else:
                inc_so = inc_q | ks_feas
                exc_so = exc_eff_q - inc_so
                df_so = discretionary_extra_schools(ys, inc_so, exc_so, edges_q)
                so_extra_by_g[gk].append(1.0 if df_so >= 1 else 0.0)
                ks_eff = (ks_feas & scope_set) if scope_set is not None else ks_feas
                so_base_by_g[gk].append(1.0 if ks_eff <= ys else 0.0)

    n_cp_g = len(cp_by_g)
    p_rule_src = (
        float((sum(float(np.mean(v)) for v in cp_by_g.values()) + 1.0) / (n_cp_g + 2.0))
        if n_cp_g > 0
        else 1.0
    )
    n_so_g = len(so_extra_by_g)
    if n_so_g > 0:
        pi_src_open_extra = float(np.mean([np.mean(v) for v in so_extra_by_g.values()]))
        p_open_base_src: float | None = float(
            (sum(float(np.mean(v)) for v in so_base_by_g.values()) + 1.0) / (n_so_g + 2.0)
        )
    else:
        pi_src_open_extra = 0.25 * float(src_regime["pi_src_free_multi"])
        p_open_base_src = None
    src_regime["pi_src_open_extra"] = round(pi_src_open_extra, 6)
    if p_open_base_src is not None:
        src_regime["p_open_base_src"] = round(p_open_base_src, 6)

    dist_priors_src = {sd: compute_district_pool_regime_prior(packs_src[sd], src_regime) for sd in sources}
    dist_prior_tgt = compute_district_pool_regime_prior(target_pack, src_regime)

    all_recs: list[tuple[dict[str, Any], set[int], str, set[int] | None, str, int, Any]] = []
    eval_by_group: dict[str, list[tuple[dict[str, Any], set[int], set[int] | None, Any, float]]] = collections.defaultdict(list)
    train_by_group: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = collections.defaultdict(list)
    all_train: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

    sat_pos_hit = 0
    sat_pos_tot = 0
    sat_neg_hit = 0
    sat_neg_tot = 0
    sn_pos_hit = 0
    sn_pos_tot = 0
    sn_neg_hit = 0
    sn_neg_tot = 0
    platt_lo: list[np.ndarray] = []
    platt_y: list[np.ndarray] = []
    platt_w: list[float] = []
    cond_sn_lo: list[np.ndarray] = []
    cond_sn_val: list[np.ndarray] = []
    cond_sn_y: list[np.ndarray] = []

    for sd in sources:
        pk = packs_src[sd]
        sup = src_sup_by_sd[sd]
        dp = dist_priors_src[sd]
        eval_idx = sup["cal_idx"] if "cal_idx" in sup else sup["va_idx"]
        mlg = sup["mean_lg"]
        mp_ovr = sup.get("mean_p")
        scope_set = sup.get("scope_set")
        n_sch_sd = len(pk["school_ids"])

        g_cnt: collections.Counter[str] = collections.Counter()
        sd_tmp = []
        sd_platt: list[tuple[np.ndarray, np.ndarray, str, int]] = []
        for ri, q in enumerate(eval_idx):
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
            is_rk = bool(rr["rule_known"] and rr["rule_school_ids"])
            pub_dir_q = pk.get("_public_directed_edges_by_q", {}).get(int(q_i))
            cross_q_i = set(_get_query_cross_district_exc(pk, q_i))
            if not is_rk:
                inc_u = set(pk["inc_sets"][q_i])
                exc_u = (set(pk["exc_sets"][q_i]) | cross_q_i) - inc_u
                avail_u = [s for s in range(n_sch_sd) if s not in exc_u and (scope_set is None or s in scope_set)]
                if len(avail_u) >= 2:
                    if p_ovr_q is not None:
                        pv_a = np.clip(np.asarray(p_ovr_q, dtype=np.float64)[avail_u], 1e-5, 1.0 - 1e-5)
                        lo_a = np.log(pv_a / (1.0 - pv_a))
                    else:
                        lo_a = np.clip(np.asarray(mlg[ri], dtype=np.float64)[avail_u], -30.0, 30.0)
                    y_a = np.array([1.0 if s in ys else 0.0 for s in avail_u], dtype=np.float64)
                    sd_platt.append((lo_a, y_a, gk, len(avail_u)))
                    if pk.get("policy_mode") == "full_pub":
                        sn_a = np.asarray(pk["pol_mat"][q_i, avail_u, 3], dtype=np.float64)
                        if np.any(sn_a > 0.0):
                            cond_sn_lo.append(lo_a)
                            cond_sn_val.append(sn_a)
                            cond_sn_y.append(y_a)
            conf_cache: Any = None
            if is_rk:
                is_cp = _is_rule_complete_proved(pk, q_i, rr) and it["known"] and not it.get("open_rule", False)
                unlocked_pk = _get_clean_unlocked_conf_view(pk)
                it_op = prepare_pace_clean_item(
                    unlocked_pk, mlg[ri], q_i, dp, beam_b=beam_b, ref_k=ref_k, precomputed_p_net=p_ovr_q
                )
                exc_op_eff = set(it_op.get("exc_eff", set(pk["exc_sets"][q_i]) | cross_q_i))
                if is_cp:
                    idxs_k = list(it["known_set"])
                    s_pred = set(idxs_k)
                    p_marg = _build_marginal_probs(mlg[ri], p_ovr_q, exc_op_eff, s_pred, pub_dir_q)
                    ej_marg = _exact_bernoulli_expected_jaccard(idxs_k, p_marg)
                    j_vec = (
                        np.array(
                            [len(s_pred & set(c)) / max(1, len(s_pred | set(c))) for c in it_op["cand_list"]],
                            dtype=np.float64,
                        )
                        if (not it_op["known"] and it_op["cand_list"])
                        else None
                    )
                    conf_cache = ("cp", ej_marg, it_op, j_vec)
                else:
                    conf_cache = (
                        "so",
                        mlg[ri],
                        p_ovr_q,
                        exc_op_eff,
                        set(it.get("exc_eff", exc_op_eff)),
                        it_op,
                        pub_dir_q,
                    )
            elif it["known"] or len(it["cand_list"]) <= 1:
                idxs_d = list(it["known_set"]) if it["known"] else (list(it["cand_list"][0]) if it["cand_list"] else [])
                if not idxs_d or it.get("is_fallback", False):
                    conf_deg = 0.0
                else:
                    p_marg_d = _build_marginal_probs(
                        mlg[ri],
                        p_ovr_q,
                        it.get("exc_eff", set(pk["exc_sets"][q_i]) | cross_q_i),
                        set(idxs_d),
                        pub_dir_q,
                    )
                    conf_deg = _unconditional_bernoulli_expected_jaccard(idxs_d, p_marg_d)
                conf_cache = ("deg", conf_deg)
            else:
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
            sd_tmp.append((it, ys, gk, scope_set, ri, conf_cache, iw_q))
            all_recs.append((it, ys, gk, scope_set, sd, ri, conf_cache))

        for lo_a, y_a, gk_p, len_av in sd_platt:
            platt_lo.append(lo_a)
            platt_y.append(y_a)
            platt_w.append(1.0 / max(1, g_cnt[gk_p] * len_av))

        for it, ys, gk, scope_set, _, conf_cache, iw_q in sd_tmp:
            w_q = iw_q / g_cnt[gk]
            eval_by_group[gk].append((it, ys, scope_set, conf_cache, iw_q))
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

    w_lo_emp = _estimate_platt_slope_emp(platt_lo, platt_y, platt_w)
    src_regime["w_lo_emp"] = w_lo_emp
    p_sat_pos = (sat_pos_hit + 1.0) / (sat_pos_tot + 2.0)
    p_sat_neg = (sat_neg_hit + 1.0) / (sat_neg_tot + 2.0)
    w_cnf_emp = round(float(np.clip(math.log(p_sat_pos / max(p_sat_neg, 1e-12)), 0.0, 1.50)), 6)
    if (sn_pos_tot + sn_neg_tot) > 0:
        p_sn_pos = (sn_pos_hit + 1.0) / (sn_pos_tot + 2.0)
        p_sn_neg = (sn_neg_hit + 1.0) / (sn_neg_tot + 2.0)
        w_sn_emp = round(float(np.clip(math.log(p_sn_neg / max(p_sn_pos, 1e-12)), 0.0, 2.00)), 6)
    else:
        w_sn_emp = 0.0

    pool_underrep_src = float(np.clip(src_regime.get("pool_underrep", 0.0), 0.0, 1.0))
    psi_imp_src = (
        float(np.clip(src_regime.get("psi_src_implicit_cozoning", 0.0), 0.0, 1.0))
        if float(src_regime.get("pi_src_raw_multi", 0.0)) >= 0.02
        else 0.0
    )
    if pool_underrep_src > 0.0:
        w_sn_cond = _estimate_conditional_soft_neg_emp(cond_sn_lo, cond_sn_val, cond_sn_y)
        src_regime["w_sn_cond_emp"] = w_sn_cond
        w_sn_prior = round(float((1.0 - pool_underrep_src) * w_sn_emp + pool_underrep_src * w_sn_cond), 6)
    else:
        w_sn_prior = w_sn_emp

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
            for it, ys, scope_set, conf_cache, iw_q in eval_by_group[gk]:
                iw_g = iw_q
                pr_list, conf_ej = decode_pace_clean_item(it, w_vec, return_confidence=True)
                if conf_cache is not None:
                    kind = conf_cache[0]
                    if kind == "deg":
                        conf_ej = float(conf_cache[1])
                    elif kind == "cp":
                        _, ej_marg, it_op, j_vec = conf_cache
                        if p_rule_src >= 1.0 - 1e-9:
                            conf_ej = 1.0
                        else:
                            if j_vec is None:
                                ej_op = ej_marg
                            else:
                                sop = it_op["phi"] @ w_vec
                                sop -= float(np.max(sop))
                                pp = np.exp(sop)
                                pp /= float(np.sum(pp))
                                ej_op = float(np.clip(0.5 * float(j_vec @ pp) + 0.5 * ej_marg, 0.0, 1.0))
                            conf_ej = float(np.clip(p_rule_src + (1.0 - p_rule_src) * ej_op, 0.0, 1.0))
                    elif kind == "so":
                        _, lg_so, povr_so, exc_u, exc_locked, it_op, pub_dir_so = conf_cache
                        s_pr = set(pr_list)
                        if p_open_base_src is not None or it["known"]:
                            p_m_u = _build_marginal_probs(lg_so, povr_so, exc_u, s_pr, pub_dir_so)
                            ej_m_u = _exact_bernoulli_expected_jaccard(pr_list, p_m_u)
                            if not it_op["known"] and it_op["cand_list"]:
                                sop = it_op["phi"] @ w_vec
                                sop -= float(np.max(sop))
                                pp = np.exp(sop)
                                pp /= float(np.sum(pp))
                                jv = np.array(
                                    [len(s_pr & set(c)) / max(1, len(s_pr | set(c))) for c in it_op["cand_list"]],
                                    dtype=np.float64,
                                )
                                ej_op = float(np.clip(0.5 * float(jv @ pp) + 0.5 * ej_m_u, 0.0, 1.0))
                            else:
                                ej_op = ej_m_u
                            conf_ej = (
                                float(np.clip(p_open_base_src * float(conf_ej) + (1.0 - p_open_base_src) * ej_op, 0.0, 1.0))
                                if p_open_base_src is not None
                                else ej_op
                            )
                        else:
                            p_m_l = _build_marginal_probs(lg_so, povr_so, exc_locked, s_pr, pub_dir_so)
                            ej_m_l = _exact_bernoulli_expected_jaccard(pr_list, p_m_l)
                            conf_ej = float(np.clip(0.5 * float(conf_ej) + 0.5 * ej_m_l, 0.0, 1.0))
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
                    tr_sub,
                    w_cnf_emp,
                    l2_reg=l2_c,
                    w_sn_emp=w_sn_prior,
                    w_lo_emp=w_lo_emp,
                    allow_neighbor_ref=allow_neighbor_ref,
                    pool_underrep=pool_underrep_src,
                    psi_implicit_cozoning=psi_imp_src,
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
        all_train,
        w_cnf_emp,
        l2_reg=best_l2,
        w_sn_emp=w_sn_prior,
        w_lo_emp=w_lo_emp,
        allow_neighbor_ref=allow_neighbor_ref,
        pool_underrep=pool_underrep_src,
        psi_implicit_cozoning=psi_imp_src,
    )

    eval_sup_for_metrics = {
        sd: (
            {**src_sup_by_sd[sd], "va_idx": src_sup_by_sd[sd]["cal_idx"]}
            if "cal_idx" in src_sup_by_sd[sd]
            else src_sup_by_sd[sd]
        )
        for sd in sources
    }
    preds_src: dict[tuple[str, int], set[int]] = {
        (sd, ri): set() for sd in sources for ri in range(len(eval_sup_for_metrics[sd]["va_idx"]))
    }
    for it, _, _, _, sd, ri, _ in all_recs:
        preds_src[(sd, ri)] = set(decode_pace_clean_item(it, w_hat))

    final_src_metrics = DEC._score_pred_map_on_sources(packs_src, eval_sup_for_metrics, sources, preds_src)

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
    if p_open_base_src is not None:
        base_cfg_eq["p_open_base_src"] = round(p_open_base_src, 6)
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
        w_soft_pos: float = 0.0,
        w_soft_neg: float = 0.0,
        hard_cnf: bool = True,
        void_cutoff_m: float = SPARSE_VOID_CUTOFF_M,
        p_rule_src: float = 1.0,
        p_open_base_src: float | None = None,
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
        self.w_soft_pos = float(w_soft_pos)
        self.w_soft_neg = float(w_soft_neg)
        self.hard_cnf = bool(hard_cnf)
        self.void_cutoff_m = float(void_cutoff_m)
        self.p_rule_src = float(p_rule_src)
        self.p_open_base_src: float | None = float(p_open_base_src) if p_open_base_src is not None else None
        self.selected_l2_reg: float = 0.10
        self.pi_src_free_multi: float = 0.10
        self.pool_underrep: float = 0.0
        self.psi_src_implicit_cozoning: float = 0.0

    def _estimate_source_regime(self, source_districts: Sequence[DistrictEvidenceIR]) -> float:
        by_g: dict[str, list[float]] = collections.defaultdict(list)
        raw_by_g: dict[str, list[float]] = collections.defaultdict(list)
        imp_hits, tot_multi = 0, 0
        pool_multi, pool_tot = 0, 0
        for d in source_districts:
            assert d.labels is not None
            group_to_sites: dict[str, list[int]] = collections.defaultdict(list)
            for qi, g in enumerate(d.groups):
                group_to_sites[str(g)].append(qi)
            explicit_u0 = d.metadata.get("pool_unit_u0")
            if explicit_u0 is None:
                explicit_u0 = d.metadata.get("ref_site_indices")
            fallback_fs = FeasibleSpace(shared_edges=tuple(d.metadata.get("global_shared_edges", ())))
            pool_tot += len(d.ref_labels)
            for u in range(len(d.ref_labels)):
                us = set(np.flatnonzero(d.ref_labels[u] > 0.5).tolist())
                if len(us) >= 2:
                    q_u = self._resolve_unit_site_index(d, u, group_to_sites, explicit_u0)
                    if q_u is not None:
                        fs_u = d.feasible_spaces[q_u]
                        fs_raw = FeasibleSpace(
                            include=(),
                            exclude=tuple(sorted(set(fs_u.exclude) - us)),
                            shared_edges=fs_u.shared_edges,
                        )
                        df_u = fs_raw.discretionary_extra(us)
                    else:
                        df_u = fallback_fs.discretionary_extra(us)
                    if df_u >= 1:
                        pool_multi += 1
            for q in range(len(d.site_ids)):
                ys = sorted(np.flatnonzero(d.labels[q] > 0.5).tolist())
                if not ys:
                    continue
                gk = f"{d.district_id}::{d.groups[q]}"
                dfree = d.feasible_spaces[q].discretionary_extra(set(ys))
                by_g[gk].append(1.0 if dfree >= 1 else 0.0)
                raw_by_g[gk].append(1.0 if len(ys) >= 2 else 0.0)
                if len(ys) >= 2:
                    tot_multi += 1
                    if any(not d.adj_cozoning[ys[i], ys[j]] for i in range(len(ys)) for j in range(i + 1, len(ys))):
                        imp_hits += 1
        pi_raw = float(np.mean([np.mean(v) for v in raw_by_g.values()])) if raw_by_g else 0.0
        pi_pool = float(pool_multi / max(1, pool_tot))
        self.psi_src_implicit_cozoning = float(imp_hits / tot_multi) if (tot_multi > 0 and pi_raw >= 0.02) else 0.0
        if pi_raw >= 0.03 and pi_pool < 0.5 * pi_raw:
            self.pool_underrep = float(np.clip(1.0 - pi_pool / max(pi_raw, 1e-4), 0.0, 1.0))
        else:
            self.pool_underrep = 0.0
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
                            exclude=tuple(sorted(set(fs_u.exclude) - inc_u - us)),
                            shared_edges=fs_u.shared_edges,
                        )
                        if inc_u != set(fs_u.include) or (set(fs_u.exclude) & us)
                        else fs_u
                    )
                    df = fs_eff.discretionary_extra(us)
                else:
                    df = fallback_fs.discretionary_extra(us)
                if df >= 1:
                    free_multi += 1

        pi_dist = (free_multi + 12.0 * self.pi_src_free_multi) / max(1.0, n_units + 12.0)
        if self.pool_underrep > 0.0 and self.city_regime != "single":
            pi_floor = float(np.clip(self.pool_underrep * max(self.pi_src_free_multi, PI_MULTI_NEUTRAL), 1e-4, 0.98))
            pi_dist = max(pi_dist, pi_floor)
        if self.city_regime == "multi":
            return float(np.clip(max(pi_dist, 0.08), 0.08, 0.98))
        return float(np.clip(pi_dist, 1e-4, 0.98))

    def _is_cnf_feasible(self, d: DistrictEvidenceIR, q: int, cand_indices: Iterable[int]) -> bool:
        if d.policy_cnf is None or d.site_obs_facts is None:
            return True
        obs_t = d.policy_cnf.obs_tuple(d.site_obs_facts[q])
        s_fset = frozenset(d.school_ids[i] for i in cand_indices)
        return bool(d.policy_cnf.feasible(obs_t, s_fset))

    @staticmethod
    def _resolve_ir_cross_district_exc(d: DistrictEvidenceIR, q: int) -> set[int]:
        s_len = len(d.school_ids)
        n_q = len(d.site_ids)
        if s_len == 0:
            return set()
        sa_raw = d.metadata.get("same_admin")
        if sa_raw is not None:
            sa = np.asarray(sa_raw)
            if sa.ndim == 2 and sa.shape == (n_q, s_len):
                in_q = set(np.flatnonzero(sa[q] > 0.5).tolist())
                return {i for i in range(s_len) if i not in in_q} if 0 < len(in_q) < s_len else set()
            if sa.ndim == 1 and sa.shape[0] == s_len:
                in_1d = set(np.flatnonzero(sa > 0.5).tolist())
                return {i for i in range(s_len) if i not in in_1d} if 0 < len(in_1d) < s_len else set()
        ind_raw = d.metadata.get("in_district")
        if ind_raw is not None:
            ind = np.asarray(ind_raw)
            ind_b = (ind > 0.5) if ind.dtype.kind == "f" else ind.astype(bool)
            if ind_b.ndim == 2 and ind_b.shape == (n_q, s_len):
                in_q = set(np.flatnonzero(ind_b[q]).tolist())
                return {i for i in range(s_len) if i not in in_q} if 0 < len(in_q) < s_len else set()
            if ind_b.ndim == 1 and ind_b.shape[0] == s_len:
                in_1d = set(np.flatnonzero(ind_b).tolist())
                return {i for i in range(s_len) if i not in in_1d} if 0 < len(in_1d) < s_len else set()
        dist_raw = str(d.district_id).split("::")[-1]
        dist_pref = f"{dist_raw}:"
        sch_strs = [str(s) for s in d.school_ids]
        if dist_raw and any(s.startswith(dist_pref) for s in sch_strs) and not all(s.startswith(dist_pref) for s in sch_strs):
            fs_q = d.feasible_spaces[q]
            forced = [sch_strs[i] for i in fs_q.include if 0 <= i < s_len]
            if fs_q.rule_known and fs_q.rule_schools:
                forced.extend(sch_strs[i] for i in fs_q.rule_schools if 0 <= i < s_len)
            f_prefs = {s.split(":", 1)[0] for s in forced if ":" in s}
            use_pref = f"{next(iter(f_prefs))}:" if len(f_prefs) == 1 else dist_pref
            c_set = {i for i, s in enumerate(sch_strs) if not s.startswith(use_pref)}
            return c_set if len(c_set) < s_len else set()
        return set()

    @staticmethod
    def _extract_ir_soft_policy(d: DistrictEvidenceIR, q: int) -> tuple[np.ndarray, np.ndarray]:
        s_len = len(d.school_ids)
        sp_meta = d.metadata.get("soft_pos")
        sn_meta = d.metadata.get("soft_neg")
        pol_mat = d.metadata.get("pol_mat")
        pol_mode = str(d.metadata.get("policy_mode", "full_pub"))
        if pol_mode != "full_pub":
            return np.zeros(s_len, dtype=np.float64), np.zeros(s_len, dtype=np.float64)
        if sp_meta is not None:
            sp_arr = np.asarray(sp_meta, dtype=np.float64)
            soft_pos = sp_arr[q] if sp_arr.ndim == 2 else sp_arr
        elif pol_mat is not None:
            pm = np.asarray(pol_mat, dtype=np.float64)
            soft_pos = pm[q, :, 2] if (pm.ndim == 3 and pm.shape[-1] >= 3) else np.zeros(s_len, dtype=np.float64)
        else:
            soft_pos = np.zeros(s_len, dtype=np.float64)
        if sn_meta is not None:
            sn_arr = np.asarray(sn_meta, dtype=np.float64)
            soft_neg = sn_arr[q] if sn_arr.ndim == 2 else sn_arr
        elif pol_mat is not None:
            pm = np.asarray(pol_mat, dtype=np.float64)
            soft_neg = pm[q, :, 3] if (pm.ndim == 3 and pm.shape[-1] >= 4) else np.zeros(s_len, dtype=np.float64)
        else:
            soft_neg = np.zeros(s_len, dtype=np.float64)
        return soft_pos, soft_neg

    def _prepare_open_menu_ir(
        self,
        d: DistrictEvidenceIR,
        q: int,
        prob_q: np.ndarray,
        pi_dist: float,
        *,
        unlock_rule_schools: bool = False,
        extra_inc: Iterable[int] | None = None,
    ) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray, np.ndarray]:
        fs_raw = d.feasible_spaces[q]
        s_len = len(d.school_ids)
        raw_inc = set(fs_raw.include)
        raw_exc = set(fs_raw.exclude)
        if unlock_rule_schools and fs_raw.rule_schools and (raw_inc & set(fs_raw.rule_schools)):
            raw_inc = raw_inc - set(fs_raw.rule_schools)
        if extra_inc is not None:
            raw_inc = raw_inc | (set(int(s) for s in extra_inc) - raw_exc)
        cross_exc = self._resolve_ir_cross_district_exc(d, q)
        inc = raw_inc - raw_exc
        exc_hard = raw_exc - inc
        exc = (exc_hard | cross_exc) - inc
        if s_len > 0 and len(exc) >= s_len and len(exc_hard) < s_len:
            exc = set(exc_hard)
        fs = (
            FeasibleSpace(
                include=tuple(sorted(inc)),
                exclude=tuple(sorted(exc)),
                shared_edges=fs_raw.shared_edges,
            )
            if (inc != set(fs_raw.include) or exc != set(fs_raw.exclude))
            else fs_raw
        )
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
            far_mask = d_all_u > self.void_cutoff_m
            if np.any(far_mask):
                uw_q[far_mask] = 0.0
                s_uw = float(uw_q.sum())
                if s_uw > 1e-6:
                    uw_q /= s_uw
                    if len(d.ref_labels) == len(uw_q):
                        ok_q = np.clip(uw_q @ (d.ref_labels > 0.5).astype(np.float64), 0.0, 1.0)
                else:
                    uw_q[:] = 0.0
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

        if cross_exc and len(d.ref_labels) > 0:
            in_cols = [i for i in range(s_len) if i not in exc]
            in_u_ir = (d.ref_labels[:, in_cols] > 0.5).any(axis=1) if in_cols else np.zeros(len(d.ref_labels), dtype=bool)
            if np.any(~in_u_ir):
                uw_q[~in_u_ir] = 0.0
                s_uw_in = float(uw_q.sum())
                if s_uw_in > 1e-6:
                    uw_q /= s_uw_in
                else:
                    uw_q[:] = 0.0
                    ok_q[:] = 0.0

        hyp_weights: dict[tuple[int, ...], float] = collections.defaultdict(float)
        elig_u = np.flatnonzero(uw_q > 1e-6)
        for ui in elig_u:
            raw_u = set(np.flatnonzero(d.ref_labels[ui] > 0.5).tolist()) - cross_exc
            if not raw_u:
                continue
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
            in_cols_lk = [i for i in range(s_len) if i not in cross_exc]
            lk_raw = float(max(1.0, float(wk_norm @ (d.ref_labels[np.ix_(elig_u, in_cols_lk)] > 0.5).sum(axis=1))))
        else:
            nu_q = 0.0
            lk_raw = 1.0

        loc_multi = sum(w for c, w in hyp_weights.items() if fs.discretionary_extra(c) >= 1)
        nu_eff_multi = nu_q * (1.0 - self.pool_underrep)
        pi_free_q = float(np.clip((nu_eff_multi * loc_multi + pi_dist) / (nu_eff_multi + 1.0), 1e-4, 0.98))
        logit_pi_free_gap = math.log(pi_free_q / (1.0 - pi_free_q)) - LOGIT_PI_NEUTRAL

        free = [s for s in avail if s not in inc]
        ranked = sorted(avail, key=lambda s: (-float(p_blend[s]), s))
        ranked_free = sorted(free, key=lambda s: (-float(p_blend[s]), s))
        raw_menu = set(
            _nominate_clean_candidates(
                ranked_free, inc, exc, fs.shared_edges, d.adj_cozoning, hyp_weights.keys(), beam_b=self.beam_b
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

        hyp_cov_proj: dict[tuple[int, ...], float] = collections.defaultdict(float)
        for h_c, w_h in hyp_weights.items():
            h_cov = tuple(s for s in h_c if bool(cov_mask[s]))
            if h_cov:
                hyp_cov_proj[h_cov] += float(w_h)

        p_uncov_0 = 1.0 / max(2, len(avail))
        m_c = len(cands)
        cand_mat = np.zeros((m_c, s_len), dtype=np.float64)
        hw_eff = np.zeros(m_c, dtype=np.float64)
        free_extra = np.zeros(m_c, dtype=np.float64)
        any_uncov = np.zeros(m_c, dtype=np.float64)
        prox_scale = nu_q
        hyp_cov_items = [(set(h_c), float(w_h)) for h_c, w_h in hyp_cov_proj.items()] if self.pool_underrep > 0.0 else []
        for i_c, c in enumerate(cands):
            c_l = list(c)
            cand_mat[i_c, c_l] = 1.0
            c_cov = tuple(s for s in c_l if bool(cov_mask[s]))
            k_u = len(c_l) - len(c_cov)
            any_uncov[i_c] = 0.0 if k_u == 0 else 1.0
            if k_u == 0:
                hw_base = prox_scale * hyp_weights.get(c, 0.0)
            else:
                base_proj = hyp_cov_proj.get(c_cov, 0.0) if c_cov else 1.0
                hw_base = prox_scale * base_proj * (p_uncov_0 ** k_u)
            if self.pool_underrep > 0.0 and hyp_cov_items:
                if c_cov:
                    c_cov_set = set(c_cov)
                    j_ov = sum(
                        w_h * (len(c_cov_set & h_set) / len(c_cov_set | h_set))
                        for h_set, w_h in hyp_cov_items
                        if c_cov_set & h_set
                    )
                else:
                    j_ov = 1.0
                hw_jacc = prox_scale * j_ov * (p_uncov_0 ** k_u)
                hw_eff[i_c] = (1.0 - self.pool_underrep) * hw_base + self.pool_underrep * hw_jacc
            else:
                hw_eff[i_c] = hw_base
            free_extra[i_c] = float(fs.discretionary_extra(c))

        if d.policy_cnf is not None and d.site_obs_facts is not None:
            sat_ok = np.array([1.0 if self._is_cnf_feasible(d, q, c) else 0.0 for c in cands], dtype=np.float64)
            if not (sat_ok.any() and not sat_ok.all()):
                sat_ok = np.zeros(m_c, dtype=np.float64)
        else:
            sat_ok = np.zeros(m_c, dtype=np.float64)

        lo_raw = np.log(p_blend / (1.0 - p_blend))
        lo_vec = lo_raw.copy()
        if free:
            eta_f = lo_raw[free]
            sh_lk = _compute_free_cardinality_shift(eta_f, lk_raw, len(inc))
            if self.pool_underrep > 0.0 and sh_lk < 0.0:
                sh_lk = (1.0 - self.pool_underrep) * sh_lk
            lo_vec[free] = eta_f + (1.0 - pi_free_q) * sh_lk

        avail_arr = np.asarray(avail, dtype=int)
        cand_mat_av = cand_mat[:, avail_arr]
        soft_pos_q, soft_neg_q = self._extract_ir_soft_policy(d, q)
        sum_sp = cand_mat_av @ soft_pos_q[avail_arr]
        sum_sn = cand_mat_av @ soft_neg_q[avail_arr]
        sz_vec = cand_mat_av.sum(axis=1)
        excl_pairs_av = (~d.adj_cozoning[np.ix_(avail_arr, avail_arr)]).astype(np.float64)
        n_excl = 0.5 * np.sum((cand_mat_av @ excl_pairs_av) * cand_mat_av, axis=1)
        log_ref = np.log((hw_eff + self.eps_ref) / self.eps_ref)

        phi = np.column_stack([
            cand_mat_av @ lo_vec[avail_arr],
            sz_vec,
            -n_excl,
            sat_ok,
            sum_sp,
            -sum_sn,
            logit_pi_free_gap * free_extra,
            log_ref,
        ])
        inter = cand_mat_av @ cand_mat_av.T
        union = sz_vec[:, None] + sz_vec[None, :] - inter
        j_cc = np.divide(inter, union, out=np.zeros_like(inter), where=(union > 0))
        return cands, phi, j_cc, p_net

    def _score_open_menu_ir(
        self,
        d: DistrictEvidenceIR,
        q: int,
        prob_q: np.ndarray,
        pi_dist: float,
        *,
        unlock_rule_schools: bool = False,
        extra_inc: Iterable[int] | None = None,
    ) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray, np.ndarray]:
        cands, phi, j_cc, p_net = self._prepare_open_menu_ir(
            d,
            q,
            prob_q,
            pi_dist,
            unlock_rule_schools=unlock_rule_schools,
            extra_inc=extra_inc,
        )
        if not cands:
            return [], np.zeros(0, dtype=np.float64), j_cc, p_net
        w_vec = np.array(
            [
                self.tau_lik,
                -self.tau_lik * self.eta_thresh,
                self.rho_excl,
                self.cnf_weight,
                self.w_soft_pos,
                self.w_soft_neg,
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
        raw_exc, raw_inc = set(fs.exclude), set(fs.include)
        cross_exc = self._resolve_ir_cross_district_exc(d, q)
        inc = raw_inc - raw_exc
        exc_hard = raw_exc - inc
        exc = (exc_hard | cross_exc) - inc
        if s_len > 0 and len(exc) >= s_len and len(exc_hard) < s_len:
            exc = set(exc_hard)
        avail = [s for s in range(s_len) if s not in exc]

        if fs.rule_known and fs.rule_schools:
            ks_feas = set(fs.rule_schools) - exc_hard
            if ks_feas:
                exc_rk = exc - ks_feas
                fs_k = FeasibleSpace(
                    include=tuple(sorted(inc | ks_feas)),
                    exclude=tuple(sorted(exc_rk)),
                    shared_edges=fs.shared_edges,
                )
                base_cur = set(fs_k.close(ks_feas)) or ks_feas
                conf_locked = 1.0
                if fs.closed_proved:
                    chosen_rk = sorted(base_cur)
                elif self.tau_rc is not None:
                    cur = set(base_cur)
                    if fs.superset_open and pi_dist >= 0.05:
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
                else:
                    cands_lk, post_lk, jcc_lk, _ = self._score_open_menu_ir(
                        d, q, prob_q, pi_dist, extra_inc=ks_feas
                    )
                    if cands_lk:
                        exp_j_lk = jcc_lk @ post_lk
                        best_lk = int(np.argmax(exp_j_lk))
                        chosen_rk = list(cands_lk[best_lk])
                        conf_locked = float(exp_j_lk[best_lk])
                    else:
                        chosen_rk = sorted(base_cur)
                if fs.closed_proved and self.p_rule_src >= 1.0 - 1e-9:
                    return chosen_rk, 1.0, 1.0
                p_rk = np.clip(prob_q.astype(np.float64), 1e-6, 1.0 - 1e-6)
                for s_ex in exc - set(chosen_rk):
                    p_rk[s_ex] = 0.0
                ej_marg = _exact_bernoulli_expected_jaccard(chosen_rk, p_rk)
                cands_op, post_op, _, _ = self._score_open_menu_ir(d, q, prob_q, pi_dist, unlock_rule_schools=True)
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
                if fs.closed_proved:
                    conf_rk = float(np.clip(self.p_rule_src + (1.0 - self.p_rule_src) * ej_open, 0.0, 1.0))
                elif self.p_open_base_src is not None:
                    conf_rk = float(
                        np.clip(self.p_open_base_src * conf_locked + (1.0 - self.p_open_base_src) * ej_open, 0.0, 1.0)
                    )
                else:
                    conf_rk = ej_open
                return chosen_rk, conf_rk, float(np.mean([p_rk[s] for s in chosen_rk]))

        if not avail:
            fb_s = int(np.argmax(prob_q)) if s_len > 0 else 0
            return [fb_s], 0.0, 0.0

        cands, post_p, j_cc, p_net = self._score_open_menu_ir(d, q, prob_q, pi_dist)
        if not cands:
            top1 = max(avail, key=lambda s: (float(p_net[s]), -s))
            return [top1], float(p_net[top1]), float(p_net[top1])

        exp_j = j_cc @ post_p
        best_i = int(np.argmax(exp_j))
        chosen = list(cands[best_i])
        if len(cands) <= 1:
            p_deg = p_net.copy()
            for s_ex in exc - set(chosen):
                p_deg[s_ex] = 0.0
            conf_deg = _unconditional_bernoulli_expected_jaccard(chosen, p_deg)
            return chosen, conf_deg, float(np.mean([p_net[s] for s in chosen]))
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

        cp_by_g: dict[str, list[float]] = collections.defaultdict(list)
        so_base_by_g: dict[str, list[float]] = collections.defaultdict(list)
        sat_pos_hit, sat_pos_tot = 0, 0
        sat_neg_hit, sat_neg_tot = 0, 0
        sn_pos_hit, sn_pos_tot = 0, 0
        sn_neg_hit, sn_neg_tot = 0, 0
        train_recs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        train_by_g: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = collections.defaultdict(list)
        eval_by_g: dict[str, list[tuple[list[tuple[int, ...]], np.ndarray, np.ndarray, set[int]]]] = collections.defaultdict(list)
        platt_lo_ir: list[np.ndarray] = []
        platt_y_ir: list[np.ndarray] = []
        platt_w_ir: list[float] = []
        cond_sn_lo_ir: list[np.ndarray] = []
        cond_sn_val_ir: list[np.ndarray] = []
        cond_sn_y_ir: list[np.ndarray] = []

        for i_d, (d, out, dp) in enumerate(zip(source_districts, source_outputs, src_priors)):
            assert d.labels is not None
            n_sch_ir = len(d.school_ids)
            for q_all in range(len(d.site_ids)):
                ys_all = set(np.flatnonzero(d.labels[q_all] > 0.5).tolist())
                if not ys_all:
                    continue
                fs_all = d.feasible_spaces[q_all]
                if fs_all.rule_known and fs_all.rule_schools:
                    ks_all = set(fs_all.rule_schools) - set(fs_all.exclude)
                    if not ks_all:
                        continue
                    gk_all = f"{d.district_id}::{d.groups[q_all]}"
                    if fs_all.closed_proved:
                        fs_k = FeasibleSpace(
                            include=tuple(sorted(set(fs_all.include) | ks_all)),
                            exclude=tuple(sorted(set(fs_all.exclude) - ks_all)),
                            shared_edges=fs_all.shared_edges,
                        )
                        cur = set(fs_k.close(ks_all)) or ks_all
                        cp_by_g[gk_all].append(1.0 if cur == ys_all else 0.0)
                    else:
                        so_base_by_g[gk_all].append(1.0 if ks_all <= ys_all else 0.0)

            has_va = val_indices is not None and len(val_indices[i_d]) > 0
            q_iter = [int(x) for x in val_indices[i_d]] if has_va else list(range(len(d.site_ids)))  # type: ignore[index]
            is_sliced_out = has_va and len(out.probs) == len(q_iter) and (
                len(out.probs) != len(d.site_ids) or q_iter != list(range(len(d.site_ids)))
            )
            g_cnt: collections.Counter[str] = collections.Counter()
            q_valid: list[tuple[int, int, set[int], str]] = []
            for ri, q in enumerate(q_iter):
                ys = set(np.flatnonzero(d.labels[q] > 0.5).tolist())
                if ys:
                    gk = f"{d.district_id}::{d.groups[q]}"
                    g_cnt[gk] += 1
                    q_valid.append((ri, q, ys, gk))

            for ri, q, ys, gk in q_valid:
                fs = d.feasible_spaces[q]
                if fs.rule_known and fs.rule_schools:
                    continue
                prob_row = out.probs[ri] if is_sliced_out else out.probs[q]
                cross_ir = self._resolve_ir_cross_district_exc(d, q)
                exc_ir = (set(fs.exclude) | cross_ir) - set(fs.include)
                avail_ir = [s for s in range(n_sch_ir) if s not in exc_ir]
                if len(avail_ir) >= 2:
                    pv_ir = np.clip(prob_row[avail_ir].astype(np.float64), 1e-5, 1.0 - 1e-5)
                    lo_ir = np.log(pv_ir / (1.0 - pv_ir))
                    y_ir = np.array([1.0 if s in ys else 0.0 for s in avail_ir], dtype=np.float64)
                    platt_lo_ir.append(lo_ir)
                    platt_y_ir.append(y_ir)
                    platt_w_ir.append(1.0 / max(1, g_cnt[gk] * len(avail_ir)))
                    _, sn_q_ir = self._extract_ir_soft_policy(d, q)
                    sn_av_ir = np.asarray(sn_q_ir[avail_ir], dtype=np.float64)
                    if np.any(sn_av_ir > 0.0):
                        cond_sn_lo_ir.append(lo_ir)
                        cond_sn_val_ir.append(sn_av_ir)
                        cond_sn_y_ir.append(y_ir)
                cands_q, phi_q, j_cc_q, _ = self._prepare_open_menu_ir(d, q, prob_row, dp)
                if len(cands_q) > 0:
                    eval_by_g[gk].append((cands_q, phi_q, j_cc_q, ys))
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
                if len(cands_q) > 0 and np.any(phi_q[:, 5] < -1e-9):
                    for c, neg_sn in zip(cands_q, phi_q[:, 5]):
                        has_sn = float(-neg_sn) >= 0.5
                        if set(c) == ys:
                            sn_pos_tot += 1
                            sn_pos_hit += int(has_sn)
                        else:
                            sn_neg_tot += 1
                            sn_neg_hit += int(has_sn)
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
                        rec_ir = (phi_q, j_cc_q, j_gold, q_tgt, 1.0 / g_cnt[gk])
                        train_recs.append(rec_ir)
                        train_by_g[gk].append(rec_ir)

        w_lo_emp_ir = _estimate_platt_slope_emp(platt_lo_ir, platt_y_ir, platt_w_ir)
        n_cp_g = len(cp_by_g)
        self.p_rule_src = (
            float((sum(float(np.mean(v)) for v in cp_by_g.values()) + 1.0) / (n_cp_g + 2.0))
            if n_cp_g > 0
            else 1.0
        )
        n_so_g = len(so_base_by_g)
        self.p_open_base_src = (
            float((sum(float(np.mean(v)) for v in so_base_by_g.values()) + 1.0) / (n_so_g + 2.0))
            if n_so_g > 0
            else None
        )
        p_sat_pos = (sat_pos_hit + 1.0) / (sat_pos_tot + 2.0)
        p_sat_neg = (sat_neg_hit + 1.0) / (sat_neg_tot + 2.0)
        w_cnf_emp = round(float(np.clip(math.log(p_sat_pos / max(p_sat_neg, 1e-12)), 0.0, 1.50)), 6)
        if (sn_pos_tot + sn_neg_tot) > 0:
            p_sn_pos = (sn_pos_hit + 1.0) / (sn_pos_tot + 2.0)
            p_sn_neg = (sn_neg_hit + 1.0) / (sn_neg_tot + 2.0)
            w_sn_emp = round(float(np.clip(math.log(p_sn_neg / max(p_sn_pos, 1e-12)), 0.0, 2.00)), 6)
        else:
            w_sn_emp = 0.0
        if self.pool_underrep > 0.0:
            w_sn_cond_ir = _estimate_conditional_soft_neg_emp(cond_sn_lo_ir, cond_sn_val_ir, cond_sn_y_ir)
            w_sn_prior_ir = round(float((1.0 - self.pool_underrep) * w_sn_emp + self.pool_underrep * w_sn_cond_ir), 6)
        else:
            w_sn_prior_ir = w_sn_emp

        best_l2 = 0.10
        sorted_gks = sorted(eval_by_g.keys())
        if len(sorted_gks) >= 6 and train_recs:
            folds_g = [sorted_gks[i::3] for i in range(3)]
            best_cv = None
            for l2_c in (0.03, 0.10, 0.30):
                j_cv, ex_cv = [], []
                for fi in range(3):
                    val_set = set(folds_g[fi])
                    tr_sub = [r for gk in sorted_gks if gk not in val_set for r in train_by_g[gk]]
                    w_cv = _solve_learned_energy_lbfgs(
                        tr_sub,
                        w_cnf_emp,
                        l2_reg=l2_c,
                        w_sn_emp=w_sn_prior_ir,
                        w_lo_emp=w_lo_emp_ir,
                        allow_neighbor_ref=True,
                        pool_underrep=self.pool_underrep,
                        psi_implicit_cozoning=self.psi_src_implicit_cozoning,
                    )
                    g_js, g_exs = [], []
                    for gk_v in folds_g[fi]:
                        q_js, q_exs = [], []
                        for c_v, phi_v, jcc_v, ys_v in eval_by_g[gk_v]:
                            sc_v = phi_v @ w_cv
                            sc_v -= float(np.max(sc_v))
                            pp_v = np.exp(sc_v)
                            pp_v /= float(np.sum(pp_v))
                            pr_v = set(c_v[int(np.argmax(jcc_v @ pp_v))])
                            q_js.append(len(pr_v & ys_v) / max(1, len(pr_v | ys_v)))
                            q_exs.append(1.0 if pr_v == ys_v else 0.0)
                        g_js.append(float(np.mean(q_js)))
                        g_exs.append(float(np.mean(q_exs)))
                    j_cv.append(float(np.mean(g_js)))
                    ex_cv.append(float(np.mean(g_exs)))
                mj, mex = float(np.mean(j_cv)), float(np.mean(ex_cv))
                k_cv = (round(mj + 0.25 * mex, 5), round(mj, 5))
                if best_cv is None or k_cv > best_cv:
                    best_cv = k_cv
                    best_l2 = l2_c
        self.selected_l2_reg = float(best_l2)

        w_hat = _solve_learned_energy_lbfgs(
            train_recs,
            w_cnf_emp,
            l2_reg=best_l2,
            w_sn_emp=w_sn_prior_ir,
            w_lo_emp=w_lo_emp_ir,
            allow_neighbor_ref=True,
            pool_underrep=self.pool_underrep,
            psi_implicit_cozoning=self.psi_src_implicit_cozoning,
        )
        self.tau_lik = float(w_hat[0])
        self.eta_thresh = -float(w_hat[1]) / max(self.tau_lik, 1e-9)
        self.rho_excl = float(w_hat[2])
        self.cnf_weight = float(w_hat[3])
        self.w_soft_pos = float(w_hat[4])
        self.w_soft_neg = float(w_hat[5])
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
                "w_soft_pos": self.w_soft_pos,
                "w_soft_neg": self.w_soft_neg,
                "selected_l2_reg": self.selected_l2_reg,
                "hard_cnf": self.hard_cnf,
                "void_cutoff_m": self.void_cutoff_m,
                "p_rule_src": self.p_rule_src,
                "p_open_base_src": self.p_open_base_src,
                "pi_src_free_multi": self.pi_src_free_multi,
                "pool_underrep": self.pool_underrep,
                "psi_src_implicit_cozoning": self.psi_src_implicit_cozoning,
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
            "w_soft_pos": self.w_soft_pos,
            "w_soft_neg": self.w_soft_neg,
            "selected_l2_reg": self.selected_l2_reg,
            "hard_cnf": self.hard_cnf,
            "void_cutoff_m": self.void_cutoff_m,
            "p_rule_src": self.p_rule_src,
            "p_open_base_src": self.p_open_base_src,
            "pi_src_free_multi": self.pi_src_free_multi,
            "pool_underrep": self.pool_underrep,
            "psi_src_implicit_cozoning": self.psi_src_implicit_cozoning,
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
        self.w_soft_pos = float(cfg.get("w_soft_pos", 0.0))
        self.w_soft_neg = float(cfg.get("w_soft_neg", 0.0))
        self.selected_l2_reg = float(cfg.get("selected_l2_reg", 0.10))
        self.hard_cnf = bool(cfg.get("hard_cnf", True))
        self.void_cutoff_m = float(cfg.get("void_cutoff_m", SPARSE_VOID_CUTOFF_M))
        self.p_rule_src = float(cfg.get("p_rule_src", 1.0))
        p_ob = cfg.get("p_open_base_src")
        self.p_open_base_src = float(p_ob) if p_ob is not None else None
        self.pi_src_free_multi = float(cfg["pi_src_free_multi"])
        self.pool_underrep = float(cfg.get("pool_underrep", 0.0))
        self.psi_src_implicit_cozoning = float(cfg.get("psi_src_implicit_cozoning", 0.0))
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
