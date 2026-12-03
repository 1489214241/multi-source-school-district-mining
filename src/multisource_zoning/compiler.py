"""Module 01: Policy-Spatial Evidence Compiler (`compiler.py`).

Compiles structured enrollment policies, directional signed boundary distances (SDF),
physical road/waterway barriers, specificity-ordered feasible set constraints F_q = (I_q, E_q, C_q),
and an epistemic-stratified public reference pool R = G1 U R_pub(alpha_hi, alpha_lo)
strictly enforcing cross-group isolation (`g(u) != g(q)`).
"""
from __future__ import annotations

import collections
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

from .schemas import DistrictEvidenceIR, FeasibleSpace


class PolicySpatialCompiler:
    """Standardized Module 01 compiler turning raw spatial + policy inputs into `DistrictEvidenceIR`."""

    def __init__(
        self,
        *,
        barrier_penalties: tuple[float, ...] = (260.0, 120.0, 40.0, 380.0),
        kernel_scale_m: float = 450.0,
        sdf_scales_m: tuple[float, float] = (50.0, 250.0),
        ref_top_k: int = 16,
    ) -> None:
        self.barrier_penalties = np.asarray(barrier_penalties, dtype=np.float64)
        self.kernel_scale_m = float(kernel_scale_m)
        self.sdf_scales_m = sdf_scales_m
        self.ref_top_k = int(ref_top_k)

    def compile_district(
        self,
        *,
        district_id: str,
        site_ids: list[str],
        school_ids: list[str],
        groups: np.ndarray,
        coords: np.ndarray,
        school_coords: np.ndarray,
        feasible_spaces: list[FeasibleSpace],
        frozen_ref_indices: np.ndarray,
        frozen_ref_labels: np.ndarray,
        signed_boundary_dist: np.ndarray | None = None,
        barrier_crossings_qs: np.ndarray | None = None,
        barrier_crossings_qu_fn: Any = None,
        alpha_hi: float = 0.75,
        alpha_lo: float = 0.25,
        labels: np.ndarray | None = None,
        policy_cnf: Any = None,
        site_obs_facts: list[dict[str, int]] | None = None,
        boundary_pair_max_dist_m: float = 650.0,
    ) -> DistrictEvidenceIR:
        n_sites, s_len = len(site_ids), len(school_ids)
        coords_f = np.asarray(coords, dtype=np.float64)
        sch_xy_f = np.asarray(school_coords, dtype=np.float64)
        grp_arr = np.asarray([str(g) for g in groups])

        ref_xy_list: list[np.ndarray] = []
        ref_y_list: list[np.ndarray] = []
        ref_g_list: list[str] = []
        ref_w_list: list[float] = []

        pool_groups: set[str] = set()
        f_idx = np.asarray(frozen_ref_indices, dtype=int)
        f_lab = np.asarray(frozen_ref_labels, dtype=np.float32)
        for i_u, q_u in enumerate(f_idx):
            g_u = str(grp_arr[q_u])
            pool_groups.add(g_u)
            ref_xy_list.append(coords_f[q_u])
            ref_y_list.append(f_lab[i_u])
            ref_g_list.append(g_u)
            ref_w_list.append(1.0)

        if alpha_hi > 1e-8 or alpha_lo > 1e-8:
            by_g: dict[str, list[int]] = collections.defaultdict(list)
            for q, g in enumerate(grp_arr):
                by_g[str(g)].append(q)
            for rg, qs in sorted(by_g.items()):
                if rg in pool_groups:
                    continue
                rk_qs = [q for q in qs if feasible_spaces[q].rule_known and feasible_spaces[q].rule_schools]
                if not rk_qs:
                    continue
                rk_sets = {tuple(sorted(feasible_spaces[q].rule_schools)) for q in rk_qs}
                if len(rk_sets) != 1:
                    continue
                r_tup = next(iter(rk_sets))
                all_exc = set().union(*(set(feasible_spaces[q].exclude) for q in qs))
                if set(r_tup) & all_exc:
                    continue
                is_tier_a = any(feasible_spaces[q].closed_proved for q in rk_qs) or len(r_tup) >= 2
                w_u = float(alpha_hi if is_tier_a else alpha_lo)
                if w_u <= 1e-8:
                    continue
                yv = np.zeros(s_len, dtype=np.float32)
                yv[list(r_tup)] = 1.0
                ref_xy_list.append(coords_f[qs].mean(axis=0))
                ref_y_list.append(yv)
                ref_g_list.append(rg)
                ref_w_list.append(w_u)

        ref_xy = np.vstack(ref_xy_list).astype(np.float32) if ref_xy_list else np.zeros((0, 2), dtype=np.float32)
        ref_y = np.vstack(ref_y_list).astype(np.float32) if ref_y_list else np.zeros((0, s_len), dtype=np.float32)
        ref_grp = np.asarray(ref_g_list)
        ref_w = np.asarray(ref_w_list, dtype=np.float32)

        u_len = len(ref_grp)
        unit_weights = np.zeros((n_sites, u_len), dtype=np.float32)
        ok_votes = np.zeros((n_sites, s_len), dtype=np.float32)
        local_ref_k = np.ones(n_sites, dtype=np.float32)
        if u_len > 0:
            d_raw_qu = cdist(coords_f, ref_xy.astype(np.float64))
            if barrier_crossings_qu_fn is not None:
                c_qu = np.asarray(barrier_crossings_qu_fn(coords_f, ref_xy.astype(np.float64)), dtype=np.float64)
                n_b = min(c_qu.shape[-1], len(self.barrier_penalties))
                d_eff_qu = d_raw_qu + np.tensordot(c_qu[..., :n_b], self.barrier_penalties[:n_b], axes=([-1], [0]))
            else:
                d_eff_qu = d_raw_qu

            u_cards = ref_y.sum(axis=1).astype(np.float64)
            local_ref_k.fill(float(u_cards.mean()))
            for q in range(n_sites):
                elig = np.flatnonzero((ref_grp != grp_arr[q]) & (ref_w > 1e-8))
                if len(elig) == 0:
                    continue
                ord_k = np.argsort(d_eff_qu[q, elig], kind="stable")[: min(self.ref_top_k, len(elig))]
                sel = elig[ord_k]
                wk = np.exp(-d_eff_qu[q, sel] / self.kernel_scale_m) * ref_w[sel].astype(np.float64)
                wk /= max(float(wk.sum()), 1e-12)
                unit_weights[q, sel] = wk.astype(np.float32)
                ok_votes[q] = (wk @ ref_y[sel]).astype(np.float32)
                local_ref_k[q] = float(wk @ u_cards[sel])

        adj_coz = np.eye(s_len, dtype=bool)
        for fs in feasible_spaces:
            for a, b in fs.shared_edges:
                adj_coz[a, b] = adj_coz[b, a] = True
        for ui in range(u_len):
            if ref_w[ui] >= 0.5:
                us = np.flatnonzero(ref_y[ui] > 0.5).tolist()
                for i in range(len(us)):
                    for j in range(i + 1, len(us)):
                        adj_coz[us[i], us[j]] = adj_coz[us[j], us[i]] = True

        dist_qs = cdist(coords_f, sch_xy_f).astype(np.float32)
        log_d = np.log1p(dist_qs / 100.0)
        camp_prox = np.exp(-dist_qs / 600.0)
        rel_prox = camp_prox - camp_prox.max(axis=1, keepdims=True)
        rel_dist = (dist_qs - dist_qs.min(axis=1, keepdims=True)) / 1000.0

        if signed_boundary_dist is not None:
            sdf_arr = np.asarray(signed_boundary_dist, dtype=np.float32)
            sdf_fine = np.tanh(sdf_arr / self.sdf_scales_m[0])
            sdf_coarse = np.tanh(sdf_arr / self.sdf_scales_m[1])
        else:
            sdf_fine = np.zeros((n_sites, s_len), dtype=np.float32)
            sdf_coarse = np.zeros((n_sites, s_len), dtype=np.float32)

        if barrier_crossings_qs is not None:
            b_arr = np.asarray(barrier_crossings_qs, dtype=np.float32)
            n_b = min(b_arr.shape[-1], len(self.barrier_penalties))
            bar_pen = np.tanh(
                np.tensordot(b_arr[..., :n_b], self.barrier_penalties[:n_b].astype(np.float32), axes=([-1], [0])) / 600.0
            )
        else:
            bar_pen = np.zeros((n_sites, s_len), dtype=np.float32)

        inc_m = np.zeros((n_sites, s_len), dtype=np.float32)
        exc_m = np.zeros((n_sites, s_len), dtype=np.float32)
        for q, fs in enumerate(feasible_spaces):
            for s in fs.include:
                inc_m[q, s] = 1.0
            for s in fs.exclude:
                exc_m[q, s] = 1.0

        has_ref_s = np.broadcast_to((ref_y.sum(axis=0) > 0.5).astype(np.float32)[None, :], (n_sites, s_len))
        rel_ok = ok_votes - ok_votes.max(axis=1, keepdims=True)

        pair_features = np.stack(
            [
                camp_prox, log_d, rel_prox, rel_dist,
                sdf_fine, sdf_coarse, bar_pen,
                ok_votes, rel_ok, has_ref_s,
                inc_m, exc_m,
            ],
            axis=-1,
        ).astype(np.float32)

        boundary_pairs: list[tuple[int, int]] = []
        if labels is not None and n_sites >= 2:
            y_bool = np.asarray(labels) > 0.5
            d_qq = cdist(coords_f, coords_f)
            cand_pairs: list[tuple[float, int, int]] = []
            for i in range(n_sites):
                for j in range(i + 1, n_sites):
                    if grp_arr[i] == grp_arr[j]:
                        continue
                    dij = float(d_qq[i, j])
                    if dij <= boundary_pair_max_dist_m and not np.array_equal(y_bool[i], y_bool[j]):
                        cand_pairs.append((dij, i, j))
            cand_pairs.sort(key=lambda t: (t[0], t[1], t[2]))
            boundary_pairs = [(i, j) for _, i, j in cand_pairs[:256]]

        return DistrictEvidenceIR(
            district_id=district_id,
            site_ids=list(site_ids),
            school_ids=list(school_ids),
            groups=grp_arr,
            coords=coords_f.astype(np.float32),
            school_coords=sch_xy_f.astype(np.float32),
            pair_features=pair_features,
            feasible_spaces=feasible_spaces,
            adj_cozoning=adj_coz,
            ref_coords=ref_xy,
            ref_labels=ref_y,
            ref_groups=ref_grp,
            ref_weights=ref_w,
            ok_votes=ok_votes,
            local_ref_k=local_ref_k,
            unit_weights=unit_weights,
            labels=labels.astype(np.float32) if labels is not None else None,
            policy_cnf=policy_cnf,
            site_obs_facts=site_obs_facts,
            boundary_pairs=boundary_pairs,
            metadata={
                "alpha_hi": float(alpha_hi),
                "alpha_lo": float(alpha_lo),
                "n_frozen_refs": int(len(f_idx)),
                "n_total_refs": int(u_len),
                "feature_dim": int(pair_features.shape[-1]),
                "n_boundary_pairs": int(len(boundary_pairs)),
            },
        )
