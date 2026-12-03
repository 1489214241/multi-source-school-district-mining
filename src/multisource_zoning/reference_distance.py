"""Controlled query-to-policy-reference retrieval for the paired distance study."""
from __future__ import annotations

import numpy as np
import shapely
from scipy.spatial.distance import cdist

from .compiler import PolicySpatialCompiler


STRAIGHT = "XGB_StraightRef"
BARRIER = "XGB_BarrierRef"
CLASS_GROUPS = (("major",), ("secondary",), ("tertiary",), ("rail", "river"))
PENALTIES_M = tuple(PolicySpatialCompiler().barrier_penalties.tolist())
RADIUS_M = 2000.0
VOTE_SCALE_M = 450.0
LOCAL_SCALE_M = 180.0
REF_K = 16


def build_line_indexes(lines):
    by_class = {cls: [] for classes in CLASS_GROUPS for cls in classes}
    for line in lines:
        cls = line["cls"]
        if cls in by_class:
            by_class[cls].append(shapely.linestrings(line["xy"]))
    return [shapely.STRtree([g for cls in classes for g in by_class[cls]]) for classes in CLASS_GROUPS]


def reference_distances(pack, indexes):
    coords = np.asarray(pack["coords"], dtype=np.float64)
    refs = np.asarray(pack["unit_xy"], dtype=np.float64)
    straight = cdist(coords, refs)
    eligible = (pack["groups"][:, None] != pack["unit_grp"][None, :]) & (pack["unit_mat"].sum(axis=1) > 0.5)
    query_idx, ref_idx = np.nonzero(eligible & (straight > 1e-6) & (straight <= RADIUS_M))
    barrier = straight.copy()
    hits_by_class = [0] * len(indexes)
    for start in range(0, len(query_idx), 4096):
        q = query_idx[start:start + 4096]
        r = ref_idx[start:start + 4096]
        segments = shapely.linestrings(np.stack((coords[q], refs[r]), axis=1))
        for i, (tree, penalty) in enumerate(zip(indexes, PENALTIES_M, strict=True)):
            hit = np.unique(tree.query(segments, predicate="crosses")[0])
            barrier[q[hit], r[hit]] += penalty
            hits_by_class[i] += int(hit.size)
    counts = {
        "eligible_pairs": int(eligible.sum()), "checked_pairs": len(query_idx),
        "penalized_pairs": int(np.count_nonzero(barrier != straight)), "pairs_by_class": hits_by_class,
    }
    return np.where(eligible, straight, np.inf), np.where(eligible, barrier, np.inf), counts


def _weights(selected_distances, scale):
    """Center on the nearest eligible unit to normalize even for remote districts."""
    weights = np.exp(-(selected_distances - selected_distances[0]) / scale)
    return weights / weights.sum()


def retrieval_pack(base, distances):
    """Both arms use the same G1 units, eligibility, kernels, ties and policy channel."""
    out = {k: v for k, v in base.items() if not k.startswith("_")}
    mat = base["unit_mat"]
    n_query, n_ref = distances.shape
    weights = {k: np.zeros((n_query, n_ref), dtype=np.float32) for k in (8, REF_K, 24, 32)}
    votes = np.zeros((n_query, mat.shape[1]), dtype=np.float32)
    local_votes = np.zeros_like(votes)
    local_k = np.ones(n_query, dtype=np.float32)
    order = np.argsort(distances, axis=1, kind="stable")[:, :32]
    for q, idx in enumerate(order):
        idx = idx[np.isfinite(distances[q, idx])]
        if not len(idx):
            continue
        for k, dst in weights.items():
            sel = idx[:k]
            dst[q, sel] = _weights(distances[q, sel], VOTE_SCALE_M)
        sel = idx[:REF_K]
        votes[q] = weights[REF_K][q, sel] @ mat[sel]
        local_votes[q] = _weights(distances[q, sel], LOCAL_SCALE_M) @ mat[sel]
        local_k[q] = votes[q].sum()
    out.update(unit_weights_all=weights.pop(32), unit_weights_by_k=weights,
               ok_votes=votes, local_ref_k=local_k, part_prob=local_votes)
    return out


def query_diagnostics(base, q, straight_d, barrier_d, straight_pack, barrier_pack):
    raw = straight_d[q]
    effective = barrier_d[q]
    elig = np.flatnonzero(np.isfinite(raw))
    if not elig.size:
        return {"top16_changed": False, "vote_changed": False, "nearest": []}
    left = elig[np.argsort(raw[elig], kind="stable")[:REF_K]]
    right = elig[np.argsort(effective[elig], kind="stable")[:REF_K]]
    return {
        "top16_changed": set(left) != set(right),
        "vote_changed": bool(np.max(np.abs(straight_pack["ok_votes"][q] - barrier_pack["ok_votes"][q])) > 1e-6),
        "nearest": [
            {"group": str(base["unit_grp"][ui]), "straight_m": round(float(raw[ui]), 2),
             "penalty_m": round(float(effective[ui] - raw[ui]), 2)}
            for ui in (left[0], right[0])
        ],
    }
