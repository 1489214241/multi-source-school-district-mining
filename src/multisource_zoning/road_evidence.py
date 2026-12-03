"""Road-separated exemplar distances, independent of supervision and Gold.

Roads change the metric between residential sites and public policy exemplars.
The graph version permits multi-hop paths through publicly located estates;
neither version asserts that crossing a road forbids enrollment.
"""
from __future__ import annotations

import numpy as np
import shapely
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .spatial_barrier import recover_exact_campus_xy_from_pack

ROAD_CLASSES = ("major", "secondary", "tertiary", "local")
ROAD_COST_M = np.array([600.0, 300.0, 150.0, 60.0])


class RoadIndex:
    """Count distinct named roads, not OSM fragments or duplicate carriageways."""

    def __init__(self, ways, policy_names=()):
        policy_names = set(policy_names)
        geoms, identity, classes, policy = [], [], [], []
        keys = {}
        for w in ways:
            if w.get("cls") not in ROAD_CLASSES or len(w["xy"]) < 2:
                continue
            name = str(w.get("name") or "").strip()
            key = (w["cls"], name or str(w.get("wid", len(geoms))))
            identity.append(keys.setdefault(key, len(keys)))
            classes.append(ROAD_CLASSES.index(w["cls"]))
            policy.append(bool(name and name in policy_names))
            geoms.append(shapely.LineString(w["xy"]))
        self.tree = shapely.STRtree(geoms)
        self.identity = np.asarray(identity, dtype=np.int32)
        self.classes = np.asarray(classes, dtype=np.int8)
        self.policy = np.asarray(policy, dtype=bool)

    def counts(self, a, b):
        out = np.zeros((len(a), 5), dtype=np.float32)
        for lo in range(0, len(a), 2048):
            hi = min(lo + 2048, len(a))
            lines = shapely.linestrings(np.stack([a[lo:hi], b[lo:hi]], axis=1))
            qi, wi = self.tree.query(lines, predicate="crosses")
            if len(qi):
                # A road appearing in multiple OSM ways contributes only once.
                _, keep = np.unique(np.stack([qi, self.identity[wi]], axis=1), axis=0, return_index=True)
                qi, wi = qi[keep] + lo, wi[keep]
                np.add.at(out, (qi, self.classes[wi]), 1)
                np.add.at(out[:, 4], qi, self.policy[wi])
        return out

    def penalty(self, a, b):
        counts = self.counts(a, b)
        return counts[:, :4] @ ROAD_COST_M + 600.0 * counts[:, 4]


def build_metrics(pack, ways, policy_names=(), k=12):
    """Return matched Euclidean/direct-road and graph/no-road distance matrices."""
    xy = np.asarray(pack["coords"], float)
    refs = np.asarray(pack["unit_xy"], float)
    campus = recover_exact_campus_xy_from_pack(pack)
    valid = np.asarray(pack["valid_camp"], bool)
    anchors = np.concatenate([refs, campus[valid]], axis=0)
    labels = np.concatenate([pack["unit_mat"], np.eye(len(valid))[valid]], axis=0).astype(np.float32)
    campus_mask = np.arange(len(anchors)) >= len(refs)
    eligible = np.ones((len(xy), len(anchors)), dtype=bool)
    eligible[:, :len(refs)] = (pack["groups"][:, None] != pack["unit_grp"][None, :]) & (pack["unit_mat"].sum(1)[None, :] > 0)
    index = RoadIndex(ways, policy_names)
    straight = cdist(xy, anchors).astype(np.float32)
    direct = straight.copy()
    qi, ai = np.nonzero((straight <= 6000) & eligible & (straight > 1e-5))
    direct[qi, ai] += index.penalty(xy[qi], anchors[ai])

    # Unique positions avoid zero-length duplicate graph edges. Public estates
    # remain unlabeled vertices; only policy exemplars and optional campuses vote.
    points, inv = np.unique(np.concatenate([xy, anchors]), axis=0, return_inverse=True)
    n = len(points)
    ds, js = cKDTree(points).query(points, k=min(k + 1, n))
    ii = np.repeat(np.arange(n), js.shape[1] - 1)
    jj = js[:, 1:].ravel()
    pairs = np.unique(np.sort(np.stack([ii, jj], axis=1), axis=1), axis=0)
    ii, jj = pairs.T
    length = np.linalg.norm(points[ii] - points[jj], axis=1)
    penalty = index.penalty(points[ii], points[jj])
    row, col = np.r_[ii, jj], np.r_[jj, ii]
    result = {"direct_plain": straight, "direct_road": direct}
    for name, cost in (("graph_plain", length), ("graph_road", length + penalty)):
        graph = csr_matrix((np.r_[cost, cost], (row, col)), shape=(n, n))
        distances = dijkstra(graph, directed=False, indices=inv[len(xy):])[:, inv[:len(xy)]].T
        # Disconnected components have no graph evidence; don't invent a path.
        result[name] = distances.astype(np.float32)
    for name in result:
        result[name] = np.where(eligible, result[name], np.inf).astype(np.float32)
    result.update(labels=labels, campus_mask=campus_mask, eligible=eligible,
                  query_groups=np.asarray(pack["groups"]), anchor_groups=np.asarray(pack["unit_grp"]),
                  school_ids=list(pack["school_ids"]), site_ids=list(pack["site_ids"]))
    audit = {"sites": len(xy), "policy_exemplars": len(refs), "campuses": int(valid.sum()),
             "graph_vertices": n, "graph_edges": len(ii), "road_separated_edges": int((penalty > 0).sum()),
             "direct_pairs_checked": len(qi), "policy_road_names": sorted(policy_names),
             "self_group_reference_pairs_excluded": int((~eligible[:, :len(refs)]).sum())}
    return result, audit


def exemplar_prior(metric, name, scale, campus_weight):
    """Per-school nearest support avoids rewarding schools with more exemplars."""
    distances = metric[name]
    strength = np.where(metric["campus_mask"], campus_weight, 1.0)
    eligible_strength = strength > 0
    distance = np.min(np.where(eligible_strength[None, :], distances, np.inf), axis=1)
    shifted = distances - np.where(np.isfinite(distance), distance, 0)[:, None]
    kernel = np.where(np.isfinite(distances), np.exp(-np.minimum(shifted / scale, 100)), 0.0) * strength[None, :]
    aff = np.zeros((len(distances), metric["labels"].shape[1]), dtype=np.float64)
    for s in range(aff.shape[1]):
        mask = metric["labels"][:, s] > 0
        if mask.any():
            aff[:, s] = np.max(kernel[:, mask] * metric["labels"][mask, s], axis=1)
    prior = aff / np.maximum(aff.sum(axis=1, keepdims=True), 1e-12)
    confidence = np.exp(-distance / (2.0 * scale))
    return prior.astype(np.float32), confidence.astype(np.float32)


def adjust_logits(logits, prior, confidence, weight, *, plain_prior=None):
    if weight == 0:
        return logits.copy()
    if plain_prior is not None:
        # The matched no-road residual is identically zero, isolating road input.
        delta = np.log(prior + 0.02) - np.log(plain_prior + 0.02)
        return (logits + weight * confidence[:, None] * delta).astype(np.float32)
    p = 1 / (1 + np.exp(-np.clip(logits.astype(float), -30, 30)))
    w = weight * confidence[:, None]
    p = np.clip((1 - w) * p + w * prior, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).astype(np.float32)
