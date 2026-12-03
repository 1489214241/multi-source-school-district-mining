"""Conditional Street-Block Joint Judgment on Frozen Base Models (`street_block_joint.py`).

Implements a clean, zero-retraining, Gold-blind spatial inference operator designed to isolate whether
road-formed street-block topology contributes genuine value beyond road-free spatial smoothing:

  - Arm 1 (`Frozen_Orig`):
    Exact unmodified base model predictions (`Hybrid_SetTabM_SASetTree`, `SA_SetTree`, `SetTabM`)
    decoded with their frozen out-of-district `AutoRegime` decoders (`0` retraining variance).
  - Arm 2 (`NoRoad_Joint`):
    Exact same frozen model, public anchor priors, self-confidence stiffness, `elig_mask` subspace
    clamping, query uncertainty gate, and 3-source `alpha` selection — with ALL road barriers and
    street-block polygons removed (`use_roads=False`).
  - Arm 3 (`StreetBlock_Joint`):
    Exact same conditional joint-judgment framework governed by 3D-purified, bridge-permeable OSM
    corridor barriers and `shapely.ops.polygonize` enclosed street blocks (`L2 meso` + `L3 non_alley`),
    gated by block area decay `exp(-Area/A_0)` and internal peer/anchor consistency `(1 - V(F_m))^2`
    (`use_roads=True`).
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree
import shapely

from .decoder import decode_target_unified
from .schemas import sigmoid_np
from .spatial_barrier import (
    EXPRESS_PAT,
    SUBWAY_PAT,
    extract_policy_salient_dividers,
)


def _logit_clipped(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _split_long_linestring(xy: np.ndarray, max_seg_m: float = 120.0) -> list[np.ndarray]:
    diffs = np.diff(xy, axis=0)
    tot = float(np.linalg.norm(diffs, axis=1).sum())
    if tot <= max_seg_m or len(xy) < 2:
        return [xy]
    g = shapely.LineString(xy)
    n_parts = max(2, int(np.ceil(tot / max_seg_m)))
    pts = shapely.line_interpolate_point(g, np.linspace(0.0, tot, n_parts + 1))
    coords = shapely.get_coordinates(pts)
    return [coords[i : i + 2] for i in range(n_parts)]


def _polygonize_street_faces(
    points_xy: np.ndarray,
    line_geoms: list[shapely.Geometry],
    bbox: shapely.Geometry,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Partition `bbox` into 2D enclosed street faces via `shapely.ops.polygonize`."""
    n = len(points_xy)
    bbox_area_km2 = float(shapely.area(bbox)) * 1e-6
    if n == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64), 0
    if not line_geoms:
        return np.zeros(n, dtype=np.int32), np.full(n, bbox_area_km2, dtype=np.float64), 1

    clipped = [shapely.intersection(g, bbox) for g in line_geoms]
    clipped = [g for g in clipped if not shapely.is_empty(g)]
    if not clipped:
        return np.zeros(n, dtype=np.int32), np.full(n, bbox_area_km2, dtype=np.float64), 1

    merged = shapely.unary_union([shapely.boundary(bbox), *clipped])
    polys = list(shapely.get_parts(shapely.polygonize([merged])))
    if not polys:
        return np.zeros(n, dtype=np.int32), np.full(n, bbox_area_km2, dtype=np.float64), 1

    areas_km2 = np.array([float(shapely.area(p)) * 1e-6 for p in polys], dtype=np.float64)
    ptree = shapely.STRtree(polys)
    pts_g = shapely.points(points_xy)
    q_i, p_i = ptree.query(pts_g, predicate="within")
    face_ids = np.full(n, -1, dtype=np.int32)
    face_ids[q_i] = p_i.astype(np.int32)
    on_bnd = np.flatnonzero(face_ids < 0)
    if len(on_bnd) > 0:
        near_p = ptree.nearest(pts_g[on_bnd])
        face_ids[on_bnd] = near_p.astype(np.int32)
    return face_ids, areas_km2[face_ids], len(polys)


@dataclass(frozen=True)
class StreetBlockBundle:
    """Public geometric & street-block topology bundle for a single district (`0` supervision labels)."""

    district: str
    n_sites: int
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_dist: np.ndarray
    edge_same_group: np.ndarray
    # Columns: [0:d_km, 1:river_eff, 2:rail, 3:express, 4:major, 5:secondary, 6:tertiary, 7:local, 8:n_poldiv]
    edge_barrier_feats: np.ndarray
    face_ids_meso: np.ndarray
    face_area_meso_km2: np.ndarray
    face_ids_l3: np.ndarray
    face_area_l3_km2: np.ndarray
    audit: dict[str, Any]


def build_district_street_block_bundle(
    u_pack: dict[str, Any],
    ways_all: list[dict[str, Any]],
    city_wtree: shapely.STRtree,
    policy_lines: list[str],
) -> StreetBlockBundle:
    """Build 3D-purified bridge-aware road barriers and `L2/L3` street-block polygons from public map & policy text."""
    t0 = time.monotonic()
    coords = np.asarray(u_pack["coords"], dtype=np.float64)
    groups = np.asarray([str(g) for g in u_pack["groups"]], dtype=object)
    n_sites = len(coords)

    pad = 2500.0
    bbox = shapely.box(
        float(coords[:, 0].min() - pad),
        float(coords[:, 1].min() - pad),
        float(coords[:, 0].max() + pad),
        float(coords[:, 1].max() + pad),
    )
    local_idx = city_wtree.query(bbox, predicate="intersects")
    local_ways = [ways_all[int(i)] for i in sorted(set(int(x) for x in local_idx))]

    osm_names = {
        str(w.get("name") or "").strip()
        for w in local_ways
        if str(w.get("name") or "").strip() and not bool(w.get("tunnel", False))
    }
    div_counts = extract_policy_salient_dividers(policy_lines, osm_names) if policy_lines else {}

    # 1. Bridge detection between surface roads and surface rivers
    surface_roads: list[shapely.Geometry] = []
    rivers_raw: list[tuple[str, np.ndarray]] = []
    for w in local_ways:
        if bool(w.get("tunnel", False)):
            continue
        cls = str(w.get("cls", ""))
        xy = np.asarray(w["xy"], dtype=np.float64)
        if len(xy) < 2:
            continue
        if cls in ("major", "secondary", "tertiary", "local"):
            surface_roads.append(shapely.LineString(xy))
        elif cls == "river":
            rivers_raw.append((str(w.get("name") or "").strip(), xy))

    bridge_kdtree: cKDTree | None = None
    n_bridges = 0
    if rivers_raw and surface_roads:
        rv_geoms = [shapely.LineString(xy) for _, xy in rivers_raw]
        rd_tree = shapely.STRtree(surface_roads)
        ri, rdi = rd_tree.query(rv_geoms, predicate="intersects")
        if len(ri) > 0:
            inter = shapely.intersection(
                np.asarray(rv_geoms, dtype=object)[ri],
                np.asarray(surface_roads, dtype=object)[rdi],
            )
            inter = inter[~shapely.is_empty(inter)]
            if len(inter) > 0:
                cents = shapely.centroid(inter)
                bxy = np.column_stack([shapely.get_x(cents), shapely.get_y(cents)])
                bridge_kdtree = cKDTree(bxy)
                n_bridges = int(len(bxy))

    # 2. Collect purified segments & multi-scale `polygonize` line sets
    seg_geoms: list[shapely.Geometry] = []
    seg_kind: list[str] = []
    seg_phi: list[float] = []
    seg_pol: list[int] = []
    named_keys: list[tuple[str, str] | None] = []
    unnamed_meta: list[tuple[int, str, float, float]] = []

    meso_lines: list[shapely.Geometry] = []
    l3_lines: list[shapely.Geometry] = []

    for w in local_ways:
        cls = str(w.get("cls", ""))
        nm = str(w.get("name") or "").strip()
        is_tunnel = bool(w.get("tunnel", False))
        xy = np.asarray(w["xy"], dtype=np.float64)
        if len(xy) < 2:
            continue
        cite_cnt = int(div_counts.get(nm, 0)) if (nm and not is_tunnel) else 0
        is_pol = 1 if cite_cnt > 0 else 0

        if cls == "rail":
            if is_tunnel or (SUBWAY_PAT.search(nm) and cite_cnt == 0):
                continue
            g = shapely.LineString(xy)
            meso_lines.append(g)
            l3_lines.append(g)
            _append_seg(seg_geoms, seg_kind, seg_phi, seg_pol, named_keys, unnamed_meta, g, xy, "rail", nm, 1.0, is_pol)
        elif is_tunnel:
            continue
        elif cls == "river":
            g_full = shapely.LineString(xy)
            meso_lines.append(g_full)
            l3_lines.append(g_full)
            for s_i, sub_xy in enumerate(_split_long_linestring(xy, max_seg_m=120.0)):
                g_sub = shapely.LineString(sub_xy)
                phi = 1.0
                if bridge_kdtree is not None:
                    d_br, _ = bridge_kdtree.query(sub_xy.mean(axis=0))
                    phi = float(np.clip(0.20 + 0.80 * (1.0 - np.exp(-d_br / 180.0)), 0.20, 1.0))
                r_nm = nm if nm else f"_riv_{len(seg_geoms)}_{s_i}"
                _append_seg(seg_geoms, seg_kind, seg_phi, seg_pol, named_keys, unnamed_meta, g_sub, sub_xy, "river", r_nm, phi, is_pol)
        elif cls == "major":
            g = shapely.LineString(xy)
            kind = "express" if EXPRESS_PAT.search(nm) else "major"
            meso_lines.append(g)
            l3_lines.append(g)
            _append_seg(seg_geoms, seg_kind, seg_phi, seg_pol, named_keys, unnamed_meta, g, xy, kind, nm, 1.0, is_pol)
        elif cls in ("secondary", "tertiary"):
            g = shapely.LineString(xy)
            meso_lines.append(g)
            l3_lines.append(g)
            _append_seg(seg_geoms, seg_kind, seg_phi, seg_pol, named_keys, unnamed_meta, g, xy, cls, nm, 1.0, is_pol)
        elif cls == "local":
            g = shapely.LineString(xy)
            seg_len = float(shapely.length(g))
            is_named = bool(nm and not nm.isdigit())
            # Exclude tiny unnamed internal footpaths/alleys from L3 street-block polygonization
            if is_named or seg_len >= 65.0 or is_pol:
                l3_lines.append(g)
            if is_named or seg_len >= 45.0 or is_pol:
                _append_seg(seg_geoms, seg_kind, seg_phi, seg_pol, named_keys, unnamed_meta, g, xy, "local", nm, 1.0, is_pol)

    # Deduplicate named ways & unnamed parallel dual carriageways (`<= 48m`, `|cos| >= 0.78`) into unique corridor IDs
    n_seg = len(seg_geoms)
    seg_cid = np.full(n_seg, -1, dtype=np.int32)
    cid_by_name: dict[tuple[str, str], int] = {}
    next_cid = 0
    for idx, nk in enumerate(named_keys):
        if nk is not None:
            if nk not in cid_by_name:
                cid_by_name[nk] = next_cid
                next_cid += 1
            seg_cid[idx] = cid_by_name[nk]

    if unnamed_meta:
        u_geoms = [seg_geoms[m[0]] for m in unnamed_meta]
        utree = shapely.STRtree(u_geoms)
        bufs = [g.buffer(48.0) for g in u_geoms]
        qi_u, hi_u = utree.query(bufs, predicate="intersects")
        rows_u, cols_u = [], []
        for a_u, b_u in zip(qi_u.tolist(), hi_u.tolist()):
            if a_u < b_u and unnamed_meta[a_u][1] == unnamed_meta[b_u][1]:
                ca, sa = unnamed_meta[a_u][2], unnamed_meta[a_u][3]
                cb, sb = unnamed_meta[b_u][2], unnamed_meta[b_u][3]
                if abs(ca * cb + sa * sb) >= 0.78:
                    rows_u.extend([a_u, b_u])
                    cols_u.extend([b_u, a_u])
        n_u = len(unnamed_meta)
        g_csr = csr_matrix((np.ones(len(rows_u), dtype=np.int8), (rows_u, cols_u)), shape=(n_u, n_u))
        n_comp, labels_u = connected_components(g_csr, directed=False)
        for u_pos, (orig_i, _, _, _) in enumerate(unnamed_meta):
            seg_cid[orig_i] = next_cid + int(labels_u[u_pos])
        next_cid += int(n_comp)

    # Corridor-level properties (max severity per deduplicated corridor)
    kind_col_map = {"river": 1, "rail": 2, "express": 3, "major": 4, "secondary": 5, "tertiary": 6, "local": 7}
    corr_col = np.zeros(max(next_cid, 1), dtype=np.int32)
    corr_phi = np.ones(max(next_cid, 1), dtype=np.float64)
    corr_pol = np.zeros(max(next_cid, 1), dtype=np.int32)
    for si in range(n_seg):
        cid = int(seg_cid[si])
        col = kind_col_map[seg_kind[si]]
        if corr_col[cid] == 0 or col < corr_col[cid]:
            corr_col[cid] = col
        corr_phi[cid] = min(corr_phi[cid], float(seg_phi[si]))
        corr_pol[cid] = max(corr_pol[cid], int(seg_pol[si]))

    # 3. Planar street-block polygonization (`L2 meso` and `L3 non_alley`)
    f_meso, a_meso, n_f_meso = _polygonize_street_faces(coords, meso_lines, bbox)
    f_l3, a_l3, n_f_l3 = _polygonize_street_faces(coords, l3_lines, bbox)

    # 4. Spatial estate neighborhood graph (`Delaunay` U `k=12 kNN` within `2,500 m`)
    edge_set: set[tuple[int, int]] = set()
    if n_sites >= 4:
        try:
            tri = Delaunay(coords)
            for simp in tri.simplices:
                for i_a in range(3):
                    for i_b in range(i_a + 1, 3):
                        u, v = int(simp[i_a]), int(simp[i_b])
                        if u > v:
                            u, v = v, u
                        if float(np.linalg.norm(coords[u] - coords[v])) <= 2500.0:
                            edge_set.add((u, v))
        except Exception:
            pass
    if n_sites >= 2:
        k_use = min(13, n_sites)
        dists_knn, idxs_knn = cKDTree(coords).query(coords, k=k_use)
        if k_use == 2 and idxs_knn.ndim == 1:
            dists_knn = dists_knn[:, None]
            idxs_knn = idxs_knn[:, None]
        for i in range(n_sites):
            for d_val, j_val in zip(dists_knn[i], idxs_knn[i]):
                j = int(j_val)
                if j != i and float(d_val) <= 2500.0:
                    u, v = (i, j) if i < j else (j, i)
                    edge_set.add((u, v))

    edges_sorted = sorted(edge_set)
    n_edges = len(edges_sorted)
    edge_u = np.array([e[0] for e in edges_sorted], dtype=np.int32)
    edge_v = np.array([e[1] for e in edges_sorted], dtype=np.int32)
    edge_dist = np.linalg.norm(coords[edge_u] - coords[edge_v], axis=1).astype(np.float32) if n_edges > 0 else np.zeros(0, dtype=np.float32)
    edge_same_group = np.array([groups[u] == groups[v] for u, v in edges_sorted], dtype=bool)

    edge_feats = np.zeros((n_edges, 9), dtype=np.float32)
    if n_edges > 0:
        edge_feats[:, 0] = edge_dist * 1e-3
        if n_seg > 0:
            stree = shapely.STRtree(seg_geoms)
            e_lines = [shapely.LineString([coords[u], coords[v]]) for u, v in edges_sorted]
            ei_arr, si_arr = stree.query(e_lines, predicate="intersects")
            seen_ec: set[tuple[int, int]] = set()
            for ei, si in zip(ei_arr.tolist(), si_arr.tolist()):
                cid = int(seg_cid[si])
                if (ei, cid) in seen_ec:
                    continue
                seen_ec.add((ei, cid))
                col = int(corr_col[cid])
                if col == 1:
                    edge_feats[ei, 1] += float(corr_phi[cid])
                elif 2 <= col <= 7:
                    edge_feats[ei, col] += 1.0
                if corr_pol[cid] > 0:
                    edge_feats[ei, 8] += 1.0

    return StreetBlockBundle(
        district=str(u_pack.get("district", "")),
        n_sites=n_sites,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_dist=edge_dist,
        edge_same_group=edge_same_group,
        edge_barrier_feats=edge_feats,
        face_ids_meso=f_meso,
        face_area_meso_km2=a_meso,
        face_ids_l3=f_l3,
        face_area_l3_km2=a_l3,
        audit={
            "sites": n_sites,
            "edges": n_edges,
            "dedup_corridors": int(next_cid),
            "detected_bridges": n_bridges,
            "policy_dividers": len(div_counts),
            "faces_meso": int(n_f_meso),
            "faces_l3": int(n_f_l3),
            "elapsed_sec": round(time.monotonic() - t0, 3),
        },
    )


def _append_seg(
    seg_geoms: list[shapely.Geometry],
    seg_kind: list[str],
    seg_phi: list[float],
    seg_pol: list[int],
    named_keys: list[tuple[str, str] | None],
    unnamed_meta: list[tuple[int, str, float, float]],
    geom: shapely.Geometry,
    xy: np.ndarray,
    kind: str,
    name: str,
    phi: float,
    is_pol: int,
) -> None:
    idx = len(seg_geoms)
    seg_geoms.append(geom)
    seg_kind.append(kind)
    seg_phi.append(phi)
    seg_pol.append(is_pol)
    if name and not name.isdigit() and not name.startswith("_riv_"):
        named_keys.append((kind, name))
    else:
        named_keys.append(None)
        dv = xy[-1] - xy[0]
        ln = float(np.hypot(dv[0], dv[1]))
        c_th = float(dv[0] / ln) if ln > 1e-6 else 1.0
        s_th = float(dv[1] / ln) if ln > 1e-6 else 0.0
        unnamed_meta.append((idx, kind, c_th, s_th))


def build_eligibility_mask(
    u_pack: dict[str, Any],
    neural_d: dict[str, Any],
    scope_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(N, S)` policy feasibility mask strictly from public `u_pack` & `neural_d`."""
    n_sites = len(u_pack["coords"])
    s_len = len(u_pack["school_ids"])
    sm = (
        np.asarray(scope_mask, dtype=bool)
        if scope_mask is not None
        else np.asarray(u_pack.get("open_catalog_mask", np.ones(s_len, dtype=bool)), dtype=bool)
    )
    if not sm.any():
        sm = np.ones(s_len, dtype=bool)

    not_forb = np.asarray(neural_d["h_self"][:, :, -1], dtype=np.float32) > 0.05
    not_carved = np.asarray(neural_d["ood_flags"][:, :, 3], dtype=np.float32) < 0.85
    elig = not_forb & not_carved & sm[None, :]
    for q in range(n_sites):
        for s_ex in u_pack["exc_sets"][q]:
            if 0 <= int(s_ex) < s_len:
                elig[q, int(s_ex)] = False
        for s_in in u_pack.get("inc_sets", [[] for _ in range(n_sites)])[q]:
            if 0 <= int(s_in) < s_len:
                elig[q, int(s_in)] = True
        if not elig[q].any():
            elig[q] = sm
    return elig, sm


def compute_query_confidence(probs: np.ndarray, elig_mask: np.ndarray) -> np.ndarray:
    """Compute per-estate model confidence `conf_q in [0, 1]` from top1-top2 margin and normalized entropy."""
    n_sites = probs.shape[0]
    conf = np.ones(n_sites, dtype=np.float64)
    for q in range(n_sites):
        p_e = probs[q, elig_mask[q]]
        if len(p_e) <= 1:
            conf[q] = 1.0
            continue
        ord_p = np.sort(p_e)[::-1]
        gap = float(ord_p[0] - ord_p[1])
        top_p = ord_p[: min(6, len(ord_p))]
        s_top = float(top_p.sum())
        if s_top > 1e-6:
            q_dist = np.clip(top_p / s_top, 1e-8, 1.0)
            ent_norm = float(-np.sum(q_dist * np.log(q_dist)) / np.log(len(top_p)))
        else:
            ent_norm = 1.0
        conf[q] = float(np.clip(0.55 * gap + 0.45 * (1.0 - ent_norm), 0.0, 1.0))
    return conf


def _compute_local_scales(n_sites: int, edge_u: np.ndarray, edge_v: np.ndarray, edge_dist: np.ndarray) -> np.ndarray:
    inc: list[list[float]] = [[] for _ in range(n_sites)]
    for u, v, d in zip(edge_u.tolist(), edge_v.tolist(), edge_dist.tolist()):
        if d > 5.0:
            inc[u].append(float(d))
            inc[v].append(float(d))
    sig = np.full(n_sites, 350.0, dtype=np.float64)
    for i in range(n_sites):
        if inc[i]:
            sig[i] = float(np.clip(np.median(sorted(inc[i])[:6]) * 1.55, 180.0, 850.0))
    return sig


def _extract_clean_public_anchors(
    u_pack: dict[str, Any],
    p0_all: np.ndarray,
    scope_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[int, ...]]]:
    """Extract high-purity public anchors strictly from `pool_unit_u0` and `boundary`-proved `rule_records`."""
    n_sites, s_len = p0_all.shape
    groups = [str(g) for g in u_pack["groups"]]
    by_sid = {sid: idx for idx, sid in enumerate(u_pack["school_ids"])}

    u0_arr = np.asarray(u_pack.get("pool_unit_u0", []), dtype=int)
    cmat = np.asarray(u_pack.get("complete_ref_unit_mat", np.zeros((0, s_len))), dtype=np.float64)
    u0_map = {int(q): ui for ui, q in enumerate(u0_arr) if 0 <= int(q) < n_sites and ui < len(cmat)}

    bnd_rk: dict[int, set[int]] = {}
    for q, rr in enumerate(u_pack.get("rule_records", [])):
        if rr.get("rule_known") and rr.get("rule_school_ids") and rr.get("complete_proved", False):
            if "boundary" in str(rr.get("decision_reason", "")):
                s_set = {by_sid[s] for s in rr["rule_school_ids"] if s in by_sid and scope_mask[by_sid[s]]}
                if s_set:
                    bnd_rk[int(q)] = s_set

    clean_q = sorted(set(u0_map.keys()) | set(bnd_rk.keys()))
    grp_cnt = collections.Counter(groups[q] for q in clean_q)

    anchor_stiff = np.zeros(n_sites, dtype=np.float64)
    pub_target = p0_all.copy()
    pub_sigs: dict[int, tuple[int, ...]] = {}

    for q in clean_q:
        gw = 1.0 / grp_cnt[groups[q]]
        s_set = bnd_rk[q] if q in bnd_rk else set(np.flatnonzero((cmat[u0_map[q]] > 0.5) & scope_mask).tolist())
        if not s_set:
            continue
        mask_s = np.zeros(s_len, dtype=bool)
        mask_s[list(s_set)] = True
        neg_bg = np.minimum(p0_all[q], 0.003)
        pub_target[q] = np.where(mask_s, np.maximum(p0_all[q], 0.992), neg_bg)
        pub_sigs[q] = tuple(sorted(s_set))
        anchor_stiff[q] = 12.0 * gw

    return anchor_stiff, pub_target, pub_sigs


def _compute_block_conflict_rate(
    face_ids: np.ndarray,
    groups: list[str],
    pub_sigs: dict[int, tuple[int, ...]],
    p0_all: np.ndarray,
    conf_all: np.ndarray,
    elig_mask: np.ndarray,
) -> np.ndarray:
    """Measure internal school disagreement `V(F_m) in [0, 1]` inside each street block from public/confident peers."""
    by_face: dict[int, dict[str, int]] = collections.defaultdict(dict)
    for q, sig in pub_sigs.items():
        if len(sig) == 1:
            by_face[int(face_ids[q])][groups[q]] = sig[0]
    for q in range(len(face_ids)):
        grp = groups[q]
        fid = int(face_ids[q])
        if grp not in by_face[fid] and conf_all[q] >= 0.72:
            p_e = np.where(elig_mask[q], p0_all[q], -1.0)
            top_s = int(np.argmax(p_e))
            if p_e[top_s] >= 0.75:
                by_face[fid][grp] = top_s

    het_by_face: dict[int, float] = {}
    for fid, grp_top in by_face.items():
        vals = list(grp_top.values())
        m = len(vals)
        if m < 2:
            het_by_face[fid] = 0.0
        else:
            cnt = collections.Counter(vals)
            same_pairs = sum(c * (c - 1) // 2 for c in cnt.values())
            het_by_face[fid] = 1.0 - (same_pairs / max(m * (m - 1) // 2, 1))
    return np.array([het_by_face.get(int(fid), 0.0) for fid in face_ids], dtype=np.float64)


def precompute_conditional_joint_field(
    u_pack: dict[str, Any],
    neural_d: dict[str, Any],
    bundle: StreetBlockBundle,
    base_logits_full: np.ndarray,
    *,
    use_roads: bool,
    scope_mask: np.ndarray | None = None,
    road_strength: float = 1.20,
    face_kappa: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the raw conditional joint logit field `(N, S)` and query uncertainty gate `(N,)` once per district.

    When `use_roads=False` (Arm 2), ALL road barriers and street-block faces are turned off while keeping
    public anchors, confidence stiffness, `elig_mask` clamping, and query gating 100% identical to `use_roads=True` (Arm 3).
    """
    lg0_all = np.asarray(base_logits_full, dtype=np.float64)
    p0_all = sigmoid_np(lg0_all).astype(np.float64)
    n_sites, _ = lg0_all.shape
    groups = [str(g) for g in u_pack["groups"]]

    elig_mask, sm = build_eligibility_mask(u_pack, neural_d, scope_mask=scope_mask)
    conf_all = compute_query_confidence(p0_all, elig_mask)
    anchor_stiff, pub_target, pub_sigs = _extract_clean_public_anchors(u_pack, p0_all, sm)

    # 1. Edge conductance
    adj = csr_matrix((n_sites, n_sites), dtype=np.float64)
    if len(bundle.edge_u) > 0:
        sig_node = _compute_local_scales(n_sites, bundle.edge_u, bundle.edge_v, bundle.edge_dist)
        sig_ij = np.sqrt(sig_node[bundle.edge_u] * sig_node[bundle.edge_v])
        w_edge = np.exp(-((bundle.edge_dist.astype(np.float64)) ** 2) / (2.0 * sig_ij ** 2))

        if use_roads:
            gf = bundle.edge_barrier_feats.astype(np.float64)
            trans = (
                (0.03 ** gf[:, 1])     # bridge-discounted river
                * (0.03 ** gf[:, 2])   # surface rail
                * (0.03 ** gf[:, 3])   # expressway
                * (0.10 ** gf[:, 4])   # major arterial
                * (0.30 ** gf[:, 5])   # secondary road
                * (0.60 ** gf[:, 6])   # tertiary road
                * (0.90 ** gf[:, 7])   # local street
                * (0.06 ** gf[:, 8])   # policy-named divider road
            ) ** float(road_strength)
            same_meso = bundle.face_ids_meso[bundle.edge_u] == bundle.face_ids_meso[bundle.edge_v]
            same_l3 = bundle.face_ids_l3[bundle.edge_u] == bundle.face_ids_l3[bundle.edge_v]
            block_mult = np.where(same_l3, 1.30, np.where(same_meso, 0.85, 0.25))
            w_edge = w_edge * trans * block_mult

        eu, ev = bundle.edge_u, bundle.edge_v
        ew = np.where(bundle.edge_same_group, np.maximum(w_edge, 2.0), w_edge)
        m_pos = ew > 1e-6
        if np.any(m_pos):
            adj = csr_matrix(
                (np.r_[ew[m_pos], ew[m_pos]], (np.r_[eu[m_pos], ev[m_pos]], np.r_[ev[m_pos], eu[m_pos]])),
                shape=(n_sites, n_sites),
                dtype=np.float64,
            )

    # 2. Enclosed `L2 + L3` street-block superpixel coupling (gated by compact urban area & internal consistency)
    if use_roads and face_kappa > 1e-6:
        rows, cols, vals = [], [], []
        for f_ids, f_areas, a0, sw in (
            (bundle.face_ids_meso, bundle.face_area_meso_km2, 0.55, 0.70),
            (bundle.face_ids_l3, bundle.face_area_l3_km2, 0.35, 1.10),
        ):
            f_hets = _compute_block_conflict_rate(f_ids, groups, pub_sigs, p0_all, conf_all, elig_mask)
            by_f: dict[int, list[int]] = collections.defaultdict(list)
            for qi, fid in enumerate(f_ids):
                by_f[int(fid)].append(qi)
            for members in by_f.values():
                m = len(members)
                if m < 2 or m > 100:
                    continue
                area_v = float(f_areas[members[0]])
                het_v = float(f_hets[members[0]])
                kap = float(face_kappa) * sw * np.exp(-area_v / a0) * ((1.0 - het_v) ** 2)
                if kap < 1e-4:
                    continue
                pw = kap / m
                for a_i in members:
                    for b_i in members:
                        if a_i != b_i:
                            rows.append(a_i)
                            cols.append(b_i)
                            vals.append(pw)
        if rows:
            adj = adj + csr_matrix((vals, (rows, cols)), shape=(n_sites, n_sites), dtype=np.float64)

    # 3. Solve clipped logit harmonic equilibrium per feasible subspace `V_s = {q : elig_mask[q, s]}`
    c_vec = 0.30 + (3.20 - 0.30) * (conf_all ** 1.6)
    c_vec = np.where(anchor_stiff > 0.0, anchor_stiff, c_vec)

    lg_target = np.clip(lg0_all, -12.0, 12.0).copy()
    is_anc = anchor_stiff > 0.0
    if np.any(is_anc):
        lg_target[is_anc] = np.clip(_logit_clipped(pub_target[is_anc], eps=1e-4), -10.0, 10.0)

    solved_lg = lg0_all.copy()
    deg_all = np.asarray(adj.sum(axis=1)).reshape(-1)

    for s in np.flatnonzero(sm):
        s = int(s)
        sub_nodes = np.flatnonzero(elig_mask[:, s])
        if len(sub_nodes) <= 1 or float(pub_target[sub_nodes, s].max()) < 0.01:
            continue
        adj_sub = adj[sub_nodes, :][:, sub_nodes]
        deg_sub = np.asarray(adj_sub.sum(axis=1)).reshape(-1)
        if float(deg_sub.max()) < 1e-6:
            continue
        lap_s = diags(deg_sub) - adj_sub
        c_sub = c_vec[sub_nodes]
        u_sub = spsolve((lap_s + diags(c_sub + 1e-6)).tocsc(), c_sub * lg_target[sub_nodes, s])
        solved_lg[sub_nodes, s] = u_sub

    # 4. Query-level conditional gate: confident or isolated estates barely move; uncertain block peers couple
    q_gate = ((1.0 - np.clip(conf_all, 0.0, 0.92)) ** 0.85) * (deg_all / (deg_all + 0.30))
    return solved_lg.astype(np.float32), q_gate.astype(np.float32)


def blend_conditional_logits(
    base_logits: np.ndarray,
    solved_logits: np.ndarray,
    q_gate: np.ndarray,
    alpha: float,
    query_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Apply scalar strength `alpha` through the per-estate conditional gate `q_gate`."""
    if query_indices is not None:
        b = np.asarray(base_logits, dtype=np.float32)
        s = np.asarray(solved_logits[query_indices], dtype=np.float32)
        g = np.asarray(q_gate[query_indices], dtype=np.float32)
    else:
        b = np.asarray(base_logits, dtype=np.float32)
        s = np.asarray(solved_logits, dtype=np.float32)
        g = np.asarray(q_gate, dtype=np.float32)
    w = np.clip((float(alpha) * g)[:, None], 0.0, 1.0).astype(np.float32)
    return ((1.0 - w) * b + w * s).astype(np.float32)


def select_joint_alpha_on_sources(
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    tpk_by_sd: dict[str, dict[str, Any]],
    cal: dict[str, Any],
    src_sup: dict[str, dict[str, Any]],
    va_base_lg_by_sd: dict[str, np.ndarray],
    va_at_by_sd: dict[str, np.ndarray],
    solved_full_by_sd: dict[str, np.ndarray],
    qgate_full_by_sd: dict[str, np.ndarray],
    alpha_grid: tuple[float, ...] = (0.55, 0.75, 0.95),
) -> tuple[float, dict[str, float]]:
    """Select `alpha` strictly on the 3 held-in source districts' unknown validation groups (`va_idx & ~rk_or_ref`)."""
    scores_by_alpha: dict[str, float] = {}
    best_alpha = float(alpha_grid[len(alpha_grid) // 2])
    best_rank: tuple[float, float] | None = None

    for alpha in alpha_grid:
        grp_j: list[float] = []
        grp_ex: list[float] = []
        for sd in sources:
            pk = packs_by_sd[sd]
            tpk = tpk_by_sd[sd]
            sup = src_sup[sd]
            va_idx = sup["va_idx"].astype(int)
            unk_mask = ~sup["rk_or_ref"][va_idx].astype(bool)
            if not np.any(unk_mask):
                continue
            va_unk_idx = va_idx[unk_mask]

            lg_va_unk = blend_conditional_logits(
                va_base_lg_by_sd[sd][unk_mask],
                solved_full_by_sd[sd],
                qgate_full_by_sd[sd],
                alpha=float(alpha),
                query_indices=va_unk_idx,
            )
            preds_str, _ = decode_target_unified(
                tpk,
                cal,
                va_unk_idx,
                lg_va_unk,
                va_at_by_sd[sd][unk_mask],
                ablation_regime=cal.get("ablation_regime"),
                arm_label="SrcAlphaCal",
            )
            by_sid = {sid: i for i, sid in enumerate(pk["school_ids"])}
            scope_set = sup.get("scope_set")

            by_g: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
            for ri, q in enumerate(va_unk_idx):
                ys_raw = set(np.flatnonzero(sup["labels"][int(q)] > 0.5).tolist())
                ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
                if not ys:
                    continue
                pr_raw = {by_sid[s] for s in preds_str[ri] if s in by_sid}
                pr = (pr_raw & scope_set) if scope_set is not None else pr_raw
                inter = len(pr & ys)
                j_val = inter / len(pr | ys) if pr else 0.0
                ex_val = 1.0 if pr == ys else 0.0
                by_g[str(pk["groups"][int(q)])].append((j_val, ex_val))

            for items in by_g.values():
                grp_j.append(float(np.mean([x[0] for x in items])))
                grp_ex.append(float(np.mean([x[1] for x in items])))

        mj = float(np.mean(grp_j)) if grp_j else 0.0
        mex = float(np.mean(grp_ex)) if grp_ex else 0.0
        scores_by_alpha[f"{alpha:.2f}"] = round(mj * 100.0, 4)
        rk = (round(mj, 6), round(mex, 6))
        if best_rank is None or rk > best_rank:
            best_rank = rk
            best_alpha = float(alpha)

    return best_alpha, scores_by_alpha
