"""Purified Multi-Scale Corridor, Superblock & Geodesic Set-Tree Integration (`geo_network_zoning.py`).

Synthesizes findings from all prior spatial/road barrier studies into a Gold-blind, leak-free,
scale-invariant, and monotone-constrained geographic learning module:

1. `FastPurifiedCorridorIndex`:
   - 3D grade-separation filtering: removes underground road/rail tunnels (`tunnel=True`) and
     urban rail transit (`地铁/轻轨/有轨电车/云巴/磁浮/APM/N号线`) unless cited as a policy boundary.
   - Local waterway bridge permeability: splits rivers into `120 m` reaches and discounts each reach
     by proximity to surface-road bridge crossings (`phi in [0.20, 1.00]`).
   - Parallel corridor deduplication: merges same-name ways AND unnamed parallel dual-carriageway
     segments within `48 m` (`|cos(theta)| >= 0.78`) into a single `corridor_id` so multi-lane
     arterials/ramps are never double-counted; ignores unmentioned `local` alleys.
   - Policy-salient boundary grounding (`extract_policy_salient_dividers`) and three nested planar
     superblock enclosures (`Cell_Pol`, `Cell_Macro`, `Cell_Meso`).

2. `build_district_geotopo_bundle` & `extract_geotopo14_features`:
   - Matched `plain` vs `topo` direct and Delaunay+kNN geodesic distances over public estates,
     cross-group-isolated policy exemplars (`q_grp != unit_grp`), and trilaterated campuses.
   - Compact `14D` dimensionless, eligibility-masked (`exc_sets` + `ood_flags`), local-coverage-gated
     (`g_ref(q)` preventing sparse-exemplar OOD drift in rural/mountainous districts), strictly
     monotone (`+1` on all 14 columns) feature block with exact per-seed school-censoring support.

3. `compute_stage2_geotopo_arena_features` & `fit_geotopo_sa_set_tree_3seeds`:
   - Stage-2 same-side spatial neighbor consensus weighted by true estate-pair (`q <-> u`) barrier
     and superblock separation (`qu_sep_csr`), eliminating `valid_camp == False` bias.
   - Source-only model selection (`quick_unk_val_jaccard`) restricted to policy-unlocked unknown
     source validation queries (`va_idx & ~rk_or_ref`).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist
import shapely
import torch

from .custom_set_tree import (
    CoupledSetBoundaryNewtonObjective,
    DUAL6_GEO_COLS,
    _predict_coupled_booster,
    _require_tree_deps,
    build_verified_monotone_constraints,
)
from .policy_clause_parser import extract_policy_dividers_clean
from .policy_road_resolver import LOCAL_NEIGHBOR_RADIUS_M
from .road_feature_tree import replay_reference_dropout
from .set_tabm import quick_val_jaccard
from .spatial_barrier import (
    EXPRESS_PAT,
    SUBWAY_PAT,
    _assign_enclosure_ids,
    _extract_atomic_crossing_xy,
    recover_exact_campus_xy_from_pack,
)

CAMPUS_BARRIER_RADIUS_M: float = 6500.0
SUPERBLOCK_MESO_PENALTY_M: float = 80.0
SUPERBLOCK_MACRO_PENALTY_M: float = 110.0
SUPERBLOCK_POL_PENALTY_M: float = 150.0

try:
    from catboost import CatBoostClassifier, Pool
    import lightgbm as lgb
    import xgboost as xgb
except ImportError:  # pragma: no cover
    CatBoostClassifier = None  # type: ignore[assignment,misc]
    Pool = None  # type: ignore[assignment,misc]
    lgb = None  # type: ignore[assignment]
    xgb = None  # type: ignore[assignment]

MONO_GEOTOPO14: list[int] = [1] * 14


def _split_long_linestring(xy: np.ndarray, max_seg_m: float = 120.0) -> list[np.ndarray]:
    """Split long polylines into ~`max_seg_m` reaches so bridge permeability is spatially local."""
    diffs = np.diff(xy, axis=0)
    tot = float(np.linalg.norm(diffs, axis=1).sum())
    if tot <= max_seg_m or len(xy) < 2:
        return [xy]
    g = shapely.LineString(xy)
    n_parts = max(2, int(np.ceil(tot / max_seg_m)))
    pts = shapely.line_interpolate_point(g, np.linspace(0.0, tot, n_parts + 1))
    coords = shapely.get_coordinates(pts)
    return [coords[i : i + 2] for i in range(n_parts)]


class FastPurifiedCorridorIndex:
    """Vectorized 3D-purified, bridge-aware, parallel-corridor-deduplicated spatial barrier index."""

    def __init__(self, ways: list[dict[str, Any]], policy_divider_counts: dict[str, int] | None = None) -> None:
        div_counts = policy_divider_counts or {}
        bridge_road_geoms: list[shapely.Geometry] = []
        surface_road_geoms: list[shapely.Geometry] = []
        river_raw: list[tuple[str, np.ndarray]] = []
        for w in ways:
            if bool(w.get("tunnel", False)):
                continue
            cls = str(w.get("cls", ""))
            nm = str(w.get("name") or "").strip()
            is_bridge = bool(w.get("bridge", False))
            xy = np.asarray(w["xy"], dtype=np.float64)
            if len(xy) < 2:
                continue
            if cls in ("major", "secondary", "tertiary", "local"):
                if cls == "major" and EXPRESS_PAT.search(nm):
                    continue
                g_rd = shapely.LineString(xy)
                if is_bridge:
                    bridge_road_geoms.append(g_rd)
                else:
                    surface_road_geoms.append(g_rd)
            elif cls == "river":
                river_raw.append((nm, xy))

        bridge_kdtree: cKDTree | None = None
        n_bridges = 0
        if river_raw and (bridge_road_geoms or surface_road_geoms):
            rv_geoms = np.asarray([shapely.LineString(xy) for _, xy in river_raw], dtype=object)
            bxy_parts: list[np.ndarray] = []
            for rd_list, pred in ((bridge_road_geoms, "intersects"), (surface_road_geoms, "crosses")):
                if not rd_list:
                    continue
                rd_arr = np.asarray(rd_list, dtype=object)
                rd_tree = shapely.STRtree(rd_list)
                ri, rdi = rd_tree.query(rv_geoms, predicate=pred)
                if len(ri) > 0:
                    inter = shapely.intersection(rv_geoms[ri], rd_arr[rdi])
                    pts_xy, _ = _extract_atomic_crossing_xy(inter)
                    if len(pts_xy) > 0:
                        bxy_parts.append(pts_xy)
            if bxy_parts:
                bxy = np.unique(np.round(np.vstack(bxy_parts), 3), axis=0)
                bridge_kdtree = cKDTree(bxy)
                n_bridges = int(len(bxy))

        geoms: list[shapely.Geometry] = []
        costs: list[float] = []
        named_keys: list[tuple[str, str] | None] = []
        unnamed_meta: list[tuple[int, str, float, float]] = []
        pol_lines: list[shapely.Geometry] = []
        macro_lines: list[shapely.Geometry] = []
        meso_lines: list[shapely.Geometry] = []

        for w in ways:
            cls = str(w.get("cls", ""))
            nm = str(w.get("name") or "").strip()
            is_tunnel = bool(w.get("tunnel", False))
            is_bridge = bool(w.get("bridge", False))
            xy = np.asarray(w["xy"], dtype=np.float64)
            if len(xy) < 2:
                continue
            cite_cnt = int(div_counts.get(nm, 0)) if not is_tunnel else 0
            s_pol = min(1.0, float(np.log1p(cite_cnt) / np.log(6.0))) if cite_cnt > 0 else 0.0

            if cls == "rail":
                if is_tunnel or (SUBWAY_PAT.search(nm) and cite_cnt == 0):
                    continue
                g = shapely.LineString(xy)
                if is_bridge:
                    # Elevated national rail / HSR viaduct: ground streets pass underneath;
                    # never slice `macro_lines`/`meso_lines`, exempt physical dead-wall penalty.
                    if cite_cnt > 0:
                        c = 240.0 * s_pol
                        pol_lines.append(g)
                        self._add_seg(geoms, costs, named_keys, unnamed_meta, g, xy, "rail", nm, c)
                    continue
                c = 420.0 + 240.0 * s_pol
                pol_lines.append(g)
                macro_lines.append(g)
                meso_lines.append(g)
                self._add_seg(geoms, costs, named_keys, unnamed_meta, g, xy, "rail", nm, c)
            elif is_tunnel:
                continue
            elif cls == "river":
                g_full = shapely.LineString(xy)
                pol_lines.append(g_full)
                macro_lines.append(g_full)
                meso_lines.append(g_full)
                for sub_idx, sub_xy in enumerate(_split_long_linestring(xy, max_seg_m=120.0)):
                    g_sub = shapely.LineString(sub_xy)
                    phi = 1.0
                    if bridge_kdtree is not None:
                        d_br, _ = bridge_kdtree.query(sub_xy.mean(axis=0))
                        phi = float(np.clip(0.20 + 0.80 * (1.0 - np.exp(-d_br / 180.0)), 0.20, 1.0))
                    c = 450.0 * phi + 240.0 * s_pol
                    r_nm = nm if nm else f"_riv_{len(geoms)}_{sub_idx}"
                    self._add_seg(geoms, costs, named_keys, unnamed_meta, g_sub, sub_xy, "river", r_nm, c)
            elif cls == "major":
                g = shapely.LineString(xy)
                is_exp = bool(EXPRESS_PAT.search(nm))
                c = (480.0 if is_exp else 300.0) + 260.0 * s_pol
                meso_lines.append(g)
                if is_exp or cite_cnt > 0:
                    macro_lines.append(g)
                if cite_cnt > 0:
                    pol_lines.append(g)
                self._add_seg(geoms, costs, named_keys, unnamed_meta, g, xy, "major", nm, c)
            elif cls == "secondary":
                g = shapely.LineString(xy)
                c = 140.0 + 240.0 * s_pol
                if cite_cnt > 0:
                    pol_lines.append(g)
                    macro_lines.append(g)
                    meso_lines.append(g)
                self._add_seg(geoms, costs, named_keys, unnamed_meta, g, xy, "secondary", nm, c)
            elif cls == "tertiary":
                g = shapely.LineString(xy)
                c = 50.0 + 220.0 * s_pol
                if cite_cnt > 0:
                    pol_lines.append(g)
                    macro_lines.append(g)
                    meso_lines.append(g)
                self._add_seg(geoms, costs, named_keys, unnamed_meta, g, xy, "tertiary", nm, c)
            elif cls == "local" and cite_cnt > 0:
                g = shapely.LineString(xy)
                c = 35.0 + 220.0 * s_pol
                pol_lines.append(g)
                macro_lines.append(g)
                meso_lines.append(g)
                self._add_seg(geoms, costs, named_keys, unnamed_meta, g, xy, "local", nm, c)

        n_g = len(geoms)
        corridor_id = np.full(n_g, -1, dtype=np.int32)
        key_map: dict[tuple[str, str], int] = {}
        next_cid = 0
        for i, nk in enumerate(named_keys):
            if nk is not None:
                cid = key_map.setdefault(nk, next_cid)
                if cid == next_cid:
                    next_cid += 1
                corridor_id[i] = cid

        if unnamed_meta:
            m_u = len(unnamed_meta)
            u_idx = np.array([x[0] for x in unnamed_meta], dtype=np.int32)
            u_cls = [x[1] for x in unnamed_meta]
            u_dir = np.array([[x[2], x[3]] for x in unnamed_meta], dtype=np.float64)
            u_bufs = [shapely.buffer(geoms[idx], 24.0) for idx in u_idx]
            btree = shapely.STRtree(u_bufs)
            bi, bj = btree.query(u_bufs, predicate="intersects")
            mask = bi < bj
            bi, bj = bi[mask], bj[mask]
            if len(bi) > 0:
                same_c = np.array([u_cls[a] == u_cls[b] for a, b in zip(bi, bj)], dtype=bool)
                par = np.abs(np.sum(u_dir[bi] * u_dir[bj], axis=1)) >= 0.78
                keep = same_c & par
                bi, bj = bi[keep], bj[keep]
            if len(bi) > 0:
                adj = csr_matrix(
                    (np.ones(len(bi) * 2, dtype=np.int8), (np.r_[bi, bj], np.r_[bj, bi])),
                    shape=(m_u, m_u),
                )
                n_cc, cc = connected_components(adj, directed=False)
                corridor_id[u_idx] = next_cid + cc
                next_cid += int(n_cc)
            else:
                corridor_id[u_idx] = next_cid + np.arange(m_u, dtype=np.int32)
                next_cid += m_u

        self.tree = shapely.STRtree(geoms) if geoms else None
        self.corridor_id = corridor_id
        self.costs = np.asarray(costs, dtype=np.float32)
        self.pol_lines = pol_lines
        self.macro_lines = macro_lines
        self.meso_lines = meso_lines
        self.n_bridges = n_bridges
        self.n_corridors = int(next_cid)
        self.n_segments = n_g

    @staticmethod
    def _add_seg(
        geoms: list[shapely.Geometry],
        costs: list[float],
        named_keys: list[tuple[str, str] | None],
        unnamed_meta: list[tuple[int, str, float, float]],
        g: shapely.Geometry,
        xy: np.ndarray,
        cls: str,
        nm: str,
        cost: float,
    ) -> None:
        idx = len(geoms)
        geoms.append(g)
        costs.append(float(cost))
        if nm and not nm.isdigit():
            named_keys.append((cls, nm))
        else:
            named_keys.append(None)
            dv = xy[-1] - xy[0]
            dn = float(np.linalg.norm(dv))
            ux, uy = (float(dv[0] / dn), float(dv[1] / dn)) if dn > 1e-6 else (1.0, 0.0)
            unnamed_meta.append((idx, cls, ux, uy))

    def penalty(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compute corridor-deduplicated barrier cost (in equivalent metres) for segment pairs `(a, b)`."""
        n = len(a)
        pen = np.zeros(n, dtype=np.float32)
        if n == 0 or self.tree is None:
            return pen
        for lo in range(0, n, 8192):
            hi = min(lo + 8192, n)
            lines = shapely.linestrings(np.stack([a[lo:hi], b[lo:hi]], axis=1))
            qi, wi = self.tree.query(lines, predicate="intersects")
            if len(qi) == 0:
                continue
            cid = self.corridor_id[wi]
            c_val = self.costs[wi]
            order = np.lexsort((-c_val, cid, qi))
            qi_s, cid_s, c_s = qi[order], cid[order], c_val[order]
            keep = np.ones(len(qi_s), dtype=bool)
            keep[1:] = (qi_s[1:] != qi_s[:-1]) | (cid_s[1:] != cid_s[:-1])
            np.add.at(pen, qi_s[keep] + lo, c_s[keep])
        return pen


def _continue_far_barrier_penalty_monotone(
    xy: np.ndarray,
    anchors_sub: np.ndarray,
    straight_sub: np.ndarray,
    elig_sub: np.ndarray,
    pen_sub_mat: np.ndarray,
    p_idx: FastPurifiedCorridorIndex,
    radius_m: float,
    *,
    min_floor_m: float = 900.0,
    n_sectors: int = 16,
) -> None:
    """Populate `pen_sub_mat` for `straight_sub > radius_m` monotonically from azimuthal boundary probes & near-sector maxima."""
    nq, na = straight_sub.shape
    if nq == 0 or na == 0:
        return
    r_lim = float(radius_m)
    far_mask = elig_sub & (straight_sub > r_lim)
    if not np.any(far_mask):
        return

    sec_w = (2.0 * np.pi) / float(n_sectors)
    sector_near_max = np.zeros((nq, n_sectors), dtype=np.float32)
    near_mask = elig_sub & (straight_sub > 1e-3) & (straight_sub <= r_lim)
    qn, an = np.nonzero(near_mask)
    if len(qn) > 0:
        ang_n = np.arctan2(anchors_sub[an, 1] - xy[qn, 1], anchors_sub[an, 0] - xy[qn, 0])
        sec_n = np.clip(np.floor((ang_n + np.pi) / sec_w).astype(np.int32), 0, n_sectors - 1)
        np.maximum.at(sector_near_max, (qn, sec_n), pen_sub_mat[qn, an])

    active_q = np.flatnonzero(np.any(far_mask, axis=1))
    ang_centers = np.linspace(-np.pi, np.pi, n_sectors, endpoint=False) + 0.5 * sec_w
    unit_dirs = np.stack([np.cos(ang_centers), np.sin(ang_centers)], axis=1)
    q_rep = np.repeat(xy[active_q], n_sectors, axis=0)
    b_rep = q_rep + r_lim * np.tile(unit_dirs, (len(active_q), 1))
    ray_pen = p_idx.penalty(q_rep, b_rep).reshape(len(active_q), n_sectors)
    ray_env = np.maximum(
        ray_pen,
        0.5 * (np.roll(ray_pen, 1, axis=1) + np.roll(ray_pen, -1, axis=1)),
    )
    sector_base_act = np.maximum(
        float(min_floor_m),
        np.maximum(ray_env, sector_near_max[active_q]),
    )
    q_to_act = np.full(nq, -1, dtype=np.int32)
    q_to_act[active_q] = np.arange(len(active_q), dtype=np.int32)

    qf, af = np.nonzero(far_mask)
    ang_f = np.arctan2(anchors_sub[af, 1] - xy[qf, 1], anchors_sub[af, 0] - xy[qf, 0])
    sec_f = np.clip(np.floor((ang_f + np.pi) / sec_w).astype(np.int32), 0, n_sectors - 1)
    base_f = sector_base_act[q_to_act[qf], sec_f]
    excess_m = np.maximum(straight_sub[qf, af] - r_lim, 0.0)
    slope_f = np.maximum(0.18, 0.25 * base_f / max(r_lim, 1.0))
    pen_sub_mat[qf, af] = (base_f + slope_f * excess_m).astype(np.float32)


def build_district_geotopo_bundle(
    pk: dict[str, Any],
    ways_all: list[dict[str, Any]],
    city_wtree: shapely.STRtree,
    pol_texts: list[str],
    *,
    alias_to_main: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Build matched `plain`/`topo` direct & geodesic distances, superblocks, and `qu_sep_csr` for one district."""
    t0 = time.monotonic()
    xy = np.asarray(pk["coords"], dtype=np.float64)
    camp_xy = recover_exact_campus_xy_from_pack(pk)
    valid_c = np.asarray(pk["valid_camp"], dtype=bool)
    refs_xy = np.asarray(pk["unit_xy"], dtype=np.float64)
    unit_mat = np.asarray(pk["unit_mat"], dtype=np.float32)
    unit_grp = np.asarray(pk["unit_grp"])
    q_grp = np.asarray(pk["groups"])

    nq = len(xy)
    nr = len(refs_xy)
    nc = int(valid_c.sum())
    s_len = len(valid_c)

    xy_min, xy_max = xy.min(axis=0), xy.max(axis=0)
    if nc > 0:
        c_in_box = (
            valid_c
            & (camp_xy[:, 0] >= xy_min[0] - 4500.0)
            & (camp_xy[:, 0] <= xy_max[0] + 4500.0)
            & (camp_xy[:, 1] >= xy_min[1] - 4500.0)
            & (camp_xy[:, 1] <= xy_max[1] + 4500.0)
        )
        core_pts = np.vstack([xy, camp_xy[c_in_box]]) if c_in_box.any() else xy
    else:
        core_pts = xy
    clip_box = shapely.box(*(core_pts.min(axis=0) - 2200.0), *(core_pts.max(axis=0) + 2200.0))
    hit_w = np.unique(city_wtree.query(clip_box, predicate="intersects"))
    ways = [ways_all[int(i)] for i in hit_w]
    osm_names = {str(w.get("name") or "").strip() for w in ways if w.get("name")}
    pol_counts = extract_policy_dividers_clean(pol_texts, osm_names, alias_to_main=alias_to_main) if pol_texts else {}
    p_idx = FastPurifiedCorridorIndex(ways, pol_counts)

    anchors = np.vstack([refs_xy, camp_xy[valid_c]]) if (nr + nc) > 0 else np.zeros((0, 2), dtype=np.float64)
    all_pts = np.vstack([xy, anchors]) if len(anchors) > 0 else xy
    bbox = shapely.box(*(core_pts.min(axis=0) - 500.0), *(core_pts.max(axis=0) + 500.0))
    cmeso = _assign_enclosure_ids(all_pts, p_idx.meso_lines, bbox)
    cmacro = _assign_enclosure_ids(all_pts, p_idx.macro_lines, bbox)
    cpol = _assign_enclosure_ids(all_pts, p_idx.pol_lines, bbox)

    cmeso_q, cmeso_a = cmeso[:nq], cmeso[nq:]
    cmacro_q, cmacro_a = cmacro[:nq], cmacro[nq:]
    cpol_q, cpol_a = cpol[:nq], cpol[nq:]

    straight = cdist(xy, anchors).astype(np.float32)
    elig_qa = np.ones((nq, len(anchors)), dtype=bool)
    if nr > 0:
        elig_qa[:, :nr] = (q_grp[:, None] != unit_grp[None, :]) & (unit_mat.sum(axis=1)[None, :] > 0)

    check_mask = np.zeros_like(elig_qa)
    if nc > 0:
        check_mask[:, nr:] = elig_qa[:, nr:] & (straight[:, nr:] > 1e-3) & (straight[:, nr:] <= CAMPUS_BARRIER_RADIUS_M)
    if nr > 0:
        check_mask[:, :nr] = elig_qa[:, :nr] & (straight[:, :nr] > 1e-3) & (straight[:, :nr] <= float(LOCAL_NEIGHBOR_RADIUS_M))

    qi, ai = np.nonzero(check_mask)
    pen_sub = p_idx.penalty(xy[qi], anchors[ai]) if len(qi) > 0 else np.zeros(0, dtype=np.float32)
    pen_mat = np.where(check_mask, 0.0, 900.0).astype(np.float32)
    if len(qi) > 0:
        pen_mat[qi, ai] = pen_sub
    if nr > 0:
        _continue_far_barrier_penalty_monotone(
            xy,
            anchors[:nr],
            straight[:, :nr],
            elig_qa[:, :nr],
            pen_mat[:, :nr],
            p_idx,
            float(LOCAL_NEIGHBOR_RADIUS_M),
            min_floor_m=900.0,
        )
    if nc > 0:
        _continue_far_barrier_penalty_monotone(
            xy,
            anchors[nr:],
            straight[:, nr:],
            elig_qa[:, nr:],
            pen_mat[:, nr:],
            p_idx,
            float(CAMPUS_BARRIER_RADIUS_M),
            min_floor_m=900.0,
        )
    pen_mat[straight <= 1e-3] = 0.0

    diff_meso = (cmeso_q[:, None] != cmeso_a[None, :]).astype(np.float32)
    diff_macro = (cmacro_q[:, None] != cmacro_a[None, :]).astype(np.float32)
    diff_pol = (cpol_q[:, None] != cpol_a[None, :]).astype(np.float32)

    direct_plain = np.where(elig_qa, straight, np.inf).astype(np.float32)
    direct_topo = np.where(
        elig_qa,
        straight
        + pen_mat
        + SUPERBLOCK_MESO_PENALTY_M * diff_meso
        + SUPERBLOCK_MACRO_PENALTY_M * diff_macro
        + SUPERBLOCK_POL_PENALTY_M * diff_pol,
        np.inf,
    ).astype(np.float32)

    # Delaunay + k=12 spatial graph
    pts, inv = np.unique(all_pts, axis=0, return_inverse=True)
    n_u = len(pts)
    _, js = cKDTree(pts).query(pts, k=min(13, n_u))
    ii_k = np.repeat(np.arange(n_u), js.shape[1] - 1)
    jj_k = js[:, 1:].ravel()
    el = [np.stack([ii_k, jj_k], axis=1)]
    if n_u >= 4:
        try:
            tri = Delaunay(pts).simplices
            ed = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
            dd = np.linalg.norm(pts[ed[:, 0]] - pts[ed[:, 1]], axis=1)
            el.append(ed[dd <= 3500.0])
        except Exception:
            pass
    pairs = np.unique(np.sort(np.vstack(el), axis=1), axis=0)
    ii, jj = pairs[:, 0], pairs[:, 1]
    keep = ii != jj
    ii, jj = ii[keep], jj[keep]
    elen = np.linalg.norm(pts[ii] - pts[jj], axis=1).astype(np.float32)
    epen = p_idx.penalty(pts[ii], pts[jj])

    first_occ = np.zeros(n_u, dtype=np.int32)
    first_occ[inv] = np.arange(len(all_pts), dtype=np.int32)
    emeso = (cmeso[first_occ[ii]] != cmeso[first_occ[jj]]).astype(np.float32)
    emacro = (cmacro[first_occ[ii]] != cmacro[first_occ[jj]]).astype(np.float32)
    epol = (cpol[first_occ[ii]] != cpol[first_occ[jj]]).astype(np.float32)
    etopo = elen + epen + 60.0 * emeso + 80.0 * emacro + 100.0 * epol

    row, col = np.r_[ii, jj], np.r_[jj, ii]
    gp = csr_matrix((np.r_[elen, elen], (row, col)), shape=(n_u, n_u))
    gt = csr_matrix((np.r_[etopo, etopo], (row, col)), shape=(n_u, n_u))

    if nc > 0:
        c_nodes = inv[nq + nr :]
        uniq_cn, cn_inv = np.unique(c_nodes, return_inverse=True)
        gp_c = dijkstra(gp, directed=False, indices=uniq_cn)[cn_inv][:, inv[:nq]].T
        gt_c = dijkstra(gt, directed=False, indices=uniq_cn)[cn_inv][:, inv[:nq]].T
    else:
        gp_c = np.zeros((nq, 0), dtype=np.float64)
        gt_c = np.zeros((nq, 0), dtype=np.float64)

    if nr > 0:
        q_nodes = inv[:nq]
        uniq_qn, qn_inv = np.unique(q_nodes, return_inverse=True)
        gp_r = dijkstra(gp, directed=False, indices=uniq_qn, limit=3200.0)[qn_inv][:, inv[nq : nq + nr]]
        gt_r = dijkstra(gt, directed=False, indices=uniq_qn, limit=4800.0)[qn_inv][:, inv[nq : nq + nr]]
    else:
        gp_r = np.zeros((nq, 0), dtype=np.float64)
        gt_r = np.zeros((nq, 0), dtype=np.float64)

    graph_plain = np.where(elig_qa, np.hstack([gp_r, gp_c]), np.inf).astype(np.float32)
    graph_topo = np.where(elig_qa, np.hstack([gt_r, gt_c]), np.inf).astype(np.float32)

    # Estate-Estate (`q <-> u`, d <= 650m) pairwise separation for Stage-2 Same-Side Neighbor Consensus
    q_tree = cKDTree(xy)
    qu_pairs = q_tree.query_pairs(r=650.0, output_type="ndarray")
    if len(qu_pairs) > 0:
        qu_i, qu_j = qu_pairs[:, 0], qu_pairs[:, 1]
        qu_pen = p_idx.penalty(xy[qu_i], xy[qu_j])
        qu_sep = (
            np.tanh(qu_pen / 600.0)
            + (
                (cmeso_q[qu_i] != cmeso_q[qu_j]).astype(np.float32)
                + (cmacro_q[qu_i] != cmacro_q[qu_j]).astype(np.float32)
                + (cpol_q[qu_i] != cpol_q[qu_j]).astype(np.float32)
            )
            / 3.0
        ).astype(np.float32)
        qu_sep_csr = csr_matrix(
            (np.r_[qu_sep, qu_sep], (np.r_[qu_i, qu_j], np.r_[qu_j, qu_i])),
            shape=(nq, nq),
        )
    else:
        qu_sep_csr = csr_matrix((nq, nq), dtype=np.float32)

    same_score_c = np.zeros((nq, s_len), dtype=np.float32)
    if nc > 0:
        same_score_c[:, valid_c] = (
            (1.0 - diff_pol[:, nr:])
            + (1.0 - diff_macro[:, nr:])
            + (1.0 - diff_meso[:, nr:])
        ) / 3.0
    same_score_r = (
        (
            (
                (1.0 - diff_pol[:, :nr])
                + (1.0 - diff_macro[:, :nr])
                + (1.0 - diff_meso[:, :nr])
            )
            / 3.0
        ).astype(np.float32)
        if nr > 0
        else np.zeros((nq, 0), dtype=np.float32)
    )

    # Pre-cache per-school nearest exemplar distances so `extract_geotopo14_features` is O(N*S) instantaneous!
    d1_dp_base = np.full((nq, s_len), np.inf, dtype=np.float32)
    d1_dt_base = np.full((nq, s_len), np.inf, dtype=np.float32)
    d1_gp_base = np.full((nq, s_len), np.inf, dtype=np.float32)
    d1_gt_base = np.full((nq, s_len), np.inf, dtype=np.float32)
    sc_r_best_base = np.zeros((nq, s_len), dtype=np.float32)

    if nr > 0:
        active_r = unit_mat.sum(axis=1) > 0
        if np.any(active_r):
            dp_r = np.where(active_r[None, :], direct_plain[:, :nr], np.inf)
            dt_r = np.where(active_r[None, :], direct_topo[:, :nr], np.inf)
            gp_r = np.where(active_r[None, :], graph_plain[:, :nr], np.inf)
            gt_r = np.where(active_r[None, :], graph_topo[:, :nr], np.inf)
            gp_r = np.where(np.isfinite(gp_r), gp_r, np.where(np.isfinite(dp_r), dp_r * 1.25, np.inf))
            gt_r = np.where(np.isfinite(gt_r), gt_r, np.where(np.isfinite(dt_r), dt_r * 1.25, np.inf))

            for s in range(s_len):
                ms = unit_mat[:, s] > 0
                if np.any(ms):
                    d1_dp_base[:, s] = np.min(dp_r[:, ms], axis=1).astype(np.float32)
                    d1_dt_base[:, s] = np.min(dt_r[:, ms], axis=1).astype(np.float32)
                    d1_gp_base[:, s] = np.min(gp_r[:, ms], axis=1).astype(np.float32)
                    d1_gt_base[:, s] = np.min(gt_r[:, ms], axis=1).astype(np.float32)
                    w_prox_r = np.where(np.isfinite(dp_r[:, ms]), np.exp(-np.minimum(dp_r[:, ms] / 600.0, 50.0)), 0.0)
                    sc_r_best_base[:, s] = np.max(w_prox_r * same_score_r[:, ms], axis=1).astype(np.float32)

    return {
        "direct_plain": direct_plain,
        "direct_topo": direct_topo,
        "graph_plain": graph_plain,
        "graph_topo": graph_topo,
        "same_score_c": same_score_c,
        "d1_dp_base": d1_dp_base,
        "d1_dt_base": d1_dt_base,
        "d1_gp_base": d1_gp_base,
        "d1_gt_base": d1_gt_base,
        "sc_r_best_base": sc_r_best_base,
        "valid_c": valid_c,
        "nr": nr,
        "nc": nc,
        "s_len": s_len,
        "qu_sep_csr": qu_sep_csr,
        "corridor_index": p_idx,
        "clipped_ways": ways,
        "pol_counts": pol_counts,
        "cmeso_q": cmeso_q,
        "cmacro_q": cmacro_q,
        "cpol_q": cpol_q,
        "cmeso_c": cmeso_a[nr:],
        "cmacro_c": cmacro_a[nr:],
        "cpol_c": cpol_a[nr:],
        "pen_qr": pen_mat[:, :nr],
        "audit": {
            "sites": nq,
            "exemplars": nr,
            "valid_campuses": nc,
            "clipped_ways": len(ways),
            "purified_segments": p_idx.n_segments,
            "dedup_corridors": p_idx.n_corridors,
            "detected_bridges": p_idx.n_bridges,
            "policy_dividers": len(pol_counts),
            "policy_divider_names": sorted(pol_counts.keys()),
            "graph_vertices": n_u,
            "graph_edges": int(len(ii)),
            "neighbor_pairs_650m": int(len(qu_pairs)),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        },
    }


def extract_geotopo14_features(
    bundle: dict[str, Any],
    pk: dict[str, Any],
    neural_d: dict[str, Any],
    *,
    use_roads: bool = True,
    dropped_schools: np.ndarray | None = None,
) -> np.ndarray:
    """Compute dimensionless, eligibility-masked, monotone (`+1`) `14D GeoTopo` features `(N, S, 14)`."""
    nr = int(bundle["nr"])
    nc = int(bundle["nc"])
    s_len = int(bundle["s_len"])
    valid_c = bundle["valid_c"]
    nq = int(bundle["direct_plain"].shape[0])

    not_forb = neural_d["h_self"][:, :, -1] > 0.05
    not_carved = neural_d["ood_flags"][:, :, 3] < 0.85
    elig_s = (not_forb & not_carved).copy()
    for q in range(nq):
        for s_ex in pk["exc_sets"][q]:
            if 0 <= s_ex < s_len:
                elig_s[q, s_ex] = False
    too_few = elig_s.sum(axis=1, keepdims=True) < 2
    elig_s = np.where(too_few, True, elig_s)

    s_ar = np.arange(s_len)[None, :]

    # --- PART A: Campus 8D (only among valid_c & elig_s; missing campuses get 0.0) ---
    elig_c = elig_s & valid_c[None, :]
    dp_c = np.full((nq, s_len), np.inf, dtype=np.float64)
    dt_c = np.full((nq, s_len), np.inf, dtype=np.float64)
    gp_c = np.full((nq, s_len), np.inf, dtype=np.float64)
    gt_c = np.full((nq, s_len), np.inf, dtype=np.float64)

    if nc > 0:
        dp_c[:, valid_c] = bundle["direct_plain"][:, nr:]
        dt_c[:, valid_c] = bundle["direct_topo"][:, nr:] if use_roads else bundle["direct_plain"][:, nr:]
        gp_c[:, valid_c] = np.where(
            np.isfinite(bundle["graph_plain"][:, nr:]),
            bundle["graph_plain"][:, nr:],
            bundle["direct_plain"][:, nr:] * 1.25,
        )
        gt_src = bundle["graph_topo"][:, nr:] if use_roads else bundle["graph_plain"][:, nr:]
        gt_c[:, valid_c] = np.where(np.isfinite(gt_src), gt_src, dt_c[:, valid_c] * 1.25)

    dp_el = np.where(elig_c, dp_c, 1e7)
    dt_el = np.where(elig_c, dt_c, 1e7)
    gp_el = np.where(elig_c, gp_c, 1e7)
    gt_el = np.where(elig_c, gt_c, 1e7)
    comb_p = 0.5 * dp_el + 0.5 * gp_el
    comb_t = 0.5 * dt_el + 0.5 * gt_el

    min_dp = np.minimum(np.min(dp_el, axis=1, keepdims=True), 50000.0)
    min_dt = np.minimum(np.min(dt_el, axis=1, keepdims=True), 50000.0)
    min_gp = np.minimum(np.min(gp_el, axis=1, keepdims=True), 50000.0)
    min_gt = np.minimum(np.min(gt_el, axis=1, keepdims=True), 50000.0)
    min_ct = np.minimum(np.min(comb_t, axis=1, keepdims=True), 50000.0)

    has_2c = (elig_c.sum(axis=1, keepdims=True) >= 2).astype(np.float64)
    prox_gate_c = np.exp(-min_dp / 2500.0) * has_2c

    if use_roads and nc > 0:
        sc_el = np.where(elig_c, bundle["same_score_c"], -2.0)
        ord_sc = np.argsort(-sc_el, axis=1)
        i0_sc = ord_sc[:, 0:1]
        v0_sc = np.take_along_axis(sc_el, i0_sc, axis=1)
        v1_sc = np.take_along_axis(sc_el, ord_sc[:, 1:2], axis=1) if s_len >= 2 else v0_sc
        r1_sc = np.where(s_ar == i0_sc, v1_sc, v0_sc)
        r1_sc = np.where(r1_sc < -1.0, 0.0, r1_sc)
        f0_same_adv = np.where(elig_c, (bundle["same_score_c"] - r1_sc) * prox_gate_c, 0.0)
    else:
        f0_same_adv = np.zeros((nq, s_len), dtype=np.float64)

    lr_dp = np.log((np.minimum(dp_el, 5e4) + 120.0) / (min_dp + 120.0))
    lr_dt = np.log((np.minimum(dt_el, 5e4) + 120.0) / (min_dt + 120.0))
    f1_dir_lr_diff = np.where(elig_c, np.clip(lr_dp - lr_dt, -2.5, 2.5) * has_2c, 0.0)

    lr_gp = np.log((np.minimum(gp_el, 5e4) + 120.0) / (min_gp + 120.0))
    lr_gt = np.log((np.minimum(gt_el, 5e4) + 120.0) / (min_gt + 120.0))
    f2_grp_lr_diff = np.where(elig_c, np.clip(lr_gp - lr_gt, -2.5, 2.5) * has_2c, 0.0)

    ord_ct = np.argsort(comb_t, axis=1)
    c0 = np.take_along_axis(comb_t, ord_ct[:, 0:1], axis=1)
    c1 = np.take_along_axis(comb_t, ord_ct[:, 1:2], axis=1) if s_len >= 2 else c0
    c2 = np.take_along_axis(comb_t, ord_ct[:, 2:3], axis=1) if s_len >= 3 else c1
    r1_ct = np.where(s_ar == ord_ct[:, 0:1], c1, c0)
    r2_ct = np.where((s_ar == ord_ct[:, 0:1]) | (s_ar == ord_ct[:, 1:2]), c2, c1)
    scale_ct = min_ct + 600.0
    f3_margin1 = np.where(elig_c, np.clip((r1_ct - comb_t) / scale_ct, -2.0, 2.0) * has_2c, 0.0)
    f4_margin2 = np.where(elig_c, np.clip((r2_ct - comb_t) / scale_ct, -2.0, 2.0) * has_2c, 0.0)

    bw_cp = np.maximum(600.0, min_dp)
    bw_ct = np.maximum(600.0, min_ct)
    kp_c = np.where(elig_c, np.exp(-np.minimum((comb_p - np.min(comb_p, axis=1, keepdims=True)) / bw_cp, 60.0)), 0.0)
    kt_c = np.where(elig_c, np.exp(-np.minimum((comb_t - min_ct) / bw_ct, 60.0)), 0.0)
    shp_c = kp_c / np.maximum(kp_c.sum(axis=1, keepdims=True), 1e-12)
    sht_c = kt_c / np.maximum(kt_c.sum(axis=1, keepdims=True), 1e-12)
    f5_share_diff = np.where(elig_c, (sht_c - shp_c) * has_2c, 0.0)

    f6_pur_prox = np.where(elig_c, np.exp(-np.minimum(dt_el, 5e4) / 600.0), 0.0)

    if use_roads and nc > 0:
        det_raw = np.maximum(np.minimum(gt_c, 1e6) - np.minimum(dp_c, 1e6), 0.0)
        det = np.where(elig_c, det_raw, 1e7)
        ord_d = np.argsort(det, axis=1)
        dv0 = np.take_along_axis(det, ord_d[:, 0:1], axis=1)
        dv1 = np.take_along_axis(det, ord_d[:, 1:2], axis=1) if s_len >= 2 else dv0
        rd1 = np.where(s_ar == ord_d[:, 0:1], dv1, dv0)
        f7_det_adv = np.where(elig_c & (rd1 < 5e6), np.tanh((rd1 - det) / 600.0) * prox_gate_c, 0.0)
    else:
        f7_det_adv = np.zeros((nq, s_len), dtype=np.float64)

    # --- PART B: Exemplar (`Refs`) Confidence-Gated 6D (fast cached O(N*S)) ---
    f8_r_dir_sh = np.zeros((nq, s_len), dtype=np.float64)
    f9_r_grp_sh = np.zeros((nq, s_len), dtype=np.float64)
    f10_r_dir_diff = np.zeros((nq, s_len), dtype=np.float64)
    f11_r_grp_diff = np.zeros((nq, s_len), dtype=np.float64)
    f12_r_margin = np.zeros((nq, s_len), dtype=np.float64)
    f13_r_cell_diff = np.zeros((nq, s_len), dtype=np.float64)

    if nr > 0:
        d1_dp = bundle["d1_dp_base"].astype(np.float64)
        d1_dt = (bundle["d1_dt_base"] if use_roads else bundle["d1_dp_base"]).astype(np.float64)
        d1_gp = bundle["d1_gp_base"].astype(np.float64)
        d1_gt = (bundle["d1_gt_base"] if use_roads else bundle["d1_gp_base"]).astype(np.float64)
        sc_r_best = bundle["sc_r_best_base"].astype(np.float64) if use_roads else np.zeros((nq, s_len), dtype=np.float64)

        if dropped_schools is not None:
            d1_dp = np.where(dropped_schools, np.inf, d1_dp)
            d1_dt = np.where(dropped_schools, np.inf, d1_dt)
            d1_gp = np.where(dropped_schools, np.inf, d1_gp)
            d1_gt = np.where(dropped_schools, np.inf, d1_gt)
            sc_r_best = np.where(dropped_schools, 0.0, sc_r_best)

        d1_dp = np.where(elig_s, d1_dp, np.inf)
        d1_dt = np.where(elig_s, d1_dt, np.inf)
        d1_gp = np.where(elig_s, d1_gp, np.inf)
        d1_gt = np.where(elig_s, d1_gt, np.inf)
        sc_r_best = np.where(elig_s, sc_r_best, 0.0)

        n_cov_schools = np.sum(d1_dp <= 1800.0, axis=1, keepdims=True)
        min_ref_p = np.minimum(np.min(d1_dp, axis=1, keepdims=True), 50000.0)
        g_ref = np.exp(-min_ref_p / 600.0) * (n_cov_schools >= 2).astype(np.float64)

        def _school_share(d_mat: np.ndarray) -> np.ndarray:
            mn = np.min(d_mat, axis=1, keepdims=True)
            mn_safe = np.where(np.isfinite(mn), mn, 0.0)
            bw = np.maximum(600.0, np.minimum(mn, 5000.0))
            k = np.where(np.isfinite(d_mat), np.exp(-np.minimum((d_mat - mn_safe) / bw, 60.0)), 0.0)
            return k / np.maximum(k.sum(axis=1, keepdims=True), 1e-12)

        sh_dp = _school_share(d1_dp)
        sh_dt = _school_share(d1_dt)
        sh_gp = _school_share(d1_gp)
        sh_gt = _school_share(d1_gt)

        f8_r_dir_sh = g_ref * sh_dt
        f9_r_grp_sh = g_ref * sh_gt
        f10_r_dir_diff = g_ref * (sh_dt - sh_dp)
        f11_r_grp_diff = g_ref * (sh_gt - sh_gp)

        comb_rt = np.where(elig_s & np.isfinite(d1_dt), 0.5 * np.minimum(d1_dt, 5e4) + 0.5 * np.minimum(d1_gt, 5e4), 1e7)
        ord_rt = np.argsort(comb_rt, axis=1)
        rc0 = np.take_along_axis(comb_rt, ord_rt[:, 0:1], axis=1)
        rc1 = np.take_along_axis(comb_rt, ord_rt[:, 1:2], axis=1) if s_len >= 2 else rc0
        rr1 = np.where(s_ar == ord_rt[:, 0:1], rc1, rc0)
        f12_r_margin = np.where(elig_s & np.isfinite(d1_dt), g_ref * np.clip((rr1 - comb_rt) / (rc0 + 300.0), -2.0, 2.0), 0.0)

        if use_roads:
            sc_sh = sc_r_best / np.maximum(sc_r_best.sum(axis=1, keepdims=True), 1e-6)
            has_sc = (sc_r_best.sum(axis=1, keepdims=True) > 1e-4).astype(np.float64)
            f13_r_cell_diff = g_ref * has_sc * (sc_sh - sh_dp)

    out = np.stack(
        [
            f0_same_adv, f1_dir_lr_diff, f2_grp_lr_diff, f3_margin1,
            f4_margin2, f5_share_diff, f6_pur_prox, f7_det_adv,
            f8_r_dir_sh, f9_r_grp_sh, f10_r_dir_diff, f11_r_grp_diff,
            f12_r_margin, f13_r_cell_diff,
        ],
        axis=-1,
    )
    return out.astype(np.float32)


def compute_stage2_geotopo_arena_features(
    stage1_logits_full_district: np.ndarray,
    u_pack: dict[str, Any],
    ood_flags_full: np.ndarray,
    h_self_last_col_full: np.ndarray,
    query_indices: np.ndarray,
    qu_sep_csr: csr_matrix | None = None,
    *,
    use_roads: bool = True,
) -> np.ndarray:
    """Compute 14D Arena + Co-Zoning Partner + Estate-Pair Barrier-Consistent Neighbor features `(len(q), S, 14)`.

    Uses ZERO ground-truth labels: `stage1_logits_full_district` contains only Stage-1 predictions,
    with strict cross-group isolation (`groups[u] != groups[q]`) and pairwise `(q <-> u)` road/river/rail
    corridor & superblock gating (`qu_sep_csr`), avoiding any `valid_camp == False` distortion.
    """
    lg_all = np.clip(stage1_logits_full_district.astype(np.float64), -25.0, 25.0)
    p_all = 1.0 / (1.0 + np.exp(-lg_all))
    _, s_len = lg_all.shape

    not_forb = h_self_last_col_full > 0.05
    not_carved = ood_flags_full[:, :, 3] < 0.85
    elig_all = not_forb & not_carved
    too_few = elig_all.sum(axis=1, keepdims=True) < 2
    elig_all = np.where(too_few, True, elig_all)

    coords = u_pack["coords"].astype(np.float64)
    groups = u_pack["groups"]
    blk = u_pack["blk_neg"].astype(np.float64)
    soft_neg = u_pack["pol_mat"][:, :, 3].astype(np.float64) if u_pack["pol_mat"].shape[-1] > 3 else np.zeros_like(blk)
    adj_exp = u_pack["adj_explicit"] > 0.5
    adj_cmp = u_pack["adj_compat"] > 0.5
    np.fill_diagonal(adj_exp, False)
    np.fill_diagonal(adj_cmp, False)

    q_idx = np.asarray(query_indices, dtype=int)
    d_mat = cdist(coords[q_idx], coords)
    out = np.zeros((len(q_idx), s_len, 14), dtype=np.float32)

    for ri, q in enumerate(q_idx):
        q = int(q)
        lg_q = lg_all[q]
        p_q = p_all[q]
        el_q = elig_all[q]

        lg_el = np.where(el_q, lg_q, -1e4)
        ord_s = np.argsort(-lg_el, kind="stable")
        ranks = np.empty(s_len, dtype=np.int32)
        ranks[ord_s] = np.arange(s_len, dtype=np.int32)
        rank_recip = (1.0 / (1.0 + ranks.astype(np.float64))) * el_q.astype(np.float64)

        if s_len >= 3:
            i0, i1, i2 = int(ord_s[0]), int(ord_s[1]), int(ord_s[2])
            v0, v1, v2 = lg_el[i0], lg_el[i1], lg_el[i2]
            s_ar = np.arange(s_len)
            r1 = np.where(s_ar == i0, v1, v0)
            r2 = np.where((s_ar == i0) | (s_ar == i1), v2, v1)
            r1 = np.where(r1 < -5e3, 0.0, r1)
            r2 = np.where(r2 < -5e3, r1, r2)
            gap1 = np.clip(lg_q - r1, -10.0, 10.0)
            gap2 = np.clip(lg_q - r2, -10.0, 10.0)
        else:
            gap1 = np.zeros(s_len)
            gap2 = np.zeros(s_len)

        ka = min(8, int(el_q.sum()))
        top_ka = ord_s[: max(ka, 1)]
        mx_a = lg_q[top_ka[0]]
        exp_a = np.zeros(s_len, dtype=np.float64)
        exp_a[top_ka] = np.exp(np.clip(lg_q[top_ka] - mx_a, -25.0, 0.0))
        arena_sh = exp_a / max(exp_a.sum(), 1e-12)
        p_nz = arena_sh[top_ka]
        arena_ent = float(-np.sum(p_nz * np.log(np.maximum(p_nz, 1e-12))))
        sum_elig_p = float(np.sum(p_q * el_q))

        part_lg = np.full(s_len, -5.0, dtype=np.float64)
        site_adj = adj_exp.copy()
        for a_e, b_e in u_pack["site_edges_list"][q]:
            if 0 <= a_e < s_len and 0 <= b_e < s_len and a_e != b_e:
                site_adj[b_e, a_e] = True
                site_adj[a_e, b_e] = True
        for s in range(s_len):
            ps = np.flatnonzero(site_adj[s])
            if len(ps) > 0:
                part_lg[s] = float(np.max(lg_q[ps]))
        cmp_lg = np.full(s_len, -5.0, dtype=np.float64)
        for s in range(s_len):
            cs = np.flatnonzero(adj_cmp[s])
            if len(cs) > 0:
                cmp_lg[s] = float(np.max(lg_q[cs]))

        cand_u = np.flatnonzero((groups != groups[q]) & (d_mat[ri] <= 650.0))
        if len(cand_u) > 0:
            if len(cand_u) > 16:
                cand_u = cand_u[np.argsort(d_mat[ri, cand_u], kind="stable")[:16]]
            w_dist = np.exp(-d_mat[ri, cand_u] / 240.0)[:, None]
            if use_roads and qu_sep_csr is not None:
                sep_qu = np.asarray(qu_sep_csr[q, cand_u].toarray(), dtype=np.float64).reshape(-1, 1)
                w_dist = w_dist * np.exp(-2.5 * sep_qu)
            diff_blk = np.abs(blk[cand_u] - blk[q : q + 1])
            diff_sneg = np.abs(soft_neg[cand_u] - soft_neg[q : q + 1])
            w_bar = w_dist * np.exp(-4.0 * diff_blk - 4.0 * diff_sneg)
            w_sum = w_bar.sum(axis=0)
            nbr_p = np.where(w_sum > 1e-6, (w_bar * p_all[cand_u]).sum(axis=0) / np.maximum(w_sum, 1e-6), p_q)
            nbr_sup_w = np.log1p(w_sum)
        else:
            nbr_p = p_q.copy()
            nbr_sup_w = np.zeros(s_len, dtype=np.float64)

        nbr_p_c = np.clip(nbr_p, 1e-4, 1.0 - 1e-4)
        nbr_lg = np.log(nbr_p_c / (1.0 - nbr_p_c))
        nbr_diff = np.clip(nbr_lg - lg_q, -6.0, 6.0)

        nbr_el = np.where(el_q, nbr_p, -1.0)
        if s_len >= 2:
            ni0, ni1 = np.argsort(-nbr_el, kind="stable")[:2]
            nr1 = np.where(np.arange(s_len) == ni0, nbr_el[ni1], nbr_el[ni0])
            nr1 = np.where(nr1 < 0.0, 0.0, nr1)
            nbr_gap1 = nbr_p - nr1
        else:
            nbr_gap1 = np.zeros(s_len)

        out[ri, :, 0] = lg_q
        out[ri, :, 1] = p_q
        out[ri, :, 2] = gap1
        out[ri, :, 3] = gap2
        out[ri, :, 4] = arena_sh
        out[ri, :, 5] = arena_ent
        out[ri, :, 6] = sum_elig_p
        out[ri, :, 7] = part_lg
        out[ri, :, 8] = cmp_lg
        out[ri, :, 9] = rank_recip
        out[ri, :, 10] = nbr_p
        out[ri, :, 11] = nbr_diff
        out[ri, :, 12] = nbr_gap1
        out[ri, :, 13] = nbr_sup_w

    return out


def quick_unk_val_jaccard(
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    va_logits_by_sd: dict[str, np.ndarray],
) -> tuple[float, float, float]:
    """Source-only selector metric `(unk_jaccard, full_jaccard, unk_precision)` on `va_idx & ~rk_or_ref`."""
    unk_sup = {}
    unk_lg = {}
    for sd in sources:
        sup = src_sup[sd]
        va_idx = sup["va_idx"]
        unk_mask = ~sup["rk_or_ref"][va_idx]
        if not np.any(unk_mask):
            unk_mask = np.ones(len(va_idx), dtype=bool)
        unk_sup[sd] = {**sup, "va_idx": va_idx[unk_mask]}
        unk_lg[sd] = va_logits_by_sd[sd][unk_mask]
    j_unk, p_unk = quick_val_jaccard(sources, packs_by_sd, unk_sup, unk_lg)
    j_all, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, va_logits_by_sd)
    return float(j_unk), float(j_all), float(p_unk)


def fit_geotopo_xgboost_3seeds(
    seeds: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    neural_by_d: dict[str, dict[str, Any]],
    target_pack: dict[str, Any],
    target_neural: dict[str, Any],
    tgt_queries: np.ndarray,
    fold_data: dict[str, Any],
    bundles_by_d: dict[str, dict[str, Any]],
    target_bundle: dict[str, Any],
    *,
    use_roads: bool,
    nthread: int = 8,
) -> dict[str, Any]:
    """Fit 3-seed `XGBoost` with `x_base + Dual6 + GeoTopo14` (monotone `+1` on `GeoTopo14`)."""
    _require_tree_deps()
    drops = replay_reference_dropout(seeds, sources, packs_by_sd, src_sup)
    ext_clean = {
        sd: extract_geotopo14_features(bundles_by_d[sd], packs_by_sd[sd], neural_by_d[sd], use_roads=use_roads)
        for sd in sources
    }
    ext_tgt = extract_geotopo14_features(target_bundle, target_pack, target_neural, use_roads=use_roads)[tgt_queries]

    def _cat(xb: np.ndarray, xg: np.ndarray, ex: np.ndarray) -> np.ndarray:
        return np.concatenate([xb, xg[:, :, DUAL6_GEO_COLS], ex], axis=-1)

    va_x = {
        sd: _cat(fold_data["va_clean"][sd][0], fold_data["va_clean"][sd][1], ext_clean[sd][src_sup[sd]["va_idx"]])
        for sd in sources
    }
    va_at = {sd: fold_data["va_clean"][sd][2] for sd in sources}
    tgt_x = _cat(fold_data["tgt_clean_q"][0], fold_data["tgt_clean_q"][1], ext_tgt)
    tgt_at = fold_data["tgt_clean_q"][2]

    d_base_d6 = tgt_x.shape[-1] - 14
    mono_xgb = (0,) * d_base_d6 + (1,) * 14

    va_lgs_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}
    tgt_lgs_seeds: list[np.ndarray] = []
    chosen_iters: list[int] = []

    for seed in seeds:
        xs, ys, ws = [], [], []
        for pass_i in (0, 1):
            cw = 1.0 if pass_i == 0 else 0.65
            for sd in sources:
                sup = src_sup[sd]
                sm = sup["scope_mask"]
                tr_idx = sup["tr_idx"]
                if pass_i == 0:
                    xb, xg, _ = fold_data["tr_clean"][sd]
                    ex = ext_clean[sd][tr_idx]
                else:
                    xb, xg = fold_data["tr_censored"][int(seed)][sd]
                    ex = extract_geotopo14_features(
                        bundles_by_d[sd], packs_by_sd[sd], neural_by_d[sd],
                        use_roads=use_roads, dropped_schools=drops[int(seed), sd],
                    )[tr_idx]
                xm = _cat(xb, xg, ex)[:, sm, :]
                ym = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)
                xs.append(xm.reshape(-1, xm.shape[-1]))
                ys.append(ym.reshape(-1))
                ws.append((np.where(ym.reshape(-1) > 0.5, 4.5, 1.0) * cw).astype(np.float32))

        dtr = xgb.DMatrix(np.concatenate(xs, axis=0), label=np.concatenate(ys, axis=0), weight=np.concatenate(ws, axis=0))
        bst = xgb.train(
            {
                "objective": "binary:logistic",
                "tree_method": "hist",
                "max_depth": 5,
                "learning_rate": 0.05,
                "min_child_weight": 8.0,
                "colsample_bytree": 0.80,
                "subsample": 0.85,
                "reg_lambda": 3.5,
                "monotone_constraints": mono_xgb,
                "seed": int(seed),
                "nthread": int(nthread),
            },
            dtr,
            num_boost_round=320,
        )
        va_dmats = {sd: xgb.DMatrix(va_x[sd].reshape(-1, va_x[sd].shape[-1])) for sd in sources}
        best_it, best_key = 320, None
        for it in (120, 180, 250, 320):
            cur_va = {
                sd: (bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(va_x[sd].shape[:2]) - np.log(4.5)).astype(np.float32)
                for sd in sources
            }
            ju, ja, pu = quick_unk_val_jaccard(sources, packs_by_sd, src_sup, cur_va)
            rk = (round(ju, 6), round(ja, 6), round(pu, 6), -it)
            if best_key is None or rk > best_key:
                best_key = rk
                best_it = it
        chosen_iters.append(int(best_it))
        for sd in sources:
            lg_v = bst.predict(va_dmats[sd], iteration_range=(0, best_it), output_margin=True).reshape(va_x[sd].shape[:2]) - np.log(4.5)
            va_lgs_seeds[sd].append(lg_v.astype(np.float32))
        bt, st, dt = tgt_x.shape
        lg_t = bst.predict(xgb.DMatrix(tgt_x.reshape(-1, dt)), iteration_range=(0, best_it), output_margin=True).reshape(bt, st) - np.log(4.5)
        tgt_lgs_seeds.append(lg_t.astype(np.float32))

    mean_va = {sd: np.mean(va_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources}
    mean_tgt = np.mean(tgt_lgs_seeds, axis=0).astype(np.float32)
    ju_f, ja_f, _ = quick_unk_val_jaccard(sources, packs_by_sd, src_sup, mean_va)
    return {
        "va_lg": mean_va,
        "va_at": va_at,
        "tgt_lg": mean_tgt,
        "tgt_at": tgt_at,
        "selected_iters": chosen_iters,
        "quick_unk_val_jaccard": ju_f,
        "quick_val_jaccard": ja_f,
    }


def fit_geotopo_sa_set_tree_3seeds(
    seeds: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    neural_by_d: dict[str, dict[str, Any]],
    target_pack: dict[str, Any],
    target_neural: dict[str, Any],
    tgt_queries: np.ndarray,
    fold_data: dict[str, Any],
    bundles_by_d: dict[str, dict[str, Any]],
    target_bundle: dict[str, Any],
    device: torch.device,
    *,
    use_roads: bool,
    nthread: int = 8,
) -> dict[str, Any]:
    """Fit full Two-Stage 3-seed `SA-SetTree` with `GeoTopo14` (Stage-1) + `qu_sep_csr` Neighbor Consensus (Stage-2)."""
    _require_tree_deps()
    d_self = fold_data["d_self"]
    va_at = {sd: fold_data["va_clean"][sd][2] for sd in sources}
    tgt_at = fold_data["tgt_clean_q"][2]

    mono_base = build_verified_monotone_constraints(d_self, include_geo12=False, include_stage2=False)
    mono_s1 = mono_base + [1, 1, 1, 0, 0, 1] + MONO_GEOTOPO14
    mono_arena14 = [1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    drops = replay_reference_dropout(seeds, sources, packs_by_sd, src_sup)
    ext_clean = {
        sd: extract_geotopo14_features(bundles_by_d[sd], packs_by_sd[sd], neural_by_d[sd], use_roads=use_roads)
        for sd in sources
    }
    ext_tgt_full = extract_geotopo14_features(target_bundle, target_pack, target_neural, use_roads=use_roads)
    ext_tgt_q = ext_tgt_full[tgt_queries]

    def _cat(xb: np.ndarray, xg: np.ndarray, ex: np.ndarray) -> np.ndarray:
        return np.concatenate([xb, xg[:, :, DUAL6_GEO_COLS], ex], axis=-1)

    va_xd = {
        sd: _cat(fold_data["va_clean"][sd][0], fold_data["va_clean"][sd][1], ext_clean[sd][src_sup[sd]["va_idx"]])
        for sd in sources
    }
    full_xd = {
        sd: _cat(fold_data["full_clean"][sd][0], fold_data["full_clean"][sd][1], ext_clean[sd])
        for sd in sources
    }
    tgt_xd_q = _cat(fold_data["tgt_clean_q"][0], fold_data["tgt_clean_q"][1], ext_tgt_q)
    tgt_xd_f = _cat(fold_data["tgt_clean_full"][0], fold_data["tgt_clean_full"][1], ext_tgt_full)

    ext_cens_cache: dict[tuple[int, str], np.ndarray] = {}
    for seed in seeds:
        for sd in sources:
            tr_idx = src_sup[sd]["tr_idx"]
            ext_cens_cache[int(seed), sd] = extract_geotopo14_features(
                bundles_by_d[sd], packs_by_sd[sd], neural_by_d[sd],
                use_roads=use_roads, dropped_schools=drops[int(seed), sd],
            )[tr_idx]

    cb_va_s, cb_full_s, cb_tq_s, cb_tf_s = {sd: [] for sd in sources}, {sd: [] for sd in sources}, [], []
    nc_va_s, nc_full_s, nc_tq_s, nc_tf_s = {sd: [] for sd in sources}, {sd: [] for sd in sources}, [], []
    chosen_cb_iters: list[int] = []
    chosen_nc_iters: list[int] = []

    for seed in seeds:
        xs, ys, ws, l_q, qw_q, bnd_g = [], [], [], [], [], []
        q_cur = 0
        for pass_i in (0, 1):
            cw = 1.0 if pass_i == 0 else 0.65
            for sd in sources:
                sup = src_sup[sd]
                sm = sup["scope_mask"]
                tr_idx = sup["tr_idx"]
                if pass_i == 0:
                    xb, xg, _ = fold_data["tr_clean"][sd]
                    ex = ext_clean[sd][tr_idx]
                else:
                    xb, xg = fold_data["tr_censored"][int(seed)][sd]
                    ex = ext_cens_cache[int(seed), sd]
                xm = _cat(xb, xg, ex)[:, sm, :]
                ym = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)
                nq, _, df = xm.shape
                xs.append(xm.reshape(-1, df))
                ys.append(ym.reshape(-1))
                ws.append((np.where(ym.reshape(-1) > 0.5, 4.5, 1.0) * cw).astype(np.float32))
                for li in range(nq):
                    l_q.append(ym[li])
                    qw_q.append(cw)
                if pass_i == 0:
                    mp = {int(oq): q_cur + li for li, oq in enumerate(tr_idx)}
                    for qa, qb in sup["bnd_pairs"]:
                        if int(qa) in mp and int(qb) in mp:
                            bnd_g.append((mp[int(qa)], mp[int(qb)]))
                q_cur += nq

        X_tr = np.concatenate(xs, axis=0)
        y_tr = np.concatenate(ys, axis=0)
        w_tr = np.concatenate(ws, axis=0)

        # Stage-1A: Ordered Monotonic Symmetric Oblivious Tree (`CatBoost`)
        cb = CatBoostClassifier(
            iterations=420,
            depth=6,
            learning_rate=0.06,
            l2_leaf_reg=5.0,
            monotone_constraints=mono_s1,
            random_seed=int(seed),
            thread_count=int(nthread),
            verbose=0,
        )
        cb.fit(Pool(X_tr, y_tr.astype(int), weight=w_tr))
        best_it_cb, best_k_cb = 420, None
        for it_c in (180, 260, 340, 420):
            cur_v = {
                sd: (cb.predict(va_xd[sd].reshape(-1, va_xd[sd].shape[-1]), prediction_type="RawFormulaVal", ntree_end=it_c).reshape(va_xd[sd].shape[:2]) - np.log(4.5)).astype(np.float32)
                for sd in sources
            }
            ju_c, ja_c, pu_c = quick_unk_val_jaccard(sources, packs_by_sd, src_sup, cur_v)
            rk_c = (round(ju_c, 6), round(ja_c, 6), round(pu_c, 6), -it_c)
            if best_k_cb is None or rk_c > best_k_cb:
                best_k_cb = rk_c
                best_it_cb = it_c
        chosen_cb_iters.append(int(best_it_cb))

        for sd in sources:
            xv, xf = va_xd[sd], full_xd[sd]
            cb_va_s[sd].append((cb.predict(xv.reshape(-1, xv.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cb).reshape(xv.shape[:2]) - np.log(4.5)).astype(np.float32))
            cb_full_s[sd].append((cb.predict(xf.reshape(-1, xf.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cb).reshape(xf.shape[:2]) - np.log(4.5)).astype(np.float32))
        cb_tq_s.append((cb.predict(tgt_xd_q.reshape(-1, tgt_xd_q.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cb).reshape(tgt_xd_q.shape[:2]) - np.log(4.5)).astype(np.float32))
        cb_tf_s.append((cb.predict(tgt_xd_f.reshape(-1, tgt_xd_f.shape[-1]), prediction_type="RawFormulaVal", ntree_end=best_it_cb).reshape(tgt_xd_f.shape[:2]) - np.log(4.5)).astype(np.float32))

        # Stage-1B: Coupled Non-Cannibalizing Set + Boundary Smooth Monotone Tree (`LightGBM`)
        obj_nc = CoupledSetBoundaryNewtonObjective(l_q, qw_q, bnd_g, device, w_bce=1.0, w_nc=1.25, w_bnd=0.40)
        init_nc = np.full(len(y_tr), obj_nc.init_logit, dtype=np.float64)
        bst_nc = lgb.train(
            {
                "objective": obj_nc.lgb_obj,
                "learning_rate": 0.045,
                "num_leaves": 31,
                "min_data_in_leaf": 25,
                "min_sum_hessian_in_leaf": 1.0,
                "feature_fraction": 0.75,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "lambda_l2": 4.0,
                "extra_trees": True,
                "path_smooth": 6.0,
                "monotone_constraints": mono_s1,
                "verbose": -1,
                "seed": int(seed),
                "num_threads": int(nthread),
            },
            lgb.Dataset(X_tr, label=y_tr, init_score=init_nc),
            num_boost_round=320,
        )
        best_it_nc, best_k_nc = 320, None
        for it_n in (140, 200, 260, 320):
            cur_vn = {sd: _predict_coupled_booster(bst_nc, "lgbm_smooth", va_xd[sd], obj_nc.init_logit, it_n) for sd in sources}
            ju_n, ja_n, pu_n = quick_unk_val_jaccard(sources, packs_by_sd, src_sup, cur_vn)
            rk_n = (round(ju_n, 6), round(ja_n, 6), round(pu_n, 6), -it_n)
            if best_k_nc is None or rk_n > best_k_nc:
                best_k_nc = rk_n
                best_it_nc = it_n
        chosen_nc_iters.append(int(best_it_nc))

        for sd in sources:
            nc_va_s[sd].append(_predict_coupled_booster(bst_nc, "lgbm_smooth", va_xd[sd], obj_nc.init_logit, best_it_nc))
            nc_full_s[sd].append(_predict_coupled_booster(bst_nc, "lgbm_smooth", full_xd[sd], obj_nc.init_logit, best_it_nc))
        nc_tq_s.append(_predict_coupled_booster(bst_nc, "lgbm_smooth", tgt_xd_q, obj_nc.init_logit, best_it_nc))
        nc_tf_s.append(_predict_coupled_booster(bst_nc, "lgbm_smooth", tgt_xd_f, obj_nc.init_logit, best_it_nc))

    va_cb = {sd: np.mean(cb_va_s[sd], axis=0).astype(np.float32) for sd in sources}
    full_cb = {sd: np.mean(cb_full_s[sd], axis=0).astype(np.float32) for sd in sources}
    tq_cb = np.mean(cb_tq_s, axis=0).astype(np.float32)
    tf_cb = np.mean(cb_tf_s, axis=0).astype(np.float32)

    va_nc = {sd: np.mean(nc_va_s[sd], axis=0).astype(np.float32) for sd in sources}
    full_nc = {sd: np.mean(nc_full_s[sd], axis=0).astype(np.float32) for sd in sources}
    tq_nc = np.mean(nc_tq_s, axis=0).astype(np.float32)
    tf_nc = np.mean(nc_tf_s, axis=0).astype(np.float32)

    # Source-adaptive selection of Stage-1 `alpha_nc` on unknown source validation (`va_idx & ~rk_or_ref`)
    best_alpha_nc, best_s1_key = 0.25, None
    for a_nc in (0.0, 0.25, 0.45):
        cand_v = {sd: ((1.0 - a_nc) * va_cb[sd] + a_nc * va_nc[sd]).astype(np.float32) for sd in sources}
        ju_a, ja_a, pu_a = quick_unk_val_jaccard(sources, packs_by_sd, src_sup, cand_v)
        rk_a = (round(ju_a, 6), round(ja_a, 6), round(pu_a, 6), -a_nc)
        if best_s1_key is None or rk_a > best_s1_key:
            best_s1_key = rk_a
            best_alpha_nc = a_nc

    va_s1 = {sd: ((1.0 - best_alpha_nc) * va_cb[sd] + best_alpha_nc * va_nc[sd]).astype(np.float32) for sd in sources}
    full_s1 = {sd: ((1.0 - best_alpha_nc) * full_cb[sd] + best_alpha_nc * full_nc[sd]).astype(np.float32) for sd in sources}
    tq_s1 = ((1.0 - best_alpha_nc) * tq_cb + best_alpha_nc * tq_nc).astype(np.float32)
    tf_s1 = ((1.0 - best_alpha_nc) * tf_cb + best_alpha_nc * tf_nc).astype(np.float32)

    # 3-Fold Group-OOF of Stage-1 on `tr_idx` for leak-free Stage-2 `Arena14` + `qu_sep_csr`
    n_oof = 3
    f_masks: dict[str, list[np.ndarray]] = {}
    oof_clean: dict[str, np.ndarray] = {}
    oof_cens: dict[int, dict[str, np.ndarray]] = {int(s): {} for s in seeds}

    for sd in sources:
        tr_idx = src_sup[sd]["tr_idx"]
        grps = packs_by_sd[sd]["groups"][tr_idx]
        ug = sorted(set(str(g) for g in grps))
        g2f = {g: (i % n_oof) for i, g in enumerate(ug)}
        fa = np.array([g2f[str(g)] for g in grps], dtype=int)
        f_masks[sd] = [fa == kf for kf in range(n_oof)]
        ns_sd = len(packs_by_sd[sd]["school_ids"])
        oof_clean[sd] = np.zeros((len(tr_idx), ns_sd), dtype=np.float32)
        for s_seed in seeds:
            oof_cens[int(s_seed)][sd] = np.zeros((len(tr_idx), ns_sd), dtype=np.float32)

    s0 = int(seeds[0])
    for kf in range(n_oof):
        xk_l, yk_l, wk_l, lqk, qwk, bndk = [], [], [], [], [], []
        qc = 0
        for pass_i in (0, 1):
            cw = 1.0 if pass_i == 0 else 0.65
            for sd in sources:
                sup = src_sup[sd]
                sm = sup["scope_mask"]
                keep = ~f_masks[sd][kf]
                sub_idx = sup["tr_idx"][keep]
                if pass_i == 0:
                    xb, xg, _ = fold_data["tr_clean"][sd]
                    ex = ext_clean[sd][sup["tr_idx"]][keep]
                else:
                    xb, xg = fold_data["tr_censored"][s0][sd]
                    ex = ext_cens_cache[s0, sd][keep]
                x_s = _cat(xb[keep], xg[keep], ex)[:, sm, :]
                y_s = (sup["labels"][sub_idx][:, sm] > 0.5).astype(np.float32)
                nq, _, df = x_s.shape
                xk_l.append(x_s.reshape(-1, df))
                yk_l.append(y_s.reshape(-1))
                wk_l.append((np.where(y_s.reshape(-1) > 0.5, 4.5, 1.0) * cw).astype(np.float32))
                for li in range(nq):
                    lqk.append(y_s[li])
                    qwk.append(cw)
                if pass_i == 0:
                    mp = {int(oq): qc + li for li, oq in enumerate(sub_idx)}
                    for qa, qb in sup["bnd_pairs"]:
                        if int(qa) in mp and int(qb) in mp:
                            bndk.append((mp[int(qa)], mp[int(qb)]))
                qc += nq

        Xk = np.concatenate(xk_l, axis=0)
        yk = np.concatenate(yk_l, axis=0)
        wk = np.concatenate(wk_l, axis=0)
        cb_k = CatBoostClassifier(
            iterations=320, depth=6, learning_rate=0.06, l2_leaf_reg=5.0,
            monotone_constraints=mono_s1, random_seed=s0 + 100 + kf, thread_count=int(nthread), verbose=0,
        )
        cb_k.fit(Pool(Xk, yk.astype(int), weight=wk))

        lgb_k = None
        ik_0 = 0.0
        if best_alpha_nc > 1e-6:
            obj_k = CoupledSetBoundaryNewtonObjective(lqk, qwk, bndk, device, w_bce=1.0, w_nc=1.25, w_bnd=0.40)
            ik_0 = obj_k.init_logit
            lgb_k = lgb.train(
                {
                    "objective": obj_k.lgb_obj, "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 25,
                    "min_sum_hessian_in_leaf": 1.0, "feature_fraction": 0.75, "bagging_fraction": 0.85,
                    "bagging_freq": 1, "lambda_l2": 4.0, "extra_trees": True, "path_smooth": 6.0,
                    "monotone_constraints": mono_s1, "verbose": -1, "seed": s0 + 100 + kf, "num_threads": int(nthread),
                },
                lgb.Dataset(Xk, label=yk, init_score=np.full(len(yk), ik_0, dtype=np.float64)),
                num_boost_round=240,
            )

        for sd in sources:
            vm = f_masks[sd][kf]
            if not np.any(vm):
                continue
            xb_v, xg_v, _ = fold_data["tr_clean"][sd]
            ex_v = ext_clean[sd][src_sup[sd]["tr_idx"]][vm]
            x_ho = _cat(xb_v[vm], xg_v[vm], ex_v)
            b0, s0_n, d0 = x_ho.shape
            p_cb = (cb_k.predict(x_ho.reshape(-1, d0), prediction_type="RawFormulaVal").reshape(b0, s0_n) - np.log(4.5)).astype(np.float32)
            if lgb_k is not None:
                p_nc = _predict_coupled_booster(lgb_k, "lgbm_smooth", x_ho, ik_0, 240)
                oof_clean[sd][vm] = ((1.0 - best_alpha_nc) * p_cb + best_alpha_nc * p_nc).astype(np.float32)
            else:
                oof_clean[sd][vm] = p_cb

            for s_seed in seeds:
                xbc, xgc = fold_data["tr_censored"][int(s_seed)][sd]
                exc = ext_cens_cache[int(s_seed), sd][vm]
                x_hoc = _cat(xbc[vm], xgc[vm], exc)
                p_cbc = (cb_k.predict(x_hoc.reshape(-1, d0), prediction_type="RawFormulaVal").reshape(b0, s0_n) - np.log(4.5)).astype(np.float32)
                if lgb_k is not None:
                    p_ncc = _predict_coupled_booster(lgb_k, "lgbm_smooth", x_hoc, ik_0, 240)
                    oof_cens[int(s_seed)][sd][vm] = ((1.0 - best_alpha_nc) * p_cbc + best_alpha_nc * p_ncc).astype(np.float32)
                else:
                    oof_cens[int(s_seed)][sd][vm] = p_cbc

    s2_tr_clean, s2_va_clean = {}, {}
    for sd in sources:
        pk = packs_by_sd[sd]
        nd = neural_by_d[sd]
        sup = src_sup[sd]
        full_map_oof = full_s1[sd].copy()
        full_map_oof[sup["tr_idx"]] = oof_clean[sd]
        s2_tr_clean[sd] = compute_stage2_geotopo_arena_features(
            full_map_oof, pk, nd["ood_flags"], nd["h_self"][:, :, -1], sup["tr_idx"],
            bundles_by_d[sd]["qu_sep_csr"], use_roads=use_roads,
        )
        s2_va_clean[sd] = compute_stage2_geotopo_arena_features(
            full_map_oof, pk, nd["ood_flags"], nd["h_self"][:, :, -1], sup["va_idx"],
            bundles_by_d[sd]["qu_sep_csr"], use_roads=use_roads,
        )

    s2_tgt_q = compute_stage2_geotopo_arena_features(
        tf_s1, target_pack, target_neural["ood_flags"], target_neural["h_self"][:, :, -1], tgt_queries,
        target_bundle["qu_sep_csr"], use_roads=use_roads,
    )

    va_s2_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}
    tq_s2_seeds: list[np.ndarray] = []
    eval_grid_s2 = (0, 50, 90, 130)
    chosen_s2_iters: list[int] = []

    for seed in seeds:
        xs2, ys2, lq2, qw2, bnd2, init2 = [], [], [], [], [], []
        qc2 = 0
        for pass_i in (0, 1):
            cw = 1.0 if pass_i == 0 else 0.65
            for sd in sources:
                pk = packs_by_sd[sd]
                nd = neural_by_d[sd]
                sup = src_sup[sd]
                sm = sup["scope_mask"]
                tr_idx = sup["tr_idx"]
                if pass_i == 0:
                    s2_f = s2_tr_clean[sd]
                    oof_cur = oof_clean[sd]
                else:
                    full_map_c = full_s1[sd].copy()
                    oof_cur = oof_cens[int(seed)][sd]
                    full_map_c[tr_idx] = oof_cur
                    s2_f = compute_stage2_geotopo_arena_features(
                        full_map_c, pk, nd["ood_flags"], nd["h_self"][:, :, -1], tr_idx,
                        bundles_by_d[sd]["qu_sep_csr"], use_roads=use_roads,
                    )
                x_ar = s2_f[:, sm, :]
                y_s = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)
                nq, _, _ = x_ar.shape
                xs2.append(x_ar.reshape(-1, 14))
                ys2.append(y_s.reshape(-1))
                init2.append(oof_cur[:, sm].reshape(-1).astype(np.float64))
                for li in range(nq):
                    lq2.append(y_s[li])
                    qw2.append(cw)
                if pass_i == 0:
                    mp = {int(oq): qc2 + li for li, oq in enumerate(tr_idx)}
                    for qa, qb in sup["bnd_pairs"]:
                        if int(qa) in mp and int(qb) in mp:
                            bnd2.append((mp[int(qa)], mp[int(qb)]))
                qc2 += nq

        X_ar_tr = np.concatenate(xs2, axis=0)
        y_ar_tr = np.concatenate(ys2, axis=0)
        init_ar_tr = np.concatenate(init2, axis=0)
        obj_s2 = CoupledSetBoundaryNewtonObjective(lq2, qw2, bnd2, device, w_bce=1.0, w_nc=1.40, w_bnd=0.45)

        bst_s2 = lgb.train(
            {
                "objective": obj_s2.lgb_obj,
                "learning_rate": 0.025,
                "num_leaves": 11,
                "max_depth": 4,
                "min_data_in_leaf": 40,
                "min_sum_hessian_in_leaf": 2.0,
                "feature_fraction": 0.85,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "lambda_l2": 10.0,
                "extra_trees": True,
                "path_smooth": 15.0,
                "monotone_constraints": mono_arena14,
                "verbose": -1,
                "seed": int(seed) + 777,
                "num_threads": int(nthread),
            },
            lgb.Dataset(X_ar_tr, label=y_ar_tr, init_score=init_ar_tr),
            num_boost_round=max(eval_grid_s2),
        )

        best_it2, best_k2 = 90, None
        for it2 in eval_grid_s2:
            if it2 == 0:
                cur_v2 = va_s1
            else:
                cur_v2 = {
                    sd: _predict_coupled_booster(bst_s2, "lgbm_smooth", s2_va_clean[sd], va_s1[sd], it2)
                    for sd in sources
                }
            ju2, ja2, pu2 = quick_unk_val_jaccard(sources, packs_by_sd, src_sup, cur_v2)
            rk2 = (round(ju2, 6), round(ja2, 6), round(pu2, 6), 1 if it2 > 0 else 0, -it2)
            if best_k2 is None or rk2 > best_k2:
                best_k2 = rk2
                best_it2 = it2

        chosen_s2_iters.append(int(best_it2))
        if best_it2 == 0:
            for sd in sources:
                va_s2_seeds[sd].append(va_s1[sd])
            tq_s2_seeds.append(tq_s1)
        else:
            for sd in sources:
                va_s2_seeds[sd].append(_predict_coupled_booster(bst_s2, "lgbm_smooth", s2_va_clean[sd], va_s1[sd], best_it2))
            tq_s2_seeds.append(_predict_coupled_booster(bst_s2, "lgbm_smooth", s2_tgt_q, tq_s1, best_it2))

    va_final = {sd: np.mean(va_s2_seeds[sd], axis=0).astype(np.float32) for sd in sources}
    tq_final = np.mean(tq_s2_seeds, axis=0).astype(np.float32)
    ju_s1, ja_s1, _ = quick_unk_val_jaccard(sources, packs_by_sd, src_sup, va_s1)
    ju_s2, ja_s2, _ = quick_unk_val_jaccard(sources, packs_by_sd, src_sup, va_final)

    return {
        "s1_va_lg": va_s1,
        "s1_tgt_lg": tq_s1,
        "va_lg": va_final,
        "va_at": va_at,
        "tgt_lg": tq_final,
        "tgt_at": tgt_at,
        "selected_cb_iters": chosen_cb_iters,
        "selected_nc_iters": chosen_nc_iters,
        "selected_alpha_nc": best_alpha_nc,
        "selected_s2_iters": chosen_s2_iters,
        "quick_unk_val_s1": ju_s1,
        "quick_unk_val_s2": ju_s2,
        "quick_val_jaccard": ja_s2,
    }
