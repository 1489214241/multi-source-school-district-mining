"""Policy-Salient & Multi-Scale Topological Spatial Barrier Engine (`spatial_barrier.py`).

Implements a Gold-blind, cross-group-isolated (`u_grp != q_grp`), four-layer spatial barrier
representation strictly from public Stage-1 inputs (`osm_lines.pkl`, `schools.csv`, `policy.csv`,
`policy_text.txt`, and `compiled_v13` public packs):

  1. Layer 1 — 3D Physical Purification & Bridge-Aware Corridor Impedance:
     - Filters underground rail/road tunnels (`tunnel=True`) and urban transit (`地铁/云巴/有轨电车/轻轨`)
     - Computes local road-over-waterway bridge proximity (`d_bridge`) to separate bridged canals
       from wide unbridged rivers without city-specific switches
     - Clusters collinear intersections within a `45 m` 1D corridor window along each query segment
       (eliminating dual-carriageway / frontage-road / collinear-subway double-counting) and
       accumulates independent corridors with diminishing returns (`gamma = 0.65`) and zero `2 km` cliff.
  2. Layer 2 — Policy-Grounded Salient Boundary Extraction:
     - Parses directional/boundary clauses in public district policies to identify official enrollment
       divider roads and waterways (`s_pol(e) in [0, 1]`), filtering out community/school name collisions.
  3. Layer 3 — Multi-Scale Planar Topological Enclosures (`shapely.polygonize`):
     - Partitions each district into nested closed cells: `Cell_Policy` (policy dividers + rivers +
       surface rail), `Cell_Macro` (+ expressways), and `Cell_Meso` (+ surface arterials / superblocks).
  4. Layer 4 — Dual-Pathway Integration (`PSB12` Scorer Features + `PurifiedRef` Decoder Retrieval):
     - `6D` Estate–Campus (`q <-> s`) topological co-enclosure & relative barrier advantage
     - `6D` Estate–Reference (`q <-> R_q`) superblock-gated & purified barrier consensus (supporting
       exact per-seed school censoring during source training).
"""
from __future__ import annotations

import collections
import csv
from pathlib import Path
import pickle
import re
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import shapely

from .reference_distance import LOCAL_SCALE_M, REF_K, VOTE_SCALE_M, retrieval_pack

SUBWAY_PAT = re.compile(r"(地铁|有轨电车|云巴|轻轨|磁浮|APM|\d+号线)")
EXPRESS_PAT = re.compile(r"(高速|快速|绕城|二环|三环|高架|过境|干线|通道|绕行线|联络线)")
VALID_DIVIDER_SUFFIX = (
    "大道", "高速", "快速", "公路", "大路", "东路", "西路", "南路", "北路", "中路",
    "支路", "辅路", "环路", "路", "街", "道", "巷", "弄",
    "河", "江", "涌", "港", "渠", "溪", "水", "铁路", "高铁", "线",
)

CORRIDOR_MERGE_M: float = 45.0
CORRIDOR_DECAY: float = 0.65
MAX_EXACT_CHECK_M: float = 5000.0

MONO_PSB_CAMPUS6: list[int] = [1, 1, 1, 1, 1, 1]
MONO_PSB_REF6: list[int] = [1, 1, 1, 1, 1, 0]
MONO_PSB12: list[int] = MONO_PSB_CAMPUS6 + MONO_PSB_REF6


_DIVIDER_VALID_LEFT_RE = (
    r"(?:(?<![\u4e00-\u9fa5])"
    r"|(?<=[至起抵临达止沿由自从往到及与和])"
    r"|(?<=以[东西南北内])"
    r"|(?<=[东西南北][侧面边岸])"
    r"|(?<=不含)|(?<=不包含)|(?<=不包括)"
    r"|(?<=街道)|(?<=社区)|(?<=社区内)|(?<=小学)|(?<=学校)|(?<=中学))"
)
_DIVIDER_NOT_ENTITY_SFX_RE = (
    r"(?!(?:小学|学校|中学|幼儿园|附小|附中|实验|校区|分校"
    r"|社区|行政村|自然村|村|居委会|村委会|街道"
    r"|花园|小区|新村|大厦|公寓|广场|山庄|别墅|公馆|家园|雅苑|名苑|华庭|豪庭|锦园|佳园"
    r"|宿舍|大院|家属|医院|派出所|公园|博物馆|水库"
    r"|苑|园|府|庭|城|里|居|阁|畔"
    r"|\d+号|\d+栋|\d+幢|\d+弄|\d+巷|单号|双号|[一二三四五六七八九十]+号))"
)
_DIVIDER_OPT_EXT_RE = r"(?:延伸段|延长段|延长线|[东西南北中]段|[一二三四1234]段)?(?:\([^）\)]*\)|（[^）\)]*）)?[）\)]?"
_DIVIDER_BND_SFX_RE = (
    r"\s*(?:以[东西南北内]|之[东西南北内]|[东西南北两][侧面边岸]|为界|一线|沿线"
    r"|及[东西南北]向延长线|(?:围成|围合|合围)(?:的)?(?:区域|范围|片区)?|以内(?:区域|范围)?)"
)
_NON_ROAD_BRIDGE_RE = re.compile(
    r"(?:社区|行政村|自然村|居委会|村委会|花园|小区|新村|大厦|公寓|广场|山庄|别墅|公馆"
    r"|家园|雅苑|名苑|华庭|豪庭|锦园|佳园|宿舍|大院|小学|学校|中学|幼儿园|\d+号|\d+栋)"
)
_GENERIC_NON_DIVIDER_NAMES = frozenset({"街道", "道路", "路线"})


def extract_policy_salient_dividers(
    policy_texts: list[str],
    osm_names: set[str],
) -> dict[str, int]:
    """Count how many public policy entries cite each OSM road/waterway name as a spatial boundary."""
    clean_candidates = [
        nm for nm in sorted(osm_names)
        if len(nm) >= 2 and nm.endswith(VALID_DIVIDER_SUFFIX) and nm not in _GENERIC_NON_DIVIDER_NAMES
    ]
    if not clean_candidates or not policy_texts:
        return {}

    joined_blob = "\n".join(policy_texts)
    active_candidates = [nm for nm in clean_candidates if nm in joined_blob]
    if not active_candidates:
        return {}

    longer_map = {
        nm: [big for big in active_candidates if len(big) > len(nm) and big.endswith(nm)]
        for nm in active_candidates
    }
    counts: dict[str, int] = {}
    for nm in active_candidates:
        sub_texts = [txt for txt in policy_texts if nm in txt]
        if not sub_texts:
            continue
        esc = re.escape(nm)
        # Pattern 1: <road> (or road chain A路、B路 / Road1→Road2) followed by boundary/enclosure marker
        pat_after = re.compile(
            _DIVIDER_VALID_LEFT_RE + r"(" + esc + r")" + _DIVIDER_NOT_ENTITY_SFX_RE + _DIVIDER_OPT_EXT_RE
            + r"(?:(?P<bridge>\s*(?:[、→—－\-~～]|以及|[和与及])[^；;。，,：\n]{1,64}?))?"
            + _DIVIDER_BND_SFX_RE
        )
        # Pattern 2: directional/prepositional prefix (with or without colon) followed by standalone <road>
        pat_before = re.compile(
            r"(?:(?<!以)[东西南北][至起抵临达止]|以|沿|由|自|[→—－~～])[:：\s]*"
            r"(?:(?:（[^（）]*）|\([^()]*\)|[^；;。，,\n（）()]){0,36}?)"
            + _DIVIDER_VALID_LEFT_RE + r"(" + esc + r")" + _DIVIDER_NOT_ENTITY_SFX_RE
            + r"(?:(?![\u4e00-\u9fa5])|(?=[的以之与和及至起抵临达止延伸段东西南北中一二三四两合围为界]))"
        )
        longers = longer_map[nm]
        c = 0
        for txt in sub_texts:
            matched = False
            for m in pat_after.finditer(txt):
                end_pos = m.end(1)
                if longers and any(end_pos >= len(bg) and txt[end_pos - len(bg) : end_pos] == bg for bg in longers):
                    continue
                br = m.group("bridge")
                if br and _NON_ROAD_BRIDGE_RE.search(br):
                    continue
                matched = True
                break
            if not matched:
                for m in pat_before.finditer(txt):
                    end_pos = m.end(1)
                    if longers and any(end_pos >= len(bg) and txt[end_pos - len(bg) : end_pos] == bg for bg in longers):
                        continue
                    matched = True
                    break
            if matched:
                c += 1
        if c > 0:
            counts[nm] = int(c)
    return counts


def _assign_enclosure_ids(points_xy: np.ndarray, line_geoms: list[shapely.Geometry], bbox: shapely.Geometry) -> np.ndarray:
    """Partition `bbox` by `line_geoms` via `shapely.polygonize` and map `points_xy` to integer cell IDs."""
    n = len(points_xy)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    if not line_geoms:
        return np.zeros(n, dtype=np.int32)

    clipped = [shapely.intersection(g, bbox) for g in line_geoms]
    clipped = [g for g in clipped if not shapely.is_empty(g)]
    if not clipped:
        return np.zeros(n, dtype=np.int32)

    merged = shapely.unary_union([shapely.boundary(bbox), *clipped])
    polys = list(shapely.get_parts(shapely.polygonize([merged])))
    if not polys:
        return np.zeros(n, dtype=np.int32)

    ptree = shapely.STRtree(polys)
    pts_g = shapely.points(points_xy)
    q_i, p_i = ptree.query(pts_g, predicate="within")
    cell_ids = np.arange(n, dtype=np.int32) + len(polys) + 16
    cell_ids[q_i] = p_i.astype(np.int32)

    # Fallback for points sitting exactly on a boundary line: nearest polygon
    on_bnd = np.flatnonzero(cell_ids >= len(polys) + 16)
    if len(on_bnd) > 0:
        near_p = ptree.nearest(pts_g[on_bnd])
        cell_ids[on_bnd] = near_p.astype(np.int32)
    return cell_ids


def _extract_atomic_crossing_xy(geoms: np.ndarray | list[shapely.Geometry]) -> tuple[np.ndarray, np.ndarray]:
    """Unpack Point/MultiPoint/LineString/GeometryCollection intersections into atomic crossing coordinates & parent indices."""
    arr = np.asarray(geoms, dtype=object)
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.intp)
    cur_geoms = arr
    cur_parent = np.arange(len(arr), dtype=np.intp)
    for _ in range(3):
        non_empty = ~shapely.is_empty(cur_geoms)
        cur_geoms = cur_geoms[non_empty]
        cur_parent = cur_parent[non_empty]
        if len(cur_geoms) == 0:
            return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.intp)
        type_ids = shapely.get_type_id(cur_geoms)
        if np.all(np.isin(type_ids, (0, 1, 3))):
            break
        parts, sub_idx = shapely.get_parts(cur_geoms, return_index=True)
        cur_geoms = parts
        cur_parent = cur_parent[sub_idx]

    type_ids = shapely.get_type_id(cur_geoms)
    pts = np.empty(len(cur_geoms), dtype=object)
    is_pt = type_ids == 0
    is_ln = type_ids == 1
    other = ~(is_pt | is_ln)
    if np.any(is_pt):
        pts[is_pt] = cur_geoms[is_pt]
    if np.any(is_ln):
        pts[is_ln] = shapely.line_interpolate_point(cur_geoms[is_ln], 0.5, normalized=True)
    if np.any(other):
        pts[other] = shapely.point_on_surface(cur_geoms[other])
    xy = np.column_stack([shapely.get_x(pts), shapely.get_y(pts)]).astype(np.float64)
    return xy, cur_parent


def build_purified_barrier_network(
    ways: list[dict[str, Any]],
    policy_divider_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Construct purified 3D-filtered barrier geometries, bridge KDTree, and enclosure line sets."""
    div_counts = policy_divider_counts or {}

    river_geoms: list[shapely.Geometry] = []
    surface_road_geoms: list[shapely.Geometry] = []
    active_geoms: list[shapely.Geometry] = []
    active_base_costs: list[float] = []
    active_is_river: list[bool] = []
    active_is_poldiv: list[bool] = []

    pol_lines: list[shapely.Geometry] = []
    macro_lines: list[shapely.Geometry] = []
    meso_lines: list[shapely.Geometry] = []

    stats = collections.Counter()

    bridge_road_geoms: list[shapely.Geometry] = []
    for w in ways:
        cls = str(w.get("cls", ""))
        nm = str(w.get("name") or "").strip()
        g = shapely.linestrings(w["xy"])
        # Apply 3D tunnel filtering to underground road/rail tunnels while preserving continuous river barriers.
        is_tunnel = bool(w.get("tunnel", False)) and cls != "river"
        is_bridge = bool(w.get("bridge", False))

        cite_cnt = int(div_counts.get(nm, 0)) if not is_tunnel else 0
        s_pol = min(1.0, float(np.log1p(cite_cnt) / np.log(6.0))) if cite_cnt > 0 else 0.0

        if cls == "rail":
            if is_tunnel or (SUBWAY_PAT.search(nm) and cite_cnt == 0):
                stats["filtered_subway_or_rail_tunnel"] += 1
                continue
            if is_bridge:
                stats["filtered_elevated_rail_bridge"] += 1
                if cite_cnt > 0:
                    pol_lines.append(g)
                    active_geoms.append(g)
                    active_base_costs.append(float(180.0 * s_pol))
                    active_is_river.append(False)
                    active_is_poldiv.append(True)
                    stats["policy_divider_segments"] += 1
                continue
            base_cost = 360.0
            is_riv = False
            stats["surface_rail"] += 1
            pol_lines.append(g)
            macro_lines.append(g)
            meso_lines.append(g)
        elif is_tunnel:
            stats["filtered_road_tunnel"] += 1
            continue
        elif cls == "river":
            river_geoms.append(g)
            base_cost = 380.0
            is_riv = True
            stats["river"] += 1
            pol_lines.append(g)
            macro_lines.append(g)
            meso_lines.append(g)
        elif cls == "major":
            is_riv = False
            if EXPRESS_PAT.search(nm):
                base_cost = 340.0
                stats["expressway"] += 1
                macro_lines.append(g)
                meso_lines.append(g)
            else:
                if is_bridge:
                    bridge_road_geoms.append(g)
                else:
                    surface_road_geoms.append(g)
                base_cost = 240.0
                stats["arterial"] += 1
                meso_lines.append(g)
            if cite_cnt > 0:
                pol_lines.append(g)
                macro_lines.append(g)
        elif cls == "secondary":
            if is_bridge:
                bridge_road_geoms.append(g)
            else:
                surface_road_geoms.append(g)
            base_cost = 90.0
            is_riv = False
            stats["secondary"] += 1
            if cite_cnt > 0:
                pol_lines.append(g)
                macro_lines.append(g)
                meso_lines.append(g)
        elif cls in ("tertiary", "local"):
            if is_bridge:
                bridge_road_geoms.append(g)
            else:
                surface_road_geoms.append(g)
            if cite_cnt == 0:
                stats["ignored_unmentioned_minor"] += 1
                continue
            base_cost = 40.0 if cls == "tertiary" else 25.0
            is_riv = False
            stats["policy_cited_minor"] += 1
            pol_lines.append(g)
            macro_lines.append(g)
            meso_lines.append(g)
        else:
            continue

        total_cost = base_cost + 180.0 * s_pol
        active_geoms.append(g)
        active_base_costs.append(float(total_cost))
        active_is_river.append(is_riv)
        active_is_poldiv.append(cite_cnt > 0)
        if cite_cnt > 0:
            stats["policy_divider_segments"] += 1

    # Detect surface/bridge road-over-river crossing points (exact atomic intersections, excluding elevated expressways)
    bridge_arr = np.zeros((0, 2), dtype=np.float64)
    if river_geoms and (bridge_road_geoms or surface_road_geoms):
        rv_arr_all = np.asarray(river_geoms, dtype=object)
        bxy_parts: list[np.ndarray] = []
        for rd_list, pred in ((bridge_road_geoms, "intersects"), (surface_road_geoms, "crosses")):
            if not rd_list:
                continue
            rd_arr = np.asarray(rd_list, dtype=object)
            rd_tree = shapely.STRtree(rd_list)
            rv_i, rd_i = rd_tree.query(rv_arr_all, predicate=pred)
            if len(rv_i) > 0:
                inter = shapely.intersection(rv_arr_all[rv_i], rd_arr[rd_i])
                pts_xy, _ = _extract_atomic_crossing_xy(inter)
                if len(pts_xy) > 0:
                    bxy_parts.append(pts_xy)
        if bxy_parts:
            bridge_arr = np.unique(np.round(np.vstack(bxy_parts), 3), axis=0)

    bridge_kdtree = cKDTree(bridge_arr) if len(bridge_arr) > 0 else None
    stats["detected_bridges"] = int(len(bridge_arr))

    geoms_arr = np.asarray(active_geoms, dtype=object)
    return {
        "tree": shapely.STRtree(active_geoms) if active_geoms else None,
        "geoms": geoms_arr,
        "costs": np.asarray(active_base_costs, dtype=np.float64),
        "is_river": np.asarray(active_is_river, dtype=bool),
        "is_poldiv": np.asarray(active_is_poldiv, dtype=bool),
        "bridge_kdtree": bridge_kdtree,
        "pol_lines": pol_lines,
        "macro_lines": macro_lines,
        "meso_lines": meso_lines,
        "stats": dict(stats),
    }


def compute_pairwise_corridor_impedance(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    net: dict[str, Any],
    *,
    elig_mask: np.ndarray | None = None,
    max_check_m: float = MAX_EXACT_CHECK_M,
    corridor_merge_m: float = CORRIDOR_MERGE_M,
    decay: float = CORRIDOR_DECAY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(straight_m, effective_m, impedance_m, poldiv_cross_score)` between `pts_a` and `pts_b`.

    Guarantees:
      1. Zero 3D tunnel/subway false positives.
      2. Bridge-permeability discount on waterways (`phi_riv in [0.25, 1.0]`).
      3. `45 m` 1D corridor de-duplication along each segment + diminishing-return multi-corridor sum.
      4. Smooth asymptotic tail beyond `max_check_m` so effective distance never drops across `max_check_m`.
    """
    a_xy = np.asarray(pts_a, dtype=np.float64)
    b_xy = np.asarray(pts_b, dtype=np.float64)
    straight = cdist(a_xy, b_xy)
    n_a, n_b = straight.shape
    if elig_mask is None:
        elig = np.ones((n_a, n_b), dtype=bool)
    else:
        elig = np.asarray(elig_mask, dtype=bool)

    imp = np.zeros((n_a, n_b), dtype=np.float64)
    pol_cross = np.zeros((n_a, n_b), dtype=np.float64)

    tree = net["tree"]
    if tree is not None and n_a > 0 and n_b > 0:
        cand_mask = elig & (straight > 1e-6) & (straight <= max_check_m)
        qa_all, qb_all = np.nonzero(cand_mask)

        geoms_arr = net["geoms"]
        costs_arr = net["costs"]
        is_riv_arr = net["is_river"]
        is_pol_arr = net["is_poldiv"]
        bkd = net["bridge_kdtree"]

        chunk = 8192
        for st in range(0, len(qa_all), chunk):
            qa = qa_all[st : st + chunk]
            qb = qb_all[st : st + chunk]
            pa = a_xy[qa]
            pb = b_xy[qb]
            seg_len = straight[qa, qb]
            segs = shapely.linestrings(np.stack([pa, pb], axis=1))

            s_hit, w_hit = tree.query(segs, predicate="crosses")
            if len(s_hit) == 0:
                continue

            raw_inter = shapely.intersection(segs[s_hit], geoms_arr[w_hit])
            ixy, p_idx_sub = _extract_atomic_crossing_xy(raw_inter)
            if len(ixy) == 0:
                continue
            s_hit = s_hit[p_idx_sub]
            w_hit = w_hit[p_idx_sub]
            ix = ixy[:, 0]
            iy = ixy[:, 1]

            # 1D projection t in [0, seg_len] meters from pa along segment (pa -> pb)
            dx = pb[s_hit, 0] - pa[s_hit, 0]
            dy = pb[s_hit, 1] - pa[s_hit, 1]
            t_proj = ((ix - pa[s_hit, 0]) * dx + (iy - pa[s_hit, 1]) * dy) / np.maximum(seg_len[s_hit], 1e-6)
            t_proj = np.clip(t_proj, 0.0, seg_len[s_hit])

            hit_cost = costs_arr[w_hit].copy()
            riv_mask = is_riv_arr[w_hit]
            if riv_mask.any() and bkd is not None:
                d_br, _ = bkd.query(np.column_stack([ix[riv_mask], iy[riv_mask]]), k=1)
                phi = 0.25 + 0.75 * (1.0 - np.exp(-np.asarray(d_br, dtype=np.float64) / 250.0))
                # Apply bridge permeability to the 380m river base portion
                pol_bonus = np.maximum(hit_cost[riv_mask] - 380.0, 0.0)
                hit_cost[riv_mask] = 380.0 * phi + pol_bonus

            hit_pol = is_pol_arr[w_hit].astype(np.float64)

            # Sort by (segment_index, 1D_projection_t) to merge collinear corridor crossings within 45m
            ord1 = np.lexsort((t_proj, s_hit))
            s_s = s_hit[ord1]
            t_s = t_proj[ord1]
            c_s = hit_cost[ord1]
            p_s = hit_pol[ord1]

            new_seg = np.empty(len(s_s), dtype=bool)
            new_seg[0] = True
            new_seg[1:] = s_s[1:] != s_s[:-1]

            dt = np.empty(len(s_s), dtype=np.float64)
            dt[0] = np.inf
            dt[1:] = t_s[1:] - t_s[:-1]
            new_corr = new_seg | (dt > corridor_merge_m)

            corr_starts = np.flatnonzero(new_corr)
            corr_seg = s_s[corr_starts]
            corr_cost = np.maximum.reduceat(c_s, corr_starts)
            corr_pol = np.maximum.reduceat(p_s, corr_starts)

            # Sort each segment's independent corridors descending by cost and apply decay^rank
            ord2 = np.lexsort((-corr_cost, corr_seg))
            cs_seg = corr_seg[ord2]
            cs_cost = corr_cost[ord2]
            cs_pol = corr_pol[ord2]

            u_segs, u_idx, u_cnts = np.unique(cs_seg, return_index=True, return_counts=True)
            ranks = np.arange(len(cs_seg)) - np.repeat(u_idx, u_cnts)
            w_decayed = cs_cost * (decay ** ranks)

            seg_imp = np.add.reduceat(w_decayed, u_idx)
            seg_pol = np.add.reduceat(cs_pol * (decay ** ranks), u_idx)

            imp[qa[u_segs], qb[u_segs]] = seg_imp
            pol_cross[qa[u_segs], qb[u_segs]] = seg_pol

        # Smooth sector-monotone continuation beyond max_check_m (eliminates any cliff at max_check_m!)
        near_checked = elig & (straight > 0.55 * max_check_m) & (straight <= max_check_m)
        tail_anchor = float(np.quantile(imp[near_checked], 0.75)) if np.any(near_checked) else 520.0
        tail_anchor = max(tail_anchor, 420.0)
        far_mask = elig & (straight > max_check_m)
        if np.any(far_mask):
            n_sec = 16
            sec_w = (2.0 * np.pi) / float(n_sec)
            sec_max = np.full((n_a, n_sec), tail_anchor, dtype=np.float64)
            qn_i, bn_i = np.nonzero(cand_mask)
            if len(qn_i) > 0:
                ang_n = np.arctan2(b_xy[bn_i, 1] - a_xy[qn_i, 1], b_xy[bn_i, 0] - a_xy[qn_i, 0])
                sn_i = np.clip(np.floor((ang_n + np.pi) / sec_w).astype(np.int32), 0, n_sec - 1)
                np.maximum.at(sec_max, (qn_i, sn_i), imp[qn_i, bn_i])
            qf_i, bf_i = np.nonzero(far_mask)
            ang_f = np.arctan2(b_xy[bf_i, 1] - a_xy[qf_i, 1], b_xy[bf_i, 0] - a_xy[qf_i, 0])
            sf_i = np.clip(np.floor((ang_f + np.pi) / sec_w).astype(np.int32), 0, n_sec - 1)
            base_f = sec_max[qf_i, sf_i]
            slope_f = np.maximum(0.18, 0.25 * base_f / max(float(max_check_m), 1.0))
            imp[qf_i, bf_i] = base_f + slope_f * (straight[qf_i, bf_i] - max_check_m)

    d_eff = straight + imp
    return (
        np.where(elig, straight, np.inf),
        np.where(elig, d_eff, np.inf),
        np.where(elig, imp, 0.0),
        np.where(elig, pol_cross, 0.0),
    )


def recover_exact_campus_xy_from_pack(base_pack: dict[str, Any]) -> np.ndarray:
    """Recover exact `(S, 2)` campus coordinates matching `base_pack['dist_qs']` via trilateration."""
    coords = np.asarray(base_pack["coords"], dtype=np.float64)
    dist_qs = np.asarray(base_pack["dist_qs"], dtype=np.float64)
    vc = np.asarray(base_pack["valid_camp"], dtype=bool)
    n_q, n_s = dist_qs.shape
    sch_xy = np.zeros((n_s, 2), dtype=np.float64)
    if n_q < 3 or not vc.any():
        return sch_xy

    sub_idx = np.linspace(0, n_q - 1, min(n_q, 48), dtype=int)
    pts = coords[sub_idx]
    a_mat = 2.0 * (pts[1:] - pts[0])
    p_norm_diff = np.sum(pts[1:] ** 2, axis=1) - float(np.sum(pts[0] ** 2))
    for s in np.flatnonzero(vc):
        d = dist_qs[sub_idx, s]
        rhs = (d[0] ** 2 - d[1:] ** 2) + p_norm_diff
        sol, *_ = np.linalg.lstsq(a_mat, rhs, rcond=None)
        sch_xy[s] = sol
    return sch_xy


def load_district_policy_texts(root: Path, city_key: str, city_name_zh: str, district: str) -> list[str]:
    """Load public policy clause texts for `(city, district)` from `policy.csv` (falling back to `policy_text.txt` only when absent)."""
    texts: list[str] = []
    pol_csv = root / "data" / "tabular_catalog" / "policy.csv"
    if pol_csv.is_file():
        with pol_csv.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["city"] == city_name_zh and r["district"] == district and r["text"]:
                    texts.append(r["text"])
    if not texts:
        raw_txt = root / "data" / city_key / "raw" / district / "policy_text.txt"
        if raw_txt.is_file():
            for block in raw_txt.read_text(encoding="utf-8").split("\n## "):
                if block.strip():
                    texts.append(block)
    return texts


def compile_district_spatial_barrier_bundle(
    root: Path,
    city_key: str,
    city_name_zh: str,
    district: str,
    base_pack: dict[str, Any],
    ways: list[dict[str, Any]],
) -> dict[str, Any]:
    """Precompute purified reference pack, campus/reference barrier matrices, and planar enclosures for one district."""
    osm_names = {str(w.get("name") or "").strip() for w in ways if w.get("name")}
    pol_texts = load_district_policy_texts(root, city_key, city_name_zh, district)
    div_counts = extract_policy_salient_dividers(pol_texts, osm_names)
    net = build_purified_barrier_network(ways, div_counts)

    coords = np.asarray(base_pack["coords"], dtype=np.float64)
    refs = np.asarray(base_pack["unit_xy"], dtype=np.float64)
    sids = list(base_pack["school_ids"])
    vc = np.asarray(base_pack["valid_camp"], dtype=bool)
    sch_xy = recover_exact_campus_xy_from_pack(base_pack)

    # Bounding box covering all sites, references, and valid campuses in the district
    pts_stack = [coords]
    if len(refs) > 0:
        pts_stack.append(refs)
    if vc.any():
        pts_stack.append(sch_xy[vc])
    all_pts = np.vstack(pts_stack)
    xmin, ymin = all_pts.min(axis=0) - 2000.0
    xmax, ymax = all_pts.max(axis=0) + 2000.0
    bbox = shapely.box(float(xmin), float(ymin), float(xmax), float(ymax))

    n_q, n_r, n_s = len(coords), len(refs), len(sids)
    cat_pts = np.vstack([coords, refs, sch_xy])
    pol_cells = _assign_enclosure_ids(cat_pts, net["pol_lines"], bbox)
    macro_cells = _assign_enclosure_ids(cat_pts, net["macro_lines"], bbox)
    meso_cells = _assign_enclosure_ids(cat_pts, net["meso_lines"], bbox)

    q_pol, r_pol, s_pol_cell = pol_cells[:n_q], pol_cells[n_q : n_q + n_r], pol_cells[n_q + n_r :]
    q_mac, r_mac, s_mac_cell = macro_cells[:n_q], macro_cells[n_q : n_q + n_r], macro_cells[n_q + n_r :]
    q_mes, r_mes, s_mes_cell = meso_cells[:n_q], meso_cells[n_q : n_q + n_r], meso_cells[n_q + n_r :]

    # 1. Query <-> Reference (`q <-> u`, strictly cross-group `groups[q] != unit_grp[u]`)
    elig_qr = (base_pack["groups"][:, None] != base_pack["unit_grp"][None, :]) & (base_pack["unit_mat"].sum(axis=1)[None, :] > 0.5)
    d_raw_qr, d_eff_qr, imp_qr, pol_qr = compute_pairwise_corridor_impedance(coords, refs, net, elig_mask=elig_qr)
    purified_pack = retrieval_pack(base_pack, d_eff_qr)

    # 2. Query <-> School Campus (`q <-> s`, on `valid_camp`)
    elig_qs = np.broadcast_to(vc[None, :], (n_q, n_s))
    d_raw_qs, d_eff_qs, imp_qs, pol_qs = compute_pairwise_corridor_impedance(coords, sch_xy, net, elig_mask=elig_qs)

    return {
        "district": district,
        "divider_counts": div_counts,
        "network_stats": net["stats"],
        "purified_pack": purified_pack,
        "d_raw_qr": d_raw_qr.astype(np.float32),
        "d_eff_qr": d_eff_qr.astype(np.float32),
        "imp_qr": imp_qr.astype(np.float32),
        "d_raw_qs": d_raw_qs.astype(np.float32),
        "d_eff_qs": d_eff_qs.astype(np.float32),
        "imp_qs": imp_qs.astype(np.float32),
        "pol_qs": pol_qs.astype(np.float32),
        "q_cells": (q_pol, q_mac, q_mes),
        "r_cells": (r_pol, r_mac, r_mes),
        "s_cells": (s_pol_cell, s_mac_cell, s_mes_cell),
    }


def extract_psb12_features(
    base_pack: dict[str, Any],
    neural_d: dict[str, Any],
    psb_bundle: dict[str, Any],
    query_indices: np.ndarray,
    *,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.0,
) -> np.ndarray:
    """Extract `(len(query_indices), S, 12)` Policy-Salient & Topological Barrier features (`PSB12`).

    Columns `0..5` (`Campus6D`): Estate–Campus topological co-enclosure & relative barrier advantage.
    Columns `6..11` (`Ref6D`)  : Estate–Reference superblock-gated & purified barrier consensus.

    When `censor_rng` and `censor_prob > 0` are passed, applies the exact same batch school-drop
    schedule (`256`-row chunks, `55%` batch gate, `censor_prob` school drop) as `slice_task_fast`
    in `custom_set_tree.py` so source training never overfits to uncensored G1 reference shortcuts.
    """
    q_idx = np.asarray(query_indices, dtype=int)
    n_out = len(q_idx)
    vc = np.asarray(base_pack["valid_camp"], dtype=bool)
    s_len = len(vc)
    unit_mat = np.asarray(base_pack["unit_mat"], dtype=np.float32)
    u_ref_sch = unit_mat.argmax(axis=1) if len(unit_mat) > 0 else np.zeros(0, dtype=int)

    # Eligibility mask combining public policy exclusions (`exc_sets`), district scope, and plausibility
    dist_name = str(base_pack.get("district", ""))
    sids_list = [str(s) for s in base_pack.get("school_ids", ())]
    if dist_name and any(s.startswith(f"{dist_name}:") for s in sids_list):
        in_dist = np.array([s.startswith(f"{dist_name}:") for s in sids_list], dtype=bool)
    else:
        in_dist = np.ones(s_len, dtype=bool)

    not_exc = np.broadcast_to(in_dist[None, :], (n_out, s_len)).copy()
    exc_sets = base_pack.get("exc_sets")
    if exc_sets is not None:
        for ri_loc, q_orig in enumerate(q_idx):
            exc_q = exc_sets[int(q_orig)]
            if exc_q:
                not_exc[ri_loc, list(exc_q)] = False

    hs_last = neural_d["h_self"][q_idx, :, -1]
    ood_c3 = neural_d["ood_flags"][q_idx, :, 3]
    elig_s = not_exc & (hs_last > 0.05) & (ood_c3 < 0.85)
    too_few = elig_s.sum(axis=1, keepdims=True) < 2
    elig_s = np.where(too_few, not_exc, elig_s)
    elig_s = np.where(elig_s.sum(axis=1, keepdims=True) < 1, True, elig_s)

    q_pol, q_mac, q_mes = (arr[q_idx] for arr in psb_bundle["q_cells"])
    r_pol, r_mac, r_mes = psb_bundle["r_cells"]
    s_pol, s_mac, s_mes = psb_bundle["s_cells"]

    # --- Group A: Estate <-> Campus (`6D`) ---
    vc_f = vc[None, :].astype(np.float32)
    same_meso_qs = ((q_mes[:, None] == s_mes[None, :]) & vc[None, :]).astype(np.float32)
    same_pol_qs = ((q_pol[:, None] == s_pol[None, :]) & vc[None, :]).astype(np.float32)

    d_raw_qs = psb_bundle["d_raw_qs"][q_idx].astype(np.float64)
    d_eff_qs = psb_bundle["d_eff_qs"][q_idx].astype(np.float64)
    imp_qs = psb_bundle["imp_qs"][q_idx].astype(np.float64)

    d_eff_clamped = np.where(np.isfinite(d_eff_qs) & vc[None, :], d_eff_qs, 25000.0)
    d_raw_clamped = np.where(np.isfinite(d_raw_qs) & vc[None, :], d_raw_qs, 25000.0)
    unblk_prox_qs = np.exp(-np.clip(d_eff_clamped, 0.0, 25000.0) / 650.0) * vc_f

    elig_camp = elig_s & vc[None, :]
    has_any_ec = elig_camp.any(axis=1, keepdims=True)
    eff_for_min = np.where(elig_camp, d_eff_clamped, np.where(vc[None, :], d_eff_clamped, 1e6))
    min_eff = np.amin(eff_for_min, axis=1, keepdims=True)
    # Monotone +1: 0 for closest effective campus, negative for farther/blocked campuses
    deff_log_ratio_qs = np.clip(np.log((min_eff + 80.0) / (d_eff_clamped + 80.0)), -5.0, 0.0) * vc_f

    if s_len >= 2:
        neg_deff = np.where(elig_camp | (~has_any_ec & vc[None, :]), -d_eff_clamped, -1e7)
        ord2 = np.argsort(-neg_deff, axis=1, kind="stable")[:, :2]
        i0, i1 = ord2[:, 0:1], ord2[:, 1:2]
        v0 = np.take_along_axis(neg_deff, i0, axis=1)
        v1 = np.take_along_axis(neg_deff, i1, axis=1)
        s_ar = np.arange(s_len)[None, :]
        rival_best_neg = np.where(s_ar == i0, v1, v0)
        rival_best_d = np.where(rival_best_neg < -5e6, d_eff_clamped, -rival_best_neg)
        deff_gap_top1_qs = np.clip((rival_best_d - d_eff_clamped) / 1000.0, -5.0, 5.0) * vc_f
    else:
        deff_gap_top1_qs = np.zeros((n_out, s_len), dtype=np.float64)

    raw_for_euc = np.where(elig_camp | (~has_any_ec & vc[None, :]), d_raw_clamped, 1e7)
    euc_best_idx = np.argmin(raw_for_euc, axis=1, keepdims=True)
    imp_euc_best = np.take_along_axis(imp_qs, euc_best_idx, axis=1)
    imp_adv_vs_euc = np.tanh((imp_euc_best - imp_qs) / 250.0) * vc_f

    # --- Group B: Estate <-> Reference (`6D`, chunk-aligned with `slice_task_fast` censoring) ---
    d_raw_qr = psb_bundle["d_raw_qr"][q_idx].astype(np.float64)
    d_eff_qr = psb_bundle["d_eff_qr"][q_idx].astype(np.float64)

    pur_vote = np.zeros((n_out, s_len), dtype=np.float32)
    pur_gap1 = np.zeros((n_out, s_len), dtype=np.float32)
    enc_vote = np.zeros((n_out, s_len), dtype=np.float32)
    enc_gap1 = np.zeros((n_out, s_len), dtype=np.float32)
    vor_marg = np.zeros((n_out, s_len), dtype=np.float32)
    meso_sup = np.zeros((n_out, s_len), dtype=np.float32)

    if len(unit_mat) > 0:
        u_bool = unit_mat > 0.5
        for lo in range(0, n_out, 256):
            hi = min(lo + 256, n_out)
            bsz = hi - lo

            # Mirror exact RNG draw order of `slice_task_fast(task, np.arange(lo, hi), ...)`
            drop_u = np.zeros(len(unit_mat), dtype=bool)
            if censor_rng is not None and censor_prob > 0.0 and censor_rng.random() < 0.55:
                drop_s = censor_rng.random(s_len) < censor_prob
                if drop_s.any():
                    drop_u = u_bool[:, drop_s].any(axis=1)

            dr_b = d_raw_qr[lo:hi].copy()
            de_b = d_eff_qr[lo:hi].copy()
            if drop_u.any():
                dr_b[:, drop_u] = np.inf
                de_b[:, drop_u] = np.inf

            qm_b = q_mes[lo:hi, None]
            qp_b = q_pol[lo:hi, None]
            qmac_b = q_mac[lo:hi, None]
            same_mes_ru = qm_b == r_mes[None, :]
            same_pol_ru = (qp_b == r_pol[None, :]) & (qmac_b == r_mac[None, :])

            # Enclosure topological gate: 1.0 same superblock, 0.35 same policy/macro compartment, 0.08 across barrier
            enc_gate = np.where(same_mes_ru, 1.0, np.where(same_pol_ru, 0.35, 0.08))

            # Support mass inside the query's own superblock
            w_meso_raw = np.where(np.isfinite(dr_b) & same_mes_ru, np.exp(-np.clip(dr_b, 0.0, 20000.0) / VOTE_SCALE_M), 0.0)
            sup_b = np.log1p(w_meso_raw.sum(axis=1)).astype(np.float32)
            meso_sup[lo:hi] = sup_b[:, None]

            for bi in range(bsz):
                row_de = de_b[bi]
                elig_u = np.flatnonzero(np.isfinite(row_de))
                if len(elig_u) == 0:
                    continue
                k_sel = elig_u[np.argsort(row_de[elig_u], kind="stable")[:REF_K]]
                d_k = row_de[k_sel]
                wk_p = np.exp(-(d_k - d_k[0]) / VOTE_SCALE_M)
                wk_p /= max(float(wk_p.sum()), 1e-12)
                pv = (wk_p @ unit_mat[k_sel]).astype(np.float64)
                pur_vote[lo + bi] = pv.astype(np.float32)

                # Enclosure-gated kernel over top-32 purified candidates
                k32 = elig_u[np.argsort(row_de[elig_u], kind="stable")[:32]]
                d_32 = row_de[k32]
                wk_e = np.exp(-(d_32 - d_32[0]) / VOTE_SCALE_M) * enc_gate[bi, k32]
                wk_e /= max(float(wk_e.sum()), 1e-12)
                ev = (wk_e @ unit_mat[k32]).astype(np.float64)
                enc_vote[lo + bi] = ev.astype(np.float32)

                # Barrier-effective Voronoi anchor margin (in km, clamped [-4, 4])
                d_u_km = np.minimum(row_de[elig_u] / 1000.0, 6.0)
                ub_sub = u_bool[elig_u]  # (E, S)
                d_self = np.where(ub_sub, d_u_km[:, None], 6.0).min(axis=0)
                d_riv = np.where(~ub_sub, d_u_km[:, None], 6.0).min(axis=0)
                vor_marg[lo + bi] = np.clip(d_riv - d_self, -4.0, 4.0).astype(np.float32)

            if s_len >= 2:
                el_b = elig_s[lo:hi]
                s_ar = np.arange(s_len)[None, :]
                for src_arr, dst_gap in ((pur_vote[lo:hi], pur_gap1), (enc_vote[lo:hi], enc_gap1)):
                    masked = np.where(el_b, src_arr, -1e4)
                    ord_v = np.argsort(-masked, axis=1, kind="stable")[:, :2]
                    t0, t1 = ord_v[:, 0:1], ord_v[:, 1:2]
                    mv0 = np.take_along_axis(masked, t0, axis=1)
                    mv1 = np.take_along_axis(masked, t1, axis=1)
                    rb = np.where(s_ar == t0, mv1, mv0)
                    rb = np.where(rb < -5e3, 0.0, rb)
                    dst_gap[lo:hi] = np.clip(src_arr - rb, -1.0, 1.0).astype(np.float32)

    out = np.stack(
        [
            same_meso_qs.astype(np.float32),
            same_pol_qs.astype(np.float32),
            unblk_prox_qs.astype(np.float32),
            deff_log_ratio_qs.astype(np.float32),
            deff_gap_top1_qs.astype(np.float32),
            imp_adv_vs_euc.astype(np.float32),
            pur_vote,
            pur_gap1,
            enc_vote,
            enc_gap1,
            vor_marg,
            meso_sup,
        ],
        axis=-1,
    )
    return out.astype(np.float32)
