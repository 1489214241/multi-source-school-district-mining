"""Stage-1 Gold-Blind 12-Fold x 3-Seed Runner: Sparse-Reference & Anchor-Free Spatial Inference Study.

Strictly enforces Stage-1 Gold-blindness via `audit_guard.py` (`install_blind_audit_hook` installed
at import time, blocking `data/gold/`, `.geojson`, `verification/`, and any scored files), and seals
`12 folds x 3 seeds` predictions across all `9,772` public rows (`7,559` labeled groups / `4,542`
`Rule-Unknown` hard groups) for 10 controlled arms:

  1. `B0_PolicyOnly`            : Symbolic policy rules + nearest unexcluded campus fallback
  2. `Arm1_DirectRaw_XGB`       : Unconstrained 27D raw public policy+map 3-seed XGBoost (no cross-estate refs)
  3. `Arm2_NoRefFeasible_XGB`   : Exact same 27D raw 3-seed XGBoost + Module-01A symbolic feasibility & closure
  4. `Base_XGB_Auto`            : Existing full compiled framework (`Fair_XGBoost_AutoRegime`)
  5. `MechA_EDS_XGB_Auto`       : `Base_XGB_Auto` + Mechanism A ONLY (`EDS` Null-Sink kernel, algebraic full-tensor
                                  reference shrinkage, synchronized school + spatial-hole censoring, decoder annealing)
  6. `MechB_GeoPrior_XGB_Auto`  : `Base_XGB_Auto` + Mechanism B ONLY (`+24D GeoPrior`: scale-invariant purified
                                  barrier Huff-Voronoi, enhanced chain-divider planar enclosures, self-boundary
                                  crossing & local directional half-planes, school-catalog IDF geo-lexical grounding)
  7. `SparseAware_XGB_Auto`     : Combined `MechA_EDS + MechB_GeoPrior` on 3-seed XGBoost (`EDS-AutoRegime`)
  8. `Base_SetTabM_Auto`        : Reloaded sealed 3-seed `Set-TabM` (`max_reload_err == 0.0`) + `AutoRegime`
  9. `SparseAware_SetTabM_Auto` : Combined `EDS + GeoPrior` on 3-seed `Set-TabM` + `EDS-AutoRegime`
 10. `SparseAware_Ensemble_Auto`: Source-calibrated dual-backbone synergy (`SparseAware_XGB + SparseAware_SetTabM`)
"""
from __future__ import annotations

import collections
import datetime
import gc
import math
import os
from pathlib import Path
import pickle
import re
import sys
import time
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
sys.dont_write_bytecode = True

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT_GUESS = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT_GUESS / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from multisource_zoning.audit_guard import (  # noqa: E402
    REPO_ROOT,
    _GUARD_STATE,
    install_blind_audit_hook,
    load_registry,
    read_json,
    set_guard_stage,
    sha256_file,
)

STUDY_DIR = REPO_ROOT / "outputs" / "sparse_ref_study_20261202"
STAGE1_OUT = STUDY_DIR / "stage1_blind"
install_blind_audit_hook(write_root=STAGE1_OUT)

import numpy as np  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
import shapely  # noqa: E402
import torch  # noqa: E402
import xgboost as xgb  # noqa: E402

from multisource_zoning.baselines import (  # noqa: E402
    calibrate_marginal_on_sources,
    decode_marginal_target,
    predict_b0_policy_only,
)
from multisource_zoning.compiler import PolicySpatialCompiler  # noqa: E402
from multisource_zoning.decoder import (  # noqa: E402
    calibrate_auto_only_standalone,
    decode_target_unified,
)
from multisource_zoning.decoder_core import MARGINAL_THRESH_GRID  # noqa: E402
from multisource_zoning.reference_distance import build_line_indexes  # noqa: E402
from multisource_zoning.schemas import sigmoid_np  # noqa: E402
from multisource_zoning.set_tabm import (  # noqa: E402
    build_fold_gpu_cache,
    quick_val_jaccard,
    reload_set_tabm_3seeds,
)
from multisource_zoning.v13_data import (  # noqa: E402
    attach_source_val_preds,
    load_compiled_city_view,
    load_three_source_supervision,
    serialize_cal_slim,
    write_stage1_json,
)
from sparse_ref_methods import (  # noqa: E402
    calibrate_eds_auto_standalone,
    compile_city_sparse_bundles,
    decode_eds_target,
    fit_anchor_free_xgb_3seeds,
    fit_controlled_xgb_3seeds,
    fuse_epistemic_logits_on_3_sources,
    load_public_catalogs_and_raw,
    train_anchor_free_set_tabm_3seeds,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BARRIER_PENALTIES = np.asarray(PolicySpatialCompiler().barrier_penalties, dtype=np.float64)

GENERIC_SUFFIX_RE = re.compile(
    r"(?:一|二|三|四|五|六|七|八|九|十|\d+)?(?:期|区|栋|幢|号院|号楼)$"
    r"|(?:住宅小区|花园|小区|新村|公寓|大厦|广场|家园|雅苑|名苑|华庭|豪庭|锦园|佳园|山庄|别墅|国际|中心|公馆|御园|府|苑|庭|园|城|里|居|阁)$"
)
EXC_CLAUSE_SPLIT_RE = re.compile(r"[；;。\n]")
EXC_MARKER_RE = re.compile(r"(不含|不包括|除外|以外|不属)")
VALID_ROAD_SUFFIX = (
    "大道", "高速", "快速", "公路", "大路", "东路", "西路", "南路", "北路", "中路",
    "支路", "辅路", "环路", "路", "街", "道", "巷", "弄",
    "河", "江", "涌", "港", "渠", "溪", "水", "运河", "铁路", "高铁", "线",
)


def _clean_text(s: str) -> str:
    return re.sub(r"[\s\(\)（）【】\[\]“”\"'、，,：:；;。·\-—_]", "", str(s or ""))


def _char_bigrams(s: str) -> set[str]:
    c = _clean_text(s)
    if len(c) < 2:
        return {c} if c else set()
    return {c[i : i + 2] for i in range(len(c) - 1)}


def _extract_core_names(raw_names: list[str], district_name: str) -> tuple[set[str], set[str]]:
    full_set: set[str] = set()
    core_set: set[str] = set()
    d_short = district_name.replace("区", "")
    stop_words = {district_name, d_short, "深圳", "长沙", "杭州", "小学", "学校", "社区", "街道", "新村", "花园", "小区"}
    for nm in raw_names:
        c = _clean_text(nm)
        c_strip_d = c[len(d_short) :] if (d_short and c.startswith(d_short) and len(c) > len(d_short) + 2) else c
        for cand in (c, c_strip_d):
            if len(cand) >= 2 and cand not in stop_words:
                full_set.add(cand)
                core = GENERIC_SUFFIX_RE.sub("", GENERIC_SUFFIX_RE.sub("", cand))
                if len(core) >= 2 and core not in stop_words and not core.endswith(("路", "街", "道")):
                    core_set.add(core)
    return full_set, core_set


def _build_district_osm_named_geoms(osm_lines: list[dict[str, Any]], coords: np.ndarray) -> dict[str, shapely.Geometry]:
    xmin, ymin = coords.min(axis=0) - 3500.0
    xmax, ymax = coords.max(axis=0) + 3500.0
    bbox = shapely.box(float(xmin), float(ymin), float(xmax), float(ymax))
    by_name: dict[str, list[shapely.Geometry]] = collections.defaultdict(list)
    for ln in osm_lines:
        nm = str(ln.get("name") or "").strip()
        if len(nm) < 2:
            continue
        if not (nm.endswith(VALID_ROAD_SUFFIX) or nm in {"湘江", "浏阳河", "钱塘江", "富春江", "浦阳江", "东江", "观澜河", "龙岗河"}):
            continue
        g = shapely.linestrings(ln["xy"])
        if shapely.intersects(g, bbox):
            by_name[nm].append(shapely.intersection(g, bbox))
    out: dict[str, shapely.Geometry] = {}
    for nm, gs in by_name.items():
        ne = [g for g in gs if not shapely.is_empty(g)]
        if ne:
            out[nm] = shapely.unary_union(ne) if len(ne) > 1 else ne[0]
    return out


def _extract_school_directional_rule_names(pos_text: str, named_geoms: dict[str, shapely.Geometry]) -> list[tuple[str, int, int]]:
    if not pos_text or not named_geoms:
        return []
    rules: list[tuple[str, int, int]] = []
    seen: set[tuple[str, int, int]] = set()
    present_names = [nm for nm in named_geoms if nm in pos_text]
    for nm in present_names:
        esc = re.escape(nm)
        for d_ch, axis, sign in (("东", 0, -1), ("西", 0, 1), ("南", 1, 1), ("北", 1, -1)):
            if re.search(rf"{d_ch}[至起抵临达止][:：\s]*[^；;。，,\n]{{0,18}}?{esc}", pos_text) and (nm, axis, sign) not in seen:
                seen.add((nm, axis, sign))
                rules.append((nm, axis, sign))
        for d_ch, axis, sign in (("东", 0, 1), ("西", 0, -1), ("南", 1, -1), ("北", 1, 1)):
            if re.search(rf"{esc}(?:以{d_ch}|{d_ch}侧|{d_ch}面|{d_ch}边)", pos_text) and (nm, axis, sign) not in seen:
                seen.add((nm, axis, sign))
                rules.append((nm, axis, sign))
    return rules


def build_raw27_features_for_city(
    city_key: str,
    districts: list[str],
    packs_by_d: dict[str, dict[str, Any]],
    catalogs: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute exact 27D raw `(estate, school)` features for `Arm1_DirectRaw_XGB` and `Arm2_NoRefFeasible_XGB`."""
    schools_by_id = catalogs["schools_csv"]
    sites_by_ds = catalogs["sites_csv"]
    policy_by_sid = catalogs["policy_csv"]

    raw_city_dir = REPO_ROOT / "data" / city_key / "raw"
    with open(raw_city_dir / "map" / "osm_lines.pkl", "rb") as f:
        osm_lines = pickle.load(f)
    line_trees = build_line_indexes(osm_lines)

    out_by_d: dict[str, np.ndarray] = {}
    for d in districts:
        pk = packs_by_d[d]
        site_ids = list(pk["site_ids"])
        school_ids = list(pk["school_ids"])
        n_q, n_s = len(site_ids), len(school_ids)
        raw_sites = read_json(raw_city_dir / d / "sites.json")
        raw_blds = read_json(raw_city_dir / d / "buildings.json")

        bld_by_id: dict[str, dict[str, Any]] = {}
        bld_by_cgrp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for b in raw_blds:
            if "building_id" in b:
                bld_by_id[str(b["building_id"])] = b
            if "coordinate_group_id" in b:
                bld_by_cgrp[str(b["coordinate_group_id"])].append(b)
        site_by_id = {str(r["site_id"]): r for r in raw_sites}

        coords = np.zeros((n_q, 2), dtype=np.float64)
        site_admin_dist: list[str] = []
        for qi, sid in enumerate(site_ids):
            q_cat = sites_by_ds[(d, sid)]
            coords[qi, 0] = float(q_cat["x"])
            coords[qi, 1] = float(q_cat["y"])
            site_admin_dist.append(str(q_cat["administrative_district"]))

        sch_xy = np.zeros((n_s, 2), dtype=np.float64)
        sch_dist_list: list[str] = []
        for si, sid in enumerate(school_ids):
            sr = schools_by_id[sid]
            sch_xy[si, 0] = float(sr["x"])
            sch_xy[si, 1] = float(sr["y"])
            sch_dist_list.append(str(sr["district"]))

        same_admin = (
            np.asarray(site_admin_dist, dtype=object)[:, None] == np.asarray(sch_dist_list, dtype=object)[None, :]
        ).astype(np.float32)

        d_raw = cdist(coords, sch_xy)
        d_km = d_raw / 1000.0
        log_d = np.log1p(d_raw / 100.0)
        prox600 = np.exp(-np.clip(d_raw, 0.0, 30000.0) / 600.0)
        prox1500 = np.exp(-np.clip(d_raw, 0.0, 30000.0) / 1500.0)
        d_min = d_raw.min(axis=1, keepdims=True)
        rel_d_min = (d_raw - d_min) / 1000.0
        log_d_ratio = np.clip(np.log((d_raw + 50.0) / (d_min + 50.0)), 0.0, 5.0)

        order = np.argsort(d_raw, axis=1, kind="stable")
        ranks = np.empty_like(order)
        ranks[np.arange(n_q)[:, None], order] = np.arange(n_s)[None, :]
        recip_rank = 1.0 / (1.0 + ranks.astype(np.float64))

        if n_s >= 2:
            top2_idx = order[:, :2]
            d1 = d_raw[np.arange(n_q), top2_idx[:, 0]][:, None]
            d2 = d_raw[np.arange(n_q), top2_idx[:, 1]][:, None]
            best_rival_d = np.where(np.arange(n_s)[None, :] == top2_idx[:, 0:1], d2, d1)
            gap_rival_km = np.clip((d_raw - best_rival_d) / 1000.0, -5.0, 10.0)
        else:
            gap_rival_km = np.zeros_like(d_km)
        cnt_1km_mat = np.broadcast_to((d_raw <= 1000.0).sum(axis=1, keepdims=True).astype(np.float64) / 10.0, (n_q, n_s))

        cross_counts = np.zeros((n_q, n_s, 4), dtype=np.float64)
        qi_arr, si_arr = np.nonzero((d_raw > 1.0) & (d_raw <= 4500.0))
        for st in range(0, len(qi_arr), 8192):
            q_sub = qi_arr[st : st + 8192]
            s_sub = si_arr[st : st + 8192]
            segs = shapely.linestrings(np.stack((coords[q_sub], sch_xy[s_sub]), axis=1))
            for bi, tree in enumerate(line_trees):
                seg_idx, _ = tree.query(segs, predicate="crosses")
                if len(seg_idx) > 0:
                    uq_seg, uq_cnt = np.unique(seg_idx, return_counts=True)
                    cross_counts[q_sub[uq_seg], s_sub[uq_seg], bi] += uq_cnt
        far_mask = d_raw > 4500.0
        if np.any(far_mask):
            cross_counts[far_mask, 0] = 2.0
            cross_counts[far_mask, 1] = 2.0
        log_cross = np.log1p(cross_counts)
        d_bar = d_raw + np.tensordot(cross_counts, BARRIER_PENALTIES, axes=([-1], [0]))
        d_bar_km = d_bar / 1000.0
        rel_d_bar = (d_bar - d_bar.min(axis=1, keepdims=True)) / 1000.0

        named_geoms = _build_district_osm_named_geoms(osm_lines, coords)
        pts_geom = shapely.points(coords)

        site_full_names, site_core_names, site_blocks, site_bigrams = [], [], [], []
        for sid in site_ids:
            sr = site_by_id[sid]
            raw_nm_list: list[str] = []
            for k in ("name", "building_name"):
                if sr.get(k):
                    raw_nm_list.append(str(sr[k]))
            for k in ("building_names", "coordinate_group_building_names"):
                for x in sr.get(k, ()) or ():
                    raw_nm_list.append(str(x))
            b_recs: list[dict[str, Any]] = []
            if sr.get("building_id") and str(sr["building_id"]) in bld_by_id:
                b_recs.append(bld_by_id[str(sr["building_id"])])
            for bid in sr.get("building_ids", ()) or sr.get("coordinate_group_building_ids", ()) or ():
                if str(bid) in bld_by_id:
                    b_recs.append(bld_by_id[str(bid)])
            if sr.get("coordinate_group_id") and str(sr["coordinate_group_id"]) in bld_by_cgrp:
                b_recs.extend(bld_by_cgrp[str(sr["coordinate_group_id"])])

            blks: set[str] = set()
            for br in b_recs:
                if br.get("building_name"):
                    raw_nm_list.append(str(br["building_name"]))
                for al in br.get("building_name_aliases", ()) or ():
                    raw_nm_list.append(str(al))
                for al_obj in br.get("aliases", ()) or ():
                    if isinstance(al_obj, dict) and al_obj.get("name"):
                        raw_nm_list.append(str(al_obj["name"]))
                for bk in ("source_block", "source_business_area"):
                    bv = _clean_text(str(br.get(bk) or ""))
                    if len(bv) >= 2:
                        blks.add(bv)

            f_set, c_set = _extract_core_names(raw_nm_list, d)
            bg: set[str] = set()
            for fnm in f_set:
                bg |= _char_bigrams(fnm)
            site_full_names.append(f_set)
            site_core_names.append(c_set)
            site_blocks.append(blks)
            site_bigrams.append(bg)

        exact_pos = np.zeros((n_q, n_s), dtype=np.float32)
        core_pos = np.zeros((n_q, n_s), dtype=np.float32)
        exc_hit = np.zeros((n_q, n_s), dtype=np.float32)
        block_pos = np.zeros((n_q, n_s), dtype=np.float32)
        bg_jacc = np.zeros((n_q, n_s), dtype=np.float32)
        has_area = np.zeros((n_q, n_s), dtype=np.float32)
        n_dir_c = np.zeros((n_q, n_s), dtype=np.float32)
        dir_sat_rat = np.full((n_q, n_s), 0.5, dtype=np.float32)
        dir_all_ok = np.zeros((n_q, n_s), dtype=np.float32)
        dir_min_th = np.zeros((n_q, n_s), dtype=np.float32)

        dir_rules_by_s: list[list[tuple[str, int, int]]] = []
        unique_dir_rnames: set[str] = set()
        for si, sc_id in enumerate(school_ids):
            p_rows = policy_by_sid.get(sc_id, [])
            pos_parts, exc_parts = [], []
            area_flag = 0.0
            for pr in p_rows:
                if pr.get("kind") in ("area", "scope", "boundary"):
                    area_flag = 1.0
                txt = str(pr.get("text") or "")
                for seg in EXC_CLAUSE_SPLIT_RE.split(txt):
                    if not seg.strip():
                        continue
                    m_ex = EXC_MARKER_RE.search(seg)
                    if m_ex:
                        pos_parts.append(seg[: m_ex.start()])
                        exc_parts.append(seg[max(0, m_ex.start() - 12) :])
                    else:
                        pos_parts.append(seg)
            raw_pos_str = "；".join(pos_parts)
            clean_pos = _clean_text(raw_pos_str)
            clean_exc = _clean_text("；".join(exc_parts))
            pos_bg = _char_bigrams(clean_pos)
            has_area[:, si] = area_flag

            if clean_pos or clean_exc:
                for qi in range(n_q):
                    if clean_pos:
                        if any(fnm in clean_pos for fnm in site_full_names[qi]):
                            exact_pos[qi, si] = 1.0
                        if any(cnm in clean_pos for cnm in site_core_names[qi]):
                            core_pos[qi, si] = 1.0
                        if site_blocks[qi] and any(bk in clean_pos for bk in site_blocks[qi]):
                            block_pos[qi, si] = 1.0
                        s_bg = site_bigrams[qi]
                        if s_bg and pos_bg:
                            inter = len(s_bg & pos_bg)
                            if inter > 0:
                                bg_jacc[qi, si] = float(inter / max(len(s_bg), 1))
                    if clean_exc:
                        if any(fnm in clean_exc for fnm in site_full_names[qi]) or any(
                            cnm in clean_exc for cnm in site_core_names[qi]
                        ):
                            exc_hit[qi, si] = 1.0

            dr = _extract_school_directional_rule_names(raw_pos_str, named_geoms)
            dir_rules_by_s.append(dr)
            for nm, _, _ in dr:
                unique_dir_rnames.add(nm)

        # Cached shortest-line deltas per unique road name (exact same math, 10x faster)
        sl_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for nm in sorted(unique_dir_rnames):
            s_lines = shapely.shortest_line(pts_geom, named_geoms[nm])
            c_arr = shapely.get_coordinates(s_lines).reshape(n_q, 2, 2)
            sl_cache[nm] = (c_arr[:, 0, 0] - c_arr[:, 1, 0], c_arr[:, 0, 1] - c_arr[:, 1, 1])

        for si, dr in enumerate(dir_rules_by_s):
            if dr:
                n_r = len(dr)
                n_dir_c[:, si] = float(math.log1p(n_r))
                margins = np.zeros((n_q, n_r), dtype=np.float64)
                for ri, (nm, axis, sign) in enumerate(dr):
                    dx, dy = sl_cache[nm]
                    margins[:, ri] = sign * (dx if axis == 0 else dy)
                sat = (margins >= -25.0).astype(np.float64)
                dir_sat_rat[:, si] = sat.mean(axis=1).astype(np.float32)
                dir_all_ok[:, si] = np.all(margins >= -25.0, axis=1).astype(np.float32)
                dir_min_th[:, si] = np.tanh(margins.min(axis=1) / 200.0).astype(np.float32)

        if n_s >= 2:
            mx1 = exact_pos.max(axis=1, keepdims=True)
            arg1 = exact_pos.argmax(axis=1, keepdims=True)
            tmp = exact_pos.copy()
            tmp[np.arange(n_q)[:, None], arg1] = -1.0
            mx2 = np.maximum(0.0, tmp.max(axis=1, keepdims=True))
            rival_pos = np.where(np.arange(n_s)[None, :] == arg1, mx2, mx1).astype(np.float32)
        else:
            rival_pos = np.zeros_like(exact_pos)

        feat27 = np.concatenate(
            [
                d_km[..., None], log_d[..., None], prox600[..., None], prox1500[..., None],
                rel_d_min[..., None], log_d_ratio[..., None], recip_rank[..., None], gap_rival_km[..., None],
                cnt_1km_mat[..., None], same_admin[..., None], log_cross, d_bar_km[..., None], rel_d_bar[..., None],
                exact_pos[..., None], core_pos[..., None], exc_hit[..., None], block_pos[..., None],
                bg_jacc[..., None], rival_pos[..., None], has_area[..., None], n_dir_c[..., None],
                dir_sat_rat[..., None], dir_all_ok[..., None], dir_min_th[..., None],
            ],
            axis=-1,
        ).astype(np.float32)
        assert feat27.shape == (n_q, n_s, 27) and np.all(np.isfinite(feat27))
        out_by_d[d] = feat27
    return out_by_d


def _pure_val_top1_jaccard(
    sources: list[str], packs_by_sd: dict[str, dict[str, Any]], src_sup: dict[str, dict[str, Any]], va_lgs: dict[str, np.ndarray]
) -> tuple[float, float]:
    by_g: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for sd in sources:
        pk = packs_by_sd[sd]
        sup = src_sup[sd]
        scope_set = sup.get("scope_set")
        lg_m = va_lgs[sd]
        for ri, q in enumerate(sup["va_idx"]):
            q = int(q)
            ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
            ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
            if not ys:
                continue
            gk = f"{sd}::{pk['groups'][q]}"
            p_q = 1.0 / (1.0 + np.exp(-np.clip(lg_m[ri], -30.0, 30.0)))
            sel = np.flatnonzero(p_q >= 0.45).tolist() or [int(np.argmax(p_q))]
            pr = (set(sel) & scope_set) if scope_set is not None else set(sel)
            if not pr:
                by_g[gk].append((0.0, 0.0))
            else:
                inter = len(pr & ys)
                by_g[gk].append((inter / len(pr | ys), inter / len(pr) + inter / len(ys)))
    arr = np.array([np.mean(v, axis=0) for v in by_g.values()], dtype=np.float64)
    m = arr.mean(axis=0)
    return float(m[0]), float(m[1])


def _decode_pure_threshold_site(probs_q: np.ndarray, tau: float, allow_multi: bool) -> list[int]:
    best = int(np.argmax(probs_q))
    if not allow_multi:
        return [best]
    sel = np.flatnonzero(probs_q >= tau).tolist()
    return sorted(sel) if sel else [best]


def _calibrate_pure_threshold_on_sources(
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    va_probs_by_sd: dict[str, np.ndarray],
) -> tuple[bool, float, float]:
    best_cfg = (False, 0.50)
    best_key = None
    for allow_m in (False, True):
        t_grid = (0.50,) if not allow_m else MARGINAL_THRESH_GRID
        for tau_m in t_grid:
            by_g: dict[str, list[tuple[float, float, float]]] = collections.defaultdict(list)
            for sd in sources:
                pk = packs_by_sd[sd]
                sup = src_sup_by_sd[sd]
                scope_set = sup.get("scope_set")
                pr_mat = va_probs_by_sd[sd]
                for ri, q in enumerate(sup["va_idx"]):
                    q = int(q)
                    ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
                    ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
                    if not ys:
                        continue
                    gk = f"{sd}::{pk['groups'][q]}"
                    raw_set = set(_decode_pure_threshold_site(pr_mat[ri], tau_m, allow_m))
                    pr = (raw_set & scope_set) if scope_set is not None else raw_set
                    if not pr:
                        by_g[gk].append((0.0, 0.0, 0.0))
                    else:
                        inter = len(pr & ys)
                        by_g[gk].append((inter / len(pr | ys), 1.0 if pr == ys else 0.0, inter / len(pr) + inter / len(ys)))
            arr = np.array([np.mean(v, axis=0) for v in by_g.values()], dtype=np.float64)
            m = arr.mean(axis=0)
            rk = (round(float(m[0]), 6), round(float(m[1]), 6), round(float(m[2]), 6))
            if best_key is None or rk > best_key:
                best_key = rk
                best_cfg = (allow_m, tau_m)
    return bool(best_cfg[0]), float(best_cfg[1]), float(best_key[0]) if best_key else 0.0


def _fit_raw27_xgb_3seeds(
    seeds: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    raw27_by_d: dict[str, np.ndarray],
    target: str,
    tgt_queries: np.ndarray,
) -> dict[str, Any]:
    va_x = {sd: raw27_by_d[sd][src_sup[sd]["va_idx"]] for sd in sources}
    tgt_x = raw27_by_d[target][tgt_queries]
    va_dmats = {sd: xgb.DMatrix(va_x[sd].reshape(-1, va_x[sd].shape[-1])) for sd in sources}
    tgt_dmat = xgb.DMatrix(tgt_x.reshape(-1, tgt_x.shape[-1]))

    xs, ys, ws = [], [], []
    for sd in sources:
        tr_idx = src_sup[sd]["tr_idx"]
        sm = src_sup[sd]["scope_mask"]
        yc = (src_sup[sd]["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
        xc = raw27_by_d[sd][tr_idx][:, sm, :]
        xs.append(xc.reshape(-1, xc.shape[-1]))
        ys.append(yc)
        ws.append(np.where(yc > 0.5, 4.5, 1.0).astype(np.float32))
    dtr = xgb.DMatrix(np.concatenate(xs, axis=0), label=np.concatenate(ys, axis=0), weight=np.concatenate(ws, axis=0))

    va_lgs_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}
    tgt_lgs_seeds: list[np.ndarray] = []
    for seed in seeds:
        bst = xgb.train(
            {
                "objective": "binary:logistic",
                "tree_method": "hist",
                "max_depth": 5,
                "learning_rate": 0.05,
                "min_child_weight": 8.0,
                "colsample_bytree": 0.80,
                "subsample": 0.85,
                "reg_lambda": 3.0,
                "seed": int(seed),
                "nthread": 8,
            },
            dtr,
            num_boost_round=320,
        )
        best_it, best_key = 320, None
        for it in (100, 160, 220, 270, 320):
            cur_va = {}
            for sd in sources:
                b, s, _ = va_x[sd].shape
                cur_va[sd] = (bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(b, s) - np.log(4.5)).astype(np.float32)
            jv, prv = _pure_val_top1_jaccard(sources, packs_by_sd, src_sup, cur_va)
            rk = (round(jv, 6), round(prv, 6), -it)
            if best_key is None or rk > best_key:
                best_key, best_it = rk, it
        for sd in sources:
            b, s, _ = va_x[sd].shape
            va_lgs_seeds[sd].append((bst.predict(va_dmats[sd], iteration_range=(0, best_it), output_margin=True).reshape(b, s) - np.log(4.5)).astype(np.float32))
        bt, st, _ = tgt_x.shape
        tgt_lgs_seeds.append((bst.predict(tgt_dmat, iteration_range=(0, best_it), output_margin=True).reshape(bt, st) - np.log(4.5)).astype(np.float32))

    return {
        "va_lg": {sd: np.mean(va_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources},
        "tgt_lg": np.mean(tgt_lgs_seeds, axis=0).astype(np.float32),
    }


def _select_dual_backbone_blend_on_sources(
    sources: list[str],
    packs_h: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    xgb_va_lg: dict[str, np.ndarray],
    tabm_va_lg: dict[str, np.ndarray],
) -> float:
    best_w = 0.50
    best_key = None
    for w in (0.50, 0.65, 0.35):
        blended = {sd: (w * xgb_va_lg[sd] + (1.0 - w) * tabm_va_lg[sd]).astype(np.float32) for sd in sources}
        jv, prv = quick_val_jaccard(sources, packs_h, src_sup, blended)
        rk = (round(jv, 6), round(prv, 6), 1 if abs(w - 0.50) < 1e-6 else 0)
        if best_key is None or rk > best_key:
            best_key = rk
            best_w = w
    return float(best_w)


def run_view(
    view_cfg: dict[str, Any],
    registry: dict[str, Any],
    catalogs: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.monotonic()
    view_id = str(view_cfg["view_id"])
    city_key = str(view_cfg["city_key"])
    seeds = [int(s) for s in registry["seeds"]]
    ckpt_dir_rel = str(view_cfg["checkpoints_dir"])

    set_guard_stage("public_inputs", None, None, allow_supervision=False, active_view=view_id)
    print(f"\n=== [Sparse-Ref Stage-1 Blind] Loading `{view_id}` (device={DEVICE}) ===", flush=True)
    compiled = load_compiled_city_view(view_cfg, registry)
    districts = compiled["districts"]
    packs_h = compiled["u_hard_g1"]
    neural_u = compiled["neural_u"]

    raw27_by_d = build_raw27_features_for_city(city_key, districts, packs_h, catalogs)
    bundles_by_d = compile_city_sparse_bundles(
        REPO_ROOT, view_cfg, packs_h, neural_u, catalogs, DEVICE,
        g2_anchor_packs=compiled["g2_grid_packs"][(1.0, 0.25)][0],
    )
    print(
        f"  Compiled `{city_key}` raw27 + GeoPrior24 + EDS bundles: "
        f"dividers={[bundles_by_d[d]['divider_count'] for d in districts]}",
        flush=True,
    )

    pred_path = STAGE1_OUT / "predictions" / f"predictions_{view_id}.json"
    all_rows_out: list[dict[str, Any]] = []
    fold_audits: dict[str, Any] = {}
    max_reload_err_view = 0.0

    for target in districts:
        ft0 = time.monotonic()
        sources = [d for d in districts if d != target]
        src_sup = load_three_source_supervision(compiled, view_cfg, sources, target)
        pk_tgt_h = packs_h[target]
        tgt_queries = pk_tgt_h["target_candidate_queries"]
        orig_man = pk_tgt_h.get("decision_manifest")
        sch_ids = pk_tgt_h["school_ids"]

        # 1) Raw 27D 3-seed XGBoost (`Arm1_DirectRaw_XGB` & `Arm2_NoRefFeasible_XGB`)
        res_raw = _fit_raw27_xgb_3seeds(seeds, sources, packs_h, src_sup, raw27_by_d, target, tgt_queries)
        raw_va_probs = {sd: sigmoid_np(res_raw["va_lg"][sd]) for sd in sources}
        arm1_allow, arm1_tau, arm1_src_j = _calibrate_pure_threshold_on_sources(packs_h, src_sup, sources, raw_va_probs)
        arm2_allow, arm2_tau, arm2_src_j = calibrate_marginal_on_sources(packs_h, src_sup, sources, raw_va_probs)

        # 2) Controlled 2x2 XGBoost Ladder (`Base`, `MechA_EDS`, `MechB_GeoPrior`, `SparseAware`)
        res_base_xgb = fit_controlled_xgb_3seeds(
            seeds, sources, target, tgt_queries, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            use_sync_censor=False, use_geoprior=False,
        )
        tpk_base_xgb, cal_base_xgb = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_base_xgb["va_lg"], res_base_xgb["va_at"]),
            sources, target,
        )

        # Mechanism A (`EDS` ONLY — strictly internal features, zero external GeoPrior!):
        # Synchronized-censoring reference expert + pure internal anchor-free expert + EDS-Decoder
        res_sync_ref_xgb = fit_controlled_xgb_3seeds(
            seeds, sources, target, tgt_queries, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            use_sync_censor=True, use_geoprior=False,
        )
        res_af_internal_xgb = fit_anchor_free_xgb_3seeds(
            seeds, sources, target, tgt_queries, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            use_geoprior=False,
        )
        res_mecha_xgb = fuse_epistemic_logits_on_3_sources(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref_xgb, res_af_internal_xgb, mechb_res=None,
        )
        tau0_mech_a = float(res_mecha_xgb["tau0"])
        tpk_mecha_xgb, cal_mecha_xgb = calibrate_eds_auto_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_mecha_xgb["va_lg"], res_mecha_xgb["va_at"]),
            bundles_by_d, sources, target, tau0_mech_a, use_same_pol_adj=False,
        )

        # Mechanism B (`GeoPrior24` ONLY — ungated feature concatenation + standard AutoRegime)
        res_mechb_xgb = fit_controlled_xgb_3seeds(
            seeds, sources, target, tgt_queries, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            use_sync_censor=False, use_geoprior=True,
        )
        tpk_mechb_xgb, cal_mechb_xgb = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_mechb_xgb["va_lg"], res_mechb_xgb["va_at"]),
            sources, target,
        )

        # Combined `SparseAware_XGB` (`EDS` Epistemic Posterior Mixture + Anchor-Free `GeoPrior24` Expert)
        res_af_geo_xgb = fit_anchor_free_xgb_3seeds(
            seeds, sources, target, tgt_queries, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            use_geoprior=True,
        )
        res_sa_xgb = fuse_epistemic_logits_on_3_sources(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref_xgb, res_af_geo_xgb, mechb_res=res_mechb_xgb,
        )
        tau0_full = float(res_sa_xgb["tau0"])
        tpk_sa_xgb, cal_sa_xgb = calibrate_eds_auto_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_sa_xgb["va_lg"], res_sa_xgb["va_at"]),
            bundles_by_d, sources, target, tau0_full, use_same_pol_adj=True,
        )

        # 3) Deep Set-TabM Backbone (`Base_SetTabM_Auto` reload + `SparseAware_SetTabM_Auto` Epistemic Mixture)
        fgpu = build_fold_gpu_cache(sources, neural_u, packs_h, src_sup, neural_u[target], tgt_queries, DEVICE)
        res_base_tabm = reload_set_tabm_3seeds(
            seeds=seeds, sources=sources, packs_by_sd=packs_h, src_sup=src_sup,
            fold_gpu=fgpu, ckpt_fold_dir=(REPO_ROOT / ckpt_dir_rel / target), device=DEVICE,
        )
        del fgpu
        max_reload_err_view = max(max_reload_err_view, float(res_base_tabm["max_reload_err"]))
        tpk_base_tabm, cal_base_tabm = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_base_tabm["va_lg"], res_base_tabm["va_at"]),
            sources, target,
        )

        res_af_tabm = train_anchor_free_set_tabm_3seeds(
            seeds=seeds, train_steps=int(view_cfg["train_steps"]), eval_steps=list(view_cfg["eval_steps"]),
            sources=sources, target=target, tgt_queries=tgt_queries,
            packs_h=packs_h, neural_u=neural_u, bundles_by_d=bundles_by_d,
            src_sup=src_sup, device=DEVICE,
        )
        res_sa_tabm = fuse_epistemic_logits_on_3_sources(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_base_tabm, res_af_tabm, mechb_res=None,
        )
        tau0_tabm = float(res_sa_tabm["tau0"])
        tpk_sa_tabm, cal_sa_tabm = calibrate_eds_auto_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_sa_tabm["va_lg"], res_sa_tabm["va_at"]),
            bundles_by_d, sources, target, tau0_tabm, use_same_pol_adj=True,
        )

        # 4) Dual-Backbone Synergy (`SparseAware_Ensemble_Auto`, calibrated strictly on 3 sources)
        w_ens = _select_dual_backbone_blend_on_sources(
            sources, packs_h, src_sup, res_sa_xgb["va_lg"], res_sa_tabm["va_lg"]
        )
        ens_va_lg = {sd: (w_ens * res_sa_xgb["va_lg"][sd] + (1.0 - w_ens) * res_sa_tabm["va_lg"][sd]).astype(np.float32) for sd in sources}
        ens_tgt_lg = (w_ens * res_sa_xgb["tgt_lg"] + (1.0 - w_ens) * res_sa_tabm["tgt_lg"]).astype(np.float32)
        tau0_ens = round(float(w_ens * tau0_full + (1.0 - w_ens) * tau0_tabm), 4)
        tpk_ens, cal_ens = calibrate_eds_auto_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, ens_va_lg, res_sa_xgb["va_at"]),
            bundles_by_d, sources, target, tau0_ens, use_same_pol_adj=True,
        )

        # Exit `fit_source` BEFORE decoding held-out target!
        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=view_id)

        pr_b0, aud_b0 = predict_b0_policy_only(pk_tgt_h, tgt_queries, orig_manifest=orig_man)

        raw_tgt_probs = sigmoid_np(res_raw["tgt_lg"])
        pr_arm1 = [
            [sch_ids[i] for i in _decode_pure_threshold_site(raw_tgt_probs[ri], arm1_tau, arm1_allow)]
            for ri in range(len(tgt_queries))
        ]
        pr_arm2, aud_arm2 = decode_marginal_target(
            pk_tgt_h, tgt_queries, raw_tgt_probs, arm2_allow, arm2_tau,
            arm_label="Arm2_NoRefFeasible_XGB", orig_manifest=orig_man,
        )

        pr_base_xgb, aud_base_xgb, ej_base_xgb = decode_target_unified(
            tpk_base_xgb, cal_base_xgb, tgt_queries, res_base_xgb["tgt_lg"], res_base_xgb["tgt_at"],
            ablation_regime=None, arm_label="Base_XGB_Auto", orig_manifest=orig_man, return_confidences=True,
        )
        pr_mecha_xgb, aud_mecha_xgb, ej_mecha_xgb = decode_eds_target(
            tpk_mecha_xgb, bundles_by_d[target], cal_mecha_xgb, tgt_queries, res_mecha_xgb["tgt_lg"], res_mecha_xgb["tgt_at"],
            arm_label="MechA_EDS_XGB_Auto", orig_manifest=orig_man, return_confidences=True,
        )
        pr_mechb_xgb, aud_mechb_xgb, ej_mechb_xgb = decode_target_unified(
            tpk_mechb_xgb, cal_mechb_xgb, tgt_queries, res_mechb_xgb["tgt_lg"], res_mechb_xgb["tgt_at"],
            ablation_regime=None, arm_label="MechB_GeoPrior_XGB_Auto", orig_manifest=orig_man, return_confidences=True,
        )
        pr_sa_xgb, aud_sa_xgb, ej_sa_xgb = decode_eds_target(
            tpk_sa_xgb, bundles_by_d[target], cal_sa_xgb, tgt_queries, res_sa_xgb["tgt_lg"], res_sa_xgb["tgt_at"],
            arm_label="SparseAware_XGB_Auto", orig_manifest=orig_man, return_confidences=True,
        )

        pr_base_tabm, aud_base_tabm, ej_base_tabm = decode_target_unified(
            tpk_base_tabm, cal_base_tabm, tgt_queries, res_base_tabm["tgt_lg"], res_base_tabm["tgt_at"],
            ablation_regime=None, arm_label="Base_SetTabM_Auto", orig_manifest=orig_man, return_confidences=True,
        )
        pr_sa_tabm, aud_sa_tabm, ej_sa_tabm = decode_eds_target(
            tpk_sa_tabm, bundles_by_d[target], cal_sa_tabm, tgt_queries, res_sa_tabm["tgt_lg"], res_sa_tabm["tgt_at"],
            arm_label="SparseAware_SetTabM_Auto", orig_manifest=orig_man, return_confidences=True,
        )
        pr_ens, aud_ens, ej_ens = decode_eds_target(
            tpk_ens, bundles_by_d[target], cal_ens, tgt_queries, ens_tgt_lg, res_sa_xgb["tgt_at"],
            arm_label="SparseAware_Ensemble_Auto", orig_manifest=orig_man, return_confidences=True,
        )

        feasible_audits = {
            "B0_PolicyOnly": aud_b0,
            "Arm2_NoRefFeasible_XGB": aud_arm2,
            "Base_XGB_Auto": aud_base_xgb,
            "MechA_EDS_XGB_Auto": aud_mecha_xgb,
            "MechB_GeoPrior_XGB_Auto": aud_mechb_xgb,
            "SparseAware_XGB_Auto": aud_sa_xgb,
            "Base_SetTabM_Auto": aud_base_tabm,
            "SparseAware_SetTabM_Auto": aud_sa_tabm,
            "SparseAware_Ensemble_Auto": aud_ens,
        }
        zero_v = all(
            int(a["policy_violations"]) == 0 and int(a["empty_predictions"]) == 0
            for a in feasible_audits.values()
        )
        assert zero_v, f"Policy/empty violation in feasible arms at {view_id}/{target}"
        assert all(len(s) > 0 for s in pr_arm1), f"Empty prediction in Arm1 at {view_id}/{target}"

        fold_audits[target] = {
            "sources": sources,
            "n_target_queries": int(len(tgt_queries)),
            "zero_violations_feasible_arms": bool(zero_v),
            "selected_tau0_mech_a": float(tau0_mech_a),
            "selected_tau0_full": float(tau0_full),
            "selected_ensemble_xgb_weight": float(w_ens),
            "ckpt_sha256": res_base_tabm["ckpt_sha256"],
            "arm_audits": feasible_audits,
            "calibrated_decoders": {
                "Base_XGB_Auto": serialize_cal_slim(cal_base_xgb),
                "MechA_EDS_XGB_Auto": serialize_cal_slim(cal_mecha_xgb),
                "MechB_GeoPrior_XGB_Auto": serialize_cal_slim(cal_mechb_xgb),
                "SparseAware_XGB_Auto": serialize_cal_slim(cal_sa_xgb),
                "Base_SetTabM_Auto": serialize_cal_slim(cal_base_tabm),
                "SparseAware_SetTabM_Auto": serialize_cal_slim(cal_sa_tabm),
                "SparseAware_Ensemble_Auto": serialize_cal_slim(cal_ens),
            },
            "elapsed_sec": round(time.monotonic() - ft0, 2),
        }

        for ri, q in enumerate(tgt_queries):
            q = int(q)
            rr = pk_tgt_h["rule_records"][q]
            all_rows_out.append({
                "district": target,
                "q": q,
                "query_index": q,
                "site_id": str(pk_tgt_h["site_ids"][q]),
                "group": str(pk_tgt_h["groups"][q]),
                "rule_known": bool(rr["rule_known"] and rr["rule_school_ids"]),
                "ej_conf_base_xgb": round(float(ej_base_xgb[ri]), 6),
                "ej_conf_sa_xgb": round(float(ej_sa_xgb[ri]), 6),
                "ej_conf_base_tabm": round(float(ej_base_tabm[ri]), 6),
                "ej_conf_sa_tabm": round(float(ej_sa_tabm[ri]), 6),
                "ej_conf_sa_ens": round(float(ej_ens[ri]), 6),
                "predictions": {
                    "B0_PolicyOnly": pr_b0[ri],
                    "Arm1_DirectRaw_XGB": pr_arm1[ri],
                    "Arm2_NoRefFeasible_XGB": pr_arm2[ri],
                    "Base_XGB_Auto": pr_base_xgb[ri],
                    "MechA_EDS_XGB_Auto": pr_mecha_xgb[ri],
                    "MechB_GeoPrior_XGB_Auto": pr_mechb_xgb[ri],
                    "SparseAware_XGB_Auto": pr_sa_xgb[ri],
                    "Base_SetTabM_Auto": pr_base_tabm[ri],
                    "SparseAware_SetTabM_Auto": pr_sa_tabm[ri],
                    "SparseAware_Ensemble_Auto": pr_ens[ri],
                },
            })

        print(
            f"  [{view_id} -> {target}] n={len(tgt_queries)} | "
            f"tau0=({tau0_mech_a},{tau0_full}) w_ens={w_ens} | "
            f"srcJ: Base={cal_base_xgb['source_val_metrics']['jaccard']*100:.2f}% "
            f"MechA={cal_mecha_xgb['source_val_metrics']['jaccard']*100:.2f}% "
            f"MechB={cal_mechb_xgb['source_val_metrics']['jaccard']*100:.2f}% "
            f"SA_XGB={cal_sa_xgb['source_val_metrics']['jaccard']*100:.2f}% "
            f"SA_TabM={cal_sa_tabm['source_val_metrics']['jaccard']*100:.2f}% "
            f"({fold_audits[target]['elapsed_sec']}s)",
            flush=True,
        )
        gc.collect()

    out_doc = {
        "schema": "sparse_ref_study_stage1_v1",
        "view_id": view_id,
        "city_key": city_key,
        "seeds": seeds,
        "n_rows": len(all_rows_out),
        "max_reload_err": max_reload_err_view,
        "ckpt_dir_used": ckpt_dir_rel,
        "fold_audits": fold_audits,
        "rows": all_rows_out,
    }
    write_stage1_json(pred_path, out_doc, STAGE1_OUT)
    return {
        "view_id": view_id,
        "pred_file": pred_path.relative_to(STAGE1_OUT).as_posix(),
        "pred_sha256": sha256_file(pred_path),
        "ckpt_dir_used": ckpt_dir_rel,
        "max_reload_err": max_reload_err_view,
        "n_rows": len(all_rows_out),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    t0 = time.monotonic()
    reg = load_registry()
    set_guard_stage("public_inputs", None, None, allow_supervision=False, active_view="catalog")
    catalogs = load_public_catalogs_and_raw(REPO_ROOT)

    view_summaries = [run_view(v, reg, catalogs) for v in reg["views"]]

    set_guard_stage("seal", None, None, allow_supervision=False, active_view="seal")
    opened_doc = {
        "schema": "sparse_ref_opened_files_audit_v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "opened_files_count": len(_GUARD_STATE["opened_files"]),
        "opened_files": sorted(_GUARD_STATE["opened_files"]),
    }
    audit_path = STAGE1_OUT / "opened_files_audit.json"
    write_stage1_json(audit_path, opened_doc, STAGE1_OUT)

    seal_doc = {
        "schema": "sparse_ref_stage1_seal_v1",
        "mode": "12fold_3seed_gold_blind_full_ablation",
        "created_utc": opened_doc["created_utc"],
        "stage1_runner_sha256": sha256_file(Path(__file__)),
        "methods_module_sha256": sha256_file(_SCRIPT_DIR / "sparse_ref_methods.py"),
        "registry_sha256": sha256_file(REPO_ROOT / "src" / "multisource_zoning" / "registry.json"),
        "opened_files_audit_sha256": sha256_file(audit_path),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "views": view_summaries,
    }
    write_stage1_json(STAGE1_OUT / "seal_stage1.json", seal_doc, STAGE1_OUT)
    print(f"\n[DONE] Sealed Sparse-Reference Stage-1 in {seal_doc['elapsed_sec']}s -> {STAGE1_OUT}", flush=True)


if __name__ == "__main__":
    main()
