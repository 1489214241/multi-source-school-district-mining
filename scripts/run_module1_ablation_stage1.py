"""Stage-1 Gold-Blind 12-Fold Runner: Isolating Module-01 Policy Compilation & Cross-Estate Reference Value.

Strictly enforces Stage-1 Gold-blindness via `audit_guard.py` (blocking `data/gold/` and any scored files),
and seals 12-fold x 3-seed predictions across all `9,772` public rows (`7,559` labeled groups) for 6 controlled arms:
  1. `B0_PolicyOnly`                  : Symbolic policy rules + nearest unexcluded campus fallback
  2. `Arm1_DirectRaw_XGB`             : Independent strong opponent built 100% from raw public `sites.csv`,
                                        `schools.csv`, `policy.csv`, `buildings.json`, and `osm_lines.pkl`
                                        (27D same-district/name/alias/exclusion/directional-road/barrier/rank features)
                                        + 3-seed XGBoost + source-calibrated multi-school threshold (no cross-estate
                                        policy references, no symbolic rule_known/co-zoning closure)
  3. `Arm2_AddRulesCoZone_XGB`        : Exact same 3-seed `Arm1` raw-feature XGBoost probabilities + Module-01A
                                        symbolic `rule_known`, `inc/exc`, and co-zoning closure readout
  4. `Arm3_AddPolicyRef_XGB`          : Exact 27D raw features of `Arm1/2` + Module-01B cross-group (`g(u) != g(q)`)
                                        policy-named estate spatial reference features (`ok_votes, rel_ok, unb_pos,
                                        local_ref_k, agg7` + 30% reference censoring) + same readout as `Arm2`
  5. `Arm4_FullCompiled_Marginal_XGB` : Full compiled Module-01+02 features (`fit_off_the_shelf_trees('xgboost')`)
                                        + same marginal feasible readout as `Arm2/3`
  6. `Arm5_FullFramework_XGB_Auto`    : Exact same `Arm4` 3-seed XGBoost logits + Module-03 `AutoRegime`
                                        Expected-Jaccard Set Decoder (reproducing `Fair_XGBoost_AutoRegime`)
"""
from __future__ import annotations

import collections
import csv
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

_SCRIPT_REPO = Path(__file__).resolve().parents[1]
_SRC_DIR = _SCRIPT_REPO / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.audit_guard import (  # noqa: E402
    REPO_ROOT,
    _GUARD_STATE,
    install_blind_audit_hook,
    load_registry,
    read_json,
    set_guard_stage,
    sha256_file,
)

STUDY_DIR = REPO_ROOT / "outputs" / "module1_policy_ablation_20261202"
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
from multisource_zoning.custom_set_tree import (  # noqa: E402
    _prepare_fold_tree_data,
    fit_off_the_shelf_trees,
)
from multisource_zoning.decoder import (  # noqa: E402
    calibrate_auto_only_standalone,
    decode_target_unified,
)
from multisource_zoning.decoder_core import MARGINAL_THRESH_GRID  # noqa: E402
from multisource_zoning.reference_distance import build_line_indexes  # noqa: E402
from multisource_zoning.schemas import sigmoid_np  # noqa: E402
from multisource_zoning.set_tabm import (  # noqa: E402
    build_gpu_task,
    extract_agg7_and_attn_torch,
    slice_task_fast,
)
from multisource_zoning.v13_data import (  # noqa: E402
    attach_source_val_preds,
    load_compiled_city_view,
    load_three_source_supervision,
    write_stage1_json,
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
        if d_short and c.startswith(d_short) and len(c) > len(d_short) + 2:
            c_strip_d = c[len(d_short) :]
        else:
            c_strip_d = c
        for cand in (c, c_strip_d):
            if len(cand) >= 2 and cand not in stop_words:
                full_set.add(cand)
                core = GENERIC_SUFFIX_RE.sub("", cand)
                core = GENERIC_SUFFIX_RE.sub("", core)
                if len(core) >= 2 and core not in stop_words and not core.endswith(("路", "街", "道")):
                    core_set.add(core)
    return full_set, core_set


def _load_public_tabular_catalogs() -> tuple[
    dict[str, dict[str, str]],
    dict[tuple[str, str], dict[str, str]],
    dict[str, list[dict[str, str]]],
]:
    schools_by_id: dict[str, dict[str, str]] = {}
    with open(REPO_ROOT / "data" / "tabular_catalog" / "schools.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            schools_by_id[str(row["school_id"])] = row

    sites_by_ds: dict[tuple[str, str], dict[str, str]] = {}
    with open(REPO_ROOT / "data" / "tabular_catalog" / "sites.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sites_by_ds[(str(row["district"]), str(row["site_id"]))] = row

    policy_by_sid: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    with open(REPO_ROOT / "data" / "tabular_catalog" / "policy.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            policy_by_sid[str(row["school_id"])].append(row)

    return schools_by_id, sites_by_ds, policy_by_sid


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


def _extract_school_directional_rules(
    pos_text: str, named_geoms: dict[str, shapely.Geometry]
) -> list[tuple[shapely.Geometry, int, int]]:
    """Return list of `(line_geom, axis, sign)` where axis=0(x)/1(y), sign=+1(>0)/-1(<0)."""
    if not pos_text or not named_geoms:
        return []
    rules: list[tuple[shapely.Geometry, int, int]] = []
    seen: set[tuple[str, int, int]] = set()
    # Check only road names that actually appear as substring in pos_text for speed
    present_names = [nm for nm in named_geoms if nm in pos_text]
    for nm in present_names:
        esc = re.escape(nm)
        # Pattern A: 东至/西至/南至/北至 ... <nm>
        # 东至 R => zone is West of R (dx < 0); 西至 R => East (dx > 0); 南至 R => North (dy > 0); 北至 R => South (dy < 0)
        for d_ch, axis, sign in (("东", 0, -1), ("西", 0, 1), ("南", 1, 1), ("北", 1, -1)):
            pat_to = re.compile(rf"{d_ch}[至起抵临达止][:：\s]*[^；;。，,\n]{{0,18}}?{esc}")
            if pat_to.search(pos_text) and (nm, axis, sign) not in seen:
                seen.add((nm, axis, sign))
                rules.append((named_geoms[nm], axis, sign))
        # Pattern B: <nm> 以东/东侧/东面 (dx > 0), 以西 (dx < 0), 以南 (dy < 0), 以北 (dy > 0)
        for d_ch, axis, sign in (("东", 0, 1), ("西", 0, -1), ("南", 1, -1), ("北", 1, 1)):
            pat_side = re.compile(rf"{esc}(?:以{d_ch}|{d_ch}侧|{d_ch}面|{d_ch}边)")
            if pat_side.search(pos_text) and (nm, axis, sign) not in seen:
                seen.add((nm, axis, sign))
                rules.append((named_geoms[nm], axis, sign))
    return rules


def build_raw_policy_map_features_for_city(
    city_key: str,
    districts: list[str],
    packs_by_d: dict[str, dict[str, Any]],
    schools_by_id: dict[str, dict[str, str]],
    sites_by_ds: dict[tuple[str, str], dict[str, str]],
    policy_by_sid: dict[str, list[dict[str, str]]],
) -> dict[str, np.ndarray]:
    """Compute 27D raw `(estate, school)` features strictly from raw public tables & OSM lines."""
    raw_city_dir = REPO_ROOT / "data" / city_key / "raw"
    with open(raw_city_dir / "map" / "osm_lines.pkl", "rb") as f:
        osm_lines = pickle.load(f)
    line_trees = build_line_indexes(osm_lines)

    out_by_d: dict[str, np.ndarray] = {}
    for d in districts:
        pk = packs_by_d[d]
        site_ids: list[str] = list(pk["site_ids"])
        school_ids: list[str] = list(pk["school_ids"])
        n_q = len(site_ids)
        n_s = len(school_ids)

        raw_sites = read_json(raw_city_dir / d / "sites.json")
        raw_blds = read_json(raw_city_dir / d / "buildings.json")

        # Map building_id / group -> aliases & block names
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

        assert np.max(np.abs(coords - np.asarray(pk["coords"], dtype=np.float64))) < 1.0, (
            f"Site coordinate mismatch in {city_key}/{d}"
        )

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

        # 1) Geometry & competition rank features (9D)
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
        cnt_1km = (d_raw <= 1000.0).sum(axis=1, keepdims=True).astype(np.float64) / 10.0
        cnt_1km_mat = np.broadcast_to(cnt_1km, (n_q, n_s))

        # 2) OSM 4-class barrier crossings between site and campus within 4,500m (6D)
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
        # Distant pairs (>4500m) receive smooth distance-scaled barrier expectation
        far_mask = d_raw > 4500.0
        if np.any(far_mask):
            cross_counts[far_mask, 0] = 2.0
            cross_counts[far_mask, 1] = 2.0
        log_cross = np.log1p(cross_counts)
        d_bar = d_raw + np.tensordot(cross_counts, BARRIER_PENALTIES, axes=([-1], [0]))
        d_bar_km = d_bar / 1000.0
        rel_d_bar = (d_bar - d_bar.min(axis=1, keepdims=True)) / 1000.0

        # 3) Direct Policy Text & Live OSM Directional Boundary Features (11D)
        named_geoms = _build_district_osm_named_geoms(osm_lines, coords)
        pts_geom = shapely.points(coords)

        # Prepare per-site name sets & block strings
        site_full_names: list[set[str]] = []
        site_core_names: list[set[str]] = []
        site_blocks: list[set[str]] = []
        site_bigrams: list[set[str]] = []

        for qi, sid in enumerate(site_ids):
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

        for si, sc_id in enumerate(school_ids):
            p_rows = policy_by_sid.get(sc_id, [])
            pos_parts: list[str] = []
            exc_parts: list[str] = []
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
                        # Before marker is positive context; around/after marker is exclusion context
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

            dir_rules = _extract_school_directional_rules(raw_pos_str, named_geoms)
            if dir_rules:
                n_r = len(dir_rules)
                n_dir_c[:, si] = float(math.log1p(n_r))
                margins = np.zeros((n_q, n_r), dtype=np.float64)
                for ri, (l_geom, axis, sign) in enumerate(dir_rules):
                    s_lines = shapely.shortest_line(pts_geom, l_geom)
                    c_arr = shapely.get_coordinates(s_lines).reshape(n_q, 2, 2)
                    # c_arr[:, 0, :] is point on pts_geom (estate), c_arr[:, 1, :] is nearest point on road
                    delta = c_arr[:, 0, axis] - c_arr[:, 1, axis]
                    margins[:, ri] = sign * delta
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
                d_km[..., None],
                log_d[..., None],
                prox600[..., None],
                prox1500[..., None],
                rel_d_min[..., None],
                log_d_ratio[..., None],
                recip_rank[..., None],
                gap_rival_km[..., None],
                cnt_1km_mat[..., None],
                same_admin[..., None],
                log_cross,
                d_bar_km[..., None],
                rel_d_bar[..., None],
                exact_pos[..., None],
                core_pos[..., None],
                exc_hit[..., None],
                block_pos[..., None],
                bg_jacc[..., None],
                rival_pos[..., None],
                has_area[..., None],
                n_dir_c[..., None],
                dir_sat_rat[..., None],
                dir_all_ok[..., None],
                dir_min_th[..., None],
            ],
            axis=-1,
        ).astype(np.float32)
        assert feat27.shape == (n_q, n_s, 27)
        assert np.all(np.isfinite(feat27)), f"Non-finite raw feature in {city_key}/{d}"
        out_by_d[d] = feat27
    return out_by_d


@torch.no_grad()
def _extract_policy_ref_11d(
    task: dict[str, Any],
    u_pack: dict[str, Any],
    q_idx: np.ndarray,
    *,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.0,
) -> np.ndarray:
    """Extract 11D pure cross-estate (`g(u) != g(q)`) policy-reference features for Arm 3."""
    parts = []
    n_tot = task["n"]
    s_len = task["ax"].shape[1]
    ok_all = u_pack["ok_votes"][q_idx].astype(np.float32)
    unb_all = u_pack["unb_pos"][q_idx].astype(np.float32)
    lk_all = np.broadcast_to(u_pack["local_ref_k"][q_idx].astype(np.float32)[:, None], (n_tot, s_len))

    for lo in range(0, n_tot, 256):
        hi = min(lo + 256, n_tot)
        if censor_rng is not None and censor_prob > 0.0 and censor_rng.random() < 0.55:
            drop_np = censor_rng.random(s_len) < censor_prob
            b = slice_task_fast(task, np.arange(lo, hi), DEVICE, censor_rng=None, censor_prob=0.0)
            if drop_np.any():
                drop_s = torch.as_tensor(drop_np, dtype=torch.bool, device=DEVICE)
                b = dict(b)
                b["valid"] = b["valid"].masked_fill(drop_s[task["ref_sch"]][None, :], False)
            ag, _ = extract_agg7_and_attn_torch(b, log_count_for_neural=True)
            ag_np = ag.cpu().numpy().astype(np.float32)
            ok_b = ok_all[lo:hi].copy()
            unb_b = unb_all[lo:hi].copy()
            if drop_np.any():
                ok_b[:, drop_np] = 0.0
                unb_b[:, drop_np] = 0.0
        else:
            b = slice_task_fast(task, np.arange(lo, hi), DEVICE)
            ag, _ = extract_agg7_and_attn_torch(b, log_count_for_neural=True)
            ag_np = ag.cpu().numpy().astype(np.float32)
            ok_b = ok_all[lo:hi]
            unb_b = unb_all[lo:hi]

        rel_ok = ok_b - ok_b.max(axis=1, keepdims=True)
        lk_b = lk_all[lo:hi]
        f11 = np.concatenate([ok_b[..., None], rel_ok[..., None], unb_b[..., None], lk_b[..., None], ag_np], axis=-1)
        parts.append(f11.astype(np.float32))
    return np.concatenate(parts, axis=0)


def _pure_val_top1_jaccard(
    sources: list[str], packs_by_sd: dict[str, dict[str, Any]], src_sup: dict[str, dict[str, Any]], va_lgs: dict[str, np.ndarray]
) -> tuple[float, float]:
    """Pure non-rule validation Jaccard for Arm 1 early-stopping (zero access to rule_known/inc/exc)."""
    by_g: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for sd in sources:
        pk = packs_by_sd[sd]
        sup = src_sup[sd]
        scope_set = sup.get("scope_set")
        va_idx = sup["va_idx"]
        lg_m = va_lgs[sd]
        for ri, q in enumerate(va_idx):
            q = int(q)
            ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
            ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
            if not ys:
                continue
            gk = f"{sd}::{pk['groups'][q]}"
            p_q = 1.0 / (1.0 + np.exp(-np.clip(lg_m[ri], -30.0, 30.0)))
            sel = np.flatnonzero(p_q >= 0.45).tolist()
            if not sel:
                sel = [int(np.argmax(p_q))]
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
                va_idx = sup["va_idx"]
                scope_set = sup.get("scope_set")
                pr_mat = va_probs_by_sd[sd]
                for ri, q in enumerate(va_idx):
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


def _fit_xgb_3seeds_controlled(
    seeds: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    raw26_by_d: dict[str, np.ndarray],
    neural_by_d: dict[str, dict[str, Any]],
    target: str,
    tgt_queries: np.ndarray,
    *,
    include_policy_ref: bool,
) -> dict[str, Any]:
    """Fit 3-seed XGBoost with identical hyperparameters for Arm1/2 (`include_policy_ref=False`) and Arm3 (`True`)."""
    from multisource_zoning.set_tabm import quick_val_jaccard

    tr_tasks = {}
    va_x = {}
    for sd in sources:
        tr_idx = src_sup[sd]["tr_idx"]
        va_idx = src_sup[sd]["va_idx"]
        if include_policy_ref:
            tr_tasks[sd] = build_gpu_task(
                neural_by_d[sd], tr_idx, DEVICE,
                labels=src_sup[sd]["labels"], scope_mask=src_sup[sd]["scope_mask"], rk_or_ref_rows=src_sup[sd]["rk_or_ref"]
            )
            va_t = build_gpu_task(neural_by_d[sd], va_idx, DEVICE, scope_mask=src_sup[sd]["scope_mask"])
            ref_va = _extract_policy_ref_11d(va_t, packs_by_sd[sd], va_idx)
            va_x[sd] = np.concatenate([raw26_by_d[sd][va_idx], ref_va], axis=-1)
        else:
            va_x[sd] = raw26_by_d[sd][va_idx]

    if include_policy_ref:
        tgt_t = build_gpu_task(neural_by_d[target], tgt_queries, DEVICE)
        ref_tgt = _extract_policy_ref_11d(tgt_t, packs_by_sd[target], tgt_queries)
        tgt_x = np.concatenate([raw26_by_d[target][tgt_queries], ref_tgt], axis=-1)
    else:
        tgt_x = raw26_by_d[target][tgt_queries]

    va_lgs_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}
    tgt_lgs_seeds: list[np.ndarray] = []

    for seed in seeds:
        rng = np.random.default_rng(int(seed) + 707)
        xs, ys, ws = [], [], []
        for sd in sources:
            tr_idx = src_sup[sd]["tr_idx"]
            sm = src_sup[sd]["scope_mask"]
            yc_mat = (src_sup[sd]["labels"][tr_idx][:, sm] > 0.5).astype(np.float32)
            yc = yc_mat.reshape(-1)
            raw_tr = raw26_by_d[sd][tr_idx]

            if include_policy_ref:
                ref_clean = _extract_policy_ref_11d(tr_tasks[sd], packs_by_sd[sd], tr_idx)
                xc = np.concatenate([raw_tr, ref_clean], axis=-1)[:, sm, :]
                xs.append(xc.reshape(-1, xc.shape[-1]))
                ys.append(yc)
                ws.append(np.where(yc > 0.5, 4.5, 1.0).astype(np.float32))

                ref_cens = _extract_policy_ref_11d(
                    tr_tasks[sd], packs_by_sd[sd], tr_idx, censor_rng=rng, censor_prob=0.30
                )
                xcs = np.concatenate([raw_tr, ref_cens], axis=-1)[:, sm, :]
                xs.append(xcs.reshape(-1, xcs.shape[-1]))
                ys.append(yc)
                ws.append(np.where(yc > 0.5, 2.25, 0.5).astype(np.float32))
            else:
                xc = raw_tr[:, sm, :]
                xs.append(xc.reshape(-1, xc.shape[-1]))
                ys.append(yc)
                ws.append(np.where(yc > 0.5, 4.5, 1.0).astype(np.float32))

        X_tr = np.concatenate(xs, axis=0)
        y_tr = np.concatenate(ys, axis=0)
        w_tr = np.concatenate(ws, axis=0)

        dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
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
        va_dmats = {sd: xgb.DMatrix(va_x[sd].reshape(-1, va_x[sd].shape[-1])) for sd in sources}
        best_it, best_key = 320, None
        for it in (100, 160, 220, 270, 320):
            cur_va = {}
            for sd in sources:
                b, s, _ = va_x[sd].shape
                lg_v = bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(b, s) - np.log(4.5)
                cur_va[sd] = lg_v.astype(np.float32)
            if include_policy_ref:
                jv, prv = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_va)
            else:
                jv, prv = _pure_val_top1_jaccard(sources, packs_by_sd, src_sup, cur_va)
            rk = (round(jv, 6), round(prv, 6), -it)
            if best_key is None or rk > best_key:
                best_key = rk
                best_it = it

        for sd in sources:
            b, s, _ = va_x[sd].shape
            lg_v = bst.predict(va_dmats[sd], iteration_range=(0, best_it), output_margin=True).reshape(b, s) - np.log(4.5)
            va_lgs_seeds[sd].append(lg_v.astype(np.float32))
        bt, st, dt = tgt_x.shape
        lg_t = bst.predict(xgb.DMatrix(tgt_x.reshape(-1, dt)), iteration_range=(0, best_it), output_margin=True).reshape(bt, st) - np.log(4.5)
        tgt_lgs_seeds.append(lg_t.astype(np.float32))

    return {
        "va_lg": {sd: np.mean(va_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources},
        "tgt_lg": np.mean(tgt_lgs_seeds, axis=0).astype(np.float32),
    }


def run_view(
    view_cfg: dict[str, Any],
    registry: dict[str, Any],
    schools_by_id: dict[str, dict[str, str]],
    sites_by_ds: dict[tuple[str, str], dict[str, str]],
    policy_by_sid: dict[str, list[dict[str, str]]],
) -> dict[str, Any]:
    t0 = time.monotonic()
    view_id = str(view_cfg["view_id"])
    city_key = str(view_cfg["city_key"])
    seeds = [int(s) for s in registry["seeds"]]

    set_guard_stage("public_inputs", None, None, allow_supervision=False, active_view=view_id)
    print(f"\n=== [Module-01 Ablation Stage-1 Blind] Loading `{view_id}` (device={DEVICE}) ===", flush=True)
    compiled = load_compiled_city_view(view_cfg, registry)
    districts = compiled["districts"]
    packs_h = compiled["u_hard_g1"]
    neural_u = compiled["neural_u"]

    raw27_by_d = build_raw_policy_map_features_for_city(
        city_key, districts, packs_h, schools_by_id, sites_by_ds, policy_by_sid
    )
    print(f"  Built 27D raw policy+map features for {city_key}: {[raw27_by_d[d].shape for d in districts]}", flush=True)

    pred_path = STAGE1_OUT / "predictions" / f"predictions_{view_id}.json"
    all_rows_out: list[dict[str, Any]] = []
    fold_audits: dict[str, Any] = {}

    for target in districts:
        ft0 = time.monotonic()
        sources = [d for d in districts if d != target]
        src_sup = load_three_source_supervision(compiled, view_cfg, sources, target)
        pk_tgt_h = packs_h[target]
        tgt_queries = pk_tgt_h["target_candidate_queries"]
        orig_man = pk_tgt_h.get("decision_manifest")
        sch_ids = pk_tgt_h["school_ids"]

        # Fit 1: Arm1 & Arm2 shared 3-seed raw-policy+map XGBoost (zero cross-estate policy reference)
        res_raw = _fit_xgb_3seeds_controlled(
            seeds, sources, packs_h, src_sup, raw27_by_d, neural_u, target, tgt_queries, include_policy_ref=False
        )
        raw_va_probs = {sd: sigmoid_np(res_raw["va_lg"][sd]) for sd in sources}
        arm1_allow, arm1_tau, arm1_src_j = _calibrate_pure_threshold_on_sources(packs_h, src_sup, sources, raw_va_probs)
        arm2_allow, arm2_tau, arm2_src_j = calibrate_marginal_on_sources(packs_h, src_sup, sources, raw_va_probs)

        # Fit 2: Arm3 (+ cross-estate policy reference 11D & censoring)
        res_ref = _fit_xgb_3seeds_controlled(
            seeds, sources, packs_h, src_sup, raw27_by_d, neural_u, target, tgt_queries, include_policy_ref=True
        )
        ref_va_probs = {sd: sigmoid_np(res_ref["va_lg"][sd]) for sd in sources}
        arm3_allow, arm3_tau, arm3_src_j = calibrate_marginal_on_sources(packs_h, src_sup, sources, ref_va_probs)

        # Fit 3: Arm4 & Arm5 shared 3-seed full compiled XGBoost (`fit_off_the_shelf_trees("xgboost")`)
        fd = _prepare_fold_tree_data(
            seeds, sources, neural_u, packs_h, src_sup, neural_u[target], pk_tgt_h, tgt_queries, DEVICE
        )
        res_full_xgb = fit_off_the_shelf_trees("xgboost", seeds, sources, packs_h, src_sup, fd)
        del fd
        full_va_probs = {sd: sigmoid_np(res_full_xgb["va_lg"][sd]) for sd in sources}
        arm4_allow, arm4_tau, arm4_src_j = calibrate_marginal_on_sources(packs_h, src_sup, sources, full_va_probs)

        xgb_tpk, xgb_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_full_xgb["va_lg"], res_full_xgb["va_at"]),
            sources,
            target,
        )

        # Exit `fit_source` BEFORE decoding held-out target
        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=view_id)

        pr_b0, aud_b0 = predict_b0_policy_only(pk_tgt_h, tgt_queries, orig_manifest=orig_man)

        raw_tgt_probs = sigmoid_np(res_raw["tgt_lg"])
        pr_arm1 = [
            [sch_ids[i] for i in _decode_pure_threshold_site(raw_tgt_probs[ri], arm1_tau, arm1_allow)]
            for ri in range(len(tgt_queries))
        ]
        pr_arm2, aud_arm2 = decode_marginal_target(
            pk_tgt_h, tgt_queries, raw_tgt_probs, arm2_allow, arm2_tau,
            arm_label="Arm2_AddRulesCoZone_XGB", orig_manifest=orig_man,
        )
        pr_arm3, aud_arm3 = decode_marginal_target(
            pk_tgt_h, tgt_queries, sigmoid_np(res_ref["tgt_lg"]), arm3_allow, arm3_tau,
            arm_label="Arm3_AddPolicyRef_XGB", orig_manifest=orig_man,
        )
        pr_arm4, aud_arm4 = decode_marginal_target(
            pk_tgt_h, tgt_queries, sigmoid_np(res_full_xgb["tgt_lg"]), arm4_allow, arm4_tau,
            arm_label="Arm4_FullCompiled_Marginal_XGB", orig_manifest=orig_man,
        )
        pr_arm5, aud_arm5, ej_arm5 = decode_target_unified(
            xgb_tpk, xgb_cal, tgt_queries, res_full_xgb["tgt_lg"], res_full_xgb["tgt_at"],
            ablation_regime=xgb_cal.get("ablation_regime"),
            arm_label="Arm5_FullFramework_XGB_Auto", orig_manifest=orig_man, return_confidences=True,
        )

        zero_v_feasible = all(
            a["policy_violations"] == 0 and a["empty_predictions"] == 0
            for a in (aud_b0, aud_arm2, aud_arm3, aud_arm4, aud_arm5)
        )
        assert zero_v_feasible, f"Policy/empty violation in feasible arms at {view_id}/{target}"
        assert all(len(s) > 0 for s in pr_arm1), f"Empty prediction in Arm1 at {view_id}/{target}"

        fold_audits[target] = {
            "sources": sources,
            "n_target_queries": int(len(tgt_queries)),
            "zero_violations_feasible_arms": bool(zero_v_feasible),
            "arm1_cal": {"allow_multi": arm1_allow, "tau": arm1_tau, "src_val_j": round(arm1_src_j, 6)},
            "arm2_cal": {"allow_multi": arm2_allow, "tau": arm2_tau, "src_val_j": round(arm2_src_j, 6)},
            "arm3_cal": {"allow_multi": arm3_allow, "tau": arm3_tau, "src_val_j": round(arm3_src_j, 6)},
            "arm4_cal": {"allow_multi": arm4_allow, "tau": arm4_tau, "src_val_j": round(arm4_src_j, 6)},
            "arm5_selected_pubref_w": list(xgb_cal["selected_pubref_weights"]),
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
                "ej_conf_arm5": round(float(ej_arm5[ri]), 6),
                "predictions": {
                    "B0_PolicyOnly": pr_b0[ri],
                    "Arm1_DirectRaw_XGB": pr_arm1[ri],
                    "Arm2_AddRulesCoZone_XGB": pr_arm2[ri],
                    "Arm3_AddPolicyRef_XGB": pr_arm3[ri],
                    "Arm4_FullCompiled_Marginal_XGB": pr_arm4[ri],
                    "Arm5_FullFramework_XGB_Auto": pr_arm5[ri],
                },
            })
        print(
            f"  [{view_id} -> {target}] n={len(tgt_queries)} | "
            f"Arm1(tau={arm1_tau},m={arm1_allow}) Arm2(tau={arm2_tau},m={arm2_allow}) "
            f"Arm3(tau={arm3_tau},m={arm3_allow}) ({fold_audits[target]['elapsed_sec']}s)",
            flush=True,
        )
        gc.collect()

    out_doc = {
        "schema": "module1_policy_ablation_stage1_v1",
        "view_id": view_id,
        "city_key": city_key,
        "seeds": seeds,
        "n_rows": len(all_rows_out),
        "fold_audits": fold_audits,
        "rows": all_rows_out,
    }
    write_stage1_json(pred_path, out_doc, STAGE1_OUT)
    return {
        "view_id": view_id,
        "pred_file": pred_path.relative_to(STAGE1_OUT).as_posix(),
        "pred_sha256": sha256_file(pred_path),
        "n_rows": len(all_rows_out),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    t0 = time.monotonic()
    reg = load_registry()
    set_guard_stage("public_inputs", None, None, allow_supervision=False, active_view="catalog")
    schools_by_id, sites_by_ds, policy_by_sid = _load_public_tabular_catalogs()

    view_summaries = [run_view(v, reg, schools_by_id, sites_by_ds, policy_by_sid) for v in reg["views"]]

    set_guard_stage("seal", None, None, allow_supervision=False, active_view="seal")
    opened_doc = {
        "schema": "module1_ablation_opened_files_audit_v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "opened_files_count": len(_GUARD_STATE["opened_files"]),
        "opened_files": sorted(_GUARD_STATE["opened_files"]),
    }
    audit_path = STAGE1_OUT / "opened_files_audit.json"
    write_stage1_json(audit_path, opened_doc, STAGE1_OUT)

    seal_doc = {
        "schema": "module1_ablation_stage1_seal_v1",
        "created_utc": opened_doc["created_utc"],
        "script_sha256": sha256_file(Path(__file__)),
        "registry_sha256": sha256_file(REPO_ROOT / "src" / "multisource_zoning" / "registry.json"),
        "opened_files_audit_sha256": sha256_file(audit_path),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "views": view_summaries,
    }
    write_stage1_json(STAGE1_OUT / "seal_stage1.json", seal_doc, STAGE1_OUT)
    print(f"\n[DONE] Sealed Module-01 Ablation Stage-1 in {seal_doc['elapsed_sec']}s -> {STAGE1_OUT}", flush=True)


if __name__ == "__main__":
    main()
