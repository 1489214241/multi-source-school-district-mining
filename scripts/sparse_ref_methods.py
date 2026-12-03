"""Unified Sparse-Reference & Anchor-Free Spatial Inference Operators (`sparse_ref_methods.py`).

Implements two orthogonal, mathematically principled, zero-city-switch mechanisms for residential
school-catchment set inference under sparse or absent policy-named reference anchors:

1. Mechanism A — `EDS` (Epistemic Density Null-Sink Shrinkage, Complete/Spatial-Hole Censoring &
   Decoder Epistemic Annealing):
   - Grounded in Posterior Networks (Charpentier et al., NeurIPS 2020), Graph Posterior Networks
     (Stadler et al., NeurIPS 2021), and Null-Sink / Gated Attention (Xiao et al., ICLR 2024;
     Qiu et al., NeurIPS 2025).
   - Replaces sum-to-1 zero-denominator amplification (`w / max(w.sum(), 1e-8)`) with a compactly
     supported (`R_0 = 1.5 km, R_max = 3.0 km`) Null-Sink kernel (`tau_0 > 0`) and Poisson
     non-void gate `psi_q = 1 - exp(-M_q / tau_0) in [0, 1)`.
   - Algebraically detects and shrinks ALL pre-baked reference columns across `h_self`,
     `z_pos[:, :, [3, 6, 7, 8]]`, `z_neg[:, :, [5, 8]]`, `agg7`, and `comp8` back to their exact
     zero-reference physical baselines as `M_q -> 0`, while preserving dense urban cores (`psi_q -> 1`).
   - Fixes incomplete training censoring (`slice_task_fast`) via synchronized full-tensor school
     censoring + Spatial-Hole Radius Dropout (`r_hole ~ U[1.5, 4.0] km`), and anneals Module-03
     decoder spatial blending (`alpha_sp`), set-hypothesis priors (`lam_base`), and cardinality
     targets (`lk_anchored`) smoothly by `psi_q` with inverse-monopoly protection on weak Tier-B pools.

2. Mechanism B — `GeoPrior` (Three-City Unified Anchor-Free Spatial & Geo-Lexical Grounding, `24D`):
   - Grounded in Network/Multiplicatively-Weighted Voronoi (Mu 2004; Okabe et al., IJGIS 2008),
     Huff Gravity (Huff 1963), Morphological Superblocks (Yuan et al., KDD 2012), and Multi-Modal
     Geo-Lexical Grounding (MGeo, SIGIR 2023; StructAM, LREC-COLING 2024).
   - `10D` Scale-Invariant Purified Barrier Huff-Voronoi & Multi-Scale Planar Co-Enclosure
     (with arrow/dash enclosure-chain divider extraction `Road1 -> Road2 -> Road3 以内区域`).
   - `6D` Policy-Cited Self-Boundary Crossing Parity & Proximity-Weighted Directional Half-Planes.
   - `8D` Unsupervised District School-Catalog IDF Multi-Granular Geo-Lexical Grounding (aligning
     estate names/aliases/blocks/250m OSM roads against school names/addresses/positive clauses
     + public identical-clause partner support).
"""
from __future__ import annotations

import collections
import csv
import math
from pathlib import Path
import pickle
import re
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
import shapely
import torch
from torch import nn
from torch.nn import functional as F
import xgboost as xgb

from multisource_zoning.audit_guard import _GUARD_STATE, read_json, sha256_file
from multisource_zoning import decoder_core as DEC
from multisource_zoning.decoder import COMM_GRID, LEAN_DISCRETE_MENU
from multisource_zoning.decoder_candidates import (
    _build_partner_clusters,
    _compute_drop_deltas_by_tau,
    check_zerosingle_comm_route,
)
from multisource_zoning.decoder_constraints import (
    DEFAULT_REF_K,
    DELTA_TAU_LOGIT_SLOPE,
    EPS0,
    LOGIT_PI_NEUTRAL,
    PI_MULTI_NEUTRAL,
    _check_dom_feasible_cached,
    _get_obs_tuple_cached,
    close_set_indices,
    discretionary_extra_schools,
    extract_topk_reference_neighborhood,
    get_complete_single_ref_counts,
    solve_shift_for_target_sum,
    solve_shift_free,
    verify_manifest_zero_violations,
)
from multisource_zoning.geo_network_zoning import (
    FastPurifiedCorridorIndex,
    _assign_enclosure_ids,
)
from multisource_zoning.schemas import sigmoid_np
from multisource_zoning.set_tabm import (
    DEFAULT_W_NEG_PRIOR,
    DEFAULT_W_POS_PRIOR,
    SetTabMNet,
    boundary_margin_loss_masked,
    build_gpu_task,
    calibrated_non_cannibalizing_set_loss,
    compute_rival_competition_torch,
    extract_agg7_and_attn_torch,
    quick_val_jaccard,
    slice_task_fast,
)
from multisource_zoning.spatial_barrier import (
    VALID_DIVIDER_SUFFIX,
    load_district_policy_texts,
    recover_exact_campus_xy_from_pack,
)

TAU0_GRID: tuple[float, ...] = (0.20, 0.35, 0.55)
DEFAULT_TAU0: float = 0.35
COMPACT_R0_KM: float = 1.50
COMPACT_RMAX_KM: float = 3.00
COMPACT_TAIL_KM: float = 0.40

Z_POS_REF_COLS: tuple[int, ...] = (3, 6, 7, 8)
Z_NEG_ZERO_REF_COL: int = 8
Z_NEG_INV_PROX_COL: int = 5

EXC_CLAUSE_SPLIT_RE = re.compile(r"[；;。\n]")
EXC_MARKER_RE = re.compile(r"(不含|不包括|除外|以外|不属)")

GENERIC_STRIP_RE = re.compile(
    r"(?:九年一贯制|高级中学|教育集团|实验学校|外国语学校|中心小学|中心学校|附属小学|附属学校|"
    r"第一小学|第二小学|第三小学|第四小学|第五小学|第六小学|第七小学|第八小学|第九小学|第十小学|"
    r"一小|二小|三小|四小|五小|六小|七小|八小|九小|十小|"
    r"小学部|初中部|本部校区|南校区|北校区|东校区|西校区|本部|校区|分校|小学|学校|中学|集团|实验|附属|中心|"
    r"股份经济合作社|经济合作社|合作社|村民委员会|居民委员会|居委会|村委会|行政村|自然村|企事业单位|"
    r"教育服务区|服务区|常住户口|住宅小区|工业园区|工业园|科技城|开发区|"
    r"(?:一|二|三|四|五|六|七|八|九|十|\d+)?(?:期|区|栋|幢|号院|号楼|号)|"
    r"花园|小区|新村|公寓|大厦|广场|家园|雅苑|名苑|华庭|豪庭|锦园|佳园|山庄|别墅|国际|公馆|御园|"
    r"街道|社区|片区|镇|乡|村|府|苑|庭|园|城|里|居|阁)"
)

STOP_GRAMS: frozenset[str] = frozenset({
    "小学", "学校", "中学", "高级", "教育", "集团", "实验", "附属", "外国", "国语", "语学", "中心",
    "第一", "第二", "第三", "第四", "第五", "第六", "第七", "第八", "第九", "第十",
    "一小", "二小", "三小", "四小", "五小", "六小", "七小", "八小", "九小", "十小",
    "本部", "校区", "分校", "公办", "民办", "服务", "务区", "学区", "范围", "区域", "以内", "以外",
    "以东", "以西", "以南", "以北", "东侧", "西侧", "南侧", "北侧", "东至", "西至", "南至", "北至",
    "合围", "围合", "所辖", "行政", "政村", "自然", "然村", "社区", "街道", "居委", "委会", "村委",
    "股份", "份经", "经济", "济合", "合作", "作社", "企事", "事业", "业单", "单位", "常住", "住户",
    "户口", "户籍", "房产", "包括", "不含", "除外", "花园", "小区", "新村", "公寓", "大厦", "广场",
    "家园", "雅苑", "名苑", "华庭", "豪庭", "锦园", "佳园", "山庄", "别墅", "国际", "公馆", "御园",
    "一期", "二期", "三期", "四期", "五期", "宿舍", "大院", "片区", "大道", "东路", "西路", "南路",
    "北路", "中路", "支路", "辅路", "环路", "公路", "高速", "快速", "铁路", "高铁", "延长", "长线",
    "延伸", "伸段", "省市", "市属", "区属",
})

WATERWAY_SPECIAL_NAMES: frozenset[str] = frozenset({
    "湘江", "浏阳河", "圭塘河", "捞刀河", "靳江河",
    "钱塘江", "富春江", "浦阳江", "苕溪", "南苕溪", "中苕溪", "锦溪", "大运河", "京杭运河",
    "观澜河", "龙岗河", "坪山河", "茅洲河", "大沙河", "布吉河",
})


def _clean_zh(s: str) -> str:
    return re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", str(s or ""))


def _tokenize_geo_lexical(texts: list[str], dynamic_stops: set[str]) -> set[str]:
    """Extract stripped stems + 2/3-char n-grams free of generic institutional/building boilerplate."""
    tokens: set[str] = set()
    all_stops = STOP_GRAMS | dynamic_stops
    for raw in texts:
        if not raw:
            continue
        # Split on punctuation first
        parts = re.split(r"[\s\(\)（）【】\[\]“”\"'、，,：:；;。·\-—_→/]+", str(raw))
        for p in parts:
            c = _clean_zh(p)
            if len(c) < 2:
                continue
            for d_st in sorted(dynamic_stops, key=len, reverse=True):
                if len(d_st) >= 2 and c.startswith(d_st) and len(c) > len(d_st) + 1:
                    c = c[len(d_st) :]
            stripped = GENERIC_STRIP_RE.sub("", c)
            stripped = GENERIC_STRIP_RE.sub("", stripped)
            for src in (c, stripped):
                if 2 <= len(src) <= 8 and src not in all_stops and not src.isdigit():
                    tokens.add(src)
                if len(src) >= 2:
                    for n in (2, 3):
                        for i in range(len(src) - n + 1):
                             ng = src[i : i + n]
                             if ng not in all_stops and not ng.isdigit():
                                 tokens.add(ng)
    return tokens


def _extract_core_estate_names(raw_names: list[str], dynamic_stops: set[str]) -> tuple[set[str], set[str]]:
    full_set: set[str] = set()
    core_set: set[str] = set()
    all_stops = STOP_GRAMS | dynamic_stops
    for nm in raw_names:
        c = _clean_zh(nm)
        for d_st in sorted(dynamic_stops, key=len, reverse=True):
            if len(d_st) >= 2 and c.startswith(d_st) and len(c) > len(d_st) + 2:
                c = c[len(d_st) :]
        if len(c) >= 2 and c not in all_stops:
            full_set.add(c)
            core = GENERIC_STRIP_RE.sub("", c)
            core = GENERIC_STRIP_RE.sub("", core)
            if len(core) >= 2 and core not in all_stops and not core.endswith(("路", "街", "道", "巷")):
                core_set.add(core)
    return full_set, core_set


# ==============================================================================
# PART 1: ENHANCED POLICY DIVIDER, SELF-BOUNDARY & GEO-LEXICAL COMPILER
# ==============================================================================
def extract_policy_dividers_enhanced(
    policy_texts: list[str],
    osm_names: set[str],
) -> dict[str, int]:
    """Enhanced three-city policy divider extractor supporting BOTH directional clauses AND
    arrow/dash enclosure chains (e.g. `Road1 -> Road2 -> Road3 以内区域 / 合围区域 / 范围内`)."""
    clean_candidates = [
        nm for nm in sorted(osm_names)
        if len(nm) >= 2 and (nm.endswith(VALID_DIVIDER_SUFFIX) or nm in WATERWAY_SPECIAL_NAMES)
    ]
    if not clean_candidates or not policy_texts:
        return {}

    counts: dict[str, int] = {}
    not_prev_zh = r"(?<![\u4e00-\u9fa5])"
    not_entity_sfx = r"(?!(?:小学|学校|中学|社区|村|花园|小区|新村|大厦|公寓|宿舍|\d+号|\d+栋))"

    for nm in clean_candidates:
        sub_texts = [txt for txt in policy_texts if nm in txt]
        if not sub_texts:
            continue
        esc = re.escape(nm)
        opt_ext = r"(?:延伸段|延长线|[东西南北]段|一段|二段|三段)?(?:\([^）\)]*\)|（[^）\)]*）)?"
        # Pattern 1: <road> followed by directional / boundary / chain separator
        pat_after = re.compile(
            not_prev_zh
            + esc
            + opt_ext
            + r"\s*(?:以[东西南北内]|之[东西南北内]|[东西南北]侧|[东西南北]面|[东西南北]边|为界|一线|合围|围合|范围内|[→—－~～])"
        )
        # Pattern 2: directional prefix or chain arrow followed by standalone <road>
        pat_before = re.compile(
            r"(?:[东西南北][至起抵临达止]|以|沿|[→—－~～])[:：\s]*(?:[^；;。\n]{0,24}?)"
            + not_prev_zh
            + esc
            + not_entity_sfx
        )
        c = sum(1 for txt in sub_texts if pat_after.search(txt) or pat_before.search(txt))
        if c > 0:
            counts[nm] = int(c)
    return counts


def _extract_school_cited_roads_and_dirs(
    pos_text: str,
    named_geoms: dict[str, shapely.Geometry],
) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Extract `(cited_boundary_road_names, directional_rules[(road_name, axis, sign)])` for one school."""
    if not pos_text or not named_geoms:
        return [], []
    present = [nm for nm in named_geoms if nm in pos_text]
    if not present:
        return [], []

    cited: set[str] = set()
    dir_rules: list[tuple[str, int, int]] = []
    seen_dir: set[tuple[str, int, int]] = set()
    not_prev_zh = r"(?<![\u4e00-\u9fa5])"
    not_entity_sfx = r"(?!(?:小学|学校|中学|社区|村|花园|小区|新村|大厦|公寓|宿舍|\d+号|\d+栋))"
    opt_ext = r"(?:延伸段|延长线|[东西南北]段|一段|二段|三段)?(?:\([^）\)]*\)|（[^）\)]*）)?"

    for nm in present:
        esc = re.escape(nm)
        # Check if cited as boundary/chain road (not just a building address like 东风路232号)
        p_bnd1 = re.compile(
            not_prev_zh + esc + opt_ext + r"\s*(?:以[东西南北内]|[东西南北]侧|[东西南北]面|[东西南北]边|为界|一线|合围|围合|范围|[→—－~～、])"
        )
        p_bnd2 = re.compile(r"(?:[东西南北][至起抵临达止]|[→—－~～])[:：\s]*[^；;。，,\n]{0,18}?" + not_prev_zh + esc + not_entity_sfx)
        if p_bnd1.search(pos_text) or p_bnd2.search(pos_text):
            cited.add(nm)

        # Directional half-planes:
        # A: 东至/西至/南至/北至 <nm> => zone is opposite of boundary direction
        for d_ch, axis, sign in (("东", 0, -1), ("西", 0, 1), ("南", 1, 1), ("北", 1, -1)):
            pat_to = re.compile(rf"{d_ch}[至起抵临达止][:：\s]*[^；;。，,→—\n]{{0,18}}?{not_prev_zh}{esc}{not_entity_sfx}")
            if pat_to.search(pos_text) and (nm, axis, sign) not in seen_dir:
                seen_dir.add((nm, axis, sign))
                dir_rules.append((nm, axis, sign))
                cited.add(nm)
        # B: <nm>(延伸段)?(320国道)? 以东/东侧/东面/东边
        for d_ch, axis, sign in (("东", 0, 1), ("西", 0, -1), ("南", 1, -1), ("北", 1, 1)):
            pat_side = re.compile(rf"{not_prev_zh}{esc}{opt_ext}(?:以{d_ch}|{d_ch}侧|{d_ch}面|{d_ch}边|之{d_ch})")
            if pat_side.search(pos_text) and (nm, axis, sign) not in seen_dir:
                seen_dir.add((nm, axis, sign))
                dir_rules.append((nm, axis, sign))
                cited.add(nm)

    return sorted(cited), dir_rules


def load_public_catalogs_and_raw(repo_root: Path) -> dict[str, Any]:
    """Load strictly public tabular catalogs (`schools.csv`, `sites.csv`, `policy.csv`)."""
    schools_csv: dict[str, dict[str, str]] = {}
    with open(repo_root / "data" / "tabular_catalog" / "schools.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            schools_csv[str(r["school_id"])] = r

    sites_csv: dict[tuple[str, str], dict[str, str]] = {}
    with open(repo_root / "data" / "tabular_catalog" / "sites.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sites_csv[(str(r["district"]), str(r["site_id"]))] = r

    policy_csv: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    with open(repo_root / "data" / "tabular_catalog" / "policy.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            policy_csv[str(r["school_id"])].append(r)

    return {
        "schools_csv": schools_csv,
        "sites_csv": sites_csv,
        "policy_csv": policy_csv,
    }


def compile_city_sparse_bundles(
    repo_root: Path,
    view_cfg: dict[str, Any],
    packs_g1: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    catalogs: dict[str, Any],
    device: torch.device,
    *,
    g2_anchor_packs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compile zero-leakage `EDS` metadata + `24D GeoPrior` features for all 4 districts of a city."""
    city_key = str(view_cfg["city_key"])
    city_zh = str(view_cfg["city_name_zh"])
    districts = [str(d) for d in view_cfg["districts"]]
    raw_city_dir = repo_root / "data" / city_key / "raw"

    with open(raw_city_dir / "map" / "osm_lines.pkl", "rb") as f:
        ways_all = pickle.load(f)
    city_wtree = shapely.STRtree([shapely.LineString(w["xy"]) for w in ways_all])

    # Index raw `schools.json` across ALL districts in the city (handles Changsha 251-school catalog cleanly)
    raw_schools_by_id: dict[str, dict[str, Any]] = {}
    for d in districts:
        sp = raw_city_dir / d / "schools.json"
        if sp.is_file():
            for sr in read_json(sp):
                raw_schools_by_id[str(sr["school_id"])] = sr

    schools_csv = catalogs["schools_csv"]
    sites_csv = catalogs["sites_csv"]
    policy_csv = catalogs["policy_csv"]

    bundles: dict[str, dict[str, Any]] = {}
    for d in districts:
        t0 = time.monotonic()
        pk = packs_g1[d]
        nd = neural_u[d]
        site_ids = [str(x) for x in pk["site_ids"]]
        school_ids = [str(x) for x in pk["school_ids"]]
        nq, ns = len(site_ids), len(school_ids)
        xy = np.asarray(pk["coords"], dtype=np.float64)
        camp_xy = recover_exact_campus_xy_from_pack(pk)
        valid_c = np.asarray(pk["valid_camp"], dtype=bool)
        refs_xy = np.asarray(pk["unit_xy"], dtype=np.float64)
        unit_mat = np.asarray(pk["unit_mat"], dtype=np.float32)
        unit_grp = np.asarray(pk["unit_grp"])
        q_grp = np.asarray(pk["groups"])
        nr = len(refs_xy)
        nc = int(valid_c.sum())

        # 1. Clip OSM ways & build enhanced purified barrier index + planar enclosures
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
        ways = [ways_all[int(i)] for i in city_wtree.query(clip_box, predicate="intersects")]
        osm_names = {str(w.get("name") or "").strip() for w in ways if w.get("name")}
        pol_texts = load_district_policy_texts(repo_root, city_key, city_zh, d)
        div_counts = extract_policy_dividers_enhanced(pol_texts, osm_names)
        p_idx = FastPurifiedCorridorIndex(ways, div_counts)

        anchors = np.vstack([refs_xy, camp_xy[valid_c]]) if (nr + nc) > 0 else np.zeros((0, 2), dtype=np.float64)
        all_pts = np.vstack([xy, anchors]) if len(anchors) > 0 else xy
        bbox = shapely.box(*(core_pts.min(axis=0) - 1500.0), *(core_pts.max(axis=0) + 1500.0))
        cmeso = _assign_enclosure_ids(all_pts, p_idx.meso_lines, bbox)
        cmacro = _assign_enclosure_ids(all_pts, p_idx.macro_lines, bbox)
        cpol = _assign_enclosure_ids(all_pts, p_idx.pol_lines, bbox)
        cmeso_q, cmeso_c = cmeso[:nq], cmeso[nq + nr :]
        cmacro_q, cmacro_c = cmacro[:nq], cmacro[nq + nr :]
        cpol_q, cpol_c = cpol[:nq], cpol[nq + nr :]

        # Pairwise purified barrier distance to G1 references (`d_eff_qr`) and campuses (`d_eff_qs`)
        if nr > 0:
            elig_qr = (q_grp[:, None] != unit_grp[None, :]) & (unit_mat.sum(axis=1)[None, :] > 0.5)
            d_euc_qr = cdist(xy, refs_xy).astype(np.float32)
            chk_r = elig_qr & (d_euc_qr > 1e-3) & (d_euc_qr <= 3500.0)
            q_ri, u_ri = np.nonzero(chk_r)
            pen_qr = np.where(chk_r, 0.0, 600.0).astype(np.float32)
            if len(q_ri) > 0:
                pen_qr[q_ri, u_ri] = p_idx.penalty(xy[q_ri], refs_xy[u_ri])
            pen_qr[d_euc_qr <= 1e-3] = 0.0
            d_eff_qr = np.where(elig_qr, d_euc_qr + pen_qr, np.inf).astype(np.float64)
            s16 = np.sort(d_eff_qr, axis=1)[:, : min(16, nr)]
            w16 = np.where(
                s16 <= 3000.0,
                np.exp(-s16 / 450.0) * np.exp(-np.maximum(0.0, s16 - 1500.0) / 400.0),
                0.0,
            )
            m_g1 = w16.sum(axis=1).astype(np.float32)
        else:
            d_eff_qr = np.zeros((nq, 0), dtype=np.float64)
            m_g1 = np.zeros(nq, dtype=np.float32)

        # Unnormalized token support mass `m_tok` from `px`
        px_np = nd["px"]
        val_np = nd["valid"]
        gb_np = nd["gb"]
        dkm_np = px_np[:, :, 0]
        wtok_np = np.where(
            val_np & (dkm_np <= COMPACT_RMAX_KM),
            np.maximum(px_np[:, :, 4], 0.0)
            * np.exp(gb_np)[None, :]
            * np.exp(-np.maximum(0.0, dkm_np - COMPACT_R0_KM) / COMPACT_TAIL_KM),
            0.0,
        )
        m_tok = wtok_np.sum(axis=1).astype(np.float32)

        # Eligible mask per (q, s) strictly from public exclusions & ood_flags
        not_forb = nd["h_self"][:, :, -1] > 0.05
        not_carved = nd["ood_flags"][:, :, 3] < 0.85
        elig_s = (not_forb & not_carved).copy()
        for qi in range(nq):
            for s_ex in pk["exc_sets"][qi]:
                if 0 <= s_ex < ns:
                    elig_s[qi, s_ex] = False
        too_few = elig_s.sum(axis=1, keepdims=True) < 2
        elig_s = np.where(too_few, True, elig_s)
        elig_c = elig_s & valid_c[None, :]
        has_any_ec = elig_c.any(axis=1, keepdims=True)
        eff_elig_c = np.where(has_any_ec, elig_c, valid_c[None, :])

        # Campus Euclidean + Purified Barrier distances (`d_euc_qs`, `d_topo_qs`)
        d_euc_qs = np.asarray(pk["dist_qs"], dtype=np.float64)
        d_topo_qs = np.full((nq, ns), 1e7, dtype=np.float64)
        same_pol_qs = np.zeros((nq, ns), dtype=np.float32)
        same_comp_encl = np.zeros((nq, ns), dtype=np.float32)
        if nc > 0:
            c_xy = camp_xy[valid_c]
            de_sub = cdist(xy, c_xy)
            chk_c = (de_sub > 1e-3) & (de_sub <= 6500.0)
            q_ci, c_ci = np.nonzero(chk_c)
            pen_c = np.where(chk_c, 0.0, 850.0).astype(np.float64)
            if len(q_ci) > 0:
                pen_c[q_ci, c_ci] = p_idx.penalty(xy[q_ci], c_xy[c_ci]).astype(np.float64)
            pen_c[de_sub <= 1e-3] = 0.0
            d_pol = (cpol_q[:, None] != cpol_c[None, :]).astype(np.float64)
            d_mac = (cmacro_q[:, None] != cmacro_c[None, :]).astype(np.float64)
            d_mes = (cmeso_q[:, None] != cmeso_c[None, :]).astype(np.float64)
            dt_sub = de_sub + pen_c + 150.0 * d_pol + 110.0 * d_mac + 80.0 * d_mes
            d_topo_qs[:, valid_c] = dt_sub
            same_pol_qs[:, valid_c] = (1.0 - d_pol).astype(np.float32)
            same_comp_encl[:, valid_c] = (0.45 * (1.0 - d_pol) + 0.35 * (1.0 - d_mac) + 0.20 * (1.0 - d_mes)).astype(np.float32)

        # --- Block B1: Scale-Invariant Barrier Huff-Voronoi & Co-Enclosure (10D) ---
        s_ar = np.arange(ns)[None, :]
        dt_el = np.where(eff_elig_c, d_topo_qs, 1e7)
        de_el = np.where(eff_elig_c, d_euc_qs, 1e7)
        min_dt = np.minimum(np.min(dt_el, axis=1, keepdims=True), 50000.0)
        min_de = np.minimum(np.min(de_el, axis=1, keepdims=True), 50000.0)

        bw_t = np.maximum(450.0, 0.75 * min_dt)
        bw_e = np.maximum(450.0, 0.75 * min_de)
        kt = np.where(eff_elig_c, np.exp(-np.minimum((dt_el - min_dt) / bw_t, 50.0)), 0.0)
        ke = np.where(eff_elig_c, np.exp(-np.minimum((de_el - min_de) / bw_e, 50.0)), 0.0)
        huff_topo = kt / np.maximum(kt.sum(axis=1, keepdims=True), 1e-12)
        huff_euc = ke / np.maximum(ke.sum(axis=1, keepdims=True), 1e-12)
        huff_diff = huff_topo - huff_euc

        def _rival_gap(mat: np.ndarray, mask: np.ndarray, fill_val: float = -1e4) -> np.ndarray:
            if ns < 2:
                return np.zeros_like(mat)
            m_mat = np.where(mask, mat, fill_val)
            ord2 = np.argsort(-m_mat, axis=1, kind="stable")[:, :2]
            i0, i1 = ord2[:, 0:1], ord2[:, 1:2]
            v0 = np.take_along_axis(m_mat, i0, axis=1)
            v1 = np.take_along_axis(m_mat, i1, axis=1)
            rb = np.where(s_ar == i0, v1, v0)
            rb = np.where(rb <= fill_val * 0.5, 0.0, rb)
            return np.where(mask, mat - rb, 0.0)

        huff_gap = _rival_gap(huff_topo, eff_elig_c)

        ord_dt = np.argsort(dt_el, axis=1, kind="stable")
        ranks_dt = np.empty_like(ord_dt)
        ranks_dt[np.arange(nq)[:, None], ord_dt] = np.arange(ns)[None, :]
        topo_recip_rank = np.where(eff_elig_c, 1.0 / (1.0 + ranks_dt.astype(np.float64)), 0.0)

        c0 = np.take_along_axis(dt_el, ord_dt[:, 0:1], axis=1)
        c1 = np.take_along_axis(dt_el, ord_dt[:, 1:2], axis=1) if ns >= 2 else c0
        c2 = np.take_along_axis(dt_el, ord_dt[:, 2:3], axis=1) if ns >= 3 else c1
        riv1_d = np.where(s_ar == ord_dt[:, 0:1], c1, c0)
        riv2_d = np.where((s_ar == ord_dt[:, 0:1]) | (s_ar == ord_dt[:, 1:2]), c2, c1)
        vor_m1 = np.where(
            eff_elig_c & (riv1_d < 5e6),
            (riv1_d - dt_el) / (dt_el + riv1_d + 120.0),
            0.0,
        )
        vor_m2 = np.where(
            eff_elig_c & (riv2_d < 5e6),
            (riv2_d - dt_el) / (dt_el + riv2_d + 120.0),
            0.0,
        )

        same_encl_adv = _rival_gap(same_comp_encl.astype(np.float64), eff_elig_c)
        detour = np.maximum(d_topo_qs - d_euc_qs, 0.0)
        det_el = np.where(eff_elig_c, detour, 1e7)
        ord_det = np.argsort(det_el, axis=1, kind="stable")
        d0 = np.take_along_axis(det_el, ord_det[:, 0:1], axis=1)
        d1 = np.take_along_axis(det_el, ord_det[:, 1:2], axis=1) if ns >= 2 else d0
        riv_det = np.where(s_ar == ord_det[:, 0:1], d1, d0)
        detour_adv = np.where(eff_elig_c & (riv_det < 5e6), np.tanh((riv_det - det_el) / 350.0), 0.0)

        q_admin = np.array([str(sites_csv[(d, sid)]["administrative_district"]) for sid in site_ids], dtype=object)
        s_admin = np.array([str(schools_csv[sid]["district"]) if sid in schools_csv else d for sid in school_ids], dtype=object)
        same_admin = (q_admin[:, None] == s_admin[None, :]).astype(np.float32)

        # --- Prepare named OSM geometries & 250m road corridors ---
        by_rname: dict[str, list[shapely.Geometry]] = collections.defaultdict(list)
        river_union_list: list[shapely.Geometry] = []
        for w in ways:
            if bool(w.get("tunnel", False)):
                continue
            nm = str(w.get("name") or "").strip()
            cls = str(w.get("cls", ""))
            g = shapely.LineString(w["xy"])
            if cls == "river":
                river_union_list.append(g)
            if len(nm) >= 2 and (nm.endswith(VALID_DIVIDER_SUFFIX) or nm in WATERWAY_SPECIAL_NAMES):
                by_rname[nm].append(g)

        named_geoms: dict[str, shapely.Geometry] = {
            nm: (shapely.unary_union(gs) if len(gs) > 1 else gs[0]) for nm, gs in by_rname.items()
        }
        rname_list = sorted(named_geoms.keys())
        rgeom_list = [named_geoms[nm] for nm in rname_list]
        rtree = shapely.STRtree(rgeom_list) if rgeom_list else None

        q_near_roads: list[list[str]] = [[] for _ in range(nq)]
        if rtree is not None and nq > 0:
            q_bufs = shapely.buffer(shapely.points(xy), 250.0)
            qi_h, ri_h = rtree.query(q_bufs, predicate="intersects")
            for qi_v, ri_v in zip(qi_h, ri_h):
                q_near_roads[int(qi_v)].append(rname_list[int(ri_v)])

        s_near_roads: list[list[str]] = [[] for _ in range(ns)]
        if rtree is not None and nc > 0:
            vc_idx = np.flatnonzero(valid_c)
            s_bufs = shapely.buffer(shapely.points(camp_xy[vc_idx]), 250.0)
            si_h, ri_h = rtree.query(s_bufs, predicate="intersects")
            for si_v, ri_v in zip(si_h, ri_h):
                s_near_roads[int(vc_idx[int(si_v)])].append(rname_list[int(ri_v)])

        # --- Block B2: Self-Boundary Crossing, Cited-Road Loop & Local Directional Rules (6D) ---
        pts_geom = shapely.points(xy)
        # Pre-parse positive/negative policy clauses per school
        s_pos_raw: list[str] = []
        s_neg_raw: list[str] = []
        s_cited_roads: list[list[str]] = []
        s_dir_rules: list[list[tuple[str, int, int]]] = []
        all_needed_rnames: set[str] = set()

        for si, sid in enumerate(school_ids):
            p_rows = policy_csv.get(sid, [])
            pos_parts, exc_parts = [], []
            for pr in p_rows:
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
            pos_str = "；".join(pos_parts)
            neg_str = "；".join(exc_parts)
            s_pos_raw.append(pos_str)
            s_neg_raw.append(neg_str)
            cited_r, dir_r = _extract_school_cited_roads_and_dirs(pos_str, named_geoms)
            s_cited_roads.append(cited_r)
            s_dir_rules.append(dir_r)
            for nm, _, _ in dir_r:
                all_needed_rnames.add(nm)

        # Cache shortest-line dx, dy, and distance once per unique road name
        road_delta_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for nm in sorted(all_needed_rnames):
            lg = named_geoms[nm]
            sl = shapely.shortest_line(pts_geom, lg)
            ca = shapely.get_coordinates(sl).reshape(nq, 2, 2)
            dx = ca[:, 0, 0] - ca[:, 1, 0]
            dy = ca[:, 0, 1] - ca[:, 1, 1]
            dist_r = np.hypot(dx, dy)
            road_delta_cache[nm] = (dx, dy, dist_r)

        own_bnd_uncrossed = np.full((nq, ns), 0.5, dtype=np.float32)
        in_cited_loop = np.zeros((nq, ns), dtype=np.float32)
        dir_local_sat = np.full((nq, ns), 0.5, dtype=np.float32)
        dir_all_sat = np.zeros((nq, ns), dtype=np.float32)
        dir_min_margin = np.zeros((nq, ns), dtype=np.float32)

        for si in range(ns):
            cited_r = s_cited_roads[si]
            # 1) Self-boundary crossing on segment (x_q -> u_s)
            if cited_r and valid_c[si]:
                u_pt = shapely.Point(camp_xy[si])
                active_bnds = [named_geoms[nm] for nm in cited_r if shapely.distance(u_pt, named_geoms[nm]) > 32.0]
                if active_bnds:
                    near_q = np.flatnonzero((d_euc_qs[:, si] > 1.0) & (d_euc_qs[:, si] <= 5500.0))
                    own_bnd_uncrossed[:, si] = 0.15
                    own_bnd_uncrossed[d_euc_qs[:, si] <= 1.0, si] = 1.0
                    if len(near_q) > 0:
                        segs = shapely.linestrings(
                            np.stack([xy[near_q], np.broadcast_to(camp_xy[si], (len(near_q), 2))], axis=1)
                        )
                        if len(active_bnds) == 1:
                            n_cr = shapely.intersects(segs, active_bnds[0]).astype(np.float64)
                        else:
                            bt = shapely.STRtree(active_bnds)
                            sh, _ = bt.query(segs, predicate="intersects")
                            n_cr = np.bincount(sh, minlength=len(near_q)).astype(np.float64)
                        own_bnd_uncrossed[near_q, si] = np.exp(-1.15 * n_cr).astype(np.float32)

            # 2) Closed road-chain loop enclosure (`m_s >= 3` cited boundary roads)
            if len(cited_r) >= 3:
                loop_lines = [named_geoms[nm] for nm in cited_r]
                # Snap small OSM junction gaps (18m buffer boundary + polygonize)
                snapped = shapely.boundary(shapely.unary_union([shapely.buffer(g, 18.0) for g in loop_lines]))
                cand_polys = [
                    p for p in shapely.get_parts(shapely.polygonize([snapped]))
                    if 1.5e4 <= float(shapely.area(p)) <= 4.0e7
                ]
                if cand_polys:
                    target_poly = None
                    if valid_c[si]:
                        u_pt = shapely.Point(camp_xy[si])
                        containing = [p for p in cand_polys if shapely.contains(p, u_pt)]
                        if containing:
                            target_poly = min(containing, key=lambda p: float(shapely.area(p)))
                        else:
                            near_p = min(cand_polys, key=lambda p: float(shapely.distance(p, u_pt)))
                            if float(shapely.distance(near_p, u_pt)) <= 450.0:
                                target_poly = near_p
                    elif len(cand_polys) == 1:
                        target_poly = cand_polys[0]
                    if target_poly is not None:
                        inside = shapely.contains(shapely.buffer(target_poly, 25.0), pts_geom)
                        in_cited_loop[:, si] = np.where(inside, 1.0, -0.4).astype(np.float32)

            # 3) Proximity-weighted directional half-planes
            drules = s_dir_rules[si]
            if drules:
                nr_d = len(drules)
                margins = np.zeros((nq, nr_d), dtype=np.float64)
                weights = np.zeros((nq, nr_d), dtype=np.float64)
                for ri_d, (nm, axis, sign) in enumerate(drules):
                    dx, dy, dist_r = road_delta_cache[nm]
                    delta = dx if axis == 0 else dy
                    margins[:, ri_d] = sign * delta
                    weights[:, ri_d] = np.exp(-dist_r / 900.0) + 0.05
                sat = (margins >= -25.0).astype(np.float64)
                dir_local_sat[:, si] = (np.sum(weights * sat, axis=1) / np.sum(weights, axis=1)).astype(np.float32)
                active_local = weights >= np.exp(-1800.0 / 900.0)
                any_loc = active_local.any(axis=1)
                all_ok = np.all(np.where(active_local, margins >= -25.0, True), axis=1)
                dir_all_sat[:, si] = np.where(any_loc, np.where(all_ok, 1.0, -0.8), 0.0).astype(np.float32)
                w_norm = weights / np.sum(weights, axis=1, keepdims=True)
                soft_min = np.min(np.where(active_local, margins, 250.0), axis=1)
                soft_min = np.where(any_loc, soft_min, np.sum(w_norm * margins, axis=1))
                dir_min_margin[:, si] = np.tanh(soft_min / 200.0).astype(np.float32)

        dir_rival_gap = _rival_gap(dir_local_sat.astype(np.float64), elig_s)

        # --- Block B3: Unsupervised District School-Catalog IDF Geo-Lexical Grounding (8D) ---
        dynamic_stops = {
            city_zh, city_zh.rstrip("市"), d, d.rstrip("区县市"),
            *(str(x).rstrip("区县市") for x in view_cfg["districts"]),
            *(str(x) for x in view_cfg["districts"]),
        }
        dynamic_stops.discard("")

        raw_sites = read_json(raw_city_dir / d / "sites.json")
        raw_blds = read_json(raw_city_dir / d / "buildings.json")
        site_by_id = {str(r["site_id"]): r for r in raw_sites}
        bld_by_id: dict[str, dict[str, Any]] = {}
        bld_by_cgrp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        bld_by_name: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for b in raw_blds:
            if b.get("building_id"):
                bld_by_id[str(b["building_id"])] = b
            if b.get("coordinate_group_id"):
                bld_by_cgrp[str(b["coordinate_group_id"])].append(b)
            if b.get("building_name"):
                bld_by_name[str(b["building_name"])].append(b)

        # School lexical tokens (Channel I: Name + Address; Channel II: Policy Pos; Channel III: Road tokens)
        s_id_toks: list[set[str]] = []
        s_pol_toks: list[set[str]] = []
        s_road_toks: list[set[str]] = []
        s_clean_pos: list[str] = []
        s_clean_neg: list[str] = []
        pol_sig_map: dict[str, list[int]] = collections.defaultdict(list)

        for si, sid in enumerate(school_ids):
            id_strs: list[str] = []
            if sid in schools_csv and schools_csv[sid].get("name"):
                id_strs.append(str(schools_csv[sid]["name"]))
            rs = raw_schools_by_id.get(sid, {})
            for k in ("school_name", "campus_name", "general_school_name", "school_address"):
                if rs.get(k):
                    id_strs.append(str(rs[k]))
            for m_obj in rs.get("map_markers") or ():
                if isinstance(m_obj, dict) and m_obj.get("address"):
                    id_strs.append(str(m_obj["address"]))

            t_id = _tokenize_geo_lexical(id_strs, dynamic_stops)
            t_pol = _tokenize_geo_lexical([s_pos_raw[si]], dynamic_stops)
            t_rd = _tokenize_geo_lexical([*s_near_roads[si], *s_cited_roads[si], *id_strs, s_pos_raw[si]], dynamic_stops)
            s_id_toks.append(t_id)
            s_pol_toks.append(t_pol)
            s_road_toks.append(t_rd)

            cp = _clean_zh(s_pos_raw[si])
            cn = _clean_zh(s_neg_raw[si])
            s_clean_pos.append(cp)
            s_clean_neg.append(cn)
            if len(cp) >= 12 and s_admin[si] == d:
                pol_sig_map[cp].append(si)

        # Unsupervised District School-Catalog IDF (strictly over in-district candidate schools)
        in_dist_schools = [si for si in range(ns) if s_admin[si] == d] or list(range(ns))
        n_doc_s = len(in_dist_schools)
        df_counter: collections.Counter[str] = collections.Counter()
        for si in in_dist_schools:
            for tok in (s_id_toks[si] | s_pol_toks[si] | s_road_toks[si]):
                df_counter[tok] += 1

        max_df = max(3, int(0.35 * n_doc_s))
        vocab: dict[str, int] = {}
        idf_list: list[float] = []
        for tok, df in sorted(df_counter.items()):
            if df <= max_df:
                vocab[tok] = len(idf_list)
                idf_list.append(math.log((n_doc_s + 1.0) / (df + 1.0)))
        idf_vec = np.asarray(idf_list, dtype=np.float32)
        v_sz = len(vocab)

        # Estate lexical tokens & direct clause match
        q_lex_toks: list[set[str]] = []
        q_road_only_toks: list[set[str]] = []
        direct_net_hit = np.zeros((nq, ns), dtype=np.float32)

        for qi, sid in enumerate(site_ids):
            sr = site_by_id.get(sid, {})
            nm_list: list[str] = []
            blk_list: list[str] = []
            if (d, sid) in sites_csv and sites_csv[(d, sid)].get("name"):
                nm_list.append(str(sites_csv[(d, sid)]["name"]))
            for k in ("name", "building_name"):
                if sr.get(k):
                    nm_list.append(str(sr[k]))
            for k in ("building_names", "coordinate_group_building_names"):
                for x in sr.get(k) or ():
                    nm_list.append(str(x))
            # Group ID stem (e.g. kaifu:project:万科城)
            gid_str = str(sr.get("group_id") or "")
            if ":project:" in gid_str:
                nm_list.append(gid_str.split(":project:", 1)[1])

            b_recs: list[dict[str, Any]] = []
            if sr.get("building_id") and str(sr["building_id"]) in bld_by_id:
                b_recs.append(bld_by_id[str(sr["building_id"])])
            for bid in (sr.get("building_ids") or sr.get("coordinate_group_building_ids") or ()):
                if str(bid) in bld_by_id:
                    b_recs.append(bld_by_id[str(bid)])
            if sr.get("coordinate_group_id") and str(sr["coordinate_group_id"]) in bld_by_cgrp:
                b_recs.extend(bld_by_cgrp[str(sr["coordinate_group_id"])])
            if not b_recs and sr.get("name") and str(sr["name"]) in bld_by_name:
                b_recs.extend(bld_by_name[str(sr["name"])])

            for br in b_recs:
                for bk in ("building_name", "building_name_original"):
                    if br.get(bk):
                        nm_list.append(str(br[bk]))
                for al in br.get("building_name_aliases") or ():
                    nm_list.append(str(al))
                for al_o in br.get("aliases") or ():
                    if isinstance(al_o, dict) and al_o.get("name"):
                        nm_list.append(str(al_o["name"]))
                    elif isinstance(al_o, str):
                        nm_list.append(al_o)
                for ak in ("source_block", "source_business_area"):
                    if br.get(ak):
                        blk_list.append(str(br[ak]))

            q_lex_toks.append(_tokenize_geo_lexical([*nm_list, *blk_list], dynamic_stops))
            q_road_only_toks.append(_tokenize_geo_lexical(q_near_roads[qi], dynamic_stops))

            f_names, c_names = _extract_core_estate_names(nm_list, dynamic_stops)
            b_clean = {_clean_zh(b) for b in blk_list if len(_clean_zh(b)) >= 2} - dynamic_stops
            if f_names or c_names or b_clean:
                for si in range(ns):
                    cp, cn = s_clean_pos[si], s_clean_neg[si]
                    pos_v = 0.0
                    if cp:
                        if any(fn in cp for fn in f_names):
                            pos_v = 1.0
                        elif any(cnm in cp for cnm in c_names):
                            pos_v = 0.75
                        elif b_clean and any(bc in cp for bc in b_clean):
                            pos_v = 0.55
                    neg_v = 0.0
                    if cn and (any(fn in cn for fn in f_names) or any(cnm in cn for cnm in c_names)):
                        neg_v = 1.0
                    direct_net_hit[qi, si] = pos_v - neg_v

        def _build_idf_csr(tok_sets: list[set[str]], weighted: bool) -> tuple[csr_matrix, np.ndarray]:
            rows_i, cols_i, vals_i = [], [], []
            norms = np.zeros(len(tok_sets), dtype=np.float32)
            for idx_r, tset in enumerate(tok_sets):
                v_ids = [vocab[t] for t in tset if t in vocab]
                if not v_ids:
                    continue
                if weighted:
                    ws = idf_vec[v_ids]
                    norms[idx_r] = float(ws.sum())
                    rows_i.extend([idx_r] * len(v_ids))
                    cols_i.extend(v_ids)
                    vals_i.extend(ws.tolist())
                else:
                    rows_i.extend([idx_r] * len(v_ids))
                    cols_i.extend(v_ids)
                    vals_i.extend([1.0] * len(v_ids))
            mat = csr_matrix((vals_i, (rows_i, cols_i)), shape=(len(tok_sets), v_sz), dtype=np.float32)
            return mat, norms

        if v_sz > 0:
            q_mat, q_norm = _build_idf_csr(q_lex_toks, weighted=True)
            qr_mat, qr_norm = _build_idf_csr(q_road_only_toks, weighted=True)
            sid_mat, _ = _build_idf_csr(s_id_toks, weighted=False)
            spol_mat, _ = _build_idf_csr(s_pol_toks, weighted=False)
            srd_mat, _ = _build_idf_csr(s_road_toks, weighted=False)

            idf_sch_id = (q_mat @ sid_mat.T).toarray() / np.maximum(q_norm[:, None], 1.5)
            idf_pol_pos = (q_mat @ spol_mat.T).toarray() / np.maximum(q_norm[:, None], 1.5)
            osm_corridor = (qr_mat @ srd_mat.T).toarray() / np.maximum(qr_norm[:, None], 1.5)
            idf_sch_id = np.clip(idf_sch_id, 0.0, 1.0).astype(np.float32)
            idf_pol_pos = np.clip(idf_pol_pos, 0.0, 1.0).astype(np.float32)
            osm_corridor = np.clip(osm_corridor, 0.0, 1.0).astype(np.float32)
        else:
            idf_sch_id = np.zeros((nq, ns), dtype=np.float32)
            idf_pol_pos = np.zeros((nq, ns), dtype=np.float32)
            osm_corridor = np.zeros((nq, ns), dtype=np.float32)

        idf_sch_gap = _rival_gap(idf_sch_id.astype(np.float64), elig_s)
        idf_pol_gap = _rival_gap(idf_pol_pos.astype(np.float64), elig_s)

        # Public identical-clause partner support
        same_pol_adj = np.zeros((ns, ns), dtype=bool)
        for _, grp_s in pol_sig_map.items():
            if 2 <= len(grp_s) <= 5:
                for a_i in grp_s:
                    for b_i in grp_s:
                        if a_i != b_i:
                            same_pol_adj[a_i, b_i] = True

        base_local_ev = huff_topo + 0.5 * idf_pol_pos + 0.5 * idf_sch_id
        same_pol_support = np.zeros((nq, ns), dtype=np.float32)
        for si in range(ns):
            ptns = np.flatnonzero(same_pol_adj[si])
            if len(ptns) > 0:
                same_pol_support[:, si] = np.max(base_local_ev[:, ptns], axis=1).astype(np.float32)

        # Unified Anchor-Free Composite Prior `p_prior(q, s)` over eligible schools `elig_s`
        prior_logit = (
            2.10 * np.log(np.maximum(huff_topo, 1e-4))
            + 0.85 * same_pol_qs
            + 0.90 * (own_bnd_uncrossed - 0.5)
            + 0.65 * in_cited_loop
            + 0.80 * (dir_local_sat - 0.5)
            + 1.60 * idf_sch_id
            + 1.80 * idf_pol_pos
            + 0.90 * osm_corridor
            + 2.20 * direct_net_hit
            + 1.50 * (same_admin - 1.0)
        )
        prior_masked = np.where(elig_s, prior_logit, -1e4)
        p_mx = np.max(prior_masked, axis=1, keepdims=True)
        p_exp = np.where(elig_s, np.exp(np.clip(prior_masked - p_mx, -30.0, 0.0)), 0.0)
        anchor_free_prior = (p_exp / np.maximum(p_exp.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

        geo_prior24 = np.stack(
            [
                huff_topo.astype(np.float32),
                huff_gap.astype(np.float32),
                vor_m1.astype(np.float32),
                vor_m2.astype(np.float32),
                topo_recip_rank.astype(np.float32),
                huff_diff.astype(np.float32),
                same_pol_qs.astype(np.float32),
                same_encl_adv.astype(np.float32),
                detour_adv.astype(np.float32),
                same_admin.astype(np.float32),
                own_bnd_uncrossed.astype(np.float32),
                in_cited_loop.astype(np.float32),
                dir_local_sat.astype(np.float32),
                dir_all_sat.astype(np.float32),
                dir_min_margin.astype(np.float32),
                dir_rival_gap.astype(np.float32),
                idf_sch_id.astype(np.float32),
                idf_sch_gap.astype(np.float32),
                idf_pol_pos.astype(np.float32),
                idf_pol_gap.astype(np.float32),
                osm_corridor.astype(np.float32),
                direct_net_hit.astype(np.float32),
                same_pol_support.astype(np.float32),
                anchor_free_prior.astype(np.float32),
            ],
            axis=-1,
        ).astype(np.float32)
        assert geo_prior24.shape == (nq, ns, 24)
        assert np.all(np.isfinite(geo_prior24)), f"Non-finite GeoPrior24 in {city_key}/{d}"

        # Extra legitimate reference support not in `px` (`same_comm_ref` + non-monopoly G2 units omitted from `px`)
        pk_soft = g2_anchor_packs[d] if (g2_anchor_packs is not None and d in g2_anchor_packs) else pk
        comm_vec = np.maximum(
            np.asarray(pk.get("has_same_comm_ref", np.zeros(nq)), dtype=np.float64),
            np.asarray(pk_soft.get("has_same_comm_ref", np.zeros(nq)), dtype=np.float64),
        )
        m_extra = 2.0 * comm_vec
        if g2_anchor_packs is not None and d in g2_anchor_packs:
            umat_g2 = np.asarray(pk_soft["unit_mat"], dtype=np.float64)
            n_px = int(px_np.shape[1])
            if len(umat_g2) > nr and n_px <= nr:
                extra_u = umat_g2[nr:]
                tot_ex = float(extra_u.sum())
                if tot_ex >= 2.0:
                    sch_sh = extra_u.sum(axis=0) / tot_ex
                    # Unsupervised monopoly filter: suppress single-school catch-all floods (`sch_sh > 0.22`)
                    if tot_ex >= 15.0:
                        cap_sc = np.where(sch_sh > 0.22, 0.0, 1.0)
                    else:
                        cap_sc = np.where(sch_sh > 0.35, 0.0, 1.0)
                    raw_unit_sum = np.maximum(extra_u.sum(axis=1), 1e-6)
                    unit_keep_ratio = (extra_u * cap_sc[None, :]).sum(axis=1) / raw_unit_sum
                    ex_xy = np.asarray(pk_soft["unit_xy"][nr:], dtype=np.float64)
                    ex_grp = pk_soft["unit_grp"][nr:]
                    elig_ex = (q_grp[:, None] != ex_grp[None, :]) & (unit_keep_ratio[None, :] > 1e-4)
                    d_ex = np.where(elig_ex, cdist(xy, ex_xy), np.inf)
                    s_ex = np.argsort(d_ex, axis=1, kind="stable")[:, : min(12, len(ex_xy))]
                    d_top = np.take_along_axis(d_ex, s_ex, axis=1)
                    w_top = unit_keep_ratio[s_ex]
                    m_extra = m_extra + np.where(
                        d_top <= 1600.0,
                        0.55 * w_top * np.exp(-d_top / 500.0) * np.exp(-np.maximum(0.0, d_top - 1100.0) / 300.0),
                        0.0,
                    ).sum(axis=1)
        m_extra_f32 = m_extra.astype(np.float32)
        m_epistemic_f32 = (m_g1.astype(np.float64) + m_extra).astype(np.float32)

        # District-level candidate reference columns (unified across city after loop!)
        ref_col_meta_d = _detect_hself_reference_columns_algebraic(pk, pk_soft, nd, device)

        bundles[d] = {
            "district": d,
            "geo_prior24": geo_prior24,
            "anchor_free_prior": anchor_free_prior,
            "d_eff_qr_g1": d_eff_qr.astype(np.float32),
            "m_g1": m_g1,
            "m_tok": m_tok,
            "m_extra_prior": m_extra_f32,
            "m_epistemic": m_epistemic_f32,
            "same_pol_adj": same_pol_adj,
            "ref_col_meta": ref_col_meta_d,
            "divider_count": len(div_counts),
            "vocab_size": v_sz,
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }

    # Unify `ref_col_meta` across all 4 districts of the city so source train & target test match 100%
    union_rel = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["rel_ok_cols"]})
    union_censor_std = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["censor_std_cols"]} - set(union_rel))
    nonspatial_any = {c for d in districts for c in bundles[d]["ref_col_meta"]["nonspatial_cols"]}
    part_any = {c for d in districts for c in bundles[d]["ref_col_meta"]["part_cols"]}
    union_shrink_std = sorted(set(union_censor_std) - nonspatial_any)
    union_af_zero = sorted(set(union_censor_std) - part_any)
    unified_censor_bases: list[float] = []
    for c in union_censor_std:
        b_vals = []
        for d in districts:
            rm = bundles[d]["ref_col_meta"]
            if c in rm["censor_std_cols"]:
                b_vals.append(rm["censor_std_baselines"][rm["censor_std_cols"].index(c)])
        unified_censor_bases.append(float(np.median(b_vals)) if b_vals else 0.0)
    base_lookup = dict(zip(union_censor_std, unified_censor_bases))
    unified_meta = {
        "censor_std_cols": union_censor_std,
        "censor_std_baselines": unified_censor_bases,
        "shrink_std_cols": union_shrink_std,
        "shrink_std_baselines": [base_lookup[c] for c in union_shrink_std],
        "af_zero_cols": union_af_zero,
        "af_zero_baselines": [base_lookup[c] for c in union_af_zero],
        "rel_ok_cols": union_rel,
    }
    for d in districts:
        bundles[d]["ref_col_meta"] = unified_meta
    return bundles


# ==============================================================================
# PART 2: MECHANISM A (`EDS`) FULL-TENSOR SHRINKAGE & SPATIAL-HOLE CENSORING
# ==============================================================================
@torch.no_grad()
def _detect_hself_reference_columns_algebraic(
    pk_g1: dict[str, Any],
    pk_soft: dict[str, Any],
    neural_d: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Algebraically separate school-censoring columns (`censor_std_cols`) from spatial-kernel
    zero-denominator columns (`shrink_std_cols`), strictly protecting administrative `part_prob`,
    `same_comm_vote`, and school-level binary `cov_mask` from spatial-void shrinkage!"""
    hs = np.asarray(neural_d["h_self"], dtype=np.float32)
    nq, ns, dh = hs.shape
    h_zero = set(int(c) for c in neural_d["h_zero_cols"] if 0 <= int(c) < dh - 1)

    tk_all = build_gpu_task(neural_d, np.arange(nq), device)
    ag_all, _ = extract_agg7_and_attn_torch(tk_all, log_count_for_neural=True)
    ag_np = ag_all.detach().cpu().numpy()

    has_pool = (pk_g1["pool_unit_mat"].sum(axis=0) > 0) | (pk_g1["unit_mat"].sum(axis=0) > 0)
    has_pol0 = pk_g1["pol_mat"][:, :, 0].sum(axis=0) > 0
    noref_s = ~(has_pool | has_pol0)
    unk_q = pk_g1["pol_mat"].sum(axis=(1, 2)) == 0
    if not np.any(unk_q):
        unk_q = np.ones(nq, dtype=bool)

    extra_cols: set[int] = set()
    for c in range(dh - 1):
        if c in h_zero:
            continue
        col = hs[:, :, c]
        if float(np.std(col)) < 1e-6:
            continue
        if float(np.max(np.abs(col - pk_g1["ok_votes"]))) < 1e-4 or float(np.max(np.abs(col - pk_soft["ok_votes"]))) < 1e-4:
            extra_cols.add(c)
            continue
        if float(np.max(np.abs(col - ag_np[:, :, 2]))) < 1e-4:
            extra_cols.add(c)
            continue
        if np.sum(noref_s) >= 3 and float(np.std(col[:, noref_s])) < 1e-5:
            sub_c = col[unk_q].reshape(-1)
            if float(np.std(sub_c)) > 1e-5 and float(np.min(col[:, noref_s])) < 0.99:
                c_ag2 = abs(float(np.corrcoef(sub_c, ag_np[unk_q, :, 2].reshape(-1))[0, 1]))
                c_ag3 = abs(float(np.corrcoef(sub_c, ag_np[unk_q, :, 3].reshape(-1))[0, 1]))
                c_dst = abs(float(np.corrcoef(sub_c, pk_g1["dist_qs"][unk_q].reshape(-1))[0, 1]))
                if max(c_ag2, c_ag3) > 0.82 and max(c_ag2, c_ag3) > c_dst + 0.15:
                    extra_cols.add(c)

    all_ref_cols = sorted(h_zero | extra_cols)
    rel_ok_cols: list[int] = []
    censor_std_cols: list[int] = []
    censor_std_baselines: list[float] = []
    nonspatial_cols: set[int] = set()
    part_cols: set[int] = set()

    for c in all_ref_cols:
        col = hs[:, :, c]
        if float(np.max(col)) <= 1e-5 and float(np.min(col)) < -0.25:
            rel_ok_cols.append(c)
            continue
        censor_std_cols.append(c)
        if np.sum(noref_s) >= 2 and float(np.std(col[:, noref_s])) < 1e-4:
            censor_std_baselines.append(float(np.median(col[:, noref_s])))
        else:
            censor_std_baselines.append(0.0)

        # Protect non-spatial administrative/catalog columns (`part_prob`, `same_comm_vote`, binary `cov_mask`)
        if float(np.std(col)) < 1e-6:
            continue
        is_part = (
            float(np.max(np.abs(col - pk_g1["part_prob"]))) < 1e-3
            or float(np.max(np.abs(col - pk_soft["part_prob"]))) < 1e-3
        )
        if is_part:
            part_cols.add(c)
        is_comm = (
            ("same_comm_vote" in pk_g1 and float(np.max(np.abs(col - pk_g1["same_comm_vote"]))) < 1e-3)
            or ("same_comm_vote" in pk_soft and float(np.max(np.abs(col - pk_soft["same_comm_vote"]))) < 1e-3)
        )
        q_std_max = float(np.max(np.std(col, axis=0)))
        is_binary = float(np.max(np.minimum(np.abs(col), np.abs(col - 1.0)))) < 1e-4
        if is_part or is_comm or q_std_max < 1e-4 or is_binary:
            nonspatial_cols.add(c)

    return {
        "censor_std_cols": censor_std_cols,
        "censor_std_baselines": censor_std_baselines,
        "nonspatial_cols": sorted(nonspatial_cols),
        "part_cols": sorted(part_cols),
        "rel_ok_cols": rel_ok_cols,
    }


@torch.no_grad()
def extract_eds_agg7_and_attn_torch(
    b: dict[str, torch.Tensor],
    tau0: float,
    *,
    log_count_for_neural: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Null-Sink Epistemic Reference Aggregation (`agg7_eds`, `ref_attn_eds`, `psi_q`, `m_q`)."""
    px = b["px"]
    valid = b["valid"]
    val_f = valid.float()
    r = px.shape[1]
    mem_r = b["mem"][:r]
    gb_exp = b["gb"].exp()

    dkm = px[:, :, 0]
    in_range = valid & (dkm <= COMPACT_RMAX_KM)
    tail_decay = torch.exp(-torch.clamp(dkm - COMPACT_R0_KM, min=0.0) / COMPACT_TAIL_KM)
    w_tok = (px[:, :, 4].clamp_min(0.0) * gb_exp[None, :]) * tail_decay * in_range.float()

    m_q = w_tok.sum(dim=1, keepdim=True).clamp_min(0.0)  # (B, 1)
    denom_ns = m_q + float(tau0)
    psi_q = 1.0 - torch.exp(-m_q / float(tau0))  # Poisson non-void gate in [0, 1)

    # Null-Sink attention: row sum = M_q / (M_q + tau0) < 1; remaining mass goes to Null-Sink
    ref_attn = w_tok / denom_ns

    w_sum_s = w_tok @ mem_r
    cnt_s = in_range.float() @ mem_r
    has_ref_b = cnt_s > 0.5

    agg0 = torch.log1p(w_sum_s.clamp_min(0.0))
    agg1 = w_sum_s / denom_ns  # Null-Sink vote share -> 0 when M_q -> 0!

    v_bsr = in_range.unsqueeze(-1) & (mem_r.unsqueeze(0) > 0.5)
    raw_max_w = torch.where(v_bsr, w_tok.unsqueeze(-1), torch.zeros_like(px[:, :, 4:5])).amax(dim=1)
    agg2 = psi_q * raw_max_w

    min_d = torch.where(v_bsr, px[:, :, 0:1], torch.full_like(px[:, :, 0:1], 10.0)).amin(dim=1)
    raw_d = torch.where(has_ref_b, min_d, torch.full_like(min_d, 10.0))
    agg3 = psi_q * raw_d + (1.0 - psi_q) * 10.0

    raw_cnt = torch.log1p(cnt_s.clamp_min(0.0)) if log_count_for_neural else cnt_s
    agg4 = psi_q * raw_cnt
    agg5 = psi_q * has_ref_b.to(px.dtype)

    max_sh = agg1.max(dim=1, keepdim=True).values.clamp_min(1e-6)
    agg6 = psi_q * (agg1 / max_sh)

    agg7 = torch.stack([agg0, agg1, agg2, agg3, agg4, agg5, agg6], dim=-1)
    return agg7, ref_attn, psi_q, m_q


@torch.no_grad()
def apply_eds_censoring_torch(
    hs_in: torch.Tensor,
    zp_in: torch.Tensor,
    zn_in: torch.Tensor,
    ref_col_meta: dict[str, Any],
    *,
    drop_s: torch.Tensor | None = None,
    hole_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Non-destructive full-tensor censoring: preserves clean inference split thresholds while
    synchronously censoring `h_self`, `z_pos[:, :, [3,6,7,8]]`, and `z_neg[:, :, [5,8]]` whenever
    schools are dropped (`drop_s`) or spatial-hole void augmentation (`hole_rows`) is active."""
    if (drop_s is None or not drop_s.any()) and (hole_rows is None or not hole_rows.any()):
        return hs_in, zp_in, zn_in

    hs = hs_in.clone()
    zp = zp_in.clone()
    zn = zn_in.clone()

    censor_cols = ref_col_meta["censor_std_cols"]
    censor_base = ref_col_meta["censor_std_baselines"]
    shrink_cols = ref_col_meta["shrink_std_cols"]
    shrink_base = ref_col_meta["shrink_std_baselines"]
    rel_cols = ref_col_meta["rel_ok_cols"]

    if drop_s is not None and drop_s.any() and censor_cols:
        c_idx_t = torch.tensor(censor_cols, dtype=torch.long, device=hs.device)
        c_base_t = torch.tensor(censor_base, dtype=hs.dtype, device=hs.device)[None, None, :]
        cur_c = hs.index_select(-1, c_idx_t)
        hs.index_copy_(-1, c_idx_t, torch.where(drop_s[None, :, None], c_base_t, cur_c))

    if hole_rows is not None and hole_rows.any() and shrink_cols:
        s_idx_t = torch.tensor(shrink_cols, dtype=torch.long, device=hs.device)
        s_base_t = torch.tensor(shrink_base, dtype=hs.dtype, device=hs.device)[None, None, :]
        cur_s = hs.index_select(-1, s_idx_t)
        hs.index_copy_(-1, s_idx_t, torch.where(hole_rows[:, None, None], s_base_t, cur_s))

    if rel_cols:
        for rc in rel_cols:
            rv = hs[:, :, rc]
            if drop_s is not None and drop_s.any():
                ok_rec = (rv - rv.amin(dim=1, keepdim=True)).clamp_min(0.0)
                ok_rec = ok_rec.masked_fill(drop_s[None, :], 0.0)
                rv = ok_rec - ok_rec.amax(dim=1, keepdim=True)
            if hole_rows is not None and hole_rows.any():
                rv = torch.where(hole_rows[:, None], torch.zeros_like(rv), rv)
            hs[:, :, rc] = rv

    zp_idx = torch.tensor(Z_POS_REF_COLS, dtype=torch.long, device=zp.device)
    zpv = zp.index_select(-1, zp_idx)
    if drop_s is not None and drop_s.any():
        zpv = zpv.masked_fill(drop_s[None, :, None], 0.0)
    if hole_rows is not None and hole_rows.any():
        zpv = zpv.masked_fill(hole_rows[:, None, None], 0.0)
    zp.index_copy_(-1, zp_idx, zpv)

    zn8 = zn[:, :, Z_NEG_ZERO_REF_COL]
    if drop_s is not None and drop_s.any():
        zn8 = zn8.masked_fill(drop_s[None, :], 0.0)
    if hole_rows is not None and hole_rows.any():
        zn8 = zn8.masked_fill(hole_rows[:, None], 0.0)
    zn[:, :, Z_NEG_ZERO_REF_COL] = zn8

    phys_pos = torch.maximum(hs_in[:, :, 4], torch.maximum(zp_in[:, :, 0], zp_in[:, :, 4])).clamp(0.0, 1.0)
    zn5_base = torch.maximum(zn_in[:, :, Z_NEG_INV_PROX_COL], 1.0 - phys_pos)
    zn5_cur = zn[:, :, Z_NEG_INV_PROX_COL]
    if drop_s is not None and drop_s.any():
        zn5_cur = torch.where(drop_s[None, :], zn5_base, zn5_cur)
    if hole_rows is not None and hole_rows.any():
        zn5_cur = torch.where(hole_rows[:, None], zn5_base, zn5_cur)
    zn[:, :, Z_NEG_INV_PROX_COL] = zn5_cur

    return hs, zp, zn


@torch.no_grad()
def _build_eds8_block_torch(
    hs_s: torch.Tensor,
    zp_s: torch.Tensor,
    ag_eds: torch.Tensor,
    psi_full: torch.Tensor,
    m_full: torch.Tensor,
) -> torch.Tensor:
    """Construct non-destructive `8D` Null-Sink Epistemic Representation (`eds8`)."""
    bsz, s_len, _ = hs_s.shape
    agg1 = ag_eds[:, :, 1]
    if s_len >= 2:
        top2_v, top2_i = torch.topk(agg1, k=2, dim=1)
        s_ar = torch.arange(s_len, device=hs_s.device)[None, :]
        riv_v = torch.where(s_ar == top2_i[:, 0:1], top2_v[:, 1:2], top2_v[:, 0:1])
        eds_gap = agg1 - riv_v
    else:
        eds_gap = torch.zeros_like(agg1)
    phys_pos = torch.maximum(hs_s[:, :, 4], torch.maximum(zp_s[:, :, 0], zp_s[:, :, 4])).clamp(0.0, 1.0)
    void_phys = (1.0 - psi_full) * phys_pos
    return torch.stack(
        [
            psi_full.expand(bsz, s_len),
            torch.log1p(m_full).expand(bsz, s_len),
            agg1,
            ag_eds[:, :, 2],
            ag_eds[:, :, 3],
            ag_eds[:, :, 6],
            eds_gap,
            void_phys,
        ],
        dim=-1,
    )


@torch.no_grad()
def extract_eds_features_batch(
    task: dict[str, Any],
    ref_col_meta: dict[str, Any],
    m_extra_arr: np.ndarray,
    tau0: float,
    device: torch.device,
    *,
    censor_mode: str = "none",
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(x_base_sync, eds8, ref_attn_eds)` under `none` | `combined` | `spatial_hole` censoring."""
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)
    s_len = int(task["ax"].shape[1])

    x_parts, ctx_parts, attn_parts = [], [], []
    for lo in range(0, task["n"], 256):
        hi = min(lo + 256, task["n"])
        bsz = hi - lo
        ix = torch.arange(lo, hi, dtype=torch.long, device=device)
        b = {
            "px": task["px"][ix],
            "ax": task["ax"][ix],
            "valid": task["valid"][ix].clone(),
            "mem": task["mem"],
            "gb": task["gb"],
            "h_self": task["h_self"][ix],
            "z_pos": task["z_pos"][ix],
            "z_neg": task["z_neg"][ix],
            "ood_flags": task["ood_flags"][ix],
        }
        m_ex_b = m_extra_arr[lo:hi].astype(np.float32).copy()
        drop_s_t: torch.Tensor | None = None
        hole_t: torch.Tensor | None = None

        if censor_mode == "combined" and censor_rng is not None:
            drop_np = censor_rng.random(s_len) < censor_prob
            if drop_np.any():
                drop_s_t = torch.as_tensor(drop_np, dtype=torch.bool, device=device)
                b["valid"] = b["valid"].masked_fill(drop_s_t[task["ref_sch"]][None, :], False)
            hole_rows = (censor_rng.random(bsz) < 0.22) & (m_ex_b < 0.35)
            if hole_rows.any():
                r_holes = np.where(hole_rows, censor_rng.uniform(1.8, 4.5, size=bsz), -1.0).astype(np.float32)
                full_void = hole_rows & (censor_rng.random(bsz) < 0.45)
                r_holes = np.where(full_void, 50.0, r_holes)
                r_t = torch.as_tensor(r_holes[:, None], dtype=torch.float32, device=device)
                b["valid"] = b["valid"] & (b["px"][:, :, 0] > r_t)
                m_ex_b[hole_rows] = 0.0
                hole_t = torch.as_tensor(full_void, dtype=torch.bool, device=device)
        elif censor_mode == "spatial_hole":
            r_t = torch.full((bsz, 1), 2.5, dtype=torch.float32, device=device)
            b["valid"] = b["valid"] & (b["px"][:, :, 0] > r_t)
            m_ex_b[:] = 0.0
            hole_t = torch.ones(bsz, dtype=torch.bool, device=device)

        ag_orig, _ = extract_agg7_and_attn_torch(b, log_count_for_neural=True)
        ag_eds, at_eds, _, m_tok = extract_eds_agg7_and_attn_torch(b, tau0, log_count_for_neural=True)
        m_ex_t = torch.as_tensor(m_ex_b[:, None], dtype=torch.float32, device=device)
        m_full = m_tok + m_ex_t
        psi_full = 1.0 - torch.exp(-m_full / float(tau0))

        hs_s, zp_s, zn_s = apply_eds_censoring_torch(
            b["h_self"], b["z_pos"], b["z_neg"], ref_col_meta, drop_s=drop_s_t, hole_rows=hole_t
        )
        cp_orig, _, _ = compute_rival_competition_torch(
            hs_s, zp_s, zn_s, b["ood_flags"], ag_orig, w_pos_t, w_neg_t
        )
        x_b = torch.cat([hs_s, zp_s, zn_s, ag_orig, cp_orig], dim=-1)
        eds8 = _build_eds8_block_torch(hs_s, zp_s, ag_eds, psi_full, m_full)
        x_parts.append(x_b.detach().cpu().numpy().astype(np.float32))
        ctx_parts.append(eds8.detach().cpu().numpy().astype(np.float32))
        attn_parts.append(at_eds.detach().cpu().numpy().astype(np.float32))

    return (
        np.concatenate(x_parts, axis=0),
        np.concatenate(ctx_parts, axis=0),
        np.concatenate(attn_parts, axis=0),
    )


# ==============================================================================
# PART 3: MODULE-03 EPISTEMIC DECODER ANNEALING (`EDS-Decoder`)
# ==============================================================================
def _compute_pack_epistemic_psi(
    u_pack: dict[str, Any],
    base_bundle: dict[str, Any],
    tau0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-query epistemic gate `psi_q in [0, 1)` and inverse-monopoly G2 unit weights (cached)."""
    cache = u_pack.setdefault("_eds_psi_cache", {})
    t_key = round(float(tau0), 4)
    if t_key in cache:
        return cache[t_key]

    umat_orig = u_pack["unit_mat"]
    n_u = len(umat_orig)
    nq = len(u_pack["coords"])
    if n_u == 0:
        res0 = (np.zeros(nq, dtype=np.float64), umat_orig)
        cache[t_key] = res0
        return res0

    # Check if this pack has extra G2 units beyond G1 and suppress single-school catch-all monopoly skew
    n_g1 = int(base_bundle["d_eff_qr_g1"].shape[1])
    umat_adj = umat_orig
    if n_u > n_g1:
        extra = np.asarray(umat_orig[n_g1:], dtype=np.float64)
        tot_extra = float(extra.sum())
        if tot_extra >= 15.0:
            sch_sh = extra.sum(axis=0) / tot_extra
            if float(np.max(sch_sh)) > 0.22:
                cap_scale = np.where(sch_sh > 0.22, 0.0, 1.0)
                umat_adj = np.asarray(umat_orig, dtype=np.float64).copy()
                umat_adj[n_g1:] = extra * cap_scale[None, :]

    # Compute local mass combining purified G1 barrier mass + same-community ref + non-monopoly G2 proximity
    m_g1 = base_bundle["m_g1"].astype(np.float64)
    m_comm = 2.0 * np.asarray(u_pack.get("has_same_comm_ref", np.zeros(nq)), dtype=np.float64)
    if n_u > n_g1:
        xy = np.asarray(u_pack["coords"], dtype=np.float64)
        ex_xy = np.asarray(u_pack["unit_xy"][n_g1:], dtype=np.float64)
        ex_grp = u_pack["unit_grp"][n_g1:]
        raw_sum = np.maximum(np.asarray(umat_orig[n_g1:], dtype=np.float64).sum(axis=1), 1e-6)
        keep_ratio = np.asarray(umat_adj[n_g1:], dtype=np.float64).sum(axis=1) / raw_sum
        elig_ex = (u_pack["groups"][:, None] != ex_grp[None, :]) & (keep_ratio[None, :] > 1e-4)
        d_ex = np.where(elig_ex, cdist(xy, ex_xy), np.inf)
        s_ex = np.argsort(d_ex, axis=1, kind="stable")[:, : min(12, len(ex_xy))]
        d_top = np.take_along_axis(d_ex, s_ex, axis=1)
        w_top = keep_ratio[s_ex]
        m_ex = np.where(
            d_top <= 1600.0,
            0.55 * w_top * np.exp(-d_top / 500.0) * np.exp(-np.maximum(0.0, d_top - 1100.0) / 300.0),
            0.0,
        ).sum(axis=1)
        m_eff = m_g1 + m_comm + m_ex
    else:
        m_eff = m_g1 + m_comm

    psi = 1.0 - np.exp(-np.maximum(m_eff, 0.0) / float(tau0))
    cache[t_key] = (psi, umat_adj)
    return psi, umat_adj


def _prepare_eds_item_core(
    u_pack: dict[str, Any],
    logits_q: np.ndarray,
    ref_attn_q: np.ndarray | None,
    q: int,
    dist_prior: dict[str, float],
    psi_q: float,
    umat_adj: np.ndarray,
    same_pol_adj: np.ndarray | None,
    *,
    alpha_sp: float = 0.15,
    lambda_prior_scale: float = 1.0,
    ref_k: int = DEFAULT_REF_K,
    precomputed_p_net: np.ndarray | None = None,
    ablation_regime: str | None = None,
) -> dict[str, Any]:
    """Epistemically annealed candidate menu & item scorer preparation (`EDS-Decoder`)."""
    assert "city" not in u_pack and "output_mode" not in u_pack
    sch_ids = u_pack["school_ids"]
    s_len = len(sch_ids)
    by_s = {s: i for i, s in enumerate(sch_ids)}
    pol_mode = u_pack["policy_mode"]

    rr = u_pack["rule_records"][q]
    inc = set(u_pack["inc_sets"][q])
    exc = set(u_pack["exc_sets"][q])
    edges = u_pack["site_edges_list"][q]

    if rr["rule_known"] and rr["rule_school_ids"]:
        ks_raw = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
        ks = list(close_set_indices(ks_raw, inc | ks_raw, exc - ks_raw, edges))
        return {"known": True, "known_set": ks if ks else sorted(ks_raw), "cand_list": [tuple(ks if ks else sorted(ks_raw))]}

    avail = [s for s in range(s_len) if s not in exc]
    if not avail:
        ks = [] if pol_mode == "official_release" else [0]
        return {"known": True, "known_set": ks, "cand_list": [tuple(ks)]}

    nb_k = extract_topk_reference_neighborhood(u_pack, q, umat_adj, ref_k=ref_k)
    elig, w_k, ok_q, lk_raw = nb_k["elig"], nb_k["w_k"], nb_k["ok_votes_k"], nb_k["local_ref_k"]
    part_q = u_pack["part_prob"][q]
    if u_pack.get("loc_cov_guard", False) and "pool_cov_mask" in u_pack:
        cov_mask = u_pack["pool_cov_mask"] | (ok_q > 0.05)
    else:
        cov_mask = umat_adj.sum(axis=0) > 0.5
    open_mask = u_pack["open_catalog_mask"] | (~cov_mask)

    p_net = (
        precomputed_p_net.astype(np.float64).copy()
        if precomputed_p_net is not None
        else 1.0 / (1.0 + np.exp(-np.clip(logits_q, -30.0, 30.0)))
    )

    # Epistemically annealed NCA spatial prior (do NOT re-inflate tiny Null-Sink attention back to 1!)
    qg = u_pack["groups"][q]
    comp_sites = u_pack["comp_sites"]
    comp_mat = u_pack["comp_mat"]
    w_nca = np.zeros(len(comp_sites), dtype=np.float64)
    if ref_attn_q is not None and len(comp_sites) > 0 and len(u_pack["ref_to_comp"]) == len(ref_attn_q):
        r2c = u_pack["ref_to_comp"]
        v_mask = r2c >= 0
        if v_mask.any():
            np.add.at(w_nca, r2c[v_mask], ref_attn_q[v_mask])
        w_nca = np.where(u_pack["comp_groups"] != qg, w_nca, 0.0)
        k_eff = max(1, int(ref_k))
        if np.count_nonzero(w_nca > 1e-8) > k_eff:
            keep_c = np.argsort(-w_nca, kind="stable")[:k_eff]
            m_keep = np.zeros_like(w_nca, dtype=bool)
            m_keep[keep_c] = True
            w_nca = np.where(m_keep, w_nca, 0.0)
        if w_nca.sum() > 1e-8:
            w_nca = (w_nca / w_nca.sum()) * float(psi_q)

    if w_nca.sum() > 1e-8:
        nca_cv = w_nca @ comp_mat
        sp_prior = 0.55 * ok_q + 0.30 * nca_cv + 0.15 * part_q
    else:
        sp_prior = 0.785 * ok_q + 0.215 * part_q

    pi_dist_val = float(dist_prior["pi_dist_free_multi"])
    hyp_weights: dict[tuple[int, ...], float] = collections.defaultdict(float)
    w_scale_u = 0.55 if w_nca.sum() > 1e-8 else 1.0
    for idx_e, ui in enumerate(elig):
        raw_u = set(np.flatnonzero(umat_adj[ui] > 0.25).tolist())
        if not raw_u:
            continue
        cl = close_set_indices(raw_u, inc, exc, edges)
        if not cl:
            continue
        if pi_dist_val < 0.02 and discretionary_extra_schools(cl, inc, exc, edges) >= 1:
            valid_singles = [close_set_indices({s}, inc, exc, edges) for s in raw_u if s not in exc]
            valid_singles = [cs for cs in valid_singles if cs]
            if valid_singles:
                share_w = (w_scale_u * float(w_k[idx_e])) / len(valid_singles)
                for cs in valid_singles:
                    hyp_weights[cs] += share_w
                continue
        hyp_weights[cl] += w_scale_u * float(w_k[idx_e])

    if w_nca.sum() > 1e-8:
        for ci in np.flatnonzero(w_nca > 1e-4):
            raw_c = set(np.flatnonzero(comp_mat[ci] > 0.5).tolist())
            cl = close_set_indices(raw_c, inc, exc, edges)
            if cl:
                hyp_weights[cl] += 0.45 * float(w_nca[ci])

    if pol_mode == "full_pub" and u_pack["has_same_comm_ref"][q] > 0.05:
        raw_sc = set(np.flatnonzero(u_pack["same_comm_vote"][q] >= 0.5).tolist())
        if raw_sc:
            cl_sc = close_set_indices(raw_sc, inc, exc, edges)
            if cl_sc:
                hyp_weights[cl_sc] += 0.35 * float(u_pack["has_same_comm_ref"][q])

    tot_hw_raw = sum(hyp_weights.values())
    if tot_hw_raw > 1e-8:
        cond_free_multi = sum(
            (w_h / tot_hw_raw) for h_c, w_h in hyp_weights.items()
            if discretionary_extra_schools(h_c, inc, exc, edges) >= 1
        )
        # Null-Sink hypothesis scaling: total observed hypothesis mass = psi_q in [0, 1)
        for k_h in list(hyp_weights.keys()):
            hyp_weights[k_h] = (hyp_weights[k_h] / tot_hw_raw) * float(psi_q)
    else:
        cond_free_multi = 0.0

    pol_q = u_pack["pol_mat"][q]
    soft_pos = pol_q[:, 2].astype(np.float64) if pol_mode == "full_pub" else np.zeros(s_len)
    soft_neg = pol_q[:, 3].astype(np.float64) if pol_mode == "full_pub" else np.zeros(s_len)
    unb_pos = u_pack["unb_pos"][q].astype(np.float64) * float(psi_q)
    blk_neg = u_pack["blk_neg"][q].astype(np.float64).copy()

    adj_exp = u_pack["adj_explicit"]
    adj_compat = u_pack["adj_compat"].copy()
    if same_pol_adj is not None:
        adj_compat = adj_compat | same_pol_adj

    g_scale = float(np.clip(lambda_prior_scale, 0.0, 2.0))
    # Epistemically annealed spatial blend: `eff_alpha_sp -> 0` when `psi_q -> 0`!
    eff_alpha_sp = float(np.clip(alpha_sp * g_scale * float(psi_q), 0.0, 0.95))
    raw_p = p_net.copy()
    if eff_alpha_sp > 0.0 and cov_mask.any():
        raw_p[cov_mask] = (1.0 - eff_alpha_sp) * p_net[cov_mask] + eff_alpha_sp * sp_prior[cov_mask]

    nu_q = float(psi_q) if tot_hw_raw > 1e-8 else 0.0
    w_loc = 0.50 * nu_q * min(1.0, pi_dist_val / 0.05)
    pi_free_q = float(np.clip((1.0 - w_loc) * pi_dist_val + w_loc * cond_free_multi, 1e-4, 0.98))
    logit_pi_free = float(np.log(pi_free_q / (1.0 - pi_free_q)))
    logit_pi_gap = min(0.0, logit_pi_free - LOGIT_PI_NEUTRAL)
    beta_card_raw = 1.0 - 0.65 * min(1.0, pi_free_q / PI_MULTI_NEUTRAL)
    beta_card_q = float(np.clip(beta_card_raw * g_scale, 0.0, 1.0))

    prior_k_base = 1.0 if pi_dist_val < 0.02 else (1.0 + min(0.8, pi_dist_val))
    lk_anchored = 1.0 if pi_dist_val < 0.02 else (float(psi_q) * lk_raw + (1.0 - float(psi_q)) * prior_k_base)

    def make_cal_p(rp_v: np.ndarray, adj_m: np.ndarray, allow_net_second: bool) -> np.ndarray:
        top_s = max(avail, key=lambda s: float(raw_p[s]))
        ptn = [s for s in avail if s != top_s and adj_m[top_s, s]]
        mp_p = max((float(raw_p[s]) for s in ptn), default=0.0)
        sec_pn = max((float(p_net[s]) for s in avail if s != top_s), default=0.0)
        has_mh = any(len(h) >= 2 and top_s in h and w >= 0.28 for h, w in hyp_weights.items())
        if len(inc) <= 1 and (not ptn or (mp_p < 0.14 and not has_mh)):
            allow_sec = allow_net_second and sec_pn >= 0.32 and (pi_free_q >= 0.12)
            lk_eff = max(1.35, lk_anchored) if allow_sec else 1.0
        else:
            lk_eff = lk_anchored

        pv = np.clip(rp_v.astype(np.float64), 1e-5, 1.0 - 1e-5).copy()
        free = [s for s in range(s_len) if s not in inc and s not in exc]
        for s in inc:
            pv[s] = 1.0 - 1e-4
        for s in exc:
            pv[s] = 1e-5
        if free and beta_card_q > 1e-8:
            cur_tot = float(len(inc) + pv[free].sum())
            tgt_tot = (1.0 - beta_card_q) * cur_tot + beta_card_q * lk_eff
            tgt_free = max(0.10 if inc else 0.85, tgt_tot - len(inc))
            eta_f = np.log(pv[free] / (1.0 - pv[free]))
            sh = solve_shift_for_target_sum(eta_f, tgt_free)
            pv[free] = 1.0 / (1.0 + np.exp(-np.clip(eta_f + sh, -30.0, 30.0)))
        return pv

    p_base = make_cal_p(raw_p, adj_exp, False)
    p_v2 = make_cal_p(raw_p, adj_compat, True)
    p_pure = make_cal_p(p_net, adj_compat, True)

    ranked_base = sorted(avail, key=lambda s: (-float(p_base[s]), s))
    ranked_v2 = sorted(avail, key=lambda s: (-float(p_v2[s]), s))

    def build_h0(ranked: list[int], p_vec: np.ndarray, adj_m: np.ndarray) -> set[tuple[int, ...]]:
        pool = set(hyp_weights.keys())
        for s in ranked[:12]:
            cl1 = close_set_indices({s}, inc, exc, edges)
            if cl1:
                pool.add(cl1)
        for m_k in range(2, min(14, len(ranked) + 1)):
            cl = close_set_indices(set(ranked[:m_k]), inc, exc, edges)
            if cl:
                pool.add(cl)
        t8 = ranked[:8]
        for sa in t8:
            p_list = [sa] + [sb for sb in t8 if sb != sa and adj_m[sa, sb] and p_vec[sb] >= 0.18]
            if len(p_list) >= 2:
                for m_p in range(2, len(p_list) + 1):
                    sub = p_list[:m_p]
                    if all(adj_m[sub[x_i], sub[x_j]] for x_i in range(len(sub)) for x_j in range(x_i + 1, len(sub))):
                        cl_p = close_set_indices(set(sub), inc, exc, edges)
                        if cl_p:
                            pool.add(cl_p)
        th4 = [h for h, w in sorted(hyp_weights.items(), key=lambda kv: -kv[1]) if w >= 0.05][:4]
        for i_h in range(len(th4)):
            for j_h in range(i_h + 1, len(th4)):
                for comb in (set(th4[i_h]) | set(th4[j_h]), set(th4[i_h]) & set(th4[j_h])):
                    if comb:
                        cl = close_set_indices(comb, inc, exc, edges)
                        if cl:
                            pool.add(cl)
        return pool

    base_pool = build_h0(ranked_base, p_base, adj_exp)
    new_pool = build_h0(ranked_v2, p_v2, adj_compat)

    top_seeds = [h for h, w in sorted(hyp_weights.items(), key=lambda kv: -kv[1]) if w >= 0.12][:3]
    for h in top_seeds:
        if len(h) >= 2:
            for s_rem in h:
                if s_rem not in inc and (
                    soft_neg[s_rem] > 0.5
                    or (p_v2[s_rem] < 0.40 and p_net[s_rem] < 0.22 and unb_pos[s_rem] < 0.28 and blk_neg[s_rem] > 0.30)
                ):
                    cl_d = close_set_indices(set(h) - {s_rem}, inc, exc, edges)
                    if cl_d and set(cl_d) == (set(h) - {s_rem}):
                        new_pool.add(cl_d)
        if len(h) <= 4:
            for s_add in ranked_v2[:6]:
                if s_add not in h and soft_neg[s_add] < 0.5:
                    if p_net[s_add] >= 0.30 or soft_pos[s_add] > 0.5 or (open_mask[s_add] and p_net[s_add] >= 0.16):
                        cl_a = close_set_indices(set(h) | {s_add}, inc, exc, edges)
                        if cl_a:
                            new_pool.add(cl_a)

    all_cands = sorted(base_pool | new_pool, key=lambda c: (len(c), c))
    m_c = len(all_cands)
    cand_mat = np.zeros((m_c, s_len), dtype=np.float64)
    in_base = np.array([c in base_pool for c in all_cands], dtype=bool)
    in_new = np.array([c in new_pool for c in all_cands], dtype=bool)

    any_uncov = np.zeros(m_c, dtype=np.float64)
    mixed_vec = np.zeros(m_c, dtype=np.float64)
    pure_uncov = np.zeros(m_c, dtype=np.float64)
    hw_exact = np.zeros(m_c, dtype=np.float64)
    hw_cov_proj = np.zeros(m_c, dtype=np.float64)
    uncov_q_sup = np.zeros(m_c, dtype=np.float64)
    min_free_pn = np.ones(m_c, dtype=np.float64)
    free_extra_vec = np.zeros(m_c, dtype=np.float64)

    for ci, c in enumerate(all_cands):
        c_idx = list(c)
        cand_mat[ci, c_idx] = 1.0
        cov_c = cov_mask[c_idx]
        has_u = not bool(cov_c.all())
        any_uncov[ci] = 1.0 if has_u else 0.0
        mixed_vec[ci] = 1.0 if (has_u and cov_c.any()) else 0.0
        pure_uncov[ci] = 1.0 if (not cov_c.any()) else 0.0
        hwe = hyp_weights.get(c, 0.0)
        hw_exact[ci] = hwe
        free_extra_vec[ci] = float(discretionary_extra_schools(c_idx, inc, exc, edges))
        if has_u and cov_c.any():
            cl_cov = close_set_indices({s for s in c_idx if cov_mask[s]}, inc, exc, edges)
            if cl_cov:
                hw_cov_proj[ci] = max(0.0, hyp_weights.get(cl_cov, 0.0) - hwe)
        if has_u:
            u_mems = [s for s in c_idx if not cov_mask[s]]
            d_u = max((float(u_pack["dist_qs"][q, s]) if u_pack["valid_camp"][s] else 2500.0) for s in u_mems)
            uncov_q_sup[ci] = min((1.0 if s in inc else float(p_net[s])) for s in u_mems) * float(np.exp(-d_u / 1500.0))
        if len(c_idx) >= 2:
            free_m = [s for s in c_idx if s not in inc]
            if free_m:
                min_free_pn[ci] = min(float(p_net[s]) + 0.35 * float(soft_pos[s]) for s in free_m)

    drop_deltas_by_tau = _compute_drop_deltas_by_tau(
        all_cands, new_pool, hyp_weights, inc, exc, edges, soft_neg, p_v2, p_net, unb_pos, blk_neg
    )

    lo_base = np.log(p_base / (1.0 - p_base))
    lo_v2 = np.log(p_v2 / (1.0 - p_v2))
    lo_pure = np.log(p_pure / (1.0 - p_pure))
    uncov_restore = np.where(~cov_mask, np.maximum(0.0, lo_pure - lo_v2), 0.0)

    excl_base = (~adj_exp).astype(np.float64)
    excl_v2 = (~adj_compat).astype(np.float64)
    n_excl_base = 0.5 * np.sum((cand_mat @ excl_base) * cand_mat, axis=1)
    n_excl_v2 = 0.5 * np.sum((cand_mat @ excl_v2) * cand_mat, axis=1)

    eff_pn = np.array([1.0 if s in inc else float(p_net[s]) for s in range(s_len)], dtype=np.float64)
    obs_q = _get_obs_tuple_cached(u_pack, q)
    plaus = np.zeros((s_len, s_len), dtype=np.float64)
    for a in ranked_v2[:10]:
        for b in ranked_v2[:10]:
            if a < b and not adj_compat[a, b] and soft_neg[a] < 0.5 and soft_neg[b] < 0.5:
                if min(eff_pn[a], eff_pn[b]) >= 0.22 or ((soft_pos[a] + soft_pos[b] > 0.5) and min(eff_pn[a], eff_pn[b]) >= 0.08):
                    if _check_dom_feasible_cached(u_pack, q, obs_q, (a, b)):
                        plaus[a, b] = plaus[b, a] = 1.0
    n_plaus = 0.5 * np.sum((cand_mat @ plaus) * cand_mat, axis=1)

    if obs_q is not None:
        sat_ok = np.array([1.0 if _check_dom_feasible_cached(u_pack, q, obs_q, c) else 0.0 for c in all_cands], dtype=np.float64)
        if not (sat_ok.any() and not sat_ok.all()):
            sat_ok = np.zeros(m_c, dtype=np.float64)
    else:
        sat_ok = np.zeros(m_c, dtype=np.float64)

    sz_vec = cand_mat.sum(1)
    icc = cand_mat @ cand_mat.T
    ucc = sz_vec[:, None] + sz_vec[None, :] - icc
    j_cc = np.divide(icc, ucc, out=np.zeros_like(icc), where=(ucc > 0))

    return {
        "known": False,
        "psi_q": float(psi_q),
        "cand_list": all_cands,
        "in_base": in_base,
        "in_new": in_new,
        "any_uncov": any_uncov,
        "mixed_vec": mixed_vec,
        "pure_uncov": pure_uncov,
        "hw_exact": hw_exact,
        "drop_deltas_by_tau": drop_deltas_by_tau,
        "hw_cov_proj": hw_cov_proj,
        "uncov_q_sup": uncov_q_sup,
        "min_free_pn": min_free_pn,
        "sum_lo_base": cand_mat @ lo_base,
        "sum_lo_v2": cand_mat @ lo_v2,
        "sum_uncov_restore": cand_mat @ uncov_restore,
        "sum_soft_pos": cand_mat @ soft_pos,
        "sum_soft_neg": cand_mat @ soft_neg,
        "sz_vec": sz_vec,
        "free_extra_vec": free_extra_vec,
        "logit_pi_free_gap": logit_pi_gap,
        "n_excl_base": n_excl_base,
        "n_excl_v2": n_excl_v2,
        "n_plaus": n_plaus,
        "sat_ok": sat_ok,
        "j_cc": j_cc,
        "pi_free_q": pi_free_q,
    }


def _score_eds_item(
    it: dict[str, Any],
    base_cfg: dict[str, float],
    disc_cfg: tuple,
    *,
    lambda_prior_scale: float = 1.0,
    delta_tau: float = 0.0,
) -> np.ndarray:
    """Posterior energy with Epistemic Annealing `lam_eff(q) = psi_q * lam_base`."""
    _, lam_base, gamma_drop, tau_drop, w_sp, w_sn, relax_e, w_min_pen, use_v2 = disc_cfg
    g_scale = float(np.clip(lambda_prior_scale, 0.0, 2.0))
    psi_q = float(it.get("psi_q", 1.0))
    eps_c = EPS0 * (1.0 + 1.5 * it["any_uncov"])
    hw_eff = np.maximum(0.0, it["hw_exact"] + gamma_drop * it["drop_deltas_by_tau"][tau_drop]) if use_v2 else it["hw_exact"]
    min_pen = (
        np.where(
            (hw_eff < 0.05) & (it["sz_vec"] >= 1.5) & (it["min_free_pn"] < 0.25),
            (0.25 - it["min_free_pn"]) / 0.25,
            0.0,
        )
        if use_v2
        else 0.0
    )
    n_excl_eff = np.maximum(0.0, it["n_excl_v2"] - relax_e * it["n_plaus"]) if use_v2 else it["n_excl_base"]
    sum_lo_use = it["sum_lo_v2"] if use_v2 else it["sum_lo_base"]

    tau_shift_term = -base_cfg["tau_lik"] * (DELTA_TAU_LOGIT_SLOPE * float(delta_tau)) * it["free_extra_vec"]
    lik = base_cfg["tau_lik"] * (sum_lo_use - base_cfg["eta_thresh"] * it["sz_vec"]) + tau_shift_term

    kappa_card = float(base_cfg.get("kappa_card", 1.0))
    card_prior = kappa_card * float(it["logit_pi_free_gap"]) * it["free_extra_vec"]
    struct = g_scale * (
        -base_cfg["rho_excl"] * n_excl_eff
        + 0.24 * it["sat_ok"]
        + w_sp * it["sum_soft_pos"]
        - w_sn * it["sum_soft_neg"]
        - w_min_pen * min_pen
        + card_prior
    )

    lam_eff = (g_scale * lam_base) * psi_q
    ell_ref = lam_eff * np.log((hw_eff + eps_c) / EPS0) if lam_eff > 1e-6 else 0.0
    return ell_ref + lik + struct


def _decode_eds_item(
    it: dict[str, Any],
    base_cfg: dict[str, float],
    disc_cfg: tuple,
    *,
    return_confidence: bool = False,
):
    if it["known"]:
        out = list(it["known_set"])
        return (out, 1.0) if return_confidence else out
    use_new_sub = bool(disc_cfg[8])
    sub = np.flatnonzero(it["in_new"] if use_new_sub else it["in_base"])
    lp = _score_eds_item(it, base_cfg, disc_cfg)[sub]
    lp = lp - np.max(lp)
    p = np.exp(lp)
    p /= p.sum()
    ej = it["j_cc"][np.ix_(sub, sub)] @ p
    best_pos = int(np.argmax(ej))
    chosen = list(it["cand_list"][int(sub[best_pos])])
    if return_confidence:
        return chosen, float(ej[best_pos])
    return chosen


def _decode_eds_site(
    pk: dict[str, Any],
    lg_q: np.ndarray,
    at_q: np.ndarray | None,
    q: int,
    dp: dict[str, float],
    psi_q: float,
    umat_adj: np.ndarray,
    same_pol_adj: np.ndarray | None,
    *,
    alpha_sp: float,
    base_cfg: dict[str, float],
    disc_cfg: tuple,
    tau_rc: float | None,
    comm_prior_weight: float = 0.0,
    ref_k: int = DEFAULT_REF_K,
) -> tuple[list[int], float | None, float]:
    rr = pk["rule_records"][q]
    routed = check_zerosingle_comm_route(pk, q, dp, comm_prior_weight, ablation_regime=None)
    if routed:
        from multisource_zoning.decoder_candidates import prepare_partner_comm_item
        it_p = prepare_partner_comm_item(
            pk, lg_q, at_q, q, dp,
            alpha_sp=alpha_sp * float(psi_q), comm_prior_weight=comm_prior_weight,
            ref_k=ref_k, cozoning_prop_cfg=None, ablation_regime=None,
        )
        it_p["psi_q"] = float(psi_q)
        idxs, conf = _decode_eds_item(it_p, base_cfg, disc_cfg, return_confidence=True)
        return idxs, it_p.get("pi_free_q"), conf

    if rr["rule_known"] and rr["rule_school_ids"]:
        idxs = DEC.complete_rule_known_superset_canonical(
            pk, lg_q, (at_q if psi_q >= 0.20 else None), q, dp,
            tau_rc=tau_rc, ref_k=ref_k,
        )
        return idxs, None, 1.0

    it = _prepare_eds_item_core(
        pk, lg_q, at_q, q, dp, psi_q, umat_adj, same_pol_adj,
        alpha_sp=alpha_sp, ref_k=ref_k, ablation_regime=None,
    )
    idxs, conf = _decode_eds_item(it, base_cfg, disc_cfg, return_confidence=True)
    return idxs, it.get("pi_free_q"), conf


def calibrate_eds_auto_standalone(
    g2_grid_packs: dict[tuple[float, float], tuple[dict[str, dict], dict[str, dict]]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
    tau0: float,
    *,
    use_same_pol_adj: bool = True,
    anchor_weights: tuple[float, float] = (0.75, 0.25),
    ref_k: int = DEFAULT_REF_K,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calibrate zero-declaration `AutoRegime` with Epistemic Annealing strictly on 3 source districts."""
    src_regime = DEC.compute_source_empirical_regime_stats(
        {sd: g2_grid_packs[anchor_weights][1][sd] for sd in sources}, src_sup_by_sd, sources
    )
    disc_grid = LEAN_DISCRETE_MENU
    base_dummy = {"tau_lik": 0.85, "eta_thresh": -0.30, "rho_excl": 2.0, "kappa_card": 1.0}

    def _cal_channel(packs_map: dict[str, dict[str, Any]], ch_name: str) -> dict[str, Any]:
        dist_priors_src = {sd: DEC.compute_district_pool_regime_prior(packs_map[sd], src_regime) for sd in sources}
        dist_prior_tgt = DEC.compute_district_pool_regime_prior(packs_map[target], src_regime)
        psi_by_sd, umat_by_sd = {}, {}
        for sd in sources:
            psi_by_sd[sd], umat_by_sd[sd] = _compute_pack_epistemic_psi(packs_map[sd], bundles_by_d[sd], tau0)

        unk_by_alpha: dict[float, dict[tuple[str, int], dict[str, Any]]] = {al: {} for al in DEC.ALPHA_SP_GRID}
        for al in DEC.ALPHA_SP_GRID:
            u_map = unk_by_alpha[al]
            for sd in sources:
                pk = packs_map[sd]
                sup = src_sup_by_sd[sd]
                dp = dist_priors_src[sd]
                mlg = sup["mean_lg"]
                mat = sup.get("mean_at")
                scope_set = sup.get("scope_set")
                sp_adj = bundles_by_d[sd]["same_pol_adj"] if use_same_pol_adj else None
                for ri, q in enumerate(sup["va_idx"]):
                    q = int(q)
                    ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
                    ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
                    if not ys:
                        continue
                    rr = pk["rule_records"][q]
                    if rr["rule_known"] and rr["rule_school_ids"]:
                        continue
                    at_q = mat[ri] if mat is not None else None
                    u_map[(sd, ri)] = _prepare_eds_item_core(
                        pk, mlg[ri], at_q, q, dp, float(psi_by_sd[sd][q]), umat_by_sd[sd], sp_adj,
                        alpha_sp=al, ref_k=ref_k,
                    )

        has_open_rk = any(
            bool(rr["rule_known"] and rr["rule_school_ids"] and not rr.get("complete_proved", False) and rr.get("superset_open", False))
            for sd in sources for rr in packs_map[sd]["rule_records"]
        )
        chosen_tau_rc: float | None = None
        if float(src_regime["pi_src_free_multi"]) >= 0.05 and has_open_rk:
            def _eval_trc(trc: float | None) -> dict[str, Any]:
                pm: dict[tuple[str, int], set[int]] = {}
                u015 = unk_by_alpha[0.15]
                for sd in sources:
                    pk = packs_map[sd]
                    sup = src_sup_by_sd[sd]
                    dp = dist_priors_src[sd]
                    mlg = sup["mean_lg"]
                    mat = sup.get("mean_at")
                    for ri, q in enumerate(sup["va_idx"]):
                        q = int(q)
                        rr = pk["rule_records"][q]
                        if rr["rule_known"] and rr["rule_school_ids"]:
                            at_q = mat[ri] if (mat is not None and psi_by_sd[sd][q] >= 0.20) else None
                            pm[(sd, ri)] = set(DEC.complete_rule_known_superset_canonical(pk, mlg[ri], at_q, q, dp, tau_rc=trc, ref_k=ref_k))
                        elif (sd, ri) in u015:
                            pm[(sd, ri)] = set(_decode_eds_item(u015[(sd, ri)], base_dummy, disc_grid[0]))
                        else:
                            pm[(sd, ri)] = set()
                return DEC._score_pred_map_on_sources(packs_map, src_sup_by_sd, sources, pm)

            ev_off = _eval_trc(None)
            best_rk = (round(ev_off["jaccard"], 6), round(ev_off["exact"], 6))
            for trc_c in (0.75, 0.70):
                ev_on = _eval_trc(trc_c)
                rk_on = (round(ev_on["jaccard"], 6), round(ev_on["exact"], 6))
                if ev_on["exact"] >= ev_off["exact"] - 1e-9 and ev_on["jaccard"] > ev_off["jaccard"] + 1e-7 and rk_on > best_rk:
                    best_rk = rk_on
                    chosen_tau_rc = trc_c

        def _build_nat(al_v: float) -> dict[str, list]:
            out_sd: dict[str, list] = {}
            u_map = unk_by_alpha[al_v]
            for sd in sources:
                pk = packs_map[sd]
                sup = src_sup_by_sd[sd]
                dp = dist_priors_src[sd]
                mlg = sup["mean_lg"]
                mat = sup.get("mean_at")
                scope_set = sup.get("scope_set")
                s_list = []
                for ri, q in enumerate(sup["va_idx"]):
                    q = int(q)
                    ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
                    ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
                    if not ys:
                        continue
                    gk = f"{sd}::{pk['groups'][q]}"
                    rr = pk["rule_records"][q]
                    if rr["rule_known"] and rr["rule_school_ids"]:
                        at_q = mat[ri] if (mat is not None and psi_by_sd[sd][q] >= 0.20) else None
                        rk_p = set(DEC.complete_rule_known_superset_canonical(pk, mlg[ri], at_q, q, dp, tau_rc=chosen_tau_rc, ref_k=ref_k))
                        s_list.append(({"known": True, "known_set": sorted(rk_p)}, ys, gk, scope_set, ri))
                    else:
                        s_list.append((u_map[(sd, ri)], ys, gk, scope_set, ri))
                out_sd[sd] = s_list
            return out_sd

        def _eval_recs(recs: list, bcfg: dict[str, float], dcfg: tuple) -> tuple[float, float, float]:
            by_g = collections.defaultdict(list)
            for it, ys, gk, scope_set, _ in recs:
                pr_raw = set(_decode_eds_item(it, bcfg, dcfg))
                pr = (pr_raw & scope_set) if scope_set is not None else pr_raw
                if not pr:
                    by_g[gk].append((0.0, 0.0, 0.0))
                else:
                    inter = len(pr & ys)
                    by_g[gk].append((inter / len(pr | ys), 1.0 if pr == ys else 0.0, inter / len(pr) + inter / len(ys)))
            arr = np.array([np.mean(v, axis=0) for v in by_g.values()], dtype=np.float64)
            m = arr.mean(axis=0)
            return float(m[0]), float(m[1]), float(m[2])

        anc_cands = [d for d in disc_grid if d[0] in ("M0_PureMarginal", "S0_BasePool_AdapOnly")]
        best_al = 0.15
        best_anc = anc_cands[0]
        best_anc_k = None
        nat_by_al: dict[float, dict[str, list]] = {}
        for al in DEC.ALPHA_SP_GRID:
            nat_al = _build_nat(al)
            nat_by_al[al] = nat_al
            flat_al = [r for sd in sources for r in nat_al[sd]]
            for anc_d in anc_cands:
                mj, mex, mpr = _eval_recs(flat_al, base_dummy, anc_d)
                ka = (round(mj, 6), round(mex, 6), round(mpr, 6))
                if best_anc_k is None or ka > best_anc_k:
                    best_anc_k, best_al, best_anc = ka, al, anc_d

        nat_sd = nat_by_al[best_al]
        all_nat = [r for sd in sources for r in nat_sd[sd]]

        best_bcfg = {"tau_lik": 0.85, "eta_thresh": -0.30, "rho_excl": 2.0, "kappa_card": DEC.KAPPA_CARD_GRID[0]}
        best_bk = None
        for tl, et, re_v in DEC.BASE_LIK_GRID:
            for kp in DEC.KAPPA_CARD_GRID:
                bc = {"tau_lik": tl, "eta_thresh": et, "rho_excl": re_v, "kappa_card": kp}
                mj, mex, mpr = _eval_recs(all_nat, bc, best_anc)
                kt = (round(mj, 6), round(mex, 6), round(mpr, 6))
                if best_bk is None or kt > best_bk:
                    best_bk, best_bcfg = kt, bc

        anc_j, anc_ex, anc_pr = _eval_recs(all_nat, best_bcfg, best_anc)
        best_disc = best_anc
        best_dk = (anc_j, anc_ex, anc_pr)
        for dcfg in disc_grid:
            mj, mex, mpr = _eval_recs(all_nat, best_bcfg, dcfg)
            if dcfg[0] != best_anc[0]:
                if mex < anc_ex - 1e-9 or mj < anc_j + DEC.PARETO_DISC_MIN_GAIN - 1e-9:
                    continue
            if (mj, mex, mpr) > best_dk:
                best_dk, best_disc = (mj, mex, mpr), dcfg

        preds_c0: dict[tuple[str, int], set[int]] = {
            (sd, ri): set() for sd in sources for ri in range(len(src_sup_by_sd[sd]["va_idx"]))
        }
        for sd in sources:
            for it, _, _, _, ri in nat_sd[sd]:
                preds_c0[(sd, ri)] = set(_decode_eds_item(it, best_bcfg, best_disc))

        src_m = DEC._score_pred_map_on_sources(packs_map, src_sup_by_sd, sources, preds_c0)
        return {
            "tau0": float(tau0),
            "use_same_pol_adj": bool(use_same_pol_adj),
            "chosen_policy_channel": ch_name,
            "ref_k": int(ref_k),
            "alpha_sp": float(best_al),
            "base_cfg": best_bcfg,
            "disc_cfg": best_disc,
            "tau_rc": chosen_tau_rc,
            "comm_prior_weight": 0.0,
            "source_regime": src_regime,
            "source_dist_priors": dist_priors_src,
            "target_pool_regime": dist_prior_tgt,
            "source_val_metrics": src_m,
            "_preds_c0": preds_c0,
        }

    auto_by_w: dict[tuple[float, float], tuple[dict[str, Any], dict[str, Any]]] = {}
    for w_pair, (ps_map, ph_map) in g2_grid_packs.items():
        same_ch = all(ps_map[d] is ph_map[d] for d in [*sources, target])
        cands = []
        c_s = _cal_channel(ps_map, "hard" if same_ch else "soft")
        cands.append(("hard" if same_ch else "soft", ps_map[target], c_s, ps_map))
        if not same_ch:
            c_h = _cal_channel(ph_map, "hard")
            cands.append(("hard", ph_map[target], c_h, ph_map))

        bt, bc, bk, bmap = None, None, None, None
        for ch_n, tpk, cal, pmap in cands:
            m = cal["source_val_metrics"]
            rk = (round(m["jaccard"], 6), round(m["exact"], 6), round(m["pr_sum"], 6), 1 if ch_n == "hard" else 0)
            if bk is None or rk > bk:
                bk, bt, bc, bmap = rk, tpk, dict(cal), pmap
        assert bt is not None and bc is not None and bmap is not None
        auto_by_w[w_pair] = (bt, bc)

    anc_key = anchor_weights if anchor_weights in auto_by_w else next(iter(auto_by_w.keys()))
    best_tpk, best_cal = auto_by_w[anc_key]
    best_w = anc_key
    anc_m = best_cal["source_val_metrics"]
    best_rank = (round(anc_m["jaccard"], 6), round(anc_m["exact"], 6))
    for w_pair, (tpk_w, cal_w) in auto_by_w.items():
        mw = cal_w["source_val_metrics"]
        if mw["exact"] < anc_m["exact"] - 1e-9:
            continue
        rk = (round(mw["jaccard"], 6), round(mw["exact"], 6))
        if rk > best_rank and mw["jaccard"] > anc_m["jaccard"] + 0.00015:
            best_rank, best_w, best_tpk, best_cal = rk, w_pair, tpk_w, cal_w

    a_ps, a_ph = g2_grid_packs[best_w]
    a_src_map = a_ph if best_cal["chosen_policy_channel"] == "hard" else a_ps
    preds_c0 = best_cal.pop("_preds_c0", None)
    if float(src_regime["pi_src_free_multi"]) >= 0.05:
        chosen_comm_w = DEC._select_comm_prior_weight_on_3_sources(
            {sd: a_src_map[sd] for sd in sources},
            src_sup_by_sd,
            best_cal["source_dist_priors"],
            sources,
            src_regime,
            alpha_sp=best_cal["alpha_sp"],
            base_cfg=best_cal["base_cfg"],
            disc_cfg=best_cal["disc_cfg"],
            theta=None,
            tau_rc=best_cal["tau_rc"],
            cozoning_prop_cfg=None,
            ref_k=best_cal["ref_k"],
            ablation_regime=None,
            base_preds_w0=preds_c0,
            comm_grid=COMM_GRID,
        )
        best_cal["comm_prior_weight"] = float(chosen_comm_w)
    best_cal["selected_pubref_weights"] = [float(best_w[0]), float(best_w[1])]
    best_cal["declared_city_regime"] = "auto_zero_decl_eds"
    return best_tpk, best_cal


def decode_eds_target(
    target_pack: dict[str, Any],
    target_bundle: dict[str, Any],
    calibrated: dict[str, Any],
    tgt_queries: np.ndarray,
    tgt_logits: np.ndarray,
    tgt_attn: np.ndarray | None,
    *,
    arm_label: str,
    orig_manifest: dict[str, Any] | None = None,
    return_confidences: bool = False,
):
    assert _GUARD_STATE["stage"] != "fit_source", "Target inference forbidden while fit_source active!"
    sch_ids = target_pack["school_ids"]
    tau0 = float(calibrated["tau0"])
    psi_tgt, umat_adj = _compute_pack_epistemic_psi(target_pack, target_bundle, tau0)
    sp_adj = target_bundle["same_pol_adj"] if calibrated.get("use_same_pol_adj", True) else None

    k_use = int(calibrated["ref_k"])
    alpha_sp = float(calibrated["alpha_sp"])
    base_cfg = calibrated["base_cfg"]
    disc_cfg = tuple(calibrated["disc_cfg"])
    tau_rc = calibrated["tau_rc"]
    comm_w = float(calibrated.get("comm_prior_weight", 0.0))
    dp_tgt = calibrated["target_pool_regime"]

    preds_out: list[list[str]] = []
    confs_out: list[float] = []
    pi_vals: list[float] = []

    for ri, q in enumerate(tgt_queries):
        q = int(q)
        at_q = tgt_attn[ri] if tgt_attn is not None else None
        idxs, pif, conf = _decode_eds_site(
            target_pack, tgt_logits[ri], at_q, q, dp_tgt, float(psi_tgt[q]), umat_adj, sp_adj,
            alpha_sp=alpha_sp, base_cfg=base_cfg, disc_cfg=disc_cfg,
            tau_rc=tau_rc, comm_prior_weight=comm_w, ref_k=k_use,
        )
        if pif is not None:
            pi_vals.append(float(pif))
        preds_out.append([sch_ids[i] for i in idxs])
        confs_out.append(float(conf))

    aud = verify_manifest_zero_violations(
        target_pack, tgt_queries, preds_out, f"{target_pack['district']}::{arm_label}", orig_manifest=orig_manifest
    )
    aud["mean_unknown_pi_free_q"] = round(float(np.mean(pi_vals)), 6) if pi_vals else None
    aud["mean_target_psi_q"] = round(float(np.mean(psi_tgt[tgt_queries])), 6)
    if return_confidences:
        return preds_out, aud, confs_out
    return preds_out, aud


# ==============================================================================
# PART 4: EPISTEMIC POSTERIOR MIXTURE OF REFERENCE & ANCHOR-FREE EXPERTS
# ==============================================================================
TAU0_FUSION_GRID: tuple[float, ...] = (0.18, 0.30, 0.45, 0.65)
BETA_GEO_GRID: tuple[float, ...] = (0.00, 0.25, 0.50, 0.75)


@torch.no_grad()
def extract_anchor_free_tensors(
    neural_d: dict[str, Any],
    q_idx: np.ndarray,
    ref_col_meta: dict[str, Any],
    device: torch.device,
    *,
    geo_prior_sub: np.ndarray | None = None,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract pure zero-reference Anchor-Free features `(x_xgb_np, full_raw_t, ple_raw_t, plaus_t)`.
    Neutralizes ALL cross-estate reference & school-coverage (`cov_mask`) columns while preserving
    public administrative subdistrict/town `part_prob` and physical/policy geometry."""
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)

    hs_in = torch.as_tensor(neural_d["h_self"][q_idx], dtype=torch.float32, device=device)
    zp_in = torch.as_tensor(neural_d["z_pos"][q_idx], dtype=torch.float32, device=device)
    zn_in = torch.as_tensor(neural_d["z_neg"][q_idx], dtype=torch.float32, device=device)
    ood_t = torch.as_tensor(neural_d["ood_flags"][q_idx], dtype=torch.float32, device=device)

    hs = hs_in.clone()
    zp = zp_in.clone()
    zn = zn_in.clone()

    af_cols = ref_col_meta["af_zero_cols"]
    af_base = ref_col_meta["af_zero_baselines"]
    rel_cols = ref_col_meta["rel_ok_cols"]

    if af_cols:
        idx_t = torch.tensor(af_cols, dtype=torch.long, device=device)
        base_t = torch.tensor(af_base, dtype=torch.float32, device=device)[None, None, :]
        hs.index_copy_(-1, idx_t, base_t.expand(hs.shape[0], hs.shape[1], len(af_cols)))
    for rc in rel_cols:
        hs[:, :, rc] = 0.0

    zp_idx = torch.tensor(Z_POS_REF_COLS, dtype=torch.long, device=device)
    zp.index_fill_(-1, zp_idx, 0.0)
    zn[:, :, Z_NEG_ZERO_REF_COL] = 0.0
    phys_pos = torch.maximum(hs_in[:, :, 4], torch.maximum(zp_in[:, :, 0], zp_in[:, :, 4])).clamp(0.0, 1.0)
    zn[:, :, Z_NEG_INV_PROX_COL] = torch.maximum(zn_in[:, :, Z_NEG_INV_PROX_COL], 1.0 - phys_pos)

    bsz, s_len, _ = hs.shape
    ag_zero = torch.zeros((bsz, s_len, 7), dtype=torch.float32, device=device)
    ag_zero[:, :, 3] = 10.0  # neutral min-ref distance
    cp_af, plaus_base, elig = compute_rival_competition_torch(hs, zp, zn, ood_t, ag_zero, w_pos_t, w_neg_t)

    if geo_prior_sub is not None:
        gp_t = torch.as_tensor(geo_prior_sub, dtype=torch.float32, device=device)
        af_p = gp_t[:, :, 23].clamp(1e-4, 1.0)
        plaus = torch.where(elig, plaus_base + 0.90 * torch.log(af_p), torch.full_like(plaus_base, -1e4))
        full_raw = torch.cat([hs, zp, zn, cp_af, gp_t], dim=-1)
        ple_raw = torch.cat([zp, zn, cp_af, hs[:, :, -6:], gp_t], dim=-1)
    else:
        plaus = torch.where(elig, plaus_base, torch.full_like(plaus_base, -1e4))
        full_raw = torch.cat([hs, zp, zn, cp_af], dim=-1)
        ple_raw = torch.cat([zp, zn, cp_af, hs[:, :, -6:]], dim=-1)

    x_np = full_raw.detach().cpu().numpy().astype(np.float32)
    return x_np, full_raw, ple_raw, plaus


@torch.no_grad()
def _extract_sync_ref_base_features(
    task: dict[str, Any],
    ref_col_meta: dict[str, Any],
    device: torch.device,
    *,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract reference-conditioned `x_base` + Null-Sink `at_eds` with synchronized full-tensor school censoring."""
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)
    s_len = int(task["ax"].shape[1])

    x_parts, at_parts = [], []
    for lo in range(0, task["n"], 256):
        hi = min(lo + 256, task["n"])
        ix = torch.arange(lo, hi, dtype=torch.long, device=device)
        b = {
            "px": task["px"][ix],
            "ax": task["ax"][ix],
            "valid": task["valid"][ix].clone(),
            "mem": task["mem"],
            "gb": task["gb"],
            "h_self": task["h_self"][ix],
            "z_pos": task["z_pos"][ix],
            "z_neg": task["z_neg"][ix],
            "ood_flags": task["ood_flags"][ix],
        }
        drop_s_t: torch.Tensor | None = None
        if censor_rng is not None:
            drop_np = censor_rng.random(s_len) < censor_prob
            if drop_np.any():
                drop_s_t = torch.as_tensor(drop_np, dtype=torch.bool, device=device)
                b["valid"] = b["valid"].masked_fill(drop_s_t[task["ref_sch"]][None, :], False)

        ag_orig, at_orig = extract_agg7_and_attn_torch(b, log_count_for_neural=True)
        hs_s, zp_s, zn_s = apply_eds_censoring_torch(
            b["h_self"], b["z_pos"], b["z_neg"], ref_col_meta, drop_s=drop_s_t, hole_rows=None
        )
        cp_orig, _, _ = compute_rival_competition_torch(hs_s, zp_s, zn_s, b["ood_flags"], ag_orig, w_pos_t, w_neg_t)
        xb = torch.cat([hs_s, zp_s, zn_s, ag_orig, cp_orig], dim=-1)
        x_parts.append(xb.detach().cpu().numpy().astype(np.float32))
        at_parts.append(at_orig.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(x_parts, axis=0), np.concatenate(at_parts, axis=0)


def fit_anchor_free_xgb_3seeds(
    seeds: list[int],
    sources: list[str],
    target: str,
    tgt_queries: np.ndarray,
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    use_geoprior: bool,
) -> dict[str, Any]:
    """Fit 3-seed Anchor-Free XGBoost expert (`use_geoprior=False` -> pure internal physical/policy;
    `use_geoprior=True` -> full public `GeoPrior24`). Completely immune to cross-estate reference noise!"""
    tr_x, va_x = {}, {}
    for sd in sources:
        sup = src_sup[sd]
        rmeta = bundles_by_d[sd]["ref_col_meta"]
        gp_tr = bundles_by_d[sd]["geo_prior24"][sup["tr_idx"]] if use_geoprior else None
        gp_va = bundles_by_d[sd]["geo_prior24"][sup["va_idx"]] if use_geoprior else None
        tr_x[sd], _, _, _ = extract_anchor_free_tensors(neural_u[sd], sup["tr_idx"], rmeta, device, geo_prior_sub=gp_tr)
        va_x[sd], _, _, _ = extract_anchor_free_tensors(neural_u[sd], sup["va_idx"], rmeta, device, geo_prior_sub=gp_va)

    gp_tgt = bundles_by_d[target]["geo_prior24"][tgt_queries] if use_geoprior else None
    tgt_x, _, _, _ = extract_anchor_free_tensors(
        neural_u[target], tgt_queries, bundles_by_d[target]["ref_col_meta"], device, geo_prior_sub=gp_tgt
    )

    xs, ys, ws = [], [], []
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        tr_idx = sup["tr_idx"]
        xc = tr_x[sd][:, sm, :]
        yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
        xs.append(xc.reshape(-1, xc.shape[-1]))
        ys.append(yc)
        ws.append(np.where(yc > 0.5, 4.5, 1.0).astype(np.float32))

    dtr = xgb.DMatrix(np.concatenate(xs, axis=0), label=np.concatenate(ys, axis=0), weight=np.concatenate(ws, axis=0))
    va_dmats = {sd: xgb.DMatrix(va_x[sd].reshape(-1, va_x[sd].shape[-1])) for sd in sources}
    tgt_dmat = xgb.DMatrix(tgt_x.reshape(-1, tgt_x.shape[-1]))
    n_thr = max(8, int(__import__("os").cpu_count() or 8))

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
                "nthread": n_thr,
            },
            dtr,
            num_boost_round=320,
        )
        best_it, best_key = 320, None
        for it in (100, 160, 220, 270, 320):
            cur_va = {}
            for sd in sources:
                b_v, s_v, _ = va_x[sd].shape
                cur_va[sd] = (bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(b_v, s_v) - np.log(4.5)).astype(np.float32)
            jv, prv = quick_val_jaccard(sources, packs_h, src_sup, cur_va)
            rk = (round(jv, 6), round(prv, 6), -it)
            if best_key is None or rk > best_key:
                best_key, best_it = rk, it
        for sd in sources:
            b_v, s_v, _ = va_x[sd].shape
            va_lgs_seeds[sd].append((bst.predict(va_dmats[sd], iteration_range=(0, best_it), output_margin=True).reshape(b_v, s_v) - np.log(4.5)).astype(np.float32))
        bt, st, _ = tgt_x.shape
        tgt_lgs_seeds.append((bst.predict(tgt_dmat, iteration_range=(0, best_it), output_margin=True).reshape(bt, st) - np.log(4.5)).astype(np.float32))

    return {
        "va_lg": {sd: np.mean(va_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources},
        "tgt_lg": np.mean(tgt_lgs_seeds, axis=0).astype(np.float32),
    }


def fit_controlled_xgb_3seeds(
    seeds: list[int],
    sources: list[str],
    target: str,
    tgt_queries: np.ndarray,
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    use_sync_censor: bool,
    use_geoprior: bool,
) -> dict[str, Any]:
    """Fit 3-seed Reference-Conditioned XGBoost with controlled censoring & feature switches:
      - `(use_sync_censor=False, use_geoprior=False)`: Exact `Base_XGB` (`Fair_XGBoost`)
      - `(use_sync_censor=True,  use_geoprior=False)`: Synchronized-Censoring Reference Expert (`MechA_Ref`)
      - `(use_sync_censor=False, use_geoprior=True)` : Ungated `MechB_GeoPrior_XGB`
    """
    from multisource_zoning.custom_set_tree import extract_base_and_geo_features

    tr_tasks = {
        sd: build_gpu_task(
            neural_u[sd], src_sup[sd]["tr_idx"], device,
            labels=src_sup[sd]["labels"], scope_mask=src_sup[sd]["scope_mask"], rk_or_ref_rows=src_sup[sd]["rk_or_ref"],
        )
        for sd in sources
    }
    va_tasks = {
        sd: build_gpu_task(neural_u[sd], src_sup[sd]["va_idx"], device, scope_mask=src_sup[sd]["scope_mask"])
        for sd in sources
    }
    tgt_task = build_gpu_task(neural_u[target], tgt_queries, device)

    va_x: dict[str, np.ndarray] = {}
    va_at: dict[str, np.ndarray] = {}
    for sd in sources:
        va_idx = src_sup[sd]["va_idx"]
        if use_sync_censor:
            xb, at = _extract_sync_ref_base_features(va_tasks[sd], bundles_by_d[sd]["ref_col_meta"], device)
        else:
            xb, _, at = extract_base_and_geo_features(va_tasks[sd], packs_h[sd], va_idx, device)
        parts = [xb] + ([bundles_by_d[sd]["geo_prior24"][va_idx]] if use_geoprior else [])
        va_x[sd] = np.concatenate(parts, axis=-1)
        va_at[sd] = at

    if use_sync_censor:
        txb, tgt_at = _extract_sync_ref_base_features(tgt_task, bundles_by_d[target]["ref_col_meta"], device)
    else:
        txb, _, tgt_at = extract_base_and_geo_features(tgt_task, packs_h[target], tgt_queries, device)
    tparts = [txb] + ([bundles_by_d[target]["geo_prior24"][tgt_queries]] if use_geoprior else [])
    tgt_x = np.concatenate(tparts, axis=-1)

    tr_clean_x: dict[str, np.ndarray] = {}
    for sd in sources:
        tr_idx = src_sup[sd]["tr_idx"]
        if use_sync_censor:
            xb, _ = _extract_sync_ref_base_features(tr_tasks[sd], bundles_by_d[sd]["ref_col_meta"], device)
        else:
            xb, _, _ = extract_base_and_geo_features(tr_tasks[sd], packs_h[sd], tr_idx, device)
        parts = [xb] + ([bundles_by_d[sd]["geo_prior24"][tr_idx]] if use_geoprior else [])
        tr_clean_x[sd] = np.concatenate(parts, axis=-1)

    va_dmats = {sd: xgb.DMatrix(va_x[sd].reshape(-1, va_x[sd].shape[-1])) for sd in sources}
    tgt_dmat = xgb.DMatrix(tgt_x.reshape(-1, tgt_x.shape[-1]))

    va_lgs_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}
    tgt_lgs_seeds: list[np.ndarray] = []

    for seed in seeds:
        rng_s = np.random.default_rng(int(seed) + 303)
        x_rows, y_rows, w_rows = [], [], []

        for sd in sources:
            sup = src_sup[sd]
            sm = sup["scope_mask"]
            tr_idx = sup["tr_idx"]
            xc = tr_clean_x[sd][:, sm, :]
            yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
            x_rows.append(xc.reshape(-1, xc.shape[-1]))
            y_rows.append(yc)
            w_rows.append(np.where(yc > 0.5, 4.5, 1.0).astype(np.float32))

        for sd in sources:
            sup = src_sup[sd]
            sm = sup["scope_mask"]
            tr_idx = sup["tr_idx"]
            if use_sync_censor:
                xb_c, _ = _extract_sync_ref_base_features(
                    tr_tasks[sd], bundles_by_d[sd]["ref_col_meta"], device, censor_rng=rng_s, censor_prob=0.30
                )
            else:
                xb_c, _, _ = extract_base_and_geo_features(
                    tr_tasks[sd], packs_h[sd], tr_idx, device, censor_rng=rng_s, censor_prob=0.30
                )
            pts_c = [xb_c[:, sm, :]] + ([bundles_by_d[sd]["geo_prior24"][tr_idx][:, sm, :]] if use_geoprior else [])
            x_sc = np.concatenate(pts_c, axis=-1)
            yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
            x_rows.append(x_sc.reshape(-1, x_sc.shape[-1]))
            y_rows.append(yc)
            w_rows.append((np.where(yc > 0.5, 4.5, 1.0) * 0.65).astype(np.float32))

        dtr = xgb.DMatrix(np.concatenate(x_rows, axis=0), label=np.concatenate(y_rows, axis=0), weight=np.concatenate(w_rows, axis=0))
        n_thr = 8 if (not use_sync_censor and not use_geoprior) else max(8, int(__import__("os").cpu_count() or 8))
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
                "nthread": n_thr,
            },
            dtr,
            num_boost_round=320,
        )

        best_it, best_key = 320, None
        for it in (100, 160, 220, 270, 320):
            cur_va = {}
            for sd in sources:
                b_v, s_v, _ = va_x[sd].shape
                cur_va[sd] = (bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(b_v, s_v) - np.log(4.5)).astype(np.float32)
            jv, prv = quick_val_jaccard(sources, packs_h, src_sup, cur_va)
            rk = (round(jv, 6), round(prv, 6), -it)
            if best_key is None or rk > best_key:
                best_key, best_it = rk, it

        for sd in sources:
            b_v, s_v, _ = va_x[sd].shape
            va_lgs_seeds[sd].append((bst.predict(va_dmats[sd], iteration_range=(0, best_it), output_margin=True).reshape(b_v, s_v) - np.log(4.5)).astype(np.float32))
        bt, st, _ = tgt_x.shape
        tgt_lgs_seeds.append((bst.predict(tgt_dmat, iteration_range=(0, best_it), output_margin=True).reshape(bt, st) - np.log(4.5)).astype(np.float32))

    return {
        "va_lg": {sd: np.mean(va_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources},
        "va_at": va_at,
        "tgt_lg": np.mean(tgt_lgs_seeds, axis=0).astype(np.float32),
        "tgt_at": tgt_at,
    }


def fuse_epistemic_logits_on_3_sources(
    sources: list[str],
    target: str,
    tgt_queries: np.ndarray,
    packs_h: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    ref_res: dict[str, Any],
    af_res: dict[str, Any],
    *,
    mechb_res: dict[str, Any] | None = None,
    tau0_grid: tuple[float, ...] = TAU0_FUSION_GRID,
) -> dict[str, Any]:
    """Calibrate Epistemic Posterior Log-Odds Mixture strictly on the 3 source districts:
      `eta_EDS(q, s) = psi_q(tau0) * eta_dense(q, s) + (1 - psi_q(tau0)) * eta_af(q, s)`
    where `psi_q(tau0) = 1 - exp(-M_q / tau0) in [0, 1)`. Zero target Gold access!"""
    beta_grid = BETA_GEO_GRID if mechb_res is not None else (0.0,)
    m_va_by_sd = {sd: bundles_by_d[sd]["m_epistemic"][src_sup[sd]["va_idx"]].astype(np.float64) for sd in sources}

    best_cfg = (0.30, 0.25 if mechb_res is not None else 0.0)
    best_key = None

    for tau_c in tau0_grid:
        psi_nat = {sd: (1.0 - np.exp(-np.maximum(m_va_by_sd[sd], 0.0) / float(tau_c)))[:, None] for sd in sources}
        # Simulated 85% anchor thinning (`0.15 * M_q`) tests partial-sparsity transition on source val!
        psi_thin = {sd: (1.0 - np.exp(-0.15 * np.maximum(m_va_by_sd[sd], 0.0) / float(tau_c)))[:, None] for sd in sources}
        for bg in beta_grid:
            va_nat, va_thin = {}, {}
            for sd in sources:
                if mechb_res is not None and bg > 0.0:
                    lg_dense = (1.0 - bg) * ref_res["va_lg"][sd] + bg * mechb_res["va_lg"][sd]
                else:
                    lg_dense = ref_res["va_lg"][sd]
                lg_af = af_res["va_lg"][sd]
                va_nat[sd] = (psi_nat[sd] * lg_dense + (1.0 - psi_nat[sd]) * lg_af).astype(np.float32)
                va_thin[sd] = (psi_thin[sd] * lg_dense + (1.0 - psi_thin[sd]) * lg_af).astype(np.float32)
            j_nat, pr_nat = quick_val_jaccard(sources, packs_h, src_sup, va_nat)
            j_thin, _ = quick_val_jaccard(sources, packs_h, src_sup, va_thin)
            comb = 0.75 * j_nat + 0.25 * j_thin
            rk = (round(comb, 6), round(j_nat, 6), round(pr_nat, 6))
            if best_key is None or rk > best_key:
                best_key = rk
                best_cfg = (float(tau_c), float(bg))

    tau_sel, bg_sel = best_cfg
    out_va_lg: dict[str, np.ndarray] = {}
    for sd in sources:
        psi_v = (1.0 - np.exp(-np.maximum(m_va_by_sd[sd], 0.0) / tau_sel))[:, None]
        lg_d = ((1.0 - bg_sel) * ref_res["va_lg"][sd] + bg_sel * mechb_res["va_lg"][sd]) if (mechb_res is not None and bg_sel > 0.0) else ref_res["va_lg"][sd]
        out_va_lg[sd] = (psi_v * lg_d + (1.0 - psi_v) * af_res["va_lg"][sd]).astype(np.float32)

    m_tgt = bundles_by_d[target]["m_epistemic"][tgt_queries].astype(np.float64)
    psi_t = (1.0 - np.exp(-np.maximum(m_tgt, 0.0) / tau_sel))[:, None]
    lg_dt = ((1.0 - bg_sel) * ref_res["tgt_lg"] + bg_sel * mechb_res["tgt_lg"]) if (mechb_res is not None and bg_sel > 0.0) else ref_res["tgt_lg"]
    out_tgt_lg = (psi_t * lg_dt + (1.0 - psi_t) * af_res["tgt_lg"]).astype(np.float32)

    return {
        "tau0": tau_sel,
        "beta_geo": bg_sel,
        "va_lg": out_va_lg,
        "va_at": ref_res["va_at"],
        "tgt_lg": out_tgt_lg,
        "tgt_at": ref_res["tgt_at"],
    }


# ==============================================================================
# PART 5: SPARSE-AWARE `Set-TabM` DEEP BACKBONE COMPATIBILITY (`EDS + GeoPrior`)
# ==============================================================================
def train_anchor_free_set_tabm_3seeds(
    *,
    seeds: list[int],
    train_steps: int,
    eval_steps: list[int],
    sources: list[str],
    target: str,
    tgt_queries: np.ndarray,
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Train 3-seed Anchor-Free `SetTabMNet` expert (`[hs_af, zp_af, zn_af, cp_af, GeoPrior24]`).
    Zero `px` token attention pass -> ~12s/fold on GPU & 100% immune to reference/monopoly hallucinations!"""
    from multisource_zoning.set_tabm import _fit_quantile_edges

    tr_clean, va_clean, pools = {}, {}, {}
    all_full, all_ple = [], []

    for sd in sources:
        sup = src_sup[sd]
        rmeta = bundles_by_d[sd]["ref_col_meta"]
        _, fr_tr, pr_tr, pl_tr = extract_anchor_free_tensors(
            neural_u[sd], sup["tr_idx"], rmeta, device, geo_prior_sub=bundles_by_d[sd]["geo_prior24"][sup["tr_idx"]]
        )
        _, fr_va, pr_va, pl_va = extract_anchor_free_tensors(
            neural_u[sd], sup["va_idx"], rmeta, device, geo_prior_sub=bundles_by_d[sd]["geo_prior24"][sup["va_idx"]]
        )
        tr_clean[sd] = (fr_tr, pr_tr, pl_tr)
        va_clean[sd] = (fr_va, pr_va, pl_va)

        by_g = collections.defaultdict(list)
        for li, g in enumerate(packs_h[sd]["groups"][sup["tr_idx"]]):
            by_g[str(g)].append(li)
        pools[sd] = list(by_g.values())

        sm = torch.as_tensor(sup["scope_mask"], dtype=torch.bool, device=device)
        all_full.append(fr_tr[:, sm, :].reshape(-1, fr_tr.shape[-1]).detach().cpu().numpy())
        all_ple.append(pr_tr[:, sm, :].reshape(-1, pr_tr.shape[-1]).detach().cpu().numpy())

    cat_full = np.concatenate(all_full, axis=0).astype(np.float64)
    cat_ple = np.concatenate(all_ple, axis=0).astype(np.float64)
    ple_lo, ple_inv_w = _fit_quantile_edges(cat_ple, n_bins=8)
    stats = {
        "mean_full": cat_full.mean(axis=0).astype(np.float32),
        "std_full": np.maximum(cat_full.std(axis=0), 1e-3).astype(np.float32),
        "ple_lo": ple_lo,
        "ple_inv_w": ple_inv_w,
    }

    _, fr_tg, pr_tg, pl_tg = extract_anchor_free_tensors(
        neural_u[target], tgt_queries, bundles_by_d[target]["ref_col_meta"], device,
        geo_prior_sub=bundles_by_d[target]["geo_prior24"][tgt_queries],
    )
    tgt_clean = (fr_tg, pr_tg, pl_tg)
    d_self = int(neural_u[target]["h_self"].shape[-1])
    eval_set = {int(x) for x in eval_steps}
    sm_by_sd = {sd: torch.as_tensor(src_sup[sd]["scope_mask"], dtype=torch.bool, device=device) for sd in sources}
    y_by_sd = {sd: torch.as_tensor(src_sup[sd]["labels"][src_sup[sd]["tr_idx"]], dtype=torch.float32, device=device) for sd in sources}

    @torch.no_grad()
    def _infer_clean(net: SetTabMNet, c_tup: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> np.ndarray:
        net.eval()
        fr_all, pr_all, pl_all = c_tup
        lgs_p = []
        for lo in range(0, int(fr_all.shape[0]), 256):
            hi = min(lo + 256, int(fr_all.shape[0]))
            lg = net.forward_features(fr_all[lo:hi], pr_all[lo:hi], pl_all[lo:hi]).mean(dim=-1)
            lgs_p.append(lg.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(lgs_p, axis=0)

    va_lgs = {sd: [] for sd in sources}
    tgt_lgs = []

    for seed in seeds:
        net = SetTabMNet(d_self, stats, seed=int(seed), dim=64, k=8).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=1e-4)
        rng = np.random.default_rng(int(seed) + 505)
        best, best_st = None, None

        for step in range(1, int(train_steps) + 1):
            sd = sources[(step - 1) % len(sources)]
            pl = pools[sd]
            picked = rng.choice(len(pl), min(32, len(pl)), replace=False)
            b_idx = np.array([rng.choice(pl[j]) for j in picked], dtype=int)
            ix = torch.as_tensor(b_idx, dtype=torch.long, device=device)

            net.train()
            fr, pr, pl_t = tr_clean[sd][0][ix], tr_clean[sd][1][ix], tr_clean[sd][2][ix]
            lg_k = net.forward_features(fr, pr, pl_t)
            smask = sm_by_sd[sd]
            yb = y_by_sd[sd][ix]
            loss = sum(
                calibrated_non_cannibalizing_set_loss(lg_k[:, :, h], yb, smask, w_soft_ce=0.22)
                for h in range(lg_k.shape[-1])
            ) / lg_k.shape[-1]

            pairs = src_sup[sd]["bnd_pairs"]
            if pairs:
                m_p = min(12, len(pairs))
                psel = rng.choice(len(pairs), m_p, replace=False)
                ab_idx = np.array([pairs[k_i][0] for k_i in psel] + [pairs[k_i][1] for k_i in psel], dtype=int)
                ix_ab = torch.as_tensor(ab_idx, dtype=torch.long, device=device)
                fr_ab, pr_ab, pl_ab = tr_clean[sd][0][ix_ab], tr_clean[sd][1][ix_ab], tr_clean[sd][2][ix_ab]
                lg_ab = net.forward_features(fr_ab, pr_ab, pl_ab).mean(dim=-1)
                y_ab = y_by_sd[sd][ix_ab]
                loss = loss + 0.18 * boundary_margin_loss_masked(
                    lg_ab[:m_p], lg_ab[m_p:], y_ab[:m_p], y_ab[m_p:], smask, margin=1.35
                )

            loss = loss + net.regularization(0.003)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

            if step in eval_set:
                cur_va = {vd: _infer_clean(net, va_clean[vd]) for vd in sources}
                jv, prv = quick_val_jaccard(sources, packs_h, src_sup, cur_va)
                rec = (round(jv, 6), round(prv, 6), -int(step))
                if best is None or rec > best:
                    best = rec
                    best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        assert best_st is not None
        net.load_state_dict(best_st)
        tgt_lgs.append(_infer_clean(net, tgt_clean))
        for vd in sources:
            va_lgs[vd].append(_infer_clean(net, va_clean[vd]))
        del net, opt, best_st

    return {
        "va_lg": {vd: np.mean(va_lgs[vd], axis=0).astype(np.float32) for vd in sources},
        "tgt_lg": np.mean(tgt_lgs, axis=0).astype(np.float32),
    }
