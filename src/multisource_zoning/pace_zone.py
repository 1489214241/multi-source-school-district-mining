"""Finalized `PACE-Zone` Three-Module Framework (`pace_zone.py`).

PACE-Zone: Policy-Anchored Competition and Expected-Jaccard Decoding for School-Zone Inference.

Streamlined post-ablation architecture (zero Gold leakage, zero city-specific switches):
  - Module 01 (Policy-Anchored Compilation):
      Symbolic policy constraints (`include`, `exclude`, co-zoning closure, `PolicyCNF`) +
      high-confidence cross-estate `G1` anchor pool (`(1.0, 0.0)` hard pack) + purified road/river
      corridor & reachability index (`m_reach`).
  - Module 02 (Candidate Competition & Adaptive Tree Scoring):
      `comp8` leave-one-out rival dominance operator + synchronized 30% school-censoring 3-seed
      `XGBoost` experts (`SyncRef`, `SyncRef+Geo`, and sparse `AnchorFree+Geo` gated by `psi_q`)
      + source-calibrated 2-hop same-block logit diffusion (`enable_block_diffusion=True` by
      default, auto-selecting `alpha_prop=0.0` on source folds where diffusion is unnecessary).
      Drops the redundant `Set-TabM` post-fusion branch.
  - Module 03 (Constrained Expected-Jaccard Set Decoding):
      `1850 m` sparse-zone far-reference cutoff + set-level neighbor co-occurrence posterior +
      zero-declaration `AutoRegime` empirical-Bayes cardinality prior + Expected-Jaccard set argmax.
      Drops the redundant 6-point `G2` soft-pool grid search (calibrating strictly on `G1` `(1.0, 0.0)`,
      6x faster calibration with higher exact-match accuracy).
"""
from __future__ import annotations

import collections
import csv
import gc
import math
import os
from pathlib import Path
import pickle
import re
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import shapely
import torch

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None  # type: ignore[assignment]

from .audit_guard import read_json
from .decoder import calibrate_auto_only_standalone, decode_target_unified
from .geo_network_zoning import (
    FastPurifiedCorridorIndex,
    _assign_enclosure_ids,
    build_district_geotopo_bundle,
    extract_geotopo14_features,
)
from .set_tabm import (
    DEFAULT_W_NEG_PRIOR,
    DEFAULT_W_POS_PRIOR,
    build_gpu_task,
    compute_rival_competition_torch,
    extract_agg7_and_attn_torch,
    quick_val_jaccard,
)
from .spatial_barrier import (
    VALID_DIVIDER_SUFFIX,
    load_district_policy_texts,
    recover_exact_campus_xy_from_pack,
)
from .v13_data import attach_source_val_preds

Z_POS_REF_COLS: tuple[int, ...] = (3, 6, 7, 8)
Z_NEG_ZERO_REF_COL: int = 8
Z_NEG_INV_PROX_COL: int = 5

TAU0_REACH_GRID: tuple[float, ...] = (0.07, 0.11, 0.16)
BETA_GEO_GRID: tuple[float, ...] = (0.00, 0.25, 0.50, 0.75)
ALPHA_PROP_GRID: tuple[float, ...] = (0.00, 0.22, 0.38)
VOID_REF_CUTOFF_EUC_M: float = 1850.0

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

GEO_PLACE_PAT = re.compile(
    r"([\u4e00-\u9fa5]{2,6}?)(?:街道办事处|街道|镇|乡|社区|行政村|居委会|村委会|片区|新区|新城|"
    r"大道|东路|西路|南路|北路|中路|支路|公路|路|街|道|巷|冲|湾|岭|坪|塘|湖|溪|河|桥)"
)


def _clean_zh(s: str) -> str:
    return re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", str(s or ""))


def _tokenize_geo_lexical(texts: list[str], dynamic_stops: set[str]) -> set[str]:
    tokens: set[str] = set()
    all_stops = STOP_GRAMS | dynamic_stops
    for raw in texts:
        if not raw:
            continue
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


def load_public_catalogs(repo_root: Path) -> dict[str, Any]:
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

    return {"schools_csv": schools_csv, "sites_csv": sites_csv, "policy_csv": policy_csv}


def extract_policy_dividers_enhanced(policy_texts: list[str], osm_names: set[str]) -> dict[str, int]:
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
        pat_after = re.compile(
            not_prev_zh + esc + opt_ext
            + r"\s*(?:以[东西南北内]|之[东西南北内]|[东西南北]侧|[东西南北]面|[东西南北]边|为界|一线|合围|围合|范围内|[→—－~～])"
        )
        pat_before = re.compile(
            r"(?:[东西南北][至起抵临达止]|以|沿|[→—－~～])[:：\s]*(?:[^；;。\n]{0,24}?)"
            + not_prev_zh + esc + not_entity_sfx
        )
        c = sum(1 for txt in sub_texts if pat_after.search(txt) or pat_before.search(txt))
        if c > 0:
            counts[nm] = int(c)
    return counts


def _extract_school_cited_roads_and_dirs(
    pos_text: str, named_geoms: dict[str, shapely.Geometry]
) -> tuple[list[str], list[tuple[str, int, int]]]:
    if not pos_text or not named_geoms:
        return [], []
    present = [nm for nm in named_geoms if nm in pos_text]
    if not present:
        return [], []

    not_prev_zh = r"(?<![\u4e00-\u9fa5])"
    not_entity_sfx = r"(?!(?:小学|学校|中学|社区|村|花园|小区|新村|大厦|公寓|宿舍|\d+号|\d+栋))"
    opt_ext = r"(?:延伸段|延长线|[东西南北]段|一段|二段|三段)?(?:\([^）\)]*\)|（[^）\)]*）)?"

    cited: set[str] = set()
    dir_rules: list[tuple[str, int, int]] = []
    seen_dir: set[tuple[str, int, int]] = set()

    for nm in present:
        esc = re.escape(nm)
        p_bnd1 = re.compile(
            not_prev_zh + esc + opt_ext + r"\s*(?:以[东西南北内]|[东西南北]侧|[东西南北]面|[东西南北]边|为界|一线|合围|围合|范围|[→—－~～、])"
        )
        p_bnd2 = re.compile(
            r"(?:[东西南北][至起抵临达止]|[→—－~～])[:：\s]*[^；;。，,\n]{0,18}?" + not_prev_zh + esc + not_entity_sfx
        )
        if p_bnd1.search(pos_text) or p_bnd2.search(pos_text):
            cited.add(nm)

        for d_ch, axis, sign in (("东", 0, -1), ("西", 0, 1), ("南", 1, 1), ("北", 1, -1)):
            pat_to = re.compile(rf"{d_ch}[至起抵临达止][:：\s]*[^；;。，,→—\n]{{0,18}}?{not_prev_zh}{esc}{not_entity_sfx}")
            if pat_to.search(pos_text) and (nm, axis, sign) not in seen_dir:
                seen_dir.add((nm, axis, sign))
                dir_rules.append((nm, axis, sign))
                cited.add(nm)
        for d_ch, axis, sign in (("东", 0, 1), ("西", 0, -1), ("南", 1, -1), ("北", 1, 1)):
            pat_side = re.compile(rf"{not_prev_zh}{esc}{opt_ext}(?:以{d_ch}|{d_ch}侧|{d_ch}面|{d_ch}边|之{d_ch})")
            if pat_side.search(pos_text) and (nm, axis, sign) not in seen_dir:
                seen_dir.add((nm, axis, sign))
                dir_rules.append((nm, axis, sign))
                cited.add(nm)

    return sorted(cited), dir_rules


@torch.no_grad()
def _detect_hself_reference_columns_algebraic(
    pk_g1: dict[str, Any],
    pk_soft: dict[str, Any],
    neural_d: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    hs = np.asarray(neural_d["h_self"], dtype=np.float32)
    nq, _, dh = hs.shape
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
def apply_synchronized_censoring_torch(
    hs_in: torch.Tensor,
    zp_in: torch.Tensor,
    zn_in: torch.Tensor,
    ref_col_meta: dict[str, Any],
    *,
    drop_s: torch.Tensor | None = None,
    hole_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
def extract_sync_ref_competitive_features(
    task: dict[str, Any],
    ref_col_meta: dict[str, Any],
    device: torch.device,
    *,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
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
        hs_s, zp_s, zn_s = apply_synchronized_censoring_torch(
            b["h_self"], b["z_pos"], b["z_neg"], ref_col_meta, drop_s=drop_s_t, hole_rows=None
        )
        cp_orig, _, _ = compute_rival_competition_torch(hs_s, zp_s, zn_s, b["ood_flags"], ag_orig, w_pos_t, w_neg_t)
        xb = torch.cat([hs_s, zp_s, zn_s, ag_orig, cp_orig], dim=-1)
        x_parts.append(xb.detach().cpu().numpy().astype(np.float32))
        at_parts.append(at_orig.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(x_parts, axis=0), np.concatenate(at_parts, axis=0)


@torch.no_grad()
def extract_spatial_hole_ref_features(
    task: dict[str, Any],
    ref_col_meta: dict[str, Any],
    device: torch.device,
    hole_radius_km: float = 2.2,
) -> np.ndarray:
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)
    x_parts = []
    for lo in range(0, task["n"], 256):
        hi = min(lo + 256, task["n"])
        bsz = hi - lo
        ix = torch.arange(lo, hi, dtype=torch.long, device=device)
        b = {
            "px": task["px"][ix],
            "ax": task["ax"][ix],
            "valid": task["valid"][ix] & (task["px"][ix][:, :, 0] > hole_radius_km),
            "mem": task["mem"],
            "gb": task["gb"],
            "h_self": task["h_self"][ix],
            "z_pos": task["z_pos"][ix],
            "z_neg": task["z_neg"][ix],
            "ood_flags": task["ood_flags"][ix],
        }
        hole_t = torch.ones(bsz, dtype=torch.bool, device=device)
        ag_h, _ = extract_agg7_and_attn_torch(b, log_count_for_neural=True)
        hs_s, zp_s, zn_s = apply_synchronized_censoring_torch(
            b["h_self"], b["z_pos"], b["z_neg"], ref_col_meta, drop_s=None, hole_rows=hole_t
        )
        cp_h, _, _ = compute_rival_competition_torch(hs_s, zp_s, zn_s, b["ood_flags"], ag_h, w_pos_t, w_neg_t)
        x_parts.append(torch.cat([hs_s, zp_s, zn_s, ag_h, cp_h], dim=-1).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(x_parts, axis=0)


@torch.no_grad()
def extract_anchor_free_competitive_features(
    neural_d: dict[str, Any],
    q_idx: np.ndarray,
    ref_col_meta: dict[str, Any],
    device: torch.device,
    *,
    geo_prior_sub: np.ndarray | None = None,
) -> np.ndarray:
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
    ag_zero[:, :, 3] = 10.0
    cp_af, _, _ = compute_rival_competition_torch(hs, zp, zn, ood_t, ag_zero, w_pos_t, w_neg_t)

    if geo_prior_sub is not None:
        gp_t = torch.as_tensor(geo_prior_sub, dtype=torch.float32, device=device)
        full_raw = torch.cat([hs, zp, zn, cp_af, gp_t], dim=-1)
    else:
        full_raw = torch.cat([hs, zp, zn, cp_af], dim=-1)
    return full_raw.detach().cpu().numpy().astype(np.float32)


def compute_psi_from_reach(m_reach: np.ndarray, tau0: float) -> np.ndarray:
    ratio = np.maximum(m_reach.astype(np.float64), 0.0) / max(float(tau0), 1e-4)
    return 1.0 - np.exp(-np.power(ratio, 1.35))


def build_stepping_stone_graph(
    xy: np.ndarray,
    groups: np.ndarray,
    p_idx: FastPurifiedCorridorIndex,
    cpol_q: np.ndarray,
    cmacro_q: np.ndarray,
    cmeso_q: np.ndarray,
    max_r: float = 900.0,
) -> csr_matrix:
    nq = len(xy)
    if nq < 2:
        return csr_matrix((nq, nq), dtype=np.float32)
    tree = cKDTree(xy)
    pairs = tree.query_pairs(r=max_r, output_type="ndarray")
    if len(pairs) == 0:
        return csr_matrix((nq, nq), dtype=np.float32)
    i_arr, j_arr = pairs[:, 0], pairs[:, 1]
    diff_grp = groups[i_arr] != groups[j_arr]
    i_arr, j_arr = i_arr[diff_grp], j_arr[diff_grp]
    if len(i_arr) == 0:
        return csr_matrix((nq, nq), dtype=np.float32)

    d_euc = np.linalg.norm(xy[i_arr] - xy[j_arr], axis=1).astype(np.float64)
    pen = p_idx.penalty(xy[i_arr], xy[j_arr]).astype(np.float64)
    same_pol = np.where(cpol_q[i_arr] == cpol_q[j_arr], 1.0, 0.06)
    same_mac = np.where(cmacro_q[i_arr] == cmacro_q[j_arr], 1.0, 0.22)
    same_mes = np.where(cmeso_q[i_arr] == cmeso_q[j_arr], 1.0, 0.55)

    w = np.exp(-d_euc / 320.0) * np.exp(-pen / 135.0) * same_pol * same_mac * same_mes
    keep = w > 1e-3
    if not np.any(keep):
        return csr_matrix((nq, nq), dtype=np.float32)

    ik, jk, wk = i_arr[keep], j_arr[keep], w[keep].astype(np.float32)
    mat = csr_matrix((np.r_[wk, wk], (np.r_[ik, jk], np.r_[jk, ik])), shape=(nq, nq), dtype=np.float32)
    indptr = mat.indptr
    indices = mat.indices.copy()
    data = mat.data.copy()
    for r in range(nq):
        s, e = indptr[r], indptr[r + 1]
        if e - s > 12:
            sub = data[s:e]
            drop_idx = np.argsort(-sub, kind="stable")[12:]
            data[s + drop_idx] = 0.0
    mat = csr_matrix((data, indices, indptr), shape=(nq, nq), dtype=np.float32)
    mat.eliminate_zeros()
    return mat


def diffuse_same_block_logits(
    full_logits: np.ndarray,
    u_pack: dict[str, Any],
    elig_s: np.ndarray,
    w_graph: csr_matrix,
    psi_all: np.ndarray,
    alpha_prop: float,
    *,
    sender_discount_mask: np.ndarray | None = None,
) -> np.ndarray:
    if alpha_prop <= 1e-6 or w_graph.nnz == 0:
        return full_logits.astype(np.float32)

    nq, ns = full_logits.shape
    lg_cur = np.clip(full_logits.astype(np.float64), -25.0, 25.0)
    p_cur = 1.0 / (1.0 + np.exp(-lg_cur))

    by_s = {str(s): i for i, s in enumerate(u_pack["school_ids"])}
    rk_mask = np.zeros(nq, dtype=bool)
    for q, rr in enumerate(u_pack["rule_records"]):
        if rr["rule_known"] and rr["rule_school_ids"]:
            ks = [by_s[str(s)] for s in rr["rule_school_ids"] if str(s) in by_s]
            if ks:
                rk_mask[q] = True
                p_cur[q, :] = 1e-4
                p_cur[q, ks] = 1.0 - 1e-4

    blk = np.asarray(u_pack["blk_neg"], dtype=np.float64)
    pol_mat = np.asarray(u_pack["pol_mat"], dtype=np.float64)
    soft_neg = pol_mat[:, :, 3] if pol_mat.shape[-1] > 3 else np.zeros_like(blk)
    hard_allow = elig_s & (blk < 0.75) & (soft_neg < 0.75)
    too_few = hard_allow.sum(axis=1, keepdims=True) < 1
    hard_allow = np.where(too_few, elig_s, hard_allow)
    psi_c = np.clip(psi_all.astype(np.float64), 0.0, 1.0)

    for _ in range(2):
        p_masked = np.where(hard_allow, p_cur, -1.0)
        if ns >= 2:
            ord2 = np.argsort(-p_masked, axis=1, kind="stable")[:, :2]
            p1 = np.maximum(np.take_along_axis(p_masked, ord2[:, 0:1], axis=1)[:, 0], 0.0)
            p2 = np.maximum(np.take_along_axis(p_masked, ord2[:, 1:2], axis=1)[:, 0], 0.0)
            margin = np.clip(p1 - p2, 0.0, 1.0)
        else:
            margin = np.ones(nq, dtype=np.float64)

        conf_u = np.where(rk_mask, 1.0, np.clip(0.35 * psi_c + 0.65 * margin, 0.05, 0.98))
        if sender_discount_mask is not None:
            conf_u = np.where(sender_discount_mask & (~rk_mask), 0.65 * conf_u, conf_u)

        receptivity_q = np.where(rk_mask, 0.0, float(alpha_prop) * (1.0 - 0.72 * psi_c) * (1.0 - 0.45 * margin))
        weighted_sender = (conf_u[:, None] * np.where(hard_allow, p_cur, 0.0)).astype(np.float32)
        num = (w_graph @ weighted_sender).astype(np.float64)
        den = np.asarray(w_graph @ conf_u.astype(np.float32), dtype=np.float64)[:, None]

        has_nbr = den > 0.08
        nbr_p = np.where(has_nbr, num / np.maximum(den, 1e-6), p_cur)
        sup_gate = np.clip(den / (den + 0.35), 0.0, 1.0)
        eff_lam = receptivity_q[:, None] * sup_gate
        p_next = (1.0 - eff_lam) * p_cur + eff_lam * nbr_p
        p_cur = np.where(hard_allow, np.clip(p_next, 1e-4, 1.0 - 1e-4), np.minimum(p_cur, 1e-4))

    p_out = np.clip(p_cur, 1e-5, 1.0 - 1e-5)
    lg_diffused = np.log(p_out / (1.0 - p_out))
    changed = (~rk_mask)[:, None] & hard_allow
    return np.where(changed, lg_diffused, lg_cur).astype(np.float32)


def compile_pace_city_bundles(
    repo_root: Path,
    view_cfg: dict[str, Any],
    packs_g1: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    catalogs: dict[str, Any],
    device: torch.device,
    *,
    g2_anchor_packs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    city_key = str(view_cfg["city_key"])
    city_zh = str(view_cfg["city_name_zh"])
    districts = [str(d) for d in view_cfg["districts"]]
    raw_city_dir = repo_root / "data" / city_key / "raw"

    with open(raw_city_dir / "map" / "osm_lines.pkl", "rb") as f:
        ways_all = pickle.load(f)
    city_wtree = shapely.STRtree([shapely.LineString(w["xy"]) for w in ways_all])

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
        xy = np.asarray(pk["coords"], dtype=np.float64)
        nq = len(xy)
        school_ids = [str(s) for s in pk["school_ids"]]
        site_ids = [str(s) for s in pk["site_ids"]]
        ns = len(school_ids)

        pol_texts = load_district_policy_texts(repo_root, city_key, city_zh, d)
        geotopo_bundle = build_district_geotopo_bundle(pk, ways_all, city_wtree, pol_texts)
        geotopo14_clean = extract_geotopo14_features(geotopo_bundle, pk, nd, use_roads=True)

        camp_xy = recover_exact_campus_xy_from_pack(pk)
        valid_c = np.asarray(pk["valid_camp"], dtype=bool)
        refs_xy = np.asarray(pk["unit_xy"], dtype=np.float64)
        unit_grp = np.asarray(pk["unit_grp"])
        unit_mat = np.asarray(pk["unit_mat"], dtype=np.float32)
        q_grp = np.asarray(pk["groups"])
        nr = len(refs_xy)
        nc = int(valid_c.sum())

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
        pad_box = shapely.box(*(core_pts.min(axis=0) - 2200.0), *(core_pts.max(axis=0) + 2200.0))
        hit_w = np.unique(city_wtree.query(pad_box, predicate="intersects"))
        ways = [ways_all[int(i)] for i in hit_w]

        osm_names = {str(w.get("name") or "").strip() for w in ways if w.get("name")}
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

        w_step_graph = build_stepping_stone_graph(xy, q_grp, p_idx, cpol_q, cmacro_q, cmeso_q, max_r=900.0)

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
            w_reach = np.where(
                s16 <= 3200.0,
                np.exp(-s16 / 1050.0) * np.exp(-np.square(np.maximum(0.0, s16 - 1350.0) / 550.0)),
                0.0,
            )
            m_reach_g1 = w_reach.sum(axis=1).astype(np.float64)
        else:
            d_eff_qr = np.zeros((nq, 0), dtype=np.float64)
            m_reach_g1 = np.zeros(nq, dtype=np.float64)

        pk_soft = g2_anchor_packs[d] if (g2_anchor_packs is not None and d in g2_anchor_packs) else pk
        comm_vec = np.maximum(
            np.asarray(pk.get("has_same_comm_ref", np.zeros(nq)), dtype=np.float64),
            np.asarray(pk_soft.get("has_same_comm_ref", np.zeros(nq)), dtype=np.float64),
        )
        m_extra = 2.0 * comm_vec
        if g2_anchor_packs is not None and d in g2_anchor_packs:
            umat_g2 = np.asarray(pk_soft["unit_mat"], dtype=np.float64)
            if len(umat_g2) > nr:
                extra_u = umat_g2[nr:]
                tot_ex = float(extra_u.sum())
                if tot_ex >= 2.0:
                    sch_sh = extra_u.sum(axis=0) / tot_ex
                    cap_sc = np.where(sch_sh > (0.22 if tot_ex >= 15.0 else 0.35), 0.0, 1.0)
                    raw_us = np.maximum(extra_u.sum(axis=1), 1e-6)
                    keep_r = (extra_u * cap_sc[None, :]).sum(axis=1) / raw_us
                    ex_xy = np.asarray(pk_soft["unit_xy"][nr:], dtype=np.float64)
                    ex_grp = pk_soft["unit_grp"][nr:]
                    elig_ex = (q_grp[:, None] != ex_grp[None, :]) & (keep_r[None, :] > 1e-4)
                    d_ex = np.where(elig_ex, cdist(xy, ex_xy), np.inf)
                    s_ex = np.argsort(d_ex, axis=1, kind="stable")[:, : min(12, len(ex_xy))]
                    d_top = np.take_along_axis(d_ex, s_ex, axis=1)
                    w_top = keep_r[s_ex]
                    m_extra = m_extra + np.where(
                        d_top <= 1650.0,
                        0.45 * w_top * np.exp(-d_top / 800.0) * np.exp(-np.square(np.maximum(0.0, d_top - 1200.0) / 400.0)),
                        0.0,
                    ).sum(axis=1)
        m_reach_full = (m_reach_g1 + m_extra).astype(np.float32)

        not_forb = nd["h_self"][:, :, -1] > 0.05
        not_carved = nd["ood_flags"][:, :, 3] < 0.85
        elig_s = (not_forb & not_carved).copy()
        for qi in range(nq):
            for s_ex_i in pk["exc_sets"][qi]:
                if 0 <= s_ex_i < ns:
                    elig_s[qi, s_ex_i] = False
        too_few = elig_s.sum(axis=1, keepdims=True) < 2
        elig_s = np.where(too_few, True, elig_s)
        elig_c = elig_s & valid_c[None, :]
        has_any_ec = elig_c.any(axis=1, keepdims=True)
        eff_elig_c = np.where(has_any_ec, elig_c, valid_c[None, :])

        d_euc_qs = np.asarray(pk["dist_qs"], dtype=np.float64)
        d_topo_qs = np.full((nq, ns), 1e7, dtype=np.float64)
        d_geod_qs = np.full((nq, ns), 1e7, dtype=np.float64)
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
            gt_raw = geotopo_bundle["graph_topo"][:, nr:]
            d_geod_qs[:, valid_c] = np.where(np.isfinite(gt_raw), gt_raw, dt_sub * 1.20)
            same_pol_qs[:, valid_c] = (1.0 - d_pol).astype(np.float32)
            same_comp_encl[:, valid_c] = (0.45 * (1.0 - d_pol) + 0.35 * (1.0 - d_mac) + 0.20 * (1.0 - d_mes)).astype(np.float32)

        d_comb_qs = 0.55 * d_topo_qs + 0.45 * d_geod_qs
        s_ar = np.arange(ns)[None, :]
        dt_el = np.where(eff_elig_c, d_comb_qs, 1e7)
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
        vor_m1 = np.where(eff_elig_c & (riv1_d < 5e6), (riv1_d - dt_el) / (dt_el + riv1_d + 120.0), 0.0)
        vor_m2 = np.where(eff_elig_c & (riv2_d < 5e6), (riv2_d - dt_el) / (dt_el + riv2_d + 120.0), 0.0)

        same_encl_adv = _rival_gap(same_comp_encl.astype(np.float64), eff_elig_c)
        detour = np.maximum(d_comb_qs - d_euc_qs, 0.0)
        det_el = np.where(eff_elig_c, detour, 1e7)
        ord_det = np.argsort(det_el, axis=1, kind="stable")
        d0 = np.take_along_axis(det_el, ord_det[:, 0:1], axis=1)
        d1 = np.take_along_axis(det_el, ord_det[:, 1:2], axis=1) if ns >= 2 else d0
        riv_det = np.where(s_ar == ord_det[:, 0:1], d1, d0)
        detour_adv = np.where(eff_elig_c & (riv_det < 5e6), np.tanh((riv_det - det_el) / 350.0), 0.0)

        q_admin = np.array(
            [str(sites_csv[(d, sid)]["administrative_district"]) if (d, sid) in sites_csv else d for sid in site_ids],
            dtype=object,
        )
        s_admin = np.array([str(schools_csv[sid]["district"]) if sid in schools_csv else d for sid in school_ids], dtype=object)
        same_admin = (q_admin[:, None] == s_admin[None, :]).astype(np.float32)

        by_rname: dict[str, list[shapely.Geometry]] = collections.defaultdict(list)
        for w in ways:
            if bool(w.get("tunnel", False)):
                continue
            nm = str(w.get("name") or "").strip()
            g = shapely.LineString(w["xy"])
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

        pts_geom = shapely.points(xy)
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

        road_delta_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for nm in sorted(all_needed_rnames):
            lg = named_geoms[nm]
            sl = shapely.shortest_line(pts_geom, lg)
            ca = shapely.get_coordinates(sl).reshape(nq, 2, 2)
            dx = ca[:, 0, 0] - ca[:, 1, 0]
            dy = ca[:, 0, 1] - ca[:, 1, 1]
            road_delta_cache[nm] = (dx, dy, np.hypot(dx, dy))

        own_bnd_uncrossed = np.full((nq, ns), 0.5, dtype=np.float32)
        in_cited_loop = np.zeros((nq, ns), dtype=np.float32)
        dir_local_sat = np.full((nq, ns), 0.5, dtype=np.float32)
        dir_all_sat = np.zeros((nq, ns), dtype=np.float32)
        dir_min_margin = np.zeros((nq, ns), dtype=np.float32)

        for si in range(ns):
            cited_r = s_cited_roads[si]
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

            if len(cited_r) >= 3:
                loop_lines = [named_geoms[nm] for nm in cited_r]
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

        all_blocks_raw: list[str] = []
        for b in raw_blds:
            if b.get("building_id"):
                bld_by_id[str(b["building_id"])] = b
            if b.get("coordinate_group_id"):
                bld_by_cgrp[str(b["coordinate_group_id"])].append(b)
            if b.get("building_name"):
                bld_by_name[str(b["building_name"])].append(b)
            for ak in ("source_block", "source_business_area"):
                if b.get(ak):
                    all_blocks_raw.append(str(b[ak]))

        geo_place_sources: list[str] = [*rname_list, *all_blocks_raw]
        for pos_s in s_pos_raw:
            for m_gp in GEO_PLACE_PAT.finditer(pos_s):
                geo_place_sources.append(m_gp.group(1))
        for sid in school_ids:
            rs = raw_schools_by_id.get(sid, {})
            if rs.get("school_address"):
                for m_gp in GEO_PLACE_PAT.finditer(str(rs["school_address"])):
                    geo_place_sources.append(m_gp.group(1))
        verified_geo_stems: set[str] = _tokenize_geo_lexical(geo_place_sources, dynamic_stops)

        s_id_toks: list[set[str]] = []
        s_pol_toks: list[set[str]] = []
        s_road_toks: list[set[str]] = []
        s_clean_pos: list[str] = []
        s_clean_neg: list[str] = []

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

            s_id_toks.append(_tokenize_geo_lexical(id_strs, dynamic_stops) & verified_geo_stems)
            s_pol_toks.append(_tokenize_geo_lexical([s_pos_raw[si]], dynamic_stops) & verified_geo_stems)
            s_road_toks.append(_tokenize_geo_lexical([*s_near_roads[si], *s_cited_roads[si]], dynamic_stops))
            s_clean_pos.append(_clean_zh(s_pos_raw[si]))
            s_clean_neg.append(_clean_zh(s_neg_raw[si]))

        in_dist_schools = [si for si in range(ns) if s_admin[si] == d] or list(range(ns))
        n_doc_s = len(in_dist_schools)
        df_counter: collections.Counter[str] = collections.Counter()
        for si in in_dist_schools:
            for tok in (s_id_toks[si] | s_pol_toks[si] | s_road_toks[si]):
                df_counter[tok] += 1

        max_df = max(2, int(0.20 * n_doc_s))
        vocab: dict[str, int] = {}
        idf_list: list[float] = []
        for tok, df in sorted(df_counter.items()):
            if df <= max_df:
                vocab[tok] = len(idf_list)
                idf_list.append(math.log((n_doc_s + 1.0) / (df + 1.0)))
        idf_vec = np.asarray(idf_list, dtype=np.float32)
        v_sz = len(vocab)

        q_geo_toks: list[set[str]] = []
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

            nm_geo_only = _tokenize_geo_lexical(nm_list, dynamic_stops) & verified_geo_stems
            blk_toks = _tokenize_geo_lexical(blk_list, dynamic_stops) & verified_geo_stems
            rd_toks = _tokenize_geo_lexical(q_near_roads[qi], dynamic_stops)
            q_geo_toks.append(nm_geo_only | blk_toks | rd_toks)
            q_road_only_toks.append(rd_toks)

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
                            pos_v = 0.45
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
            q_mat, q_norm = _build_idf_csr(q_geo_toks, weighted=True)
            qr_mat, qr_norm = _build_idf_csr(q_road_only_toks, weighted=True)
            sid_mat, _ = _build_idf_csr(s_id_toks, weighted=False)
            spol_mat, _ = _build_idf_csr(s_pol_toks, weighted=False)
            srd_mat, _ = _build_idf_csr(s_road_toks, weighted=False)

            idf_sch_id = np.clip((q_mat @ sid_mat.T).toarray() / np.maximum(q_norm[:, None], 1.8), 0.0, 1.0).astype(np.float32)
            idf_pol_pos = np.clip((q_mat @ spol_mat.T).toarray() / np.maximum(q_norm[:, None], 1.8), 0.0, 1.0).astype(np.float32)
            osm_corridor = np.clip((qr_mat @ srd_mat.T).toarray() / np.maximum(qr_norm[:, None], 1.8), 0.0, 1.0).astype(np.float32)
        else:
            idf_sch_id = np.zeros((nq, ns), dtype=np.float32)
            idf_pol_pos = np.zeros((nq, ns), dtype=np.float32)
            osm_corridor = np.zeros((nq, ns), dtype=np.float32)

        idf_sch_gap = _rival_gap(idf_sch_id.astype(np.float64), elig_s)
        idf_pol_gap = _rival_gap(idf_pol_pos.astype(np.float64), elig_s)
        same_pol_support = np.zeros((nq, ns), dtype=np.float32)

        prior_logit = (
            1.40 * np.log(np.maximum(huff_topo, 1e-4))
            + 0.95 * same_pol_qs
            + 1.05 * (own_bnd_uncrossed - 0.5)
            + 0.75 * in_cited_loop
            + 0.90 * (dir_local_sat - 0.5)
            + 1.25 * idf_sch_id
            + 1.55 * idf_pol_pos
            + 0.95 * osm_corridor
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
                same_pol_support,
                anchor_free_prior,
            ],
            axis=-1,
        ).astype(np.float32)

        ref_col_meta_d = _detect_hself_reference_columns_algebraic(pk, pk_soft, nd, device)

        bundles[d] = {
            "district": d,
            "geo_prior24": geo_prior24,
            "geotopo_bundle": geotopo_bundle,
            "geotopo14_clean": geotopo14_clean,
            "elig_s": elig_s,
            "w_step_graph": w_step_graph,
            "m_reach": m_reach_full,
            "d_eff_qr_g1": d_eff_qr.astype(np.float32),
            "ref_col_meta": ref_col_meta_d,
            "vocab_size": v_sz,
            "step_edges": int(w_step_graph.nnz),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }

    union_rel = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["rel_ok_cols"]})
    union_censor_std = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["censor_std_cols"]} - set(union_rel))
    nonspatial_any = {c for d in districts for c in bundles[d]["ref_col_meta"]["nonspatial_cols"]}
    part_any = {c for d in districts for c in bundles[d]["ref_col_meta"]["part_cols"]}
    union_shrink_std = sorted(set(union_censor_std) - nonspatial_any)
    union_af_zero = sorted(set(union_censor_std) - part_any)
    unified_censor_bases: list[float] = []
    for c in union_censor_std:
        b_vals = [
            bundles[d]["ref_col_meta"]["censor_std_baselines"][bundles[d]["ref_col_meta"]["censor_std_cols"].index(c)]
            for d in districts if c in bundles[d]["ref_col_meta"]["censor_std_cols"]
        ]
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


def _train_and_predict_xgb_seed(
    seed: int,
    n_thr: int,
    x_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
    w_rows: list[np.ndarray],
    sources: list[str],
    all_ds: list[str],
    packs_h: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    full_x_map: dict[str, np.ndarray],
    va_hole_map: dict[str, np.ndarray] | None,
    it_grid: tuple[int, ...],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    if xgb is None:
        raise ImportError("PACE-Zone tree scorer requires `xgboost` (`pip install -e .[experiments]`).")
    dtr = xgb.DMatrix(
        np.concatenate(x_rows, axis=0),
        label=np.concatenate(y_rows, axis=0),
        weight=np.concatenate(w_rows, axis=0),
    )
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
    del dtr
    gc.collect()

    va_dmats = {
        sd: xgb.DMatrix(full_x_map[sd][src_sup[sd]["va_idx"]].reshape(-1, full_x_map[sd].shape[-1]))
        for sd in sources
    }
    best_it, best_key = 320, None
    for it in it_grid:
        cur_va = {}
        for sd in sources:
            n_v = len(src_sup[sd]["va_idx"])
            s_v = full_x_map[sd].shape[1]
            cur_va[sd] = (
                bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(n_v, s_v) - np.log(4.5)
            ).astype(np.float32)
        jv, prv = quick_val_jaccard(sources, packs_h, src_sup, cur_va)
        rk = (round(jv, 6), round(prv, 6), -it)
        if best_key is None or rk > best_key:
            best_key, best_it = rk, it
    del va_dmats

    full_pred: dict[str, np.ndarray] = {}
    for d in all_ds:
        nq_d, ns_d, nf_d = full_x_map[d].shape
        dm = xgb.DMatrix(full_x_map[d].reshape(-1, nf_d))
        full_pred[d] = (
            bst.predict(dm, iteration_range=(0, best_it), output_margin=True).reshape(nq_d, ns_d) - np.log(4.5)
        ).astype(np.float32)
        del dm

    vh_pred: dict[str, np.ndarray] | None = None
    if va_hole_map is not None:
        vh_pred = {}
        for sd in sources:
            nv_d, ns_d, nf_d = va_hole_map[sd].shape
            dm = xgb.DMatrix(va_hole_map[sd].reshape(-1, nf_d))
            vh_pred[sd] = (
                bst.predict(dm, iteration_range=(0, best_it), output_margin=True).reshape(nv_d, ns_d) - np.log(4.5)
            ).astype(np.float32)
            del dm

    del bst
    gc.collect()
    return full_pred, vh_pred


def fit_pace_sync_ref_xgb_3seeds(
    seeds: list[int],
    sources: list[str],
    target: str,
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    use_geoprior_and_geotopo: bool,
    precomputed_base: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    all_ds = [*sources, target]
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

    full_x: dict[str, np.ndarray] = {}
    full_at: dict[str, np.ndarray] = {}
    for d in all_ds:
        if precomputed_base is not None and d in precomputed_base:
            xb, at = precomputed_base[d]
        else:
            ft = build_gpu_task(neural_u[d], np.arange(len(packs_h[d]["coords"])), device)
            xb, at = extract_sync_ref_competitive_features(ft, bundles_by_d[d]["ref_col_meta"], device)
            del ft
        if use_geoprior_and_geotopo:
            xb = np.concatenate([xb, bundles_by_d[d]["geo_prior24"], bundles_by_d[d]["geotopo14_clean"]], axis=-1)
        full_x[d] = xb
        full_at[d] = at

    va_hole_x: dict[str, np.ndarray] = {}
    for sd in sources:
        va_idx = src_sup[sd]["va_idx"]
        xh = extract_spatial_hole_ref_features(va_tasks[sd], bundles_by_d[sd]["ref_col_meta"], device)
        if use_geoprior_and_geotopo:
            gt_h = bundles_by_d[sd]["geotopo14_clean"][va_idx].copy()
            gt_h[:, :, 8:] = 0.0
            xh = np.concatenate([xh, bundles_by_d[sd]["geo_prior24"][va_idx], gt_h], axis=-1)
        va_hole_x[sd] = xh

    clean_x_list, clean_y_list, clean_w_list = [], [], []
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        tr_idx = sup["tr_idx"]
        xc = full_x[sd][tr_idx][:, sm, :]
        yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
        clean_x_list.append(xc.reshape(-1, xc.shape[-1]))
        clean_y_list.append(yc)
        clean_w_list.append(np.where(yc > 0.5, 4.5, 1.0).astype(np.float32))

    n_thr = max(8, int(os.cpu_count() or 8))
    full_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}
    vh_lgs_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}

    for seed in seeds:
        rng_s = np.random.default_rng(int(seed) + 303)
        x_rows = list(clean_x_list)
        y_rows = list(clean_y_list)
        w_rows = list(clean_w_list)

        for sd in sources:
            sup = src_sup[sd]
            sm = sup["scope_mask"]
            tr_idx = sup["tr_idx"]
            s_len = int(full_x[sd].shape[1])

            drop_rng = np.random.default_rng(int(rng_s.integers(0, 2**31 - 1)))
            xb_c, _ = extract_sync_ref_competitive_features(
                tr_tasks[sd], bundles_by_d[sd]["ref_col_meta"], device, censor_rng=drop_rng, censor_prob=0.30
            )
            if use_geoprior_and_geotopo:
                drop_mask_s = rng_s.random(s_len) < 0.30
                gt_c = extract_geotopo14_features(
                    bundles_by_d[sd]["geotopo_bundle"],
                    packs_h[sd],
                    neural_u[sd],
                    use_roads=True,
                    dropped_schools=drop_mask_s[None, :],
                )[tr_idx]
                xb_c = np.concatenate([xb_c, bundles_by_d[sd]["geo_prior24"][tr_idx], gt_c], axis=-1)

            x_sc = xb_c[:, sm, :]
            yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
            x_rows.append(x_sc.reshape(-1, x_sc.shape[-1]))
            y_rows.append(yc)
            w_rows.append((np.where(yc > 0.5, 4.5, 1.0) * 0.65).astype(np.float32))

        fp, vh = _train_and_predict_xgb_seed(
            seed, n_thr, x_rows, y_rows, w_rows, sources, all_ds, packs_h, src_sup,
            full_x, va_hole_x, (120, 180, 240, 280, 320),
        )
        assert vh is not None
        for d in all_ds:
            full_lgs_seeds[d].append(fp[d])
        for sd in sources:
            vh_lgs_seeds[sd].append(vh[sd])
        del x_rows, y_rows, w_rows

    del tr_tasks, va_tasks, full_x, va_hole_x
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    flg = {d: np.mean(full_lgs_seeds[d], axis=0).astype(np.float32) for d in all_ds}
    vlg = {sd: np.mean(vh_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources}
    return {
        "full_lg": flg,
        "full_at": full_at,
        "va_lg": {sd: flg[sd][src_sup[sd]["va_idx"]] for sd in sources},
        "va_hole_lg": vlg,
        "va_at": {sd: full_at[sd][src_sup[sd]["va_idx"]] for sd in sources},
    }


def fit_pace_anchor_free_xgb_3seeds(
    seeds: list[int],
    sources: list[str],
    target: str,
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    precomputed_af: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    all_ds = [*sources, target]
    full_x: dict[str, np.ndarray] = {}
    for d in all_ds:
        if precomputed_af is not None and d in precomputed_af:
            full_x[d] = precomputed_af[d]
        else:
            nq_d = len(packs_h[d]["coords"])
            x_af = extract_anchor_free_competitive_features(
                neural_u[d], np.arange(nq_d), bundles_by_d[d]["ref_col_meta"], device,
                geo_prior_sub=bundles_by_d[d]["geo_prior24"],
            )
            camp_geod8 = bundles_by_d[d]["geotopo14_clean"][:, :, :8]
            full_x[d] = np.concatenate([x_af, camp_geod8], axis=-1).astype(np.float32)

    xs, ys, ws = [], [], []
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        tr_idx = sup["tr_idx"]
        xc = full_x[sd][tr_idx][:, sm, :]
        yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
        xs.append(xc.reshape(-1, xc.shape[-1]))
        ys.append(yc)
        ws.append(np.where(yc > 0.5, 4.5, 1.0).astype(np.float32))

    n_thr = max(8, int(os.cpu_count() or 8))
    full_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}
    for seed in seeds:
        fp, _ = _train_and_predict_xgb_seed(
            seed, n_thr, xs, ys, ws, sources, all_ds, packs_h, src_sup,
            full_x, None, (100, 160, 220, 270, 320),
        )
        for d in all_ds:
            full_lgs_seeds[d].append(fp[d])

    if precomputed_af is None:
        del full_x
    del xs, ys, ws
    gc.collect()

    flg = {d: np.mean(full_lgs_seeds[d], axis=0).astype(np.float32) for d in all_ds}
    return {"full_lg": flg, "va_lg": {sd: flg[sd][src_sup[sd]["va_idx"]] for sd in sources}}


def calibrate_pace_scorer_on_sources(
    sources: list[str],
    target: str,
    tgt_queries: np.ndarray,
    packs_h: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    res_sync_ref: dict[str, Any],
    res_sync_geo: dict[str, Any],
    res_af_geo: dict[str, Any],
    *,
    enable_block_diffusion: bool = True,
) -> dict[str, Any]:
    """Calibrate `(tau0, beta_geo, alpha_prop)` strictly on 3 source districts.
    When `enable_block_diffusion=True` (default), 2-hop same-block diffusion is activated only when
    source validation improves over `alpha_prop=0.0` by > 0.0001."""
    all_ds = [*sources, target]
    best_tau0 = 0.11
    best_beta = 0.25
    best_key = None

    for tau_c in TAU0_REACH_GRID:
        psi_va = {sd: compute_psi_from_reach(bundles_by_d[sd]["m_reach"][src_sup[sd]["va_idx"]], tau_c)[:, None] for sd in sources}
        psi_hole_scalar = float(compute_psi_from_reach(np.array([0.008]), tau_c)[0])
        for beta_c in BETA_GEO_GRID:
            va_nat, va_hole = {}, {}
            for sd in sources:
                dense_va = (1.0 - beta_c) * res_sync_ref["va_lg"][sd] + beta_c * res_sync_geo["va_lg"][sd]
                dense_hole = (1.0 - beta_c) * res_sync_ref["va_hole_lg"][sd] + beta_c * res_sync_geo["va_hole_lg"][sd]
                pv = psi_va[sd]
                va_nat[sd] = (pv * dense_va + (1.0 - pv) * res_af_geo["va_lg"][sd]).astype(np.float32)
                va_hole[sd] = (psi_hole_scalar * dense_hole + (1.0 - psi_hole_scalar) * res_af_geo["va_lg"][sd]).astype(np.float32)

            j_nat, pr_nat = quick_val_jaccard(sources, packs_h, src_sup, va_nat)
            j_hole, _ = quick_val_jaccard(sources, packs_h, src_sup, va_hole)
            comb = 0.82 * j_nat + 0.18 * j_hole
            rk = (round(comb, 6), round(j_nat, 6), round(pr_nat, 6))
            if best_key is None or rk > best_key:
                best_key, best_tau0, best_beta = rk, float(tau_c), float(beta_c)

    psi_full = {d: compute_psi_from_reach(bundles_by_d[d]["m_reach"], best_tau0) for d in all_ds}
    fused_full_raw: dict[str, np.ndarray] = {}
    for d in all_ds:
        dense_d = (1.0 - best_beta) * res_sync_ref["full_lg"][d] + best_beta * res_sync_geo["full_lg"][d]
        pd = psi_full[d][:, None]
        fused_full_raw[d] = (pd * dense_d + (1.0 - pd) * res_af_geo["full_lg"][d]).astype(np.float32)

    best_alpha_prop = 0.0
    tr_masks_src: dict[str, np.ndarray] = {}
    for sd in sources:
        tm = np.zeros(len(packs_h[sd]["coords"]), dtype=bool)
        tm[src_sup[sd]["tr_idx"]] = True
        tr_masks_src[sd] = tm

    if enable_block_diffusion:
        unk_sup = {}
        for sd in sources:
            va_idx = src_sup[sd]["va_idx"]
            um = ~src_sup[sd]["rk_or_ref"][va_idx]
            unk_sup[sd] = {**src_sup[sd], "va_idx": va_idx[um] if np.any(um) else va_idx}

        best_prop_key = None
        base_score_p = 0.0
        for ap in ALPHA_PROP_GRID:
            va_prop, unk_prop = {}, {}
            for sd in sources:
                diff_sd = diffuse_same_block_logits(
                    fused_full_raw[sd], packs_h[sd], bundles_by_d[sd]["elig_s"],
                    bundles_by_d[sd]["w_step_graph"], psi_full[sd], ap,
                    sender_discount_mask=tr_masks_src[sd],
                )
                va_prop[sd] = diff_sd[src_sup[sd]["va_idx"]]
                unk_prop[sd] = diff_sd[unk_sup[sd]["va_idx"]]
            j_all, pr_all = quick_val_jaccard(sources, packs_h, src_sup, va_prop)
            j_unk, _ = quick_val_jaccard(sources, packs_h, unk_sup, unk_prop)
            score_p = 0.55 * j_unk + 0.45 * j_all
            rk_p = (round(score_p, 6), round(j_all, 6), round(pr_all, 6))
            if ap == 0.0:
                base_score_p = score_p
                best_prop_key, best_alpha_prop = rk_p, 0.0
            elif score_p > base_score_p + 0.0001 and rk_p > best_prop_key:
                best_prop_key, best_alpha_prop = rk_p, float(ap)

    va_lg, va_at = {}, {}
    for sd in sources:
        diff_sd = diffuse_same_block_logits(
            fused_full_raw[sd], packs_h[sd], bundles_by_d[sd]["elig_s"],
            bundles_by_d[sd]["w_step_graph"], psi_full[sd], best_alpha_prop,
            sender_discount_mask=tr_masks_src[sd],
        )
        va_idx = src_sup[sd]["va_idx"]
        va_lg[sd] = diff_sd[va_idx]
        at_s = res_sync_ref["va_at"][sd].copy()
        at_s[psi_full[sd][va_idx] < 0.25] = 0.0
        va_at[sd] = at_s

    diff_tgt_full = diffuse_same_block_logits(
        fused_full_raw[target], packs_h[target], bundles_by_d[target]["elig_s"],
        bundles_by_d[target]["w_step_graph"], psi_full[target], best_alpha_prop,
        sender_discount_mask=None,
    )
    tgt_lg = diff_tgt_full[tgt_queries]
    tgt_at = res_sync_ref["full_at"][target][tgt_queries].copy()
    tgt_at[psi_full[target][tgt_queries] < 0.25] = 0.0

    return {
        "tau0": best_tau0,
        "beta_geo": best_beta,
        "alpha_prop": best_alpha_prop,
        "psi_full": psi_full,
        "psi_va": {sd: psi_full[sd][src_sup[sd]["va_idx"]] for sd in sources},
        "psi_tgt": psi_full[target][tgt_queries],
        "va_lg": va_lg,
        "va_at": va_at,
        "tgt_lg": tgt_lg,
        "tgt_at": tgt_at,
    }


def build_void_pruned_pack_copy(u_pack: dict[str, Any], psi_vec: np.ndarray) -> dict[str, Any]:
    """Prune far-distance reference neighbors (`> 1850 m`) for sparse queries (`psi_q < 0.25`)."""
    u_pack.setdefault("_feas_cache", {})
    u_pack.setdefault("_obs_tuple_cache", {})
    u_pack.setdefault("_nb_cache", {})
    out = {k: v for k, v in u_pack.items() if not k.startswith("_")}
    out["_feas_cache"] = u_pack["_feas_cache"]
    out["_obs_tuple_cache"] = u_pack["_obs_tuple_cache"]

    xy = np.asarray(u_pack["coords"], dtype=np.float64)
    u_xy = np.asarray(u_pack["unit_xy"], dtype=np.float64)
    if len(u_xy) == 0:
        out["_nb_cache"] = u_pack["_nb_cache"]
        return out

    d_qu = cdist(xy, u_xy)
    far_mask = d_qu > VOID_REF_CUTOFF_EUC_M
    void_q = psi_vec < 0.25
    prune_mask = void_q[:, None] & far_mask
    if not np.any(prune_mask):
        out["_nb_cache"] = u_pack["_nb_cache"]
        return out

    uw_all = np.asarray(u_pack["unit_weights_all"], dtype=np.float32).copy()
    uw_all[prune_mask] = 0.0
    out["unit_weights_all"] = uw_all

    if "unit_weights_by_k" in u_pack and u_pack["unit_weights_by_k"] is not None:
        new_by_k = {}
        for k_val, mat_k in u_pack["unit_weights_by_k"].items():
            mk = np.asarray(mat_k, dtype=np.float32).copy()
            mk[prune_mask] = 0.0
            new_by_k[k_val] = mk
        out["unit_weights_by_k"] = new_by_k

    no_close = void_q & (uw_all.sum(axis=1) <= 1e-6)
    if np.any(no_close):
        ok_v = np.asarray(u_pack["ok_votes"], dtype=np.float32).copy()
        unb_v = np.asarray(u_pack["unb_pos"], dtype=np.float32).copy()
        lk_v = np.asarray(u_pack["local_ref_k"], dtype=np.float32).copy()
        ok_v[no_close] = 0.0
        unb_v[no_close] = 0.0
        lk_v[no_close] = 1.0
        out["ok_votes"] = ok_v
        out["unb_pos"] = unb_v
        out["local_ref_k"] = lk_v
    return out


def calibrate_pace_g1_decoder(
    g1_pair: tuple[dict[str, dict], dict[str, dict]],
    psi_full: dict[str, np.ndarray],
    src_sup: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
    va_lg: dict[str, np.ndarray],
    va_at: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Streamlined Module-03 calibration on `G1` `(1.0, 0.0)` hard anchors ONLY (no 6-point `G2` grid search)."""
    ps_map, ph_map = g1_pair
    same_ch = all(ps_map[d] is ph_map[d] for d in ps_map)
    pruned_ph = {d: build_void_pruned_pack_copy(ph_map[d], psi_full[d]) for d in ph_map}
    pruned_ps = pruned_ph if same_ch else {d: build_void_pruned_pack_copy(ps_map[d], psi_full[d]) for d in ps_map}
    single_g1_grid = {(1.0, 0.0): (pruned_ps, pruned_ph)}
    return calibrate_auto_only_standalone(
        single_g1_grid,
        attach_source_val_preds(src_sup, sources, va_lg, va_at),
        sources,
        target,
        anchor_weights=(1.0, 0.0),
    )


def decode_pace_target(
    target_pack: dict[str, Any],
    cal_decoder: dict[str, Any],
    tgt_queries: np.ndarray,
    tgt_lg: np.ndarray,
    tgt_at: np.ndarray | None,
    *,
    arm_label: str = "PACEZone_XGB",
    orig_manifest: dict[str, Any] | None = None,
    return_confidences: bool = False,
):
    return decode_target_unified(
        target_pack,
        cal_decoder,
        tgt_queries,
        tgt_lg,
        tgt_at,
        ablation_regime=None,
        arm_label=arm_label,
        orig_manifest=orig_manifest,
        return_confidences=return_confidences,
    )
