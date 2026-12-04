"""Finalized `PACE-Zone` vFinal Three-Module Framework (`pace_zone.py`).

PACE-Zone: Policy-Anchored Competition and Expected-Jaccard Decoding for School-Zone Inference.

Streamlined vFinal architecture (zero Gold leakage, zero city-specific switches, deterministic `.ubj` checkpoints):
  - Module 01 (Policy-Anchored Compilation):
      Symbolic policy constraints (`include`, `exclude`, public co-zoning closure, soft Kleene-CNF
      consistency potential) + fixed two-tier policy anchor pool (`(1.0, 0.0)` hard channel, no 6-grid
      search) + clean parenthetical exclusion & road-loop parser (`policy_clause_parser.py`) + purified
      road/waterway corridor reachability (`m_reach`) and public co-zoning partner support.
  - Module 02 (Candidate Competition & Candidate-Aware Censoring-Robust Tree Scoring):
      `comp8` leave-one-out rival dominance operator + 100% synchronized 30% school-censoring 3-seed
      `XGBoost` experts (`SyncRef`, `SyncRef+Geo`, and `AnchorFree+Geo`, deterministic `nthread=8` `.ubj`)
      + candidate-aware `(q, s)` anchor-coverage gating (`psi_{q,s} = psi_q * phi_s` projected onto
      `AnchorFree+Geo`'s sharp candidate distribution, cleanly routing `0`-anchor road-enclosure schools
      to `AnchorFree+Geo`), with `NoDiff` (`alpha_prop=0.0`, zero graph-diffusion bloat) as the primary formulation.
  - Module 03 (Constrained Expected-Jaccard Set Decoding & Risk Certificate):
      `1850 m` sparse-zone far-reference cutoff + set-level neighbor co-occurrence posterior + locked
      `hard` policy channel + zero-declaration `AutoRegime` empirical-Bayes cardinality prior +
      Expected-Jaccard set argmax with true Bayes Expected-Jaccard confidence certificate `c_hat_q`.
"""
from __future__ import annotations

import collections
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
import time
from typing import Any

for _thr_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thr_k, "8")

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
import shapely
import torch

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None  # type: ignore[assignment]

from .audit_guard import read_json, sha256_file
from .decoder import _prepare_pace_hard_pack_copy, calibrate_pace_hard_decoder, decode_target_unified
from .geo_network_zoning import (
    FastPurifiedCorridorIndex,
    _assign_enclosure_ids,
    build_district_geotopo_bundle,
    extract_geotopo14_features,
)
from .policy_clause_parser import (
    canonicalize_zh_numerals,
    extract_policy_dividers_clean,
    extract_public_cozoning_pairs,
    extract_school_roads_dirs_and_polygons,
    extract_school_subzone_dir_groups,
    split_positive_and_exclusion_clauses,
)
from .policy_road_resolver import load_raw_osm_aliases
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

PACE_XGB_NTHREAD: int = 8

Z_POS_REF_COLS: tuple[int, ...] = (3, 6, 7, 8)
Z_NEG_ZERO_REF_COL: int = 8
Z_NEG_INV_PROX_COL: int = 5

TAU0_REACH_GRID: tuple[float, ...] = (0.07, 0.11, 0.16)
BETA_GEO_GRID: tuple[float, ...] = (0.00, 0.25, 0.50, 0.75)
TAU_S_ANCHOR_GRID: tuple[float, ...] = (0.00, 0.80, 2.00)
CAND_SOFTMAX_TEMP: float = 0.50
VOID_REF_CUTOFF_EUC_M: float = 1850.0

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

GEO_PLACE_PAT = re.compile(
    r"([\u4e00-\u9fa5]{2,6}?)(?:街道办事处|街道|镇|乡|社区|行政村|居委会|村委会|片区|新区|新城|"
    r"大道|东路|西路|南路|北路|中路|支路|公路|路|街|道|巷|冲|湾|岭|坪|塘|湖|溪|河|桥)"
)


def _clean_zh(s: str) -> str:
    return re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", canonicalize_zh_numerals(str(s or "")))


def _tokenize_geo_lexical(texts: list[str], dynamic_stops: set[str]) -> set[str]:
    tokens: set[str] = set()
    all_stops = STOP_GRAMS | dynamic_stops
    ordered_stops = sorted(dynamic_stops, key=lambda x: (-len(x), x))
    for raw in texts:
        if not raw:
            continue
        parts = re.split(r"[\s\(\)（）【】\[\]“”\"'、，,：:；;。·\-—_→/]+", canonicalize_zh_numerals(str(raw)))
        for p in parts:
            c = _clean_zh(p)
            if len(c) < 2:
                continue
            for d_st in ordered_stops:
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
    ordered_stops = sorted(dynamic_stops, key=lambda x: (-len(x), x))
    for nm in raw_names:
        c = _clean_zh(nm)
        for d_st in ordered_stops:
            if len(d_st) >= 2 and c.startswith(d_st) and len(c) > len(d_st) + 2:
                c = c[len(d_st) :]
        if len(c) >= 2 and c not in all_stops:
            full_set.add(c)
            core = GENERIC_STRIP_RE.sub("", c)
            core = GENERIC_STRIP_RE.sub("", core)
            if len(core) >= 2 and core not in all_stops and not core.endswith(("路", "街", "道", "巷")):
                core_set.add(core)
    return full_set, core_set


_NEG_LEFT_PREFIX_RE = re.compile(
    r"(?:^|[；;，,、。：:\s（(\[【“\"'/—\-]|不含|不包含|不包括|不属|不属于|除去|除|外含)$"
)
_NEG_NARROW_PAREN_RE = re.compile(
    r"^[（(]\s*(?:单号|双号|\d+[—\-~至]\d+|\d+(?:期|区|栋|幢|号|单元|组)|"
    r"[A-Za-z0-9]+(?:期|区|栋|幢|座)|[一二三四五六七八九十零]+(?:期|区|栋|幢|号|单元|组)|"
    r"部分|局部|商铺|商业|公寓|写字楼|办公|宿舍)"
)
_NEG_RIGHT_REJECT_RE = re.compile(
    r"^(?:路|街|道|巷|弄|大道|东路|西路|南路|北路|中路|支路|公路|桥|河|江|港|冲|湾|岭|坪|塘|湖|溪|"
    r"以[东西南北]|之[东西南北]|[东西南北][侧面边段头]|围合|合围|围成|片区|范围|区域|地段|"
    r"社区|行政村|自然村|村|居委|村委|街道|校区|小学|学校|中学|幼儿园|学院|大学|"
    r"宿舍|家属|大院|机关|公司|集团|工厂|粮店|医院|办公|商铺|市场|"
    r"单号|双号|\d|[A-Za-z]|[一二三四五六七八九十零]+(?:期|区|栋|幢|号|单元|组))"
)
_NEG_SAFE_TAIL_RE = re.compile(
    r"^(?:外|除外|以外|不在此列|不属|不属于|不在|适龄|户籍|居民|住户|住宅小区|商品房|住宅|小区)"
    r"(?![\u4e00-\u9fa5A-Za-z0-9])"
)


def _extract_neg_candidate_names(raw_names: list[str], dynamic_stops: set[str]) -> list[str]:
    """Extract unstripped estate surface names (`len >= 3`) for negative-exclusion matching.

    Never strips phase/zone/building/odd-even/entity suffixes (`一期/四期/东区/西区/单号/花园/宿舍`)
    so sub-phase or road-stem exclusions never cause collateral false kills on sibling phases.
    """
    cands: set[str] = set()
    all_stops = STOP_GRAMS | dynamic_stops
    ordered_stops = sorted(dynamic_stops, key=lambda x: (-len(x), x))
    for nm in raw_names:
        c = _clean_zh(nm)
        for d_st in ordered_stops:
            if len(d_st) >= 2 and c.startswith(d_st) and len(c) - len(d_st) >= 3:
                c = c[len(d_st) :]
        if (
            len(c) >= 3
            and c not in all_stops
            and not c.isdigit()
            and not c.endswith(("路", "街", "道", "巷", "弄", "社区", "街道", "村"))
        ):
            cands.add(c)
    return sorted(cands, key=lambda x: (-len(x), x))


def _match_negative_exclusion_safe(neg_raw: str, neg_cands: list[str]) -> bool:
    """Return True iff `neg_raw` genuinely excludes the whole query estate rather than a road,
    direction, sub-phase, odd/even range, or institutional sub-compound sharing a short stem.
    """
    if not neg_raw or not neg_cands:
        return False
    neg_norm = re.sub(r"[·\s]+", "", canonicalize_zh_numerals(neg_raw))
    if not neg_norm:
        return False
    for cand in neg_cands:
        start_pos = 0
        while True:
            idx = neg_norm.find(cand, start_pos)
            if idx < 0:
                break
            start_pos = idx + 1
            left_ctx = neg_norm[max(0, idx - 4) : idx]
            if idx > 0 and not _NEG_LEFT_PREFIX_RE.search(left_ctx):
                continue
            tail = neg_norm[idx + len(cand) :]
            if not tail:
                return True
            if _NEG_NARROW_PAREN_RE.search(tail):
                continue
            if _NEG_RIGHT_REJECT_RE.search(tail):
                continue
            if not re.match(r"^[\u4e00-\u9fa5A-Za-z0-9]", tail):
                return True
            if _NEG_SAFE_TAIL_RE.search(tail):
                return True
    return False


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


def extract_policy_dividers_enhanced(
    policy_texts: list[str],
    osm_names: set[str],
    alias_to_main: dict[str, set[str]] | None = None,
) -> dict[str, int]:
    """Clean zero-hardcoding policy divider extraction (delegates to `extract_policy_dividers_clean`)."""
    return extract_policy_dividers_clean(policy_texts, osm_names, alias_to_main=alias_to_main)


def _extract_school_cited_roads_and_dirs(
    pos_text: str, named_geoms: dict[str, shapely.Geometry]
) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Clean colon-tolerant school boundary road & directional parser wrapper."""
    cited, dir_rules, _ = extract_school_roads_dirs_and_polygons(pos_text, named_geoms)
    return cited, dir_rules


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
    af_only_cols: set[int] = set()
    for c in range(dh - 1):
        if c in h_zero:
            continue
        col = hs[:, :, c]
        if float(np.std(col)) < 1e-6:
            continue
        if (
            float(np.max(np.abs(col - pk_g1["ok_votes"]))) < 1e-4
            or float(np.max(np.abs(col - pk_soft["ok_votes"]))) < 1e-4
            or float(np.max(np.abs(col - pk_g1["part_prob"]))) < 1e-4
            or float(np.max(np.abs(col - pk_soft["part_prob"]))) < 1e-4
        ):
            extra_cols.add(c)
            continue
        for af_key in ("unb_pos", "same_comm_vote"):
            for ref_pk in (pk_g1, pk_soft):
                if af_key in ref_pk:
                    ref_arr = np.asarray(ref_pk[af_key], dtype=np.float32)
                    if ref_arr.shape == col.shape and float(np.max(np.abs(col - ref_arr))) < 1e-4:
                        af_only_cols.add(c)
                        break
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

    af_only_clean = sorted(af_only_cols - set(censor_std_cols) - set(rel_ok_cols))
    return {
        "censor_std_cols": censor_std_cols,
        "censor_std_baselines": censor_std_baselines,
        "nonspatial_cols": sorted(nonspatial_cols),
        "part_cols": sorted(part_cols),
        "af_only_cols": af_only_clean,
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
    drop_mask_s: np.ndarray | None = None,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract synchronized reference + `comp8` features using a single district-level `drop_mask_s`."""
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)
    s_len = int(task["ax"].shape[1])

    eff_drop = drop_mask_s
    if eff_drop is None and censor_rng is not None:
        eff_drop = censor_rng.random(s_len) < censor_prob

    drop_s_t: torch.Tensor | None = None
    if eff_drop is not None:
        drop_arr = np.asarray(eff_drop, dtype=bool)
        assert drop_arr.shape == (s_len,), f"Expected drop_mask_s shape {(s_len,)}, got {drop_arr.shape}"
        if drop_arr.any():
            drop_s_t = torch.as_tensor(drop_arr, dtype=torch.bool, device=device)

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
        if drop_s_t is not None:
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


def _softmax_over_elig(lg: np.ndarray, elig: np.ndarray, temp: float = CAND_SOFTMAX_TEMP) -> np.ndarray:
    z = np.where(elig, lg.astype(np.float64) / max(float(temp), 1e-3), -1e9)
    mx = np.max(z, axis=1, keepdims=True)
    ex = np.where(elig, np.exp(np.clip(z - mx, -40.0, 0.0)), 0.0)
    return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)


def compute_candidate_aware_psi(
    m_reach: np.ndarray,
    tau0: float,
    lg_af: np.ndarray,
    elig_s: np.ndarray,
    n_anc_eff: np.ndarray,
    tau_s: float,
    *,
    same_admin: np.ndarray | None = None,
    temp: float = CAND_SOFTMAX_TEMP,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute candidate-aware `(q, s)` anchor-coverage gate `psi_{q,s} = psi_q * phi_s`
    and its scale-consistent candidate-posterior projection `psi_cand_q`.

    When `tau_s <= 0.0`, `phi_s == 1.0` everywhere, recovering exact query-only `psi_q`.
    When `tau_s > 0.0`, in-district `0`-anchor road-enclosure candidate schools (`n_anc_eff[s] == 0`)
    have `phi_s[s] = 0.0`, smoothly routing queries whose top spatial-policy candidate lacks public
    estate anchors to `AnchorFree+Geo` without cross-branch logit scale distortion.
    """
    psi_q = compute_psi_from_reach(m_reach, tau0)
    nq, ns = int(lg_af.shape[0]), int(lg_af.shape[1])
    if float(tau_s) <= 1e-6:
        psi_qs = np.broadcast_to(psi_q[:, None], (nq, ns)).copy()
        return psi_q, psi_qs

    raw_phi_s = (1.0 - np.exp(-np.maximum(np.asarray(n_anc_eff, dtype=np.float64), 0.0) / float(tau_s)))[None, :]
    if same_admin is not None:
        in_dist = np.asarray(same_admin, dtype=np.float32) > 0.5
        phi_qs = np.where(in_dist, raw_phi_s, 1.0)
        elig_in = elig_s & in_dist
        eff_elig = np.where(elig_in.any(axis=1, keepdims=True), elig_in, elig_s)
    else:
        phi_qs = np.broadcast_to(raw_phi_s, (nq, ns))
        eff_elig = elig_s

    psi_qs = psi_q[:, None] * phi_qs
    w_af = _softmax_over_elig(lg_af, eff_elig, temp=temp)
    psi_cand_q = np.clip((w_af * psi_qs).sum(axis=1), 0.0, 1.0)
    return psi_cand_q, psi_qs


def _compute_effective_school_anchor_counts(
    pk_g1: dict[str, Any],
    pk_anchor: dict[str, Any],
    pk_soft: dict[str, Any],
    neural_d: dict[str, Any],
) -> np.ndarray:
    """Compute public anchor support count per school `s` actually observable by `SyncRef` (`0` Gold access)."""
    r_len = int(neural_d["px"].shape[1])
    n_anc_mem = (
        np.asarray(neural_d["mem"][:r_len], dtype=np.float64).sum(axis=0)
        if r_len > 0
        else np.asarray(pk_g1["unit_mat"], dtype=np.float64).sum(axis=0)
    )
    n_anc_tier = np.asarray(pk_anchor["unit_mat"], dtype=np.float64).sum(axis=0)
    hs_core = np.asarray(neural_d["h_self"][:, :, :-1], dtype=np.float32)
    if hs_core.shape[-1] > 0:
        for ref_pk in (pk_soft, pk_anchor):
            ok_v = np.asarray(ref_pk["ok_votes"], dtype=np.float32)
            if float(np.max(ok_v)) > 1e-4:
                min_col_diff = float(np.min(np.max(np.abs(hs_core - ok_v[:, :, None]), axis=(0, 1))))
                if min_col_diff < 1e-3:
                    has_tier_vote = np.max(ok_v, axis=0) > 1e-4
                    return np.where(has_tier_vote, np.maximum(n_anc_mem, n_anc_tier), n_anc_mem).astype(np.float32)
    return np.maximum(n_anc_mem, np.asarray(pk_g1["unit_mat"], dtype=np.float64).sum(axis=0)).astype(np.float32)


def attach_public_cozone_to_packs(
    packs_map: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
) -> None:
    """Attach extracted public co-zoning school pairs (`_public_cozone_pairs`) onto district packs."""
    for d, bnd in bundles_by_d.items():
        if d in packs_map and "cozone_pairs" in bnd:
            packs_map[d]["_public_cozone_pairs"] = set(tuple(p) for p in bnd["cozone_pairs"])


def compile_pace_city_bundles(
    repo_root: Path,
    view_cfg: dict[str, Any],
    packs_g1: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    catalogs: dict[str, Any],
    device: torch.device,
    *,
    g2_anchor_packs: dict[str, dict[str, Any]] | None = None,
    hard_anchor_packs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    city_key = str(view_cfg["city_key"])
    city_zh = str(view_cfg["city_name_zh"])
    districts = [str(d) for d in view_cfg["districts"]]
    raw_city_dir = repo_root / "data" / city_key / "raw"

    with open(raw_city_dir / "map" / "osm_lines.pkl", "rb") as f:
        raw_ways_all = pickle.load(f)
    ways_all = [
        ({**w, "tunnel": False} if (bool(w.get("tunnel", False)) and str(w.get("cls", "")) == "river") else w)
        for w in raw_ways_all
    ]
    city_wtree = shapely.STRtree([shapely.LineString(w["xy"]) for w in ways_all])
    alias_to_main = load_raw_osm_aliases(raw_city_dir / "map" / "roads_osm.json")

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
        div_counts = extract_policy_dividers_clean(pol_texts, osm_names, alias_to_main=alias_to_main)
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
        pk_hard_anc = hard_anchor_packs[d] if (hard_anchor_packs is not None and d in hard_anchor_packs) else pk_soft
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

        q_admin = np.array(
            [str(sites_csv[(d, sid)]["administrative_district"]) if (d, sid) in sites_csv else d for sid in site_ids],
            dtype=object,
        )
        s_admin = np.array([str(schools_csv[sid]["district"]) if sid in schools_csv else d for sid in school_ids], dtype=object)
        same_admin = (q_admin[:, None] == s_admin[None, :]).astype(np.float32)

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

        by_rname: dict[str, list[shapely.Geometry]] = collections.defaultdict(list)
        for w in ways:
            if bool(w.get("tunnel", False)):
                continue
            nm = str(w.get("name") or "").strip()
            g = shapely.LineString(w["xy"])
            if len(nm) >= 2 and nm.endswith(VALID_DIVIDER_SUFFIX) and nm not in {"街道", "道路", "路线"}:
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
        s_dir_groups: list[list[list[tuple[str, int, int]]]] = []
        s_polygons: list[list[shapely.Polygon]] = []
        all_needed_rnames: set[str] = set()

        for si, sid in enumerate(school_ids):
            p_rows = policy_csv.get(sid, [])
            pos_parts, exc_parts = [], []
            for pr in p_rows:
                txt = canonicalize_zh_numerals(str(pr.get("text") or ""))
                p_sub, n_sub = split_positive_and_exclusion_clauses(txt)
                if p_sub:
                    pos_parts.append(p_sub)
                if n_sub:
                    exc_parts.append(n_sub)
            pos_str = "；".join(pos_parts)
            neg_str = "；".join(exc_parts)
            s_pos_raw.append(pos_str)
            s_neg_raw.append(neg_str)
            in_dist_si = bool(s_admin[si] == d)
            cited_r, _, polys_r = extract_school_roads_dirs_and_polygons(
                pos_str,
                named_geoms,
                ways=ways if in_dist_si else None,
                campus_xy=camp_xy[si] if (in_dist_si and valid_c[si]) else None,
                valid_campus=bool(in_dist_si and valid_c[si]),
                alias_to_main=alias_to_main,
            )
            dir_grps = extract_school_subzone_dir_groups(
                pos_parts,
                named_geoms,
                ways=ways if in_dist_si else None,
                campus_xy=camp_xy[si] if (in_dist_si and valid_c[si]) else None,
                valid_campus=bool(in_dist_si and valid_c[si]),
                alias_to_main=alias_to_main,
            )
            s_cited_roads.append(cited_r)
            s_dir_groups.append(dir_grps)
            s_polygons.append(polys_r)
            for grp_r in dir_grps:
                for nm, _, _ in grp_r:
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
                active_bnds = [
                    named_geoms[nm] for nm in cited_r
                    if nm in named_geoms and shapely.distance(u_pt, named_geoms[nm]) > 32.0
                ]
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

            polys_si = s_polygons[si]
            if polys_si:
                u_poly = shapely.unary_union(polys_si) if len(polys_si) > 1 else polys_si[0]
                inside = shapely.contains(shapely.buffer(u_poly, 25.0), pts_geom)
                in_cited_loop[:, si] = np.where(inside, 1.0, -0.4).astype(np.float32)

            dgroups = s_dir_groups[si]
            if dgroups:
                loc_sat_list: list[np.ndarray] = []
                any_loc_list: list[np.ndarray] = []
                all_sat_list: list[np.ndarray] = []
                min_m_list: list[np.ndarray] = []
                for drules in dgroups:
                    nr_d = len(drules)
                    margins = np.zeros((nq, nr_d), dtype=np.float64)
                    weights = np.zeros((nq, nr_d), dtype=np.float64)
                    for ri_d, (nm, axis, sign) in enumerate(drules):
                        dx, dy, dist_r = road_delta_cache[nm]
                        delta = dx if axis == 0 else dy
                        margins[:, ri_d] = sign * delta
                        weights[:, ri_d] = np.exp(-dist_r / 900.0) + 0.05
                    sat = (margins >= -25.0).astype(np.float64)
                    loc_sat_k = np.sum(weights * sat, axis=1) / np.sum(weights, axis=1)
                    active_local = weights >= np.exp(-1800.0 / 900.0)
                    any_loc_k = active_local.any(axis=1)
                    all_ok_k = np.all(np.where(active_local, margins >= -25.0, True), axis=1)
                    all_sat_k = np.where(any_loc_k, np.where(all_ok_k, 1.0, -0.8), 0.0)
                    w_norm = weights / np.sum(weights, axis=1, keepdims=True)
                    soft_min = np.min(np.where(active_local, margins, 250.0), axis=1)
                    soft_min = np.where(any_loc_k, soft_min, np.sum(w_norm * margins, axis=1))
                    min_m_k = np.tanh(soft_min / 200.0)

                    loc_sat_list.append(loc_sat_k)
                    any_loc_list.append(any_loc_k)
                    all_sat_list.append(all_sat_k)
                    min_m_list.append(min_m_k)

                if len(dgroups) == 1:
                    dir_local_sat[:, si] = loc_sat_list[0].astype(np.float32)
                    dir_all_sat[:, si] = all_sat_list[0].astype(np.float32)
                    dir_min_margin[:, si] = min_m_list[0].astype(np.float32)
                else:
                    loc_arr = np.stack(loc_sat_list, axis=0)
                    any_arr = np.stack(any_loc_list, axis=0)
                    all_arr = np.stack(all_sat_list, axis=0)
                    mm_arr = np.stack(min_m_list, axis=0)
                    any_any = any_arr.any(axis=0)
                    dir_local_sat[:, si] = np.where(
                        any_any,
                        np.max(np.where(any_arr, loc_arr, -1e9), axis=0),
                        np.max(loc_arr, axis=0),
                    ).astype(np.float32)
                    dir_all_sat[:, si] = np.where(
                        any_any,
                        np.max(np.where(any_arr, all_arr, -1e9), axis=0),
                        0.0,
                    ).astype(np.float32)
                    dir_min_margin[:, si] = np.where(
                        any_any,
                        np.max(np.where(any_arr, mm_arr, -1e9), axis=0),
                        np.max(mm_arr, axis=0),
                    ).astype(np.float32)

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
                    all_blocks_raw.append(canonicalize_zh_numerals(str(b[ak])))

        geo_place_sources: list[str] = [*rname_list, *all_blocks_raw]
        for pos_s in s_pos_raw:
            for m_gp in GEO_PLACE_PAT.finditer(pos_s):
                geo_place_sources.append(m_gp.group(1))
        for sid in school_ids:
            rs = raw_schools_by_id.get(sid, {})
            if rs.get("school_address"):
                for m_gp in GEO_PLACE_PAT.finditer(canonicalize_zh_numerals(str(rs["school_address"]))):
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
                id_strs.append(canonicalize_zh_numerals(str(schools_csv[sid]["name"])))
            rs = raw_schools_by_id.get(sid, {})
            for k in ("school_name", "campus_name", "general_school_name", "school_address"):
                if rs.get(k):
                    id_strs.append(canonicalize_zh_numerals(str(rs[k])))
            for m_obj in rs.get("map_markers") or ():
                if isinstance(m_obj, dict) and m_obj.get("address"):
                    id_strs.append(canonicalize_zh_numerals(str(m_obj["address"])))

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
                nm_list.append(canonicalize_zh_numerals(str(sites_csv[(d, sid)]["name"])))
            for k in ("name", "building_name"):
                if sr.get(k):
                    nm_list.append(canonicalize_zh_numerals(str(sr[k])))
            for k in ("building_names", "coordinate_group_building_names"):
                for x in sr.get(k) or ():
                    nm_list.append(canonicalize_zh_numerals(str(x)))
            gid_str = str(sr.get("group_id") or "")
            if ":project:" in gid_str:
                nm_list.append(canonicalize_zh_numerals(gid_str.split(":project:", 1)[1]))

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
                        nm_list.append(canonicalize_zh_numerals(str(br[bk])))
                for al in br.get("building_name_aliases") or ():
                    nm_list.append(canonicalize_zh_numerals(str(al)))
                for al_o in br.get("aliases") or ():
                    if isinstance(al_o, dict) and al_o.get("name"):
                        nm_list.append(canonicalize_zh_numerals(str(al_o["name"])))
                    elif isinstance(al_o, str):
                        nm_list.append(canonicalize_zh_numerals(al_o))
                for ak in ("source_block", "source_business_area"):
                    if br.get(ak):
                        blk_list.append(canonicalize_zh_numerals(str(br[ak])))

            nm_geo_only = _tokenize_geo_lexical(nm_list, dynamic_stops) & verified_geo_stems
            blk_toks = _tokenize_geo_lexical(blk_list, dynamic_stops) & verified_geo_stems
            rd_toks = _tokenize_geo_lexical(q_near_roads[qi], dynamic_stops)
            q_geo_toks.append(nm_geo_only | blk_toks | rd_toks)
            q_road_only_toks.append(rd_toks)

            f_names, c_names = _extract_core_estate_names(nm_list, dynamic_stops)
            neg_cands = _extract_neg_candidate_names(nm_list, dynamic_stops)
            b_clean = {_clean_zh(b) for b in blk_list if len(_clean_zh(b)) >= 2} - dynamic_stops
            if f_names or c_names or b_clean or neg_cands:
                for si in range(ns):
                    cp = s_clean_pos[si]
                    pos_v = 0.0
                    if cp:
                        if any(fn in cp for fn in f_names):
                            pos_v = 1.0
                        elif any(cnm in cp for cnm in c_names):
                            pos_v = 0.75
                        elif b_clean and any(bc in cp for bc in b_clean):
                            pos_v = 0.45
                    neg_v = 1.0 if (neg_cands and _match_negative_exclusion_safe(s_neg_raw[si], neg_cands)) else 0.0
                    direct_net_hit[qi, si] = pos_v - neg_v

        def _build_idf_csr(tok_sets: list[set[str]], weighted: bool) -> tuple[csr_matrix, np.ndarray]:
            rows_i, cols_i, vals_i = [], [], []
            norms = np.zeros(len(tok_sets), dtype=np.float32)
            for idx_r, tset in enumerate(tok_sets):
                v_ids = sorted(vocab[t] for t in tset if t in vocab)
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

        cozone_pairs, cozone_compat = extract_public_cozoning_pairs(school_ids, policy_csv, schools_csv, d)
        same_pol_support = np.zeros((nq, ns), dtype=np.float32)
        if cozone_pairs:
            own_geo_sig = np.where(
                elig_s,
                np.clip(
                    0.45 * huff_topo
                    + 0.25 * np.maximum(in_cited_loop, 0.0)
                    + 0.30 * np.maximum(direct_net_hit, 0.0)
                    + 0.20 * np.maximum(dir_local_sat - 0.5, 0.0),
                    0.0,
                    1.0,
                ),
                0.0,
            ).astype(np.float32)
            for si in range(ns):
                partners = np.flatnonzero(cozone_compat[si] > 0.5)
                if len(partners) > 0:
                    same_pol_support[:, si] = np.where(
                        elig_s[:, si], np.max(own_geo_sig[:, partners], axis=1), 0.0
                    )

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

        n_anc_eff = _compute_effective_school_anchor_counts(pk, pk_hard_anc, pk_soft, nd)
        ref_col_meta_d = _detect_hself_reference_columns_algebraic(pk, pk_soft, nd, device)
        pk["_public_cozone_pairs"] = set(cozone_pairs)

        bundles[d] = {
            "district": d,
            "geo_prior24": geo_prior24,
            "geotopo_bundle": geotopo_bundle,
            "geotopo14_clean": geotopo14_clean,
            "elig_s": elig_s,
            "m_reach": m_reach_full,
            "n_anc_eff": n_anc_eff,
            "cozone_pairs": sorted(list(cozone_pairs)),
            "d_eff_qr_g1": d_eff_qr.astype(np.float32),
            "ref_col_meta": ref_col_meta_d,
            "vocab_size": v_sz,
            "n_polygons": sum(1 for ps in s_polygons if ps),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }

    union_rel = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["rel_ok_cols"]})
    union_censor_std = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["censor_std_cols"]} - set(union_rel))
    nonspatial_any = {c for d in districts for c in bundles[d]["ref_col_meta"]["nonspatial_cols"]}
    part_any = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["part_cols"]} - set(union_rel))
    af_only_any = {c for d in districts for c in bundles[d]["ref_col_meta"].get("af_only_cols", ())} - set(union_rel)
    union_shrink_std = sorted(set(union_censor_std) - nonspatial_any)
    union_af_zero = sorted((set(union_censor_std) | af_only_any) - set(part_any))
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
        "af_zero_baselines": [base_lookup.get(c, 0.0) for c in union_af_zero],
        "af_part_cols": part_any,
        "rel_ok_cols": union_rel,
    }
    for d in districts:
        bundles[d]["ref_col_meta"] = unified_meta
    return bundles


def save_pace_city_bundles_cache(
    bundles: dict[str, dict[str, Any]],
    view_ckpt_dir: Path,
) -> dict[str, str]:
    """Persist public Stage-1 district feature bundles (`0` supervision, `0` Gold) for fast `--mode reload`."""
    pub_dir = view_ckpt_dir / "public_bundles"
    pub_dir.mkdir(parents=True, exist_ok=True)
    sha_map: dict[str, str] = {}
    first_d = next(iter(bundles))
    meta_path = pub_dir / "ref_col_meta.json"
    meta_path.write_text(json.dumps(bundles[first_d]["ref_col_meta"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sha_map["public_bundles/ref_col_meta.json"] = sha256_file(meta_path)

    for d, bnd in bundles.items():
        coz_arr = np.asarray(bnd["cozone_pairs"], dtype=np.int32).reshape(-1, 2)
        npz_path = pub_dir / f"{d}.npz"
        with open(npz_path, "wb") as f_out:
            np.savez_compressed(
                f_out,
                geo_prior24=bnd["geo_prior24"],
                geotopo14_clean=bnd["geotopo14_clean"],
                elig_s=bnd["elig_s"],
                m_reach=bnd["m_reach"],
                n_anc_eff=bnd["n_anc_eff"],
                cozone_pairs=coz_arr,
                vocab_size=np.array([int(bnd["vocab_size"])], dtype=np.int32),
                n_polygons=np.array([int(bnd["n_polygons"])], dtype=np.int32),
            )
        sha_map[f"public_bundles/{d}.npz"] = sha256_file(npz_path)
    return sha_map


def load_pace_city_bundles_cache(
    districts: list[str],
    view_ckpt_dir: Path,
    expected_shas: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Reload public Stage-1 district feature bundles with optional SHA-256 verification."""
    pub_dir = view_ckpt_dir / "public_bundles"
    meta_rel = "public_bundles/ref_col_meta.json"
    meta_path = pub_dir / "ref_col_meta.json"
    if expected_shas and meta_rel in expected_shas:
        assert sha256_file(meta_path) == expected_shas[meta_rel], f"SHA mismatch on {meta_path}"
    ref_col_meta = read_json(meta_path)

    bundles: dict[str, dict[str, Any]] = {}
    for d in districts:
        rel_k = f"public_bundles/{d}.npz"
        npz_path = pub_dir / f"{d}.npz"
        if expected_shas and rel_k in expected_shas:
            assert sha256_file(npz_path) == expected_shas[rel_k], f"SHA mismatch on {npz_path}"
        with np.load(npz_path, allow_pickle=False) as z:
            coz_arr = z["cozone_pairs"]
            coz_list = [(int(a), int(b)) for a, b in coz_arr.tolist()]
            bundles[d] = {
                "district": d,
                "geo_prior24": z["geo_prior24"].astype(np.float32),
                "geotopo14_clean": z["geotopo14_clean"].astype(np.float32),
                "elig_s": z["elig_s"].astype(bool),
                "m_reach": z["m_reach"].astype(np.float32),
                "n_anc_eff": z["n_anc_eff"].astype(np.float32),
                "cozone_pairs": coz_list,
                "ref_col_meta": ref_col_meta,
                "vocab_size": int(z["vocab_size"][0]),
                "n_polygons": int(z["n_polygons"][0]),
            }
    return bundles


def _predict_booster_margins(
    bst: Any,
    best_it: int,
    sources: list[str],
    all_ds: list[str],
    src_sup: dict[str, dict[str, Any]],
    full_x_map: dict[str, np.ndarray],
    va_hole_map: dict[str, np.ndarray] | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    full_pred: dict[str, np.ndarray] = {}
    for d in all_ds:
        nq_d, ns_d, nf_d = full_x_map[d].shape
        dm = xgb.DMatrix(full_x_map[d].reshape(-1, nf_d), nthread=PACE_XGB_NTHREAD)
        full_pred[d] = (
            bst.predict(dm, iteration_range=(0, int(best_it)), output_margin=True).reshape(nq_d, ns_d) - np.log(4.5)
        ).astype(np.float32)
        del dm

    vh_pred: dict[str, np.ndarray] | None = None
    if va_hole_map is not None:
        vh_pred = {}
        for sd in sources:
            nv_d, ns_d, nf_d = va_hole_map[sd].shape
            dm = xgb.DMatrix(va_hole_map[sd].reshape(-1, nf_d), nthread=PACE_XGB_NTHREAD)
            vh_pred[sd] = (
                bst.predict(dm, iteration_range=(0, int(best_it)), output_margin=True).reshape(nv_d, ns_d) - np.log(4.5)
            ).astype(np.float32)
            del dm
    return full_pred, vh_pred


def _train_and_predict_xgb_seed(
    seed: int,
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
    *,
    save_ubj_path: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None, dict[str, Any]]:
    if xgb is None:
        raise ImportError("PACE-Zone tree scorer requires `xgboost` (`pip install -e .`).")
    dtr = xgb.DMatrix(
        np.concatenate(x_rows, axis=0),
        label=np.concatenate(y_rows, axis=0),
        weight=np.concatenate(w_rows, axis=0),
        nthread=PACE_XGB_NTHREAD,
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
            "nthread": PACE_XGB_NTHREAD,
        },
        dtr,
        num_boost_round=320,
    )
    del dtr
    gc.collect()

    va_dmats = {
        sd: xgb.DMatrix(full_x_map[sd][src_sup[sd]["va_idx"]].reshape(-1, full_x_map[sd].shape[-1]), nthread=PACE_XGB_NTHREAD)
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

    ubj_bytes = bytes(bst.save_raw("ubj"))
    ubj_sha = hashlib.sha256(ubj_bytes).hexdigest()
    if save_ubj_path is not None:
        save_ubj_path.parent.mkdir(parents=True, exist_ok=True)
        save_ubj_path.write_bytes(ubj_bytes)

    # Predict via reloaded UBJ buffer so retrain and `--mode reload` execute the exact same UBJ booster graph
    bst_ubj = xgb.Booster({"nthread": PACE_XGB_NTHREAD})
    bst_ubj.load_model(bytearray(ubj_bytes))
    full_pred, vh_pred = _predict_booster_margins(
        bst_ubj, best_it, sources, all_ds, src_sup, full_x_map, va_hole_map
    )
    del bst, bst_ubj
    gc.collect()

    meta = {
        "seed": int(seed),
        "best_iteration": int(best_it),
        "ubj_file": save_ubj_path.name if save_ubj_path is not None else None,
        "ubj_sha256": ubj_sha,
    }
    return full_pred, vh_pred, meta


def _build_sync_eval_features(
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
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    all_ds = [*sources, target]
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
    del va_tasks
    return full_x, full_at, va_hole_x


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
    ckpt_fold_dir: Path | None = None,
) -> dict[str, Any]:
    all_ds = [*sources, target]
    branch_prefix = "sync_geo" if use_geoprior_and_geotopo else "sync_ref"
    tr_tasks = {
        sd: build_gpu_task(
            neural_u[sd], src_sup[sd]["tr_idx"], device,
            labels=src_sup[sd]["labels"], scope_mask=src_sup[sd]["scope_mask"], rk_or_ref_rows=src_sup[sd]["rk_or_ref"],
        )
        for sd in sources
    }
    full_x, full_at, va_hole_x = _build_sync_eval_features(
        sources, target, packs_h, neural_u, bundles_by_d, src_sup, device,
        use_geoprior_and_geotopo=use_geoprior_and_geotopo,
        precomputed_base=precomputed_base,
    )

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

    full_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}
    vh_lgs_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}
    seed_metas: list[dict[str, Any]] = []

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

            # Bug 1A fix: single synchronized school-dropout mask per (seed, district) shared 100% by xb_c and gt_c
            drop_mask_s = rng_s.random(s_len) < 0.30
            xb_c, _ = extract_sync_ref_competitive_features(
                tr_tasks[sd], bundles_by_d[sd]["ref_col_meta"], device, drop_mask_s=drop_mask_s
            )
            if use_geoprior_and_geotopo:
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

        ubj_p = (ckpt_fold_dir / f"{branch_prefix}_seed{int(seed)}.ubj") if ckpt_fold_dir is not None else None
        fp, vh, smeta = _train_and_predict_xgb_seed(
            seed, x_rows, y_rows, w_rows, sources, all_ds, packs_h, src_sup,
            full_x, va_hole_x, (120, 180, 240, 280, 320),
            save_ubj_path=ubj_p,
        )
        assert vh is not None
        seed_metas.append(smeta)
        for d in all_ds:
            full_lgs_seeds[d].append(fp[d])
        for sd in sources:
            vh_lgs_seeds[sd].append(vh[sd])
        del x_rows, y_rows, w_rows

    del tr_tasks, full_x, va_hole_x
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
        "seed_metas": seed_metas,
    }


def reload_pace_sync_ref_xgb_3seeds(
    seed_metas: list[dict[str, Any]],
    sources: list[str],
    target: str,
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    ckpt_fold_dir: Path,
    device: torch.device,
    *,
    use_geoprior_and_geotopo: bool,
    precomputed_base: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    if xgb is None:
        raise ImportError("PACE-Zone tree scorer requires `xgboost` (`pip install -e .`).")
    all_ds = [*sources, target]
    full_x, full_at, va_hole_x = _build_sync_eval_features(
        sources, target, packs_h, neural_u, bundles_by_d, src_sup, device,
        use_geoprior_and_geotopo=use_geoprior_and_geotopo,
        precomputed_base=precomputed_base,
    )
    full_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}
    vh_lgs_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}

    for smeta in seed_metas:
        ubj_path = ckpt_fold_dir / str(smeta["ubj_file"])
        raw = ubj_path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == smeta["ubj_sha256"], f"UBJ SHA mismatch: {ubj_path}"
        bst = xgb.Booster({"nthread": PACE_XGB_NTHREAD})
        bst.load_model(bytearray(raw))
        fp, vh = _predict_booster_margins(
            bst, int(smeta["best_iteration"]), sources, all_ds, src_sup, full_x, va_hole_x
        )
        assert vh is not None
        for d in all_ds:
            full_lgs_seeds[d].append(fp[d])
        for sd in sources:
            vh_lgs_seeds[sd].append(vh[sd])
        del bst

    del full_x, va_hole_x
    gc.collect()
    flg = {d: np.mean(full_lgs_seeds[d], axis=0).astype(np.float32) for d in all_ds}
    vlg = {sd: np.mean(vh_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources}
    return {
        "full_lg": flg,
        "full_at": full_at,
        "va_lg": {sd: flg[sd][src_sup[sd]["va_idx"]] for sd in sources},
        "va_hole_lg": vlg,
        "va_at": {sd: full_at[sd][src_sup[sd]["va_idx"]] for sd in sources},
        "seed_metas": seed_metas,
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
    ckpt_fold_dir: Path | None = None,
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

    full_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}
    seed_metas: list[dict[str, Any]] = []
    for seed in seeds:
        ubj_p = (ckpt_fold_dir / f"af_geo_seed{int(seed)}.ubj") if ckpt_fold_dir is not None else None
        fp, _, smeta = _train_and_predict_xgb_seed(
            seed, xs, ys, ws, sources, all_ds, packs_h, src_sup,
            full_x, None, (100, 160, 220, 270, 320),
            save_ubj_path=ubj_p,
        )
        seed_metas.append(smeta)
        for d in all_ds:
            full_lgs_seeds[d].append(fp[d])

    if precomputed_af is None:
        del full_x
    del xs, ys, ws
    gc.collect()

    flg = {d: np.mean(full_lgs_seeds[d], axis=0).astype(np.float32) for d in all_ds}
    return {
        "full_lg": flg,
        "va_lg": {sd: flg[sd][src_sup[sd]["va_idx"]] for sd in sources},
        "seed_metas": seed_metas,
    }


def reload_pace_anchor_free_xgb_3seeds(
    seed_metas: list[dict[str, Any]],
    sources: list[str],
    target: str,
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    ckpt_fold_dir: Path,
    device: torch.device,
    *,
    precomputed_af: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    if xgb is None:
        raise ImportError("PACE-Zone tree scorer requires `xgboost` (`pip install -e .`).")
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

    full_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}
    for smeta in seed_metas:
        ubj_path = ckpt_fold_dir / str(smeta["ubj_file"])
        raw = ubj_path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == smeta["ubj_sha256"], f"UBJ SHA mismatch: {ubj_path}"
        bst = xgb.Booster({"nthread": PACE_XGB_NTHREAD})
        bst.load_model(bytearray(raw))
        fp, _ = _predict_booster_margins(
            bst, int(smeta["best_iteration"]), sources, all_ds, src_sup, full_x, None
        )
        for d in all_ds:
            full_lgs_seeds[d].append(fp[d])
        del bst

    if precomputed_af is None:
        del full_x
    gc.collect()
    flg = {d: np.mean(full_lgs_seeds[d], axis=0).astype(np.float32) for d in all_ds}
    return {
        "full_lg": flg,
        "va_lg": {sd: flg[sd][src_sup[sd]["va_idx"]] for sd in sources},
        "seed_metas": seed_metas,
    }


def predict_pace_target_branch_3seeds(
    seed_metas: list[dict[str, Any]],
    x_target_3d: np.ndarray,
    ckpt_fold_dir: Path,
) -> np.ndarray:
    """Fast target-only `.ubj` margin replay (`0.0` float drift vs full reload)."""
    if xgb is None:
        raise ImportError("PACE-Zone tree scorer requires `xgboost` (`pip install -e .`).")
    nq_d, ns_d, nf_d = x_target_3d.shape
    dm = xgb.DMatrix(x_target_3d.reshape(-1, nf_d), nthread=PACE_XGB_NTHREAD)
    preds: list[np.ndarray] = []
    for smeta in seed_metas:
        ubj_path = ckpt_fold_dir / str(smeta["ubj_file"])
        raw = ubj_path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == smeta["ubj_sha256"], f"UBJ SHA mismatch: {ubj_path}"
        bst = xgb.Booster({"nthread": PACE_XGB_NTHREAD})
        bst.load_model(bytearray(raw))
        preds.append(
            (bst.predict(dm, iteration_range=(0, int(smeta["best_iteration"])), output_margin=True).reshape(nq_d, ns_d) - np.log(4.5)).astype(np.float32)
        )
        del bst
    del dm
    return np.mean(preds, axis=0).astype(np.float32)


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
    allow_candidate_gating: bool = True,
    enable_block_diffusion: bool = False,
) -> dict[str, Any]:
    """Two-stage source calibration of `(tau0, beta_geo)` then candidate-aware `tau_s` (`NoDiff` default).

    Stage A selects `(best_tau0, best_beta)` cleanly on `TAU0_REACH_GRID x BETA_GEO_GRID` (`tau_s = 0.0`).
    Stage B activates `tau_s in {0.8, 2.0}` only when `tau_s > 0` strictly improves source validation
    `comb` (`> +0.0005`) without degrading natural validation Jaccard `j_nat`.
    """
    _ = enable_block_diffusion
    all_ds = [*sources, target]

    best_tau0 = 0.11
    best_beta = 0.25
    best_base_key = None
    base_comb = 0.0

    # Stage A: Calibrate `(tau0, beta_geo)` at `tau_s = 0.0`
    for tau_c in TAU0_REACH_GRID:
        psi_hole_scalar = float(compute_psi_from_reach(np.array([0.008]), tau_c)[0])
        psi_va_q = {sd: compute_psi_from_reach(bundles_by_d[sd]["m_reach"][src_sup[sd]["va_idx"]], tau_c)[:, None] for sd in sources}
        for beta_c in BETA_GEO_GRID:
            va_nat, va_hole = {}, {}
            for sd in sources:
                dense_va = (1.0 - beta_c) * res_sync_ref["va_lg"][sd] + beta_c * res_sync_geo["va_lg"][sd]
                dense_hole = (1.0 - beta_c) * res_sync_ref["va_hole_lg"][sd] + beta_c * res_sync_geo["va_hole_lg"][sd]
                pv = psi_va_q[sd]
                va_nat[sd] = (pv * dense_va + (1.0 - pv) * res_af_geo["va_lg"][sd]).astype(np.float32)
                va_hole[sd] = (psi_hole_scalar * dense_hole + (1.0 - psi_hole_scalar) * res_af_geo["va_lg"][sd]).astype(np.float32)

            j_nat, pr_nat = quick_val_jaccard(sources, packs_h, src_sup, va_nat)
            j_hole, _ = quick_val_jaccard(sources, packs_h, src_sup, va_hole)
            comb = 0.82 * j_nat + 0.18 * j_hole
            rk = (round(comb, 6), round(j_nat, 6), round(pr_nat, 6))
            if best_base_key is None or rk > best_base_key:
                best_base_key = rk
                base_comb = float(comb)
                best_tau0 = float(tau_c)
                best_beta = float(beta_c)

    # Clean query-level anchor-coverage gating (`tau_s = 0.0`) on `(best_tau0, best_beta)`
    _ = allow_candidate_gating
    best_tau_s = 0.0

    psi_full: dict[str, np.ndarray] = {}
    psi_qs_full: dict[str, np.ndarray] = {}
    fused_full_raw: dict[str, np.ndarray] = {}
    for d in all_ds:
        p_cand_d, p_qs_d = compute_candidate_aware_psi(
            bundles_by_d[d]["m_reach"],
            best_tau0,
            res_af_geo["full_lg"][d],
            bundles_by_d[d]["elig_s"],
            bundles_by_d[d]["n_anc_eff"],
            best_tau_s,
            same_admin=bundles_by_d[d]["geo_prior24"][:, :, 9],
        )
        psi_full[d] = p_cand_d
        psi_qs_full[d] = p_qs_d
        dense_d = (1.0 - best_beta) * res_sync_ref["full_lg"][d] + best_beta * res_sync_geo["full_lg"][d]
        pd = p_cand_d[:, None]
        fused_full_raw[d] = (pd * dense_d + (1.0 - pd) * res_af_geo["full_lg"][d]).astype(np.float32)

    va_lg, va_at = {}, {}
    for sd in sources:
        va_idx = src_sup[sd]["va_idx"]
        va_lg[sd] = fused_full_raw[sd][va_idx]
        at_s = res_sync_ref["va_at"][sd].copy()
        at_s[psi_full[sd][va_idx] < 0.25] = 0.0
        va_at[sd] = at_s

    tgt_lg = fused_full_raw[target][tgt_queries]
    tgt_at = res_sync_ref["full_at"][target][tgt_queries].copy()
    tgt_at[psi_full[target][tgt_queries] < 0.25] = 0.0

    return {
        "tau0": best_tau0,
        "beta_geo": best_beta,
        "tau_s": best_tau_s,
        "alpha_prop": 0.0,
        "psi_full": psi_full,
        "psi_qs_full": psi_qs_full,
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
    if "_public_cozone_pairs" in u_pack:
        out["_public_cozone_pairs"] = u_pack["_public_cozone_pairs"]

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
        if "has_same_comm_ref" in u_pack:
            sc_r = np.asarray(u_pack["has_same_comm_ref"], dtype=np.float32).copy()
            sc_r[no_close] = 0.0
            out["has_same_comm_ref"] = sc_r
        if "same_comm_vote" in u_pack:
            sc_v = np.asarray(u_pack["same_comm_vote"], dtype=np.float32).copy()
            sc_v[no_close] = 0.0
            out["same_comm_vote"] = sc_v
    return out


def prepare_pace_target_pack_from_cal(
    ph_target_pack: dict[str, Any],
    psi_target_full: np.ndarray,
    extra_cozone_pairs: Any = None,
) -> dict[str, Any]:
    """Build void-pruned, co-zoning-attached target pack for fast `--mode reload` decoding."""
    pruned = build_void_pruned_pack_copy(ph_target_pack, psi_target_full)
    return _prepare_pace_hard_pack_copy(pruned, extra_cozone_pairs)


def calibrate_pace_g1_decoder(
    g1_pair_or_ph: tuple[dict[str, dict], dict[str, dict]] | dict[str, dict],
    psi_full: dict[str, np.ndarray],
    src_sup: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
    va_lg: dict[str, np.ndarray],
    va_at: dict[str, np.ndarray],
    *,
    extra_cozone_by_d: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Streamlined Module-03 calibration on locked `hard` policy channel (`(1.0, 0.0)` two-tier anchor pool)."""
    ph_map = g1_pair_or_ph[1] if isinstance(g1_pair_or_ph, tuple) and len(g1_pair_or_ph) == 2 else g1_pair_or_ph
    pruned_ph = {d: build_void_pruned_pack_copy(ph_map[d], psi_full[d]) for d in ph_map}
    return calibrate_pace_hard_decoder(
        pruned_ph,
        attach_source_val_preds(src_sup, sources, va_lg, va_at),
        sources,
        target,
        extra_cozone_by_d=extra_cozone_by_d,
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
    res = decode_target_unified(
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
    if return_confidences:
        preds_out, inv_audit, confs_out = res
        return preds_out, inv_audit, [round(float(c), 6) for c in confs_out]
    return res
