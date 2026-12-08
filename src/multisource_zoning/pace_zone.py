"""Finalized `PACE-Zone` Three-Module Single-Tree Framework (`pace_zone.py`).

PACE-Zone: Policy-Anchored Competition and Expected-Jaccard Decoding for School-Zone Inference.

Streamlined three-module architecture (zero Gold leakage, zero city-specific switches, deterministic `.ubj` checkpoints):
  - Module 01 (Discrete Ternary Policy Compilation & Hard Feasible Space):
      Symbolic policy constraints (`include`, `exclude`, public co-zoning closure, soft Kleene-CNF
      consistency potential) + fixed two-tier policy anchor pool (`(1.0, 0.0)` hard channel, no 6-grid
      search) + clean parenthetical exclusion & road-loop parser (`policy_clause_parser.py`) + purified
      corridor reachability and public co-zoning partner support.
  - Module 02 (Continuous Policy-Boundary & 3D Corridor-Barrier Fields + Rival-Competitive Single-Tree Scoring):
      Continuous policy-boundary geometric field (`geo_prior24`, signed four-boundary/half-plane/road-loop
      enclosure & administrative alignment) + 3D corridor-barrier topology (`geotopo14`) + `comp8`
      leave-one-out rival dominance operator + 100% synchronized 30% school-censoring 3-seed single-tree
      `XGBoost` scorer (`sync_geo`: `24` deterministic `nthread=8` `.ubj` boosters across 8 SZ+CS folds,
      `12` across 4 Hangzhou folds; zero `af_geo`, zero `sync_ref`, zero `tau0`/`psi_q` gate, zero `beta_geo`)
      with cross-source LOSO OOF margins handed off directly into Module 03 (`NoDiff`, `alpha_prop=0.0`).
  - Module 03 (Constrained Expected-Jaccard Set Decoding & Open-Rule Risk Certificate):
      `1800 m` (`3 * REF_KERNEL_SCALE_M`) physical far-reference horizon + set-level neighbor co-occurrence
      posterior + locked `hard` policy channel + zero-declaration `AutoRegime` empirical-Bayes cardinality
      prior + Expected-Jaccard set argmax with true Bayes Expected-Jaccard confidence certificate `c_hat_q`.
"""
from __future__ import annotations

import collections
import csv
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
import time
from typing import Any, Iterable, Sequence

for _thr_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thr_k, "8")

import numpy as np
from pyproj import Transformer
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
import shapely
from shapely.geometry import shape
import torch

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None  # type: ignore[assignment]

from .audit_guard import read_json, sha256_file
from .decoder import _prepare_pace_hard_pack_copy, calibrate_pace_hard_decoder, decode_target_unified
from .decoder_constraints import (
    REF_KERNEL_SCALE_M,
    SPARSE_VOID_CUTOFF_M,
    reconcile_packs_with_bundles,
    reconcile_public_named_exclusions,
    stratify_public_exclusions,
)
from .geo_network_zoning import (
    FastPurifiedCorridorIndex,
    build_district_geotopo_bundle,
    extract_geotopo14_features,
)
from .policy_clause_parser import (
    _BARE_ROAD_SUFFIX_TUP,
    _clean_stem_token,
    _extract_single_clause_roads_and_dirs,
    _get_ways_by_name,
    _specs_have_compatible_overlap,
    canonicalize_zh_numerals,
    compile_district_scoped_naming_priors,
    extract_policy_dividers_clean,
    extract_public_cozoning_directives,
    extract_public_cozoning_pairs,
    extract_school_roads_dirs_and_polygons,
    extract_school_subzone_dir_groups,
    is_q_spec_strictly_covered,
    parse_policy_clause_specs,
    parse_site_scoped_specs,
    split_positive_and_exclusion_clauses,
)
from .policy_road_resolver import (
    LOCAL_NEIGHBOR_RADIUS_M,
    ROAD_SETBACK_TOL_M,
    load_raw_osm_aliases,
    resolve_named_line,
)
from .reference_distance import LOCAL_SCALE_M, REF_K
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
PACE_POS_WEIGHT: float = float(int(round(math.sqrt(REF_K))))
PACE_PRIOR_SHIFT: float = math.log(PACE_POS_WEIGHT)
CROSS_DISTRICT_OVERLAP_RADIUS_M: float = 650.0  # Aligned with Stage-0 BND_PAIR_RADIUS_M

Z_POS_REF_COLS: tuple[int, ...] = (3, 6, 7, 8)
Z_NEG_ZERO_REF_COL: int = 8
Z_NEG_INV_PROX_COL: int = 5

CAND_SOFTMAX_TEMP: float = 0.50
VOID_REF_CUTOFF_EUC_M: float = SPARSE_VOID_CUTOFF_M
SPATIAL_HOLE_RADIUS_KM: float = VOID_REF_CUTOFF_EUC_M / 1000.0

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


_POS_BOUNDARY_LEFT_RE = re.compile(
    r"(?:[东西南北]{1,2}[至起抵临达止]|[至抵临达止]|沿|起于|止于|起自)$"
)
_POS_VALID_LEFT_DELIM_RE = re.compile(
    r"(?:^|[；;，,、。：:\s（(\[【“\"'/—\-0-9.]|包括|包含|含|即|及|与|和|以及|招收|覆盖|辖|内|的|"
    r"街道办事处|街道|社区|片区|镇|乡|行政村|自然村|村)$"
)
_POS_BOUNDARY_RIGHT_RE = re.compile(
    r"^(?:[（(][^）)]*[）)])?\s*(?:[-—~～至][^，,；;。]{0,18}?)?"
    r"(?:以[东西南北内]|之[东西南北]|[东西南北][侧面边岸]|为界|一线|"
    r"(?:所)?(?:围成|围合|合围)|通道以[东西南北]|交汇处|交叉口|路口)"
)
_POS_NARROW_DOOR_RIGHT_RE = re.compile(
    r"^[（(：:\s]*(?:单号|双号|\d+[—\-~至]\d+|\d+号)"
)


def _match_positive_admission_safe(pos_raw: str, cand_names: set[str] | list[str]) -> float:
    """Match positive policy admission mentions while rejecting boundary endpoints, road dividers,
    institutional prefix collisions, and narrowed bare road + house-number ranges (`0.0` exact hit)."""
    if not pos_raw or not cand_names:
        return 0.0
    pos_norm = re.sub(r"[·•\s]+", "", canonicalize_zh_numerals(pos_raw))
    if not pos_norm:
        return 0.0
    for cand in cand_names:
        if not cand or len(cand) < 2:
            continue
        start_pos = 0
        while True:
            idx = pos_norm.find(cand, start_pos)
            if idx < 0:
                break
            start_pos = idx + 1
            left_ctx = pos_norm[max(0, idx - 6) : idx]
            right_ctx = pos_norm[idx + len(cand) : idx + len(cand) + 24]
            if _POS_BOUNDARY_LEFT_RE.search(left_ctx):
                continue
            if _POS_BOUNDARY_RIGHT_RE.search(right_ctx):
                continue
            if idx > 0 and not _POS_VALID_LEFT_DELIM_RE.search(left_ctx):
                continue
            if cand.endswith(("路", "街", "道", "巷", "弄")) and _POS_NARROW_DOOR_RIGHT_RE.search(right_ctx):
                continue
            return 1.0
    return 0.0


def _norm_public_school_name(s: str) -> str:
    s_norm = canonicalize_zh_numerals(str(s or "")).strip()
    s_norm = re.sub(r"[（(][^）)]*(?:原|现|过渡|公办|民办|小学部|校区)[^）)]*[）)]", "", s_norm)
    return re.sub(r"[\s·•（）()]", "", s_norm)


def _text_alnum_sig(s: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", canonicalize_zh_numerals(str(s or "")))


def _build_enriched_school_policy_texts(
    repo_root: Path,
    city_key: str,
    district: str,
    school_ids: list[str],
    schools_csv: dict[str, dict[str, str]],
    policy_csv: dict[str, list[dict[str, str]]],
    *,
    include_map_scope_text: bool = True,
    out_raw_clauses: list[list[str]] | None = None,
) -> tuple[list[str], list[str], dict[str, list[dict[str, str]]]]:
    """Combine `policy.csv` with whitelisted `data/{city}/raw/{district}/policy.json` fields
    (`policy_text`, `scope_transcribed`, `map_scope_text`, `named_list_text`, `independent_texts`)
    and align renamed schools uniquely via normalized name, column index, or verbatim clause match."""
    p_path = repo_root / "data" / city_key / "raw" / district / "policy.json"
    raw_by_sid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    if p_path.is_file():
        doc = read_json(p_path)
        rows = doc.get("schools", []) if isinstance(doc, dict) else doc
        dist_schools = {sid: sr for sid, sr in schools_csv.items() if sr["district"] == district}
        by_col = {
            int(sr["column_index"]): sid
            for sid, sr in dist_schools.items()
            if str(sr.get("column_index", "")).lstrip("-").isdigit()
        }
        by_nm: dict[str, list[str]] = collections.defaultdict(list)
        for sid, sr in dist_schools.items():
            by_nm[_norm_public_school_name(sr["name"])].append(sid)

        for row in rows:
            sid = str(row.get("school_id", ""))
            if sid not in dist_schools:
                raw_nm = str(row.get("school_name_normalized") or row.get("school_name") or "")
                cands_nm = by_nm.get(_norm_public_school_name(raw_nm), [])
                if len(cands_nm) == 1:
                    sid = cands_nm[0]
                elif int(row.get("column_index", -1)) in by_col:
                    sid = by_col[int(row.get("column_index", -1))]
                else:
                    raw_blob = _text_alnum_sig(
                        "\n".join(
                            str(row.get(k, ""))
                            for k in (
                                "policy_text",
                                "scope_transcribed",
                                "named_list_text",
                                "named_list_text_verbatim",
                                "ocr_scope_cell",
                                *(["map_scope_text"] if include_map_scope_text else []),
                            )
                        )
                    )
                    cands = []
                    for c_sid in dist_schools:
                        clauses = [_text_alnum_sig(p["text"]) for p in policy_csv.get(c_sid, []) if p.get("text")]
                        if clauses and sum(map(len, clauses)) >= 20 and all(c in raw_blob for c in clauses):
                            cands.append(c_sid)
                    sid = cands[0] if len(cands) == 1 else ""
            if sid:
                raw_by_sid[sid].append(row)

    enriched_pol = {sid: list(r_list) for sid, r_list in policy_csv.items()}
    s_pos_out: list[str] = []
    s_neg_out: list[str] = []
    scope_fields = ("policy_text", "scope_transcribed", "map_scope_text") if include_map_scope_text else ("policy_text", "scope_transcribed")

    for sid in school_ids:
        base_texts = [
            canonicalize_zh_numerals(str(pr.get("text") or ""))
            for pr in policy_csv.get(sid, [])
            if pr.get("text")
        ]
        seen_sigs = {_text_alnum_sig(t) for t in base_texts if _text_alnum_sig(t)}
        all_texts = list(base_texts)

        for r_row in raw_by_sid.get(sid, ()):
            for fk in scope_fields:
                v = canonicalize_zh_numerals(str(r_row.get(fk) or "")).strip()
                sg = _text_alnum_sig(v)
                if sg and all(sg not in ex_sg for ex_sg in seen_sigs):
                    all_texts.append(v)
                    seen_sigs.add(sg)
                    if fk in ("policy_text", "scope_transcribed"):
                        enriched_pol.setdefault(sid, []).append({"school_id": sid, "text": v})
            for nk in ("named_list_text", "named_list_text_verbatim"):
                nv = canonicalize_zh_numerals(str(r_row.get(nk) or "")).strip()
                sg = _text_alnum_sig(nv)
                if sg and all(sg not in ex_sg for ex_sg in seen_sigs):
                    pref_v = f"主要楼盘包括：{nv}"
                    all_texts.append(pref_v)
                    seen_sigs.add(sg)
                    enriched_pol.setdefault(sid, []).append({"school_id": sid, "text": pref_v})
            for it in r_row.get("independent_texts") or ():
                if isinstance(it, dict):
                    st = canonicalize_zh_numerals(str(it.get("scope_text") or "")).strip()
                    sg = _text_alnum_sig(st)
                    if sg and all(sg not in ex_sg for ex_sg in seen_sigs):
                        all_texts.append(st)
                        seen_sigs.add(sg)

        if out_raw_clauses is not None:
            out_raw_clauses.append(list(all_texts))

        pos_parts, neg_parts = [], []
        for t in all_texts:
            p_sub, n_sub = split_positive_and_exclusion_clauses(t)
            if p_sub:
                pos_parts.append(p_sub)
            if n_sub:
                neg_parts.append(n_sub)
        s_pos_out.append("；".join(pos_parts))
        s_neg_out.append("；".join(neg_parts))

    return s_pos_out, s_neg_out, enriched_pol


def _merge_tabular_catalog_dir(
    cat_dir: Path,
    schools_csv: dict[str, dict[str, str]],
    sites_csv: dict[tuple[str, str], dict[str, str]],
    policy_csv: dict[str, list[dict[str, str]]],
) -> None:
    schools_p = cat_dir / "schools.csv"
    sites_p = cat_dir / "sites.csv"
    policy_p = cat_dir / "policy.csv"
    if not (schools_p.is_file() and sites_p.is_file() and policy_p.is_file()):
        return
    new_school_ids: set[str] = set()
    with open(schools_p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sid = str(r["school_id"])
            if sid not in schools_csv:
                new_school_ids.add(sid)
            schools_csv[sid] = r

    with open(sites_p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sites_csv[(str(r["district"]), str(r["site_id"]))] = r

    with open(policy_p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sid = str(r["school_id"])
            if sid in new_school_ids or sid not in policy_csv:
                policy_csv.setdefault(sid, []).append(r)
                new_school_ids.add(sid)


def load_public_catalogs(
    repo_root: Path,
    city_keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    schools_csv: dict[str, dict[str, str]] = {}
    sites_csv: dict[tuple[str, str], dict[str, str]] = {}
    policy_csv: dict[str, list[dict[str, str]]] = collections.defaultdict(list)

    _merge_tabular_catalog_dir(repo_root / "data" / "tabular_catalog", schools_csv, sites_csv, policy_csv)
    if city_keys is not None:
        for ck in city_keys:
            ck_s = str(ck).strip()
            if ck_s:
                _merge_tabular_catalog_dir(
                    repo_root / "data" / ck_s / "tabular_catalog", schools_csv, sites_csv, policy_csv
                )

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


def _verify_invariant_non_anchor_part_prior(
    pk_g1: dict[str, Any],
    pk_anchor: dict[str, Any],
    ns: int,
) -> np.ndarray | None:
    """Return `part_prob` only if it is an anchor-invariant `PolicyCNF` partition prior (never a `180 m` anchor kernel vote)."""
    if pk_g1.get("dom") is None and pk_g1.get("policy_cnf") is None:
        return None
    if "part_prob" not in pk_g1 or "part_prob" not in pk_anchor:
        return None
    pp_g1 = np.asarray(pk_g1["part_prob"], dtype=np.float64)
    pp_anc = np.asarray(pk_anchor["part_prob"], dtype=np.float64)
    if pp_g1.ndim != 2 or pp_g1.shape[1] != ns or pp_anc.shape != pp_g1.shape:
        return None
    if float(np.max(np.abs(pp_g1 - pp_anc))) >= 1e-6:
        return None

    umat_g1 = np.asarray(pk_g1.get("unit_mat", np.zeros((0, ns))), dtype=np.float64)
    umat_anc = np.asarray(pk_anchor.get("unit_mat", np.zeros((0, ns))), dtype=np.float64)
    has_u = np.zeros(ns, dtype=bool)
    if umat_g1.ndim == 2 and umat_g1.shape[1] == ns and len(umat_g1) > 0:
        has_u |= umat_g1.sum(axis=0) > 0
    if umat_anc.ndim == 2 and umat_anc.shape[1] == ns and len(umat_anc) > 0:
        has_u |= umat_anc.sum(axis=0) > 0
    no_u = ~has_u
    if np.any(no_u) and float(np.max(np.abs(pp_g1[:, no_u]))) <= 1e-3:
        return None

    uxy = np.asarray(pk_g1.get("unit_xy", np.zeros((0, 2))), dtype=np.float64)
    xy = np.asarray(pk_g1.get("coords", np.zeros((0, 2))), dtype=np.float64)
    if len(uxy) > 0 and len(xy) == pp_g1.shape[0] and len(umat_g1) == len(uxy):
        q_grp = np.asarray([str(x) for x in pk_g1.get("groups", ())], dtype=object)
        u_grp = np.asarray([str(x) for x in pk_g1.get("unit_grp", ())], dtype=object)
        if len(q_grp) == len(xy) and len(u_grp) == len(uxy):
            elig_qu = (q_grp[:, None] != u_grp[None, :]) & (umat_g1.sum(axis=1)[None, :] > 0.5)
            d_qu = np.where(elig_qu, cdist(xy, uxy), np.inf)
            lv180 = np.zeros_like(pp_g1)
            ord_k = np.argsort(d_qu, axis=1, kind="stable")[:, : int(REF_K)]
            for q_i, idx_u in enumerate(ord_k):
                idx_v = idx_u[np.isfinite(d_qu[q_i, idx_u])]
                if len(idx_v) > 0:
                    sd = d_qu[q_i, idx_v]
                    w_loc = np.exp(-(sd - sd[0]) / float(LOCAL_SCALE_M))
                    w_loc /= max(float(w_loc.sum()), 1e-12)
                    lv180[q_i] = w_loc @ umat_g1[idx_v]
            if float(np.mean(np.abs(pp_g1 - lv180))) <= 5e-3:
                return None

    return pp_g1.astype(np.float32)


@torch.no_grad()
def _detect_hself_reference_columns_algebraic(
    pk_g1: dict[str, Any],
    pk_anchor: dict[str, Any],
    neural_d: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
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

    verified_part_prior = _verify_invariant_non_anchor_part_prior(pk_g1, pk_anchor, ns)

    extra_cols: set[int] = set()
    af_only_cols: set[int] = set()
    comm_flag_cols: set[int] = set()
    ref_k_cols: set[int] = set()
    log_ref_k_cols: set[int] = set()

    for c in range(dh - 1):
        if c in h_zero:
            continue
        col = hs[:, :, c]
        if float(np.std(col)) < 1e-6:
            continue
        if (
            float(np.max(np.abs(col - pk_g1["ok_votes"]))) < 1e-4
            or float(np.max(np.abs(col - pk_anchor["ok_votes"]))) < 1e-4
            or ("part_prob" in pk_g1 and float(np.max(np.abs(col - pk_g1["part_prob"]))) < 1e-4)
            or ("part_prob" in pk_anchor and float(np.max(np.abs(col - pk_anchor["part_prob"]))) < 1e-4)
        ):
            extra_cols.add(c)
            continue
        matched_per_school_anc = False
        for anc_key in ("unb_pos", "same_comm_vote"):
            for ref_pk in (pk_g1, pk_anchor):
                if anc_key in ref_pk:
                    ref_arr = np.asarray(ref_pk[anc_key], dtype=np.float32)
                    if ref_arr.shape == col.shape and float(np.std(ref_arr)) > 1e-6 and float(np.max(np.abs(col - ref_arr))) < 1e-4:
                        extra_cols.add(c)
                        matched_per_school_anc = True
                        break
            if matched_per_school_anc:
                break
        if matched_per_school_anc:
            continue
        # Row-broadcast query-level public anchor statistics (`has_same_comm_ref`, `local_ref_k`, `log1p(local_ref_k)`)
        matched_af = False
        for ref_pk in (pk_g1, pk_anchor):
            if "has_same_comm_ref" in ref_pk:
                sc_1d = np.asarray(ref_pk["has_same_comm_ref"], dtype=np.float32).reshape(nq, 1)
                if float(np.std(sc_1d)) > 1e-6 and float(np.max(np.abs(col - sc_1d))) < 1e-4:
                    af_only_cols.add(c)
                    comm_flag_cols.add(c)
                    matched_af = True
                    break
            if "local_ref_k" in ref_pk:
                lk_1d = np.asarray(ref_pk["local_ref_k"], dtype=np.float32).reshape(nq, 1)
                lk_log = np.log1p(np.maximum(lk_1d, 0.0))
                if float(np.std(lk_1d)) > 1e-6 and float(np.max(np.abs(col - lk_1d))) < 1e-4:
                    af_only_cols.add(c)
                    ref_k_cols.add(c)
                    matched_af = True
                    break
                if float(np.std(lk_log)) > 1e-6 and float(np.max(np.abs(col - lk_log))) < 1e-4:
                    af_only_cols.add(c)
                    log_ref_k_cols.add(c)
                    matched_af = True
                    break
        if matched_af:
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
    comm_vote_cols: set[int] = set()
    vote_renorm_cols: set[int] = set()

    ok_g1 = np.asarray(pk_g1["ok_votes"], dtype=np.float32)
    ok_anc = np.asarray(pk_anchor["ok_votes"], dtype=np.float32)
    unb_g1 = np.asarray(pk_g1["unb_pos"], dtype=np.float32) if "unb_pos" in pk_g1 else None
    unb_anc = np.asarray(pk_anchor["unb_pos"], dtype=np.float32) if "unb_pos" in pk_anchor else None

    for c in all_ref_cols:
        col = hs[:, :, c]
        if float(np.max(col)) <= 1e-5 and float(np.min(col)) < -0.25:
            rel_ok_cols.append(c)
            continue
        censor_std_cols.append(c)
        if np.sum(noref_s) >= 2 and float(np.std(col[:, noref_s])) < 1e-4:
            base_c = float(np.median(col[:, noref_s]))
        else:
            base_c = 0.0
        censor_std_baselines.append(base_c)

        if float(np.std(col)) < 1e-6:
            continue
        is_part = bool(
            verified_part_prior is not None
            and float(np.max(np.abs(col - verified_part_prior))) < 1e-3
        )
        if is_part:
            part_cols.add(c)
        is_comm = (
            ("same_comm_vote" in pk_g1 and float(np.max(np.abs(col - pk_g1["same_comm_vote"]))) < 1e-3)
            or ("same_comm_vote" in pk_anchor and float(np.max(np.abs(col - pk_anchor["same_comm_vote"]))) < 1e-3)
        )
        if is_comm:
            comm_vote_cols.add(c)
        q_std_max = float(np.max(np.std(col, axis=0)))
        is_binary = float(np.max(np.minimum(np.abs(col), np.abs(col - 1.0)))) < 1e-4
        if is_part or is_comm or q_std_max < 1e-4 or is_binary:
            nonspatial_cols.add(c)

        is_unb = bool(
            (unb_g1 is not None and unb_g1.shape == col.shape and float(np.max(np.abs(col - unb_g1))) < 1e-3)
            or (unb_anc is not None and unb_anc.shape == col.shape and float(np.max(np.abs(col - unb_anc))) < 1e-3)
        )
        is_ag2 = float(np.max(np.abs(col - ag_np[:, :, 2]))) < 1e-3
        row_sum_mean = float(np.mean(np.sum(col, axis=1)))
        if (
            not is_part
            and not is_comm
            and not is_binary
            and not is_unb
            and not is_ag2
            and abs(base_c) < 1e-4
            and float(np.min(col)) >= -1e-4
            and float(np.max(col)) <= 1.25
            and 0.25 <= row_sum_mean <= 8.0
        ):
            is_exact_ok = (
                float(np.max(np.abs(col - ok_g1))) < 1e-3
                or float(np.max(np.abs(col - ok_anc))) < 1e-3
            )
            corr_ok = (
                float(np.corrcoef(col.reshape(-1), ok_g1.reshape(-1))[0, 1])
                if float(np.std(ok_g1)) > 1e-6
                else 0.0
            )
            if is_exact_ok or corr_ok > 0.85:
                vote_renorm_cols.add(c)

    # Positive-scale row-max-centered relative columns (`col == alpha * (src_col - src_col.max(axis=1))`, `alpha > 0`)
    cand_src_cols = [
        sc for sc in sorted(set(censor_std_cols) | af_only_cols)
        if float(np.max(np.std(hs[:, :, sc], axis=1))) > 1e-5
    ]
    rel_censor_pairs: list[list[int]] = []
    rel_censor_scales: list[float] = []
    already_tagged = set(censor_std_cols) | set(rel_ok_cols) | af_only_cols
    for c in range(dh - 1):
        if c in already_tagged:
            continue
        col = hs[:, :, c]
        if float(np.std(col)) < 1e-5:
            continue
        col_f64 = col.astype(np.float64)
        if float(np.max(col_f64)) > 1e-5 or float(np.min(col_f64)) >= -1e-3:
            continue
        for sc in cand_src_cols:
            sc_col = hs[:, :, sc].astype(np.float64)
            rel_sc = sc_col - np.max(sc_col, axis=1, keepdims=True)
            denom = float(np.sum(rel_sc * rel_sc))
            if denom <= 1e-8:
                continue
            alpha = float(np.sum(col_f64 * rel_sc) / denom)
            if alpha > 0.05 and float(np.max(np.abs(col_f64 - alpha * rel_sc))) < 1e-4 * max(1.0, alpha):
                if sc in censor_std_cols:
                    rel_censor_pairs.append([int(c), int(sc)])
                    rel_censor_scales.append(round(float(alpha), 6))
                else:
                    af_only_cols.add(int(c))
                break

    rel_pair_targets = {rc for rc, _ in rel_censor_pairs}
    af_only_clean = sorted(af_only_cols - set(censor_std_cols) - set(rel_ok_cols) - rel_pair_targets)
    return {
        "censor_std_cols": censor_std_cols,
        "censor_std_baselines": censor_std_baselines,
        "nonspatial_cols": sorted(nonspatial_cols),
        "part_cols": sorted(part_cols),
        "af_only_cols": af_only_clean,
        "rel_ok_cols": rel_ok_cols,
        "rel_censor_pairs": rel_censor_pairs,
        "rel_censor_scales": rel_censor_scales,
        "vote_renorm_cols": sorted(vote_renorm_cols),
        "comm_vote_cols": sorted(comm_vote_cols),
        "comm_flag_cols": sorted(comm_flag_cols - rel_pair_targets),
        "ref_k_cols": sorted(ref_k_cols - rel_pair_targets),
        "log_ref_k_cols": sorted(log_ref_k_cols - rel_pair_targets),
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
    surv_frac_q: torch.Tensor | None = None,
    surv_scale_q: torch.Tensor | None = None,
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
    rel_pairs = ref_col_meta.get("rel_censor_pairs", ())
    rel_scales = ref_col_meta.get("rel_censor_scales", ())
    vote_renorm_cols = ref_col_meta.get("vote_renorm_cols", ())
    comm_vote_cols = ref_col_meta.get("comm_vote_cols", ())
    comm_flag_cols = ref_col_meta.get("comm_flag_cols", ())
    ref_k_cols = ref_col_meta.get("ref_k_cols", ())
    log_ref_k_cols = ref_col_meta.get("log_ref_k_cols", ())

    if drop_s is not None and drop_s.any() and censor_cols:
        c_idx_t = torch.tensor(censor_cols, dtype=torch.long, device=hs.device)
        c_base_t = torch.tensor(censor_base, dtype=hs.dtype, device=hs.device)[None, None, :]
        cur_c = hs.index_select(-1, c_idx_t)
        hs.index_copy_(-1, c_idx_t, torch.where(drop_s[None, :, None], c_base_t, cur_c))

    # Re-normalize surviving schools' normalized anchor vote shares so row sums match surviving `agg7[1]`/`geotopo14`
    eff_surv_frac = surv_frac_q
    if drop_s is not None and drop_s.any() and vote_renorm_cols:
        vr0 = int(vote_renorm_cols[0])
        v0_orig = hs_in[:, :, vr0].clamp_min(0.0).sum(dim=1, keepdim=True)
        v0_surv = hs[:, :, vr0].clamp_min(0.0).sum(dim=1, keepdim=True)
        emp_frac = torch.where(v0_orig > 1e-6, (v0_surv / v0_orig).clamp(0.0, 1.0), torch.zeros_like(v0_orig))
        emp_scale = torch.where(v0_surv > 1e-6, (v0_orig / v0_surv).clamp(1.0, 5.0), torch.zeros_like(v0_orig))
        ren_scale = surv_scale_q if surv_scale_q is not None else emp_scale
        if eff_surv_frac is None:
            eff_surv_frac = emp_frac
        for vc in vote_renorm_cols:
            v_ci = int(vc)
            col_max = max(1.0, float(hs_in[:, :, v_ci].amax().item()))
            hs[:, :, v_ci] = torch.where(
                drop_s[None, :],
                hs[:, :, v_ci],
                (hs[:, :, v_ci].clamp_min(0.0) * ren_scale).clamp(0.0, col_max),
            )

    if hole_rows is not None and hole_rows.any() and shrink_cols:
        s_idx_t = torch.tensor(shrink_cols, dtype=torch.long, device=hs.device)
        s_base_t = torch.tensor(shrink_base, dtype=hs.dtype, device=hs.device)[None, None, :]
        cur_s = hs.index_select(-1, s_idx_t)
        hs.index_copy_(-1, s_idx_t, torch.where(hole_rows[:, None, None], s_base_t, cur_s))

    # Synchronize query-broadcast anchor statistics (`has_same_comm_ref`, `local_ref_k`, `log1p(local_ref_k)`)
    if comm_flag_cols:
        comm_ratio: torch.Tensor | None = None
        if drop_s is not None and drop_s.any():
            if comm_vote_cols:
                cv0 = int(comm_vote_cols[0])
                c_orig = hs_in[:, :, cv0].clamp_min(0.0).sum(dim=1, keepdim=True)
                c_surv = hs[:, :, cv0].clamp_min(0.0).sum(dim=1, keepdim=True)
                fallback_r = eff_surv_frac if eff_surv_frac is not None else torch.ones_like(c_orig)
                comm_ratio = torch.where(c_orig > 1e-6, (c_surv / c_orig).clamp(0.0, 1.0), fallback_r)
            elif eff_surv_frac is not None:
                comm_ratio = eff_surv_frac
        for fc in comm_flag_cols:
            f_ci = int(fc)
            fv = hs[:, :, f_ci]
            if comm_ratio is not None:
                fv = fv * comm_ratio
            if hole_rows is not None and hole_rows.any():
                fv = torch.where(hole_rows[:, None], torch.zeros_like(fv), fv)
            hs[:, :, f_ci] = fv

    if log_ref_k_cols or ref_k_cols:
        sf_k: torch.Tensor | None = None
        if drop_s is not None and drop_s.any():
            if eff_surv_frac is not None:
                sf_k = eff_surv_frac
            else:
                keep_ratio = float((~drop_s).float().mean().item())
                sf_k = torch.full((hs.shape[0], 1), keep_ratio, dtype=hs.dtype, device=hs.device)
        for lc in log_ref_k_cols:
            l_ci = int(lc)
            lv = hs[:, :, l_ci]
            if sf_k is not None:
                lk0 = torch.expm1(lv).clamp_min(1.0)
                lv = torch.log1p(1.0 + sf_k * (lk0 - 1.0))
            if hole_rows is not None and hole_rows.any():
                lv = torch.where(hole_rows[:, None], torch.full_like(lv, math.log(2.0)), lv)
            hs[:, :, l_ci] = lv
        for kc in ref_k_cols:
            k_ci = int(kc)
            kv = hs[:, :, k_ci]
            if sf_k is not None:
                rk0 = kv.clamp_min(1.0)
                kv = 1.0 + sf_k * (rk0 - 1.0)
            if hole_rows is not None and hole_rows.any():
                kv = torch.where(hole_rows[:, None], torch.ones_like(kv), kv)
            hs[:, :, k_ci] = kv

    if rel_pairs:
        for idx_p, (rc, sc) in enumerate(rel_pairs):
            scale_p = float(rel_scales[idx_p]) if idx_p < len(rel_scales) else 1.0
            src_v = hs[:, :, int(sc)]
            rv = scale_p * (src_v - src_v.amax(dim=1, keepdim=True))
            if hole_rows is not None and hole_rows.any():
                rv = torch.where(hole_rows[:, None], torch.zeros_like(rv), rv)
            hs[:, :, int(rc)] = rv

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
    if drop_s is not None and drop_s.any() and vote_renorm_cols and surv_scale_q is not None:
        for zp_vc in (6, 7):
            if zp_vc < zp.shape[-1]:
                z_max = max(1.0, float(zp_in[:, :, zp_vc].amax().item()))
                zp[:, :, zp_vc] = torch.where(
                    drop_s[None, :],
                    zp[:, :, zp_vc],
                    (zp[:, :, zp_vc].clamp_min(0.0) * surv_scale_q).clamp(0.0, z_max),
                )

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


def _apply_elig_override_for_competition_torch(
    hs: torch.Tensor,
    ood: torch.Tensor,
    elig_sub: np.ndarray | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synchronize `h_self[:, :, -1]` and `ood_flags[:, :, 3]` with Module-01 post-stratification & in-district `elig_s`."""
    if elig_sub is None:
        return hs, ood
    elig_t = torch.as_tensor(elig_sub, dtype=torch.bool, device=hs.device)
    hs_out = hs.clone()
    hs_out[:, :, -1] = elig_t.to(hs.dtype)
    if ood.shape[-1] >= 4:
        ood_out = ood.clone()
        ood_out[:, :, 3] = (~elig_t).to(ood.dtype)
    else:
        ood_out = ood
    return hs_out, ood_out


@torch.no_grad()
def extract_sync_ref_competitive_features(
    task: dict[str, Any],
    ref_col_meta: dict[str, Any],
    device: torch.device,
    *,
    drop_mask_s: np.ndarray | None = None,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.30,
    elig_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract synchronized reference + `comp8` features using a single district-level `drop_mask_s`."""
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)
    s_len = int(task["ax"].shape[1])

    eff_elig: np.ndarray | None = elig_mask
    if eff_elig is None and "_elig_s" in task:
        eff_elig = np.asarray(task["_elig_s"], dtype=bool)
    elif eff_elig is None and isinstance(ref_col_meta, dict) and "_elig_s" in ref_col_meta:
        meta_el = np.asarray(ref_col_meta["_elig_s"], dtype=bool)
        if meta_el.shape == (int(task["n"]), s_len):
            eff_elig = meta_el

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
        valid_orig = task["valid"][ix]
        b = {
            "px": task["px"][ix],
            "ax": task["ax"][ix],
            "valid": valid_orig.clone(),
            "mem": task["mem"],
            "gb": task["gb"],
            "h_self": task["h_self"][ix],
            "z_pos": task["z_pos"][ix],
            "z_neg": task["z_neg"][ix],
            "ood_flags": task["ood_flags"][ix],
        }
        surv_frac_q: torch.Tensor | None = None
        surv_scale_q: torch.Tensor | None = None
        if drop_s_t is not None:
            b["valid"] = b["valid"].masked_fill(drop_s_t[task["ref_sch"]][None, :], False)
            gb_exp = b["gb"].exp()[None, :]
            w_orig = (b["px"][:, :, 4].clamp_min(0.0) * gb_exp) * valid_orig.float()
            w_cens = (b["px"][:, :, 4].clamp_min(0.0) * gb_exp) * b["valid"].float()
            tot_orig = w_orig.sum(dim=1, keepdim=True)
            tot_cens = w_cens.sum(dim=1, keepdim=True)
            surv_frac_q = torch.where(tot_orig > 1e-7, (tot_cens / tot_orig).clamp(0.0, 1.0), torch.zeros_like(tot_orig))
            surv_scale_q = torch.where(tot_cens > 1e-7, (tot_orig / tot_cens).clamp(1.0, 5.0), torch.zeros_like(tot_orig))

        ag_orig, at_orig = extract_agg7_and_attn_torch(b, log_count_for_neural=True)
        hs_s, zp_s, zn_s = apply_synchronized_censoring_torch(
            b["h_self"],
            b["z_pos"],
            b["z_neg"],
            ref_col_meta,
            drop_s=drop_s_t,
            hole_rows=None,
            surv_frac_q=surv_frac_q,
            surv_scale_q=surv_scale_q,
        )
        elig_chunk = eff_elig[lo:hi] if eff_elig is not None else None
        hs_s, ood_s = _apply_elig_override_for_competition_torch(hs_s, b["ood_flags"], elig_chunk)
        cp_orig, _, _ = compute_rival_competition_torch(hs_s, zp_s, zn_s, ood_s, ag_orig, w_pos_t, w_neg_t)
        xb = torch.cat([hs_s, zp_s, zn_s, ag_orig, cp_orig], dim=-1)
        x_parts.append(xb.detach().cpu().numpy().astype(np.float32))
        at_parts.append(at_orig.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(x_parts, axis=0), np.concatenate(at_parts, axis=0)


@torch.no_grad()
def extract_spatial_hole_ref_features(
    task: dict[str, Any],
    ref_col_meta: dict[str, Any],
    device: torch.device,
    hole_radius_km: float = SPATIAL_HOLE_RADIUS_KM,
    *,
    elig_mask: np.ndarray | None = None,
) -> np.ndarray:
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)
    s_len = int(task["ax"].shape[1])
    eff_elig: np.ndarray | None = elig_mask
    if eff_elig is None and "_elig_s" in task:
        eff_elig = np.asarray(task["_elig_s"], dtype=bool)
    elif eff_elig is None and isinstance(ref_col_meta, dict) and "_elig_s" in ref_col_meta:
        meta_el = np.asarray(ref_col_meta["_elig_s"], dtype=bool)
        if meta_el.shape == (int(task["n"]), s_len):
            eff_elig = meta_el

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
        elig_chunk = eff_elig[lo:hi] if eff_elig is not None else None
        hs_s, ood_s = _apply_elig_override_for_competition_torch(hs_s, b["ood_flags"], elig_chunk)
        cp_h, _, _ = compute_rival_competition_torch(hs_s, zp_s, zn_s, ood_s, ag_h, w_pos_t, w_neg_t)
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
    elig_sub: np.ndarray | None = None,
    rk_or_ref_rows: np.ndarray | None = None,
) -> np.ndarray:
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)

    q_arr = np.asarray(q_idx, dtype=int)
    hs_in = torch.as_tensor(neural_d["h_self"][q_arr], dtype=torch.float32, device=device)
    zp_np = np.asarray(neural_d["z_pos"][q_arr], dtype=np.float32).copy()
    if rk_or_ref_rows is not None:
        rk_sub = np.asarray(rk_or_ref_rows, dtype=bool)[q_arr]
        if rk_sub.any():
            zp_np[rk_sub, :, 0:2] = 0.0
    zp_in = torch.as_tensor(zp_np, dtype=torch.float32, device=device)
    zn_in = torch.as_tensor(neural_d["z_neg"][q_arr], dtype=torch.float32, device=device)
    ood_t = torch.as_tensor(neural_d["ood_flags"][q_arr], dtype=torch.float32, device=device)

    hs = hs_in.clone()
    zp = zp_in.clone()
    zn = zn_in.clone()

    af_cols = ref_col_meta["af_zero_cols"]
    rel_cols = ref_col_meta["rel_ok_cols"]
    rel_pairs = ref_col_meta.get("rel_censor_pairs", ())

    if af_cols:
        idx_t = torch.tensor(af_cols, dtype=torch.long, device=device)
        hs.index_fill_(-1, idx_t, 0.0)
    for rc in rel_cols:
        hs[:, :, int(rc)] = 0.0
    for rc, _ in rel_pairs:
        hs[:, :, int(rc)] = 0.0

    zp_idx = torch.tensor(Z_POS_REF_COLS, dtype=torch.long, device=device)
    zp.index_fill_(-1, zp_idx, 0.0)
    zn[:, :, Z_NEG_ZERO_REF_COL] = 0.0
    phys_pos = torch.maximum(hs_in[:, :, 4], torch.maximum(zp_in[:, :, 0], zp_in[:, :, 4])).clamp(0.0, 1.0)
    zn[:, :, Z_NEG_INV_PROX_COL] = torch.maximum(zn_in[:, :, Z_NEG_INV_PROX_COL], 1.0 - phys_pos)

    eff_elig = elig_sub
    if eff_elig is None and isinstance(ref_col_meta, dict) and "_elig_s" in ref_col_meta:
        meta_el = np.asarray(ref_col_meta["_elig_s"], dtype=bool)
        if meta_el.shape[0] == int(neural_d["h_self"].shape[0]) and meta_el.shape[1] == int(hs.shape[1]):
            eff_elig = meta_el[q_arr]
        elif meta_el.shape == (len(q_arr), int(hs.shape[1])):
            eff_elig = meta_el
    hs, ood_eff = _apply_elig_override_for_competition_torch(hs, ood_t, eff_elig)

    bsz, s_len, _ = hs.shape
    ag_zero = torch.zeros((bsz, s_len, 7), dtype=torch.float32, device=device)
    ag_zero[:, :, 3] = 10.0
    cp_af, _, _ = compute_rival_competition_torch(hs, zp, zn, ood_eff, ag_zero, w_pos_t, w_neg_t)

    if geo_prior_sub is not None:
        gp_t = torch.as_tensor(geo_prior_sub, dtype=torch.float32, device=device)
        full_raw = torch.cat([hs, zp, zn, cp_af, gp_t], dim=-1)
    else:
        full_raw = torch.cat([hs, zp, zn, cp_af], dim=-1)
    return full_raw.detach().cpu().numpy().astype(np.float32)


def compute_psi_from_reach(m_reach: np.ndarray, tau0: float) -> np.ndarray:
    m_pos = np.clip(
        np.nan_to_num(np.asarray(m_reach, dtype=np.float64), nan=0.0, posinf=1e6, neginf=0.0),
        0.0,
        1e6,
    )
    denom = float(tau0) if (np.isfinite(tau0) and float(tau0) > 1e-4) else 1e-4
    return 1.0 - np.exp(-m_pos / denom)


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
    exc_sets: Sequence[Iterable[int]] | None = None,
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

    raw_phi_s = (
        1.0 - np.exp(-np.minimum(np.maximum(np.asarray(n_anc_eff, dtype=np.float64), 0.0) / float(tau_s), 60.0))
    )[None, :]
    if exc_sets is not None:
        el = np.asarray(elig_s, dtype=bool).copy()
        in_dist = (
            (np.asarray(same_admin, dtype=np.float32) > 0.5).copy()
            if same_admin is not None
            else np.ones((nq, ns), dtype=bool)
        )
        for ri, ex_q in enumerate(exc_sets):
            if ri >= nq:
                break
            for s_ex in ex_q:
                if 0 <= int(s_ex) < ns:
                    el[ri, int(s_ex)] = False
                    in_dist[ri, int(s_ex)] = False
        phi_qs = np.where(in_dist, raw_phi_s, 1.0)
        el_in = el & in_dist
        eff_elig = np.where(
            el_in.any(axis=1, keepdims=True),
            el_in,
            np.where(el.any(axis=1, keepdims=True), el, True),
        )
        psi_qs = psi_q[:, None] * phi_qs
        w_af = _softmax_over_elig(lg_af, eff_elig, temp=temp)
        psi_cand_q = np.clip(psi_q * np.sum(w_af * phi_qs, axis=1), 0.0, 1.0)
        return psi_cand_q, psi_qs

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


def _build_explicit_keep_mask(pk_d: dict[str, Any], nq: int, ns: int) -> np.ndarray:
    """Return `(nq, ns)` bool mask of schools explicitly required by `inc_sets` or `rule_records`."""
    keep = np.zeros((nq, ns), dtype=bool)
    by_s = {str(s): i for i, s in enumerate(pk_d.get("school_ids", ()))}
    inc_sets = pk_d.get("inc_sets") or ()
    r_recs = pk_d.get("rule_records") or ()
    for qi in range(nq):
        if qi < len(inc_sets):
            for si in inc_sets[qi]:
                if 0 <= int(si) < ns:
                    keep[qi, int(si)] = True
        if qi < len(r_recs):
            rr = r_recs[qi]
            if rr.get("rule_known") and rr.get("rule_school_ids"):
                for sid in rr["rule_school_ids"]:
                    si_r = by_s.get(str(sid))
                    if si_r is not None and 0 <= si_r < ns:
                        keep[qi, si_r] = True
    return keep


def _enforce_same_admin_exclusions_inplace(
    pk_d: dict[str, Any],
    same_admin: np.ndarray,
) -> bool:
    """Exclude out-of-district schools (`same_admin <= 0.5`) not explicitly required by `inc_sets`/`rule_records`."""
    sa_arr = np.asarray(same_admin, dtype=np.float32)
    if sa_arr.ndim != 2 or bool(np.all(sa_arr > 0.5)):
        return False
    nq, ns = sa_arr.shape
    if "exc_sets" not in pk_d or len(pk_d["exc_sets"]) != nq:
        return False
    keep_exp = _build_explicit_keep_mask(pk_d, nq, ns)
    in_adm = (sa_arr > 0.5) | keep_exp
    new_exc = list(pk_d["exc_sets"])
    changed = False
    for qi in range(nq):
        out_s = set(np.flatnonzero(~in_adm[qi]).tolist())
        if not out_s:
            continue
        cur_q = set(new_exc[qi])
        if not out_s.issubset(cur_q):
            upd_q = cur_q | out_s
            orig_c = new_exc[qi]
            new_exc[qi] = (
                frozenset(upd_q)
                if isinstance(orig_c, frozenset)
                else tuple(sorted(upd_q))
                if isinstance(orig_c, tuple)
                else sorted(upd_q)
            )
            changed = True
    pk_d["same_admin"] = in_adm.astype(np.float32)
    for ck in ("_cross_district_exc_cache", "_in_dist_nb_cache"):
        pk_d.pop(ck, None)
    if changed:
        pk_d["exc_sets"] = new_exc
        for ck in ("_feas_cache", "_obs_tuple_cache", "_nb_cache", "_clean_unlocked_conf_view", "_unlocked_conf_view"):
            pk_d.pop(ck, None)
    return changed


def _apply_public_site_edges_inplace(
    pk_d: dict[str, Any],
    pub_edges: Sequence[tuple[int, int, int]],
    verified_neg_exc_pairs: Sequence[tuple[int, int]] | None,
) -> list[tuple[int, int]]:
    """Apply directed co-zoning implication edges `src_a -> dst_b` only at queries where `src_a` is eligible."""
    extra_lifted: list[tuple[int, int]] = []
    if not pub_edges:
        return extra_lifted

    sch_ids = [str(s) for s in pk_d["school_ids"]]
    nq_d = len(pk_d["exc_sets"])
    ns_d = len(sch_ids)
    dm = pk_d.get("decision_manifest")
    hard_neg_set = {(int(q), int(s)) for q, s in (verified_neg_exc_pairs or ())}

    def _dm_excl_sids(q_idx: int) -> set[str]:
        if dm is None or not isinstance(dm, dict):
            return set()
        forb_q = np.asarray(dm["forbidden"][q_idx], dtype=bool) if "forbidden" in dm else None
        m_excl: set[str] = set()
        if "checked_policy" in dm:
            sid_q = dm["site_ids"][q_idx]
            pkt = dm["checked_policy"]
            facts = pkt["sites"].get(sid_q, {})
            m_edges = [*pkt["shared"], *facts.get("shared", ())]
            m_excl = set(facts.get("exclude", ()))
            if forb_q is not None:
                m_excl |= {sch_ids[i] for i in np.flatnonzero(forb_q)}
            while True:
                add_e = {a_s for a_s, b_s in m_edges if b_s in m_excl} - m_excl
                if not add_e:
                    break
                m_excl.update(add_e)
        elif forb_q is not None:
            m_excl = {sch_ids[i] for i in np.flatnonzero(forb_q)}
        return m_excl

    new_exc = list(pk_d["exc_sets"])
    new_edges = list(pk_d["site_edges_list"])
    pub_dir_by_q: dict[int, set[tuple[int, int]]] = collections.defaultdict(
        set,
        {int(qk): set(vs) for qk, vs in (pk_d.get("_public_directed_edges_by_q") or {}).items()},
    )
    pm_arr = np.asarray(pk_d["pol_mat"]).copy() if "pol_mat" in pk_d else None
    exc_changed = False
    edges_changed = False

    by_q_pub: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for q_e, src_e, dst_e in pub_edges:
        qi, si_a, si_b = int(q_e), int(src_e), int(dst_e)
        if 0 <= qi < nq_d and 0 <= si_a < ns_d and 0 <= si_b < ns_d and si_a != si_b:
            by_q_pub[qi].append((si_a, si_b))

    for qi, e_list in sorted(by_q_pub.items()):
        m_excl_q = _dm_excl_sids(qi)
        orig_exc_q = set(new_exc[qi])
        exc_q = set(orig_exc_q)
        cur_e = list(new_edges[qi])
        cur_e_set = {(int(a), int(b)) for a, b in cur_e}
        q_exc_mod = False
        q_edg_mod = False
        for si_a, si_b in e_list:
            # Source school `si_a` must itself be eligible at query `qi` before propagating co-zoning to `si_b`
            if si_a in orig_exc_q or sch_ids[si_a] in m_excl_q or (qi, si_a) in hard_neg_set:
                continue
            if sch_ids[si_b] in m_excl_q or (qi, si_b) in hard_neg_set:
                continue
            if si_b in exc_q:
                exc_q.remove(si_b)
                q_exc_mod = True
                extra_lifted.append((qi, si_b))
                if pm_arr is not None:
                    pm_arr[qi, si_b, 1] = 0.0
                    if pm_arr.shape[2] >= 4:
                        pm_arr[qi, si_b, 3] = 0.0
            if (si_a, si_b) not in cur_e_set:
                cur_e.append((si_a, si_b))
                cur_e_set.add((si_a, si_b))
                q_edg_mod = True
            pub_dir_by_q[qi].add((si_a, si_b))

        if q_exc_mod:
            orig_c = new_exc[qi]
            new_exc[qi] = (
                frozenset(exc_q)
                if isinstance(orig_c, frozenset)
                else tuple(sorted(exc_q))
                if isinstance(orig_c, tuple)
                else sorted(exc_q)
            )
            exc_changed = True
        if q_edg_mod:
            orig_e = new_edges[qi]
            new_edges[qi] = tuple(cur_e) if isinstance(orig_e, tuple) else cur_e
            edges_changed = True

    if exc_changed:
        pk_d["exc_sets"] = new_exc
        if pm_arr is not None:
            pk_d["pol_mat"] = pm_arr
    if edges_changed:
        pk_d["site_edges_list"] = new_edges
    if pub_dir_by_q:
        pk_d["_public_directed_edges_by_q"] = {qk: sorted(vs) for qk, vs in pub_dir_by_q.items()}
    if exc_changed or edges_changed:
        for ck in ("_feas_cache", "_obs_tuple_cache", "_nb_cache", "_clean_unlocked_conf_view", "_unlocked_conf_view"):
            pk_d.pop(ck, None)
    return extra_lifted


def _extract_all_softened_pair_indices(pk_d: dict[str, Any]) -> list[tuple[int, int]]:
    """Collect all `(q, s_idx)` pairs softened by `stratify_public_exclusions` (not just `clause_cov_softened_pairs`)."""
    out: list[tuple[int, int]] = [
        (int(q), int(s)) for q, s in (pk_d.get("clause_cov_softened_pairs") or ())
    ]
    soft_recs = pk_d.get("softened_exclusions") or ()
    if soft_recs and "school_ids" in pk_d:
        by_s = {str(sid): idx for idx, sid in enumerate(pk_d["school_ids"])}
        for q_r, sid_r in soft_recs:
            s_idx = by_s.get(str(sid_r)) if not isinstance(sid_r, (int, np.integer)) else int(sid_r)
            if s_idx is not None:
                out.append((int(q_r), int(s_idx)))
    return out


def _compute_synchronized_elig_s(
    pk_d: dict[str, Any],
    same_admin: np.ndarray | None,
    *,
    neural_d: dict[str, Any] | None = None,
    base_elig_s: np.ndarray | None = None,
    lifted_pairs: Iterable[tuple[int, int]] = (),
) -> np.ndarray:
    """Compute `(nq, ns)` candidate eligibility mask strictly synchronized across Module 01, Module 02, and Module 03."""
    nq = len(pk_d["exc_sets"])
    ns = len(pk_d["school_ids"])
    if neural_d is not None:
        not_forb = np.asarray(neural_d["h_self"][:, :, -1]) > 0.05
        not_carved = np.asarray(neural_d["ood_flags"][:, :, 3]) < 0.85
        elig_s = (not_forb & not_carved).copy()
    elif base_elig_s is not None:
        elig_s = np.asarray(base_elig_s, dtype=bool).copy()
    else:
        elig_s = np.ones((nq, ns), dtype=bool)

    for q_l, s_l in lifted_pairs:
        qi, si = int(q_l), int(s_l)
        if 0 <= qi < nq and 0 <= si < ns:
            elig_s[qi, si] = True

    if same_admin is not None:
        in_adm = (np.asarray(same_admin, dtype=np.float32) > 0.5) | _build_explicit_keep_mask(pk_d, nq, ns)
        elig_s &= in_adm
    else:
        in_adm = np.ones((nq, ns), dtype=bool)

    for qi in range(nq):
        for s_ex in pk_d["exc_sets"][qi]:
            if 0 <= int(s_ex) < ns:
                elig_s[qi, int(s_ex)] = False

    fallback = in_adm if bool(np.all(in_adm.sum(axis=1) >= 1)) else np.ones((nq, ns), dtype=bool)
    too_few = elig_s.sum(axis=1, keepdims=True) < 2
    return np.where(too_few, fallback, elig_s)


def _build_neural_elig_view(neural_d: dict[str, Any], elig_s: np.ndarray) -> dict[str, Any]:
    """Return shallow view of `neural_d` whose `h_self[:, :, -1]` and `ood_flags[:, :, 3]` match `elig_s`."""
    cur_el = (np.asarray(neural_d["h_self"][:, :, -1]) > 0.05) & (np.asarray(neural_d["ood_flags"][:, :, 3]) < 0.85)
    if np.array_equal(cur_el, elig_s):
        return neural_d
    hs_copy = np.asarray(neural_d["h_self"], dtype=np.float32).copy()
    hs_copy[:, :, -1] = elig_s.astype(np.float32)
    ood_copy = np.asarray(neural_d["ood_flags"], dtype=np.float32).copy()
    if ood_copy.shape[-1] >= 4:
        ood_copy[:, :, 3] = (~elig_s).astype(np.float32)
    out = dict(neural_d)
    out["h_self"] = hs_copy
    out["ood_flags"] = ood_copy
    return out


def _recompute_geotopo14_with_dropout(
    bnd_d: dict[str, Any],
    pk_d: dict[str, Any],
    neural_d: dict[str, Any],
    drop_mask_s: np.ndarray,
) -> np.ndarray:
    """Recompute 14D `GeoTopo` features under `drop_mask_s` via a single unified Part-A + Part-B path
    (`0.00000000` drift between fresh in-memory compile and `.npz` cache reload).
    """
    _ = (pk_d, neural_d)
    elig_s = np.asarray(bnd_d["elig_s"], dtype=bool)
    gt_clean = np.asarray(bnd_d["geotopo14_clean"], dtype=np.float32)
    partb = bnd_d.get("geotopo_bundle") or bnd_d.get("geotopo_partb_cache")
    if partb is None:
        gt_fallback = gt_clean.copy()
        gt_fallback[:, drop_mask_s, 8:] = 0.0
        return gt_fallback

    nq, s_len, _ = gt_clean.shape
    nr = int(partb.get("nr", 0))
    f8 = np.zeros((nq, s_len), dtype=np.float64)
    f9 = np.zeros((nq, s_len), dtype=np.float64)
    f10 = np.zeros((nq, s_len), dtype=np.float64)
    f11 = np.zeros((nq, s_len), dtype=np.float64)
    f12 = np.zeros((nq, s_len), dtype=np.float64)
    f13 = np.zeros((nq, s_len), dtype=np.float64)

    if nr > 0 and "d1_dp_base" in partb:
        drop_row = np.asarray(drop_mask_s, dtype=bool)[None, :]
        d1_dp = np.where(drop_row | (~elig_s), np.inf, np.asarray(partb["d1_dp_base"], dtype=np.float32).astype(np.float64))
        d1_dt = np.where(drop_row | (~elig_s), np.inf, np.asarray(partb["d1_dt_base"], dtype=np.float32).astype(np.float64))
        d1_gp = np.where(drop_row | (~elig_s), np.inf, np.asarray(partb["d1_gp_base"], dtype=np.float32).astype(np.float64))
        d1_gt = np.where(drop_row | (~elig_s), np.inf, np.asarray(partb["d1_gt_base"], dtype=np.float32).astype(np.float64))
        sc_r_best = np.where(drop_row | (~elig_s), 0.0, np.asarray(partb["sc_r_best_base"], dtype=np.float32).astype(np.float64))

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

        f8 = g_ref * sh_dt
        f9 = g_ref * sh_gt
        f10 = g_ref * (sh_dt - sh_dp)
        f11 = g_ref * (sh_gt - sh_gp)

        s_ar = np.arange(s_len)[None, :]
        comb_rt = np.where(elig_s & np.isfinite(d1_dt), 0.5 * np.minimum(d1_dt, 5e4) + 0.5 * np.minimum(d1_gt, 5e4), 1e7)
        ord_rt = np.argsort(comb_rt, axis=1)
        rc0 = np.take_along_axis(comb_rt, ord_rt[:, 0:1], axis=1)
        rc1 = np.take_along_axis(comb_rt, ord_rt[:, 1:2], axis=1) if s_len >= 2 else rc0
        rr1 = np.where(s_ar == ord_rt[:, 0:1], rc1, rc0)
        f12 = np.where(elig_s & np.isfinite(d1_dt), g_ref * np.clip((rr1 - comb_rt) / (rc0 + 300.0), -2.0, 2.0), 0.0)

        sc_sh = sc_r_best / np.maximum(sc_r_best.sum(axis=1, keepdims=True), 1e-6)
        has_sc = (sc_r_best.sum(axis=1, keepdims=True) > 1e-4).astype(np.float64)
        f13 = g_ref * has_sc * (sc_sh - sh_dp)

    partb_arr = np.stack([f8, f9, f10, f11, f12, f13], axis=-1).astype(np.float32)
    return np.concatenate([gt_clean[:, :, :8], partb_arr], axis=-1).astype(np.float32)


def attach_public_cozone_to_packs(
    packs_map: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Reconcile exact public named exclusions and attach public co-zoning pairs & directed implication edges."""
    reconciled_counts = reconcile_packs_with_bundles(packs_map, bundles_by_d)
    for d, bnd in bundles_by_d.items():
        if d not in packs_map:
            continue
        pk_d = packs_map[d]
        if "cozone_pairs" in bnd:
            pk_d["_public_cozone_pairs"] = set(tuple(p) for p in bnd["cozone_pairs"])

        sa_d = (
            np.asarray(bnd["geo_prior24"][:, :, 9], dtype=np.float32)
            if ("geo_prior24" in bnd and np.asarray(bnd["geo_prior24"]).ndim == 3 and bnd["geo_prior24"].shape[2] >= 10)
            else None
        )
        if sa_d is not None:
            _enforce_same_admin_exclusions_inplace(pk_d, sa_d)

        pub_edges = list(bnd.get("public_site_edges") or ())
        extra_lifted = _apply_public_site_edges_inplace(pk_d, pub_edges, bnd.get("verified_neg_exc_pairs"))

        if "elig_s" in bnd:
            all_lift_pairs = (
                _extract_all_softened_pair_indices(pk_d)
                + list(bnd.get("verified_pos_lift_pairs") or ())
                + extra_lifted
            )
            bnd["elig_s"] = _compute_synchronized_elig_s(
                pk_d,
                sa_d,
                base_elig_s=bnd["elig_s"],
                lifted_pairs=all_lift_pairs,
            )
            if isinstance(bnd.get("ref_col_meta"), dict):
                bnd["ref_col_meta"] = {**bnd["ref_col_meta"], "_elig_s": bnd["elig_s"]}
    return reconciled_counts


def _load_city_public_admin_and_comm_layers(
    raw_city_dir: Path,
    districts: list[str],
    epsg: int | None,
) -> tuple[dict[str, shapely.Geometry], dict[str, dict[str, shapely.Geometry]], dict[str, list[dict[str, Any]]]]:
    """Load optional `admin_boundaries.json.gz` (projected to `epsg`) and `community_points.json`."""
    adm6_polys: dict[str, shapely.Geometry] = {}
    adm8_by_dist: dict[str, dict[str, shapely.Geometry]] = collections.defaultdict(dict)
    comm_pts_by_dist: dict[str, list[dict[str, Any]]] = {}

    to_utm = Transformer.from_crs(4326, int(epsg), always_xy=True) if epsg is not None else None
    adm_path = raw_city_dir / "map" / "admin_boundaries.json.gz"
    if adm_path.is_file() and to_utm is not None:
        with gzip.open(adm_path, "rt", encoding="utf-8-sig") as gz:
            adm_doc = json.load(gz)
        adm8_raw: list[tuple[str, shapely.Geometry]] = []
        for feat in adm_doc.get("features", ()):
            props = feat.get("properties") or {}
            lv = str(props.get("admin_level") or "").strip()
            nm = str(props.get("name") or "").strip()
            if not nm or lv not in ("6", "8"):
                continue
            g_utm = shapely.transform(shape(feat["geometry"]), to_utm.transform, interleaved=False)
            if lv == "6":
                for d in districts:
                    d_sh = re.sub(r"[区县市]$", "", d)
                    if nm == d or (len(d_sh) >= 2 and nm.startswith(d_sh)):
                        adm6_polys[d] = g_utm
            elif lv == "8":
                adm8_raw.append((nm, g_utm))
        for d, dp in adm6_polys.items():
            for nm, g_utm in adm8_raw:
                if shapely.contains(dp, shapely.point_on_surface(g_utm)):
                    adm8_by_dist[d][nm] = g_utm

    cp_path = raw_city_dir / "map" / "community_points.json"
    if cp_path.is_file():
        cp_doc = read_json(cp_path)
        if isinstance(cp_doc, dict):
            for d in districts:
                d_sec = cp_doc.get(d)
                if not isinstance(d_sec, dict):
                    continue
                pts_d: list[dict[str, Any]] = []
                for pt_rec in d_sec.get("points") or ():
                    pnames = [str(pn).strip() for pn in (pt_rec.get("policy_names") or ()) if str(pn).strip()]
                    if not pnames:
                        continue
                    if pt_rec.get("x") is not None and pt_rec.get("y") is not None:
                        px, py = float(pt_rec["x"]), float(pt_rec["y"])
                    elif pt_rec.get("coordinates_wgs84") and to_utm is not None:
                        wlon, wlat = pt_rec["coordinates_wgs84"]
                        px, py = to_utm.transform(float(wlon), float(wlat))
                    else:
                        continue
                    pts_d.append({"x": float(px), "y": float(py), "policy_names": pnames})
                if pts_d:
                    comm_pts_by_dist[d] = pts_d

    return adm6_polys, adm8_by_dist, comm_pts_by_dist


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
    include_map_scope_text: bool = True,
) -> dict[str, dict[str, Any]]:
    city_key = str(view_cfg["city_key"])
    city_zh = str(view_cfg["city_name_zh"])
    districts = [str(d) for d in view_cfg["districts"]]
    raw_city_dir = repo_root / "data" / city_key / "raw"

    with open(raw_city_dir / "map" / "osm_lines.pkl", "rb") as f:
        ways_all = pickle.load(f)
    city_wtree = shapely.STRtree([shapely.LineString(w["xy"]) for w in ways_all])
    alias_to_main = load_raw_osm_aliases(raw_city_dir / "map" / "roads_osm.json")

    raw_schools_by_id: dict[str, dict[str, Any]] = {}
    for d in districts:
        sp = raw_city_dir / d / "schools.json"
        if sp.is_file():
            for sr in read_json(sp):
                raw_schools_by_id[str(sr["school_id"])] = sr

    schools_csv = dict(catalogs["schools_csv"])
    sites_csv = dict(catalogs["sites_csv"])
    policy_csv: dict[str, list[dict[str, str]]] = collections.defaultdict(
        list, {k: list(v) for k, v in catalogs["policy_csv"].items()}
    )
    city_cat_dir = repo_root / "data" / city_key / "tabular_catalog"
    if (city_cat_dir / "schools.csv").is_file():
        first_sids = [str(s) for d in districts for s in packs_g1[d].get("school_ids", ())[:2]]
        if not first_sids or any(sid not in schools_csv for sid in first_sids):
            _merge_tabular_catalog_dir(city_cat_dir, schools_csv, sites_csv, policy_csv)

    city_epsg: int | None = None
    for s_row in schools_csv.values():
        if s_row.get("district") in set(districts) and s_row.get("epsg"):
            city_epsg = int(s_row["epsg"])
            break
    if city_epsg is None:
        for sr_v in raw_schools_by_id.values():
            if sr_v.get("epsg"):
                city_epsg = int(sr_v["epsg"])
                break
    adm6_polys, adm8_by_dist, comm_pts_by_dist = _load_city_public_admin_and_comm_layers(
        raw_city_dir, districts, city_epsg
    )

    # Build city-wide public corpus strictly from whitelisted Stage-1 files for dot-brand (`·`/`•`) discovery
    city_brand_corpus: list[str] = []
    dist_set = set(districts)
    for (d_k, _), s_row in sites_csv.items():
        if d_k in dist_set and s_row.get("name"):
            city_brand_corpus.append(str(s_row["name"]))
    for sid_c, s_row in schools_csv.items():
        if s_row.get("district") in dist_set:
            for pr in policy_csv.get(sid_c, ()):
                if pr.get("text"):
                    city_brand_corpus.append(str(pr["text"]))
    for d in districts:
        for fn, keys in (
            ("sites.json", ("name", "building_name")),
            ("buildings.json", ("building_name", "building_name_original")),
        ):
            fp = raw_city_dir / d / fn
            if fp.is_file():
                for rec in read_json(fp):
                    for k in keys:
                        if rec.get(k):
                            city_brand_corpus.append(str(rec[k]))
        pp = raw_city_dir / d / "policy.json"
        if pp.is_file():
            pdoc = read_json(pp)
            prows = pdoc.get("schools", []) if isinstance(pdoc, dict) else pdoc
            p_keys = ("policy_text", "scope_transcribed", "named_list_text", *(["map_scope_text"] if include_map_scope_text else []))
            for rec in prows:
                for k in p_keys:
                    if rec.get(k):
                        city_brand_corpus.append(str(rec[k]))
                for it in rec.get("independent_texts") or ():
                    if isinstance(it, dict) and it.get("scope_text"):
                        city_brand_corpus.append(str(it["scope_text"]))

    bundles: dict[str, dict[str, Any]] = {}
    for d in districts:
        t0 = time.monotonic()
        pk = packs_g1[d]
        pk_hard_anc = (
            hard_anchor_packs[d]
            if (hard_anchor_packs is not None and d in hard_anchor_packs)
            else (g2_anchor_packs[d] if (g2_anchor_packs is not None and d in g2_anchor_packs) else pk)
        )
        nd = neural_u[d]
        xy = np.asarray(pk["coords"], dtype=np.float64)
        nq = len(xy)
        school_ids = [str(s) for s in pk["school_ids"]]
        site_ids = [str(s) for s in pk["site_ids"]]
        ns = len(school_ids)

        pol_texts = load_district_policy_texts(repo_root, city_key, city_zh, d)
        geotopo_bundle = build_district_geotopo_bundle(
            pk_hard_anc, ways_all, city_wtree, pol_texts, alias_to_main=alias_to_main
        )

        camp_xy = recover_exact_campus_xy_from_pack(pk)
        valid_c = np.asarray(pk["valid_camp"], dtype=bool)
        nr_anc = int(geotopo_bundle["nr"])
        nc = int(valid_c.sum())
        ways = geotopo_bundle["clipped_ways"]
        cmeso_q, cmeso_c = geotopo_bundle["cmeso_q"], geotopo_bundle["cmeso_c"]
        cmacro_q, cmacro_c = geotopo_bundle["cmacro_q"], geotopo_bundle["cmacro_c"]
        cpol_q, cpol_c = geotopo_bundle["cpol_q"], geotopo_bundle["cpol_c"]

        # Clean single-scale barrier-exponential anchor reachability on unified `(1.0, 0.0)` hard anchor pool
        if nr_anc > 0:
            d_euc_qr = geotopo_bundle["direct_plain"][:, :nr_anc]
            d_eff_qr = np.where(
                np.isfinite(d_euc_qr) & (d_euc_qr <= float(LOCAL_NEIGHBOR_RADIUS_M)),
                d_euc_qr + geotopo_bundle["pen_qr"],
                np.inf,
            ).astype(np.float64)
            k_reach = min(int(REF_K), nr_anc)
            d_top_k = np.sort(d_eff_qr, axis=1)[:, :k_reach]
            m_kernel = np.where(
                np.isfinite(d_top_k),
                np.exp(-d_top_k / float(REF_KERNEL_SCALE_M)),
                0.0,
            ).sum(axis=1)
        else:
            d_eff_qr = np.zeros((nq, 0), dtype=np.float64)
            m_kernel = np.zeros(nq, dtype=np.float64)

        comm_vec = np.clip(
            np.asarray(pk_hard_anc.get("has_same_comm_ref", np.zeros(nq)), dtype=np.float64),
            0.0,
            1.0,
        )
        m_reach_full = (m_kernel + comm_vec).astype(np.float32)

        q_admin = np.array(
            [str(sites_csv[(d, sid)]["administrative_district"]) if (d, sid) in sites_csv else d for sid in site_ids],
            dtype=object,
        )
        s_admin = np.array([str(schools_csv[sid]["district"]) if sid in schools_csv else d for sid in school_ids], dtype=object)
        same_admin = (q_admin[:, None] == s_admin[None, :]).astype(np.float32)

        d_euc_qs = np.asarray(pk["dist_qs"], dtype=np.float64)
        d_topo_qs = np.full((nq, ns), 1e7, dtype=np.float64)
        d_geod_qs = np.full((nq, ns), 1e7, dtype=np.float64)
        same_pol_qs = np.zeros((nq, ns), dtype=np.float32)
        same_comp_encl = np.zeros((nq, ns), dtype=np.float32)
        if nc > 0:
            dt_sub = geotopo_bundle["direct_topo"][:, nr_anc:].astype(np.float64)
            d_pol = (cpol_q[:, None] != cpol_c[None, :]).astype(np.float64)
            d_mac = (cmacro_q[:, None] != cmacro_c[None, :]).astype(np.float64)
            d_mes = (cmeso_q[:, None] != cmeso_c[None, :]).astype(np.float64)
            d_topo_qs[:, valid_c] = dt_sub
            gt_raw = geotopo_bundle["graph_topo"][:, nr_anc:]
            d_geod_qs[:, valid_c] = np.where(np.isfinite(gt_raw), gt_raw, dt_sub * 1.25)
            same_pol_qs[:, valid_c] = (1.0 - d_pol).astype(np.float32)
            same_comp_encl[:, valid_c] = (((1.0 - d_pol) + (1.0 - d_mac) + (1.0 - d_mes)) / 3.0).astype(np.float32)

        d_comb_qs = 0.5 * d_topo_qs + 0.5 * d_geod_qs
        detour = np.maximum(d_comb_qs - d_euc_qs, 0.0)
        s_ar = np.arange(ns)[None, :]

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

        s_raw_clause_lists: list[list[str]] = []
        s_pos_lex, s_neg_lex, enriched_policy_csv = _build_enriched_school_policy_texts(
            repo_root,
            city_key,
            d,
            school_ids,
            schools_csv,
            policy_csv,
            include_map_scope_text=include_map_scope_text,
            out_raw_clauses=s_raw_clause_lists,
        )
        cozone_pairs, cozone_compat, global_dir_edges, scoped_dir_rules = extract_public_cozoning_directives(
            school_ids, enriched_policy_csv, schools_csv, d
        )
        in_dist_valid_c = valid_c & (s_admin == d)
        all_dist_camp_pts = (
            shapely.points(camp_xy[in_dist_valid_c]) if np.any(in_dist_valid_c) else None
        )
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
                district_name=d if in_dist_si else None,
                admin_district_poly=adm6_polys.get(d) if in_dist_si else None,
                admin_town_polys=adm8_by_dist.get(d) if in_dist_si else None,
                all_district_campus_pts=all_dist_camp_pts if in_dist_si else None,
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

        if global_dir_edges:
            for src_i, dst_j in sorted(global_dir_edges):
                if s_polygons[src_i] and not s_polygons[dst_j]:
                    s_polygons[dst_j] = list(s_polygons[src_i])
                if s_dir_groups[src_i] and not s_dir_groups[dst_j]:
                    s_dir_groups[dst_j] = list(s_dir_groups[src_i])
                    for grp_r in s_dir_groups[dst_j]:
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
                    if nm in named_geoms and shapely.distance(u_pt, named_geoms[nm]) > float(ROAD_SETBACK_TOL_M)
                ]
                if active_bnds:
                    near_q = np.flatnonzero((d_euc_qs[:, si] > 1.0) & (d_euc_qs[:, si] <= float(LOCAL_NEIGHBOR_RADIUS_M)))
                    own_bnd_uncrossed[:, si] = 0.0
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
                        own_bnd_uncrossed[near_q, si] = np.exp(-n_cr).astype(np.float32)

            polys_si = s_polygons[si]
            if polys_si:
                u_poly = shapely.unary_union(polys_si) if len(polys_si) > 1 else polys_si[0]
                inside = shapely.contains(shapely.buffer(u_poly, float(ROAD_SETBACK_TOL_M)), pts_geom)
                in_cited_loop[:, si] = np.where(inside, 1.0, -1.0).astype(np.float32)

            dgroups = s_dir_groups[si]
            if dgroups:
                loc_sat_list: list[np.ndarray] = []
                any_loc_list: list[np.ndarray] = []
                all_sat_list: list[np.ndarray] = []
                min_m_list: list[np.ndarray] = []
                setback_tol = float(ROAD_SETBACK_TOL_M)
                for drules in dgroups:
                    nr_d = len(drules)
                    margins = np.zeros((nq, nr_d), dtype=np.float64)
                    weights = np.zeros((nq, nr_d), dtype=np.float64)
                    dists_r = np.zeros((nq, nr_d), dtype=np.float64)
                    for ri_d, (nm, axis, sign) in enumerate(drules):
                        dx, dy, dist_r = road_delta_cache[nm]
                        delta = dx if axis == 0 else dy
                        margins[:, ri_d] = sign * delta
                        dists_r[:, ri_d] = dist_r
                        weights[:, ri_d] = np.exp(-dist_r / float(REF_KERNEL_SCALE_M))
                    w_sum = np.maximum(np.sum(weights, axis=1), 1e-12)
                    sat = (margins >= -setback_tol).astype(np.float64)
                    loc_sat_k = np.sum(weights * sat, axis=1) / w_sum
                    active_local = dists_r <= float(VOID_REF_CUTOFF_EUC_M)
                    any_loc_k = active_local.any(axis=1)
                    all_ok_k = np.all(np.where(active_local, margins >= -setback_tol, True), axis=1)
                    all_sat_k = np.where(any_loc_k, np.where(all_ok_k, 1.0, -1.0), 0.0)
                    w_norm = weights / w_sum[:, None]
                    soft_min = np.min(np.where(active_local, margins, float(VOID_REF_CUTOFF_EUC_M)), axis=1)
                    soft_min = np.where(any_loc_k, soft_min, np.sum(w_norm * margins, axis=1))
                    min_m_k = np.tanh(soft_min / float(REF_KERNEL_SCALE_M))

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

                if polys_si and len(dgroups) == 1 and len(dgroups[0]) >= 6 and np.any(inside):
                    ax_sg_cnts = collections.Counter((int(ax), int(sg)) for _, ax, sg in dgroups[0])
                    if (
                        sum(1 for c_v in ax_sg_cnts.values() if c_v >= 2) >= 3
                        and float(np.mean(dir_all_sat[inside, si] < 0.0)) > 0.50
                    ):
                        d_bnd = np.asarray(shapely.distance(pts_geom[inside], shapely.boundary(u_poly)), dtype=np.float64)
                        dir_all_sat[inside, si] = 1.0
                        dir_local_sat[inside, si] = np.maximum(dir_local_sat[inside, si], 0.90).astype(np.float32)
                        dir_min_margin[inside, si] = np.maximum(
                            dir_min_margin[inside, si], np.tanh(d_bnd / float(REF_KERNEL_SCALE_M)).astype(np.float32)
                        )

        dynamic_stops = {
            city_zh, f"{city_zh.rstrip('市')}市", city_zh.rstrip("市"), d, d.rstrip("区县市"),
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
        if d in comm_pts_by_dist:
            for cp_rec in comm_pts_by_dist[d]:
                for pn_c in cp_rec["policy_names"]:
                    geo_place_sources.append(canonicalize_zh_numerals(pn_c))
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
        site_own_names_list: list[list[str]] = []
        site_fallback_groups: list[str | None] = []
        site_block_lists: list[list[str]] = []

        for qi, sid in enumerate(site_ids):
            sr = site_by_id.get(sid, {})
            nm_list: list[str] = []
            own_nm_list: list[str] = []
            blk_list: list[str] = []
            fallback_grp: str | None = None
            if (d, sid) in sites_csv and sites_csv[(d, sid)].get("name"):
                v_nm = canonicalize_zh_numerals(str(sites_csv[(d, sid)]["name"]))
                nm_list.append(v_nm)
                own_nm_list.append(v_nm)
            for k in ("name", "building_name"):
                if sr.get(k):
                    v_nm = canonicalize_zh_numerals(str(sr[k]))
                    nm_list.append(v_nm)
                    own_nm_list.append(v_nm)
            for k in ("building_names", "coordinate_group_building_names"):
                for x in sr.get(k) or ():
                    v_nm = canonicalize_zh_numerals(str(x))
                    nm_list.append(v_nm)
                    own_nm_list.append(v_nm)
            gid_str = str(sr.get("group_id") or "")
            if ":project:" in gid_str:
                fallback_grp = canonicalize_zh_numerals(gid_str.split(":project:", 1)[1])
                nm_list.append(fallback_grp)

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
                        v_nm = canonicalize_zh_numerals(str(br[bk]))
                        nm_list.append(v_nm)
                        own_nm_list.append(v_nm)
                for al in br.get("building_name_aliases") or ():
                    v_nm = canonicalize_zh_numerals(str(al))
                    nm_list.append(v_nm)
                    own_nm_list.append(v_nm)
                for al_o in br.get("aliases") or ():
                    if isinstance(al_o, dict) and al_o.get("name"):
                        v_nm = canonicalize_zh_numerals(str(al_o["name"]))
                        nm_list.append(v_nm)
                        own_nm_list.append(v_nm)
                    elif isinstance(al_o, str):
                        v_nm = canonicalize_zh_numerals(al_o)
                        nm_list.append(v_nm)
                        own_nm_list.append(v_nm)
                for ak in ("source_block", "source_business_area"):
                    if br.get(ak):
                        blk_list.append(canonicalize_zh_numerals(str(br[ak])))

            site_own_names_list.append(own_nm_list)
            site_fallback_groups.append(fallback_grp)
            site_block_lists.append(blk_list)

            nm_geo_only = _tokenize_geo_lexical(nm_list, dynamic_stops) & verified_geo_stems
            blk_toks = _tokenize_geo_lexical(blk_list, dynamic_stops) & verified_geo_stems
            rd_toks = _tokenize_geo_lexical(q_near_roads[qi], dynamic_stops)
            q_geo_toks.append(nm_geo_only | blk_toks | rd_toks)
            q_road_only_toks.append(rd_toks)

        # Nearest-first, purified-corridor (`FastPurifiedCorridorIndex`, HSR viaduct exempt) community/village fallback
        # strictly on non-polygon queries lacking observed block/community attribution (prevents cross-village hijacking)
        if d in comm_pts_by_dist and nq > 0:
            all_cpts = comm_pts_by_dist[d]
            is_active_cpt = [
                any(any(pn in p_raw for p_raw in s_pos_raw) for pn in cp_r["policy_names"])
                for cp_r in all_cpts
            ]
            if any(is_active_cpt):
                sof_list = pk.get("site_obs_facts") or ()
                sc_ref_arr = np.asarray(pk_hard_anc.get("has_same_comm_ref", np.zeros(nq)), dtype=np.float64)
                c_xy_arr = np.array([[cp_r["x"], cp_r["y"]] for cp_r in all_cpts], dtype=np.float64)
                p_idx_d = FastPurifiedCorridorIndex(ways, geotopo_bundle.get("pol_counts") or {})
                deuc_qc = cdist(xy, c_xy_arr)
                qi_near, ci_near = np.nonzero(deuc_qc <= 750.0)
                deff_qc = np.full_like(deuc_qc, np.inf)
                if len(qi_near) > 0:
                    pen_near = p_idx_d.penalty(xy[qi_near], c_xy_arr[ci_near]).astype(np.float64)
                    deff_qc[qi_near, ci_near] = deuc_qc[qi_near, ci_near] + pen_near
                for qi in range(nq):
                    if bool(np.any(in_cited_loop[qi] > 0.5)):
                        continue
                    has_sof_comm = bool(
                        qi < len(sof_list)
                        and isinstance(sof_list[qi], dict)
                        and any("community_membership" in str(k) for k in sof_list[qi].keys())
                    )
                    if site_block_lists[qi] or has_sof_comm or float(sc_ref_arr[qi]) > 1e-6:
                        continue
                    ci_best = int(np.argmin(deff_qc[qi]))
                    if float(deff_qc[qi, ci_best]) <= 750.0 and is_active_cpt[ci_best]:
                        cp_pns = [canonicalize_zh_numerals(pn) for pn in all_cpts[ci_best]["policy_names"]]
                        site_block_lists[qi].extend(cp_pns)
                        cp_toks = _tokenize_geo_lexical(cp_pns, dynamic_stops) & verified_geo_stems
                        if cp_toks:
                            q_geo_toks[qi] = q_geo_toks[qi] | cp_toks

        scoped_res = compile_district_scoped_naming_priors(
            site_own_names_list,
            site_fallback_groups,
            site_block_lists,
            s_raw_clause_lists,
            same_admin,
            public_brand_corpus=city_brand_corpus,
            dynamic_stops=dynamic_stops,
            pts_geom=pts_geom,
            named_geoms=named_geoms,
            ways=ways,
            camp_xy=camp_xy,
            valid_c=valid_c,
            s_admin_in_dist=(s_admin == d),
            alias_to_main=alias_to_main,
            road_delta_cache=road_delta_cache,
            cutoff_m=float(VOID_REF_CUTOFF_EUC_M),
        )
        direct_net_hit = scoped_res["direct_net_hit"]
        core_or_block_net_hit = scoped_res["core_or_block_net_hit"]
        verified_pos_lift_pairs = list(scoped_res["verified_pos_lift_pairs"])
        verified_neg_exc_pairs = list(scoped_res["verified_neg_exc_pairs"])
        verified_clause_cov_pairs = list(scoped_res["verified_clause_cov_pairs"])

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

            idf_sch_id = np.clip((q_mat @ sid_mat.T).toarray() / np.maximum(q_norm[:, None], 1.0), 0.0, 1.0).astype(np.float32)
            idf_pol_pos = np.clip((q_mat @ spol_mat.T).toarray() / np.maximum(q_norm[:, None], 1.0), 0.0, 1.0).astype(np.float32)
            osm_corridor = np.clip((qr_mat @ srd_mat.T).toarray() / np.maximum(qr_norm[:, None], 1.0), 0.0, 1.0).astype(np.float32)
        else:
            idf_sch_id = np.zeros((nq, ns), dtype=np.float32)
            idf_pol_pos = np.zeros((nq, ns), dtype=np.float32)
            osm_corridor = np.zeros((nq, ns), dtype=np.float32)

        public_site_edges: set[tuple[int, int, int]] = set()
        if (global_dir_edges or scoped_dir_rules) and nq > 0:
            neg_exc_fast = {(int(q), int(s)) for q, s in verified_neg_exc_pairs}
            pos_lift_fast = {(int(q), int(s)) for q, s in verified_pos_lift_pairs}
            clause_cov_fast = {(int(q), int(s)) for q, s in verified_clause_cov_pairs}
            sa_ok = same_admin > 0.5
            orig_exc_sets = [set(ex) for ex in pk["exc_sets"]]

            def _src_has_pos_scope(qi_v: int, si_v: int) -> bool:
                return bool(
                    float(in_cited_loop[qi_v, si_v]) > 0.5
                    or (qi_v, si_v) in clause_cov_fast
                    or (qi_v, si_v) in pos_lift_fast
                    or float(direct_net_hit[qi_v, si_v]) > 0.5
                    or float(core_or_block_net_hit[qi_v, si_v]) > 0.5
                )

            def _src_not_hard_neg(qi_v: int, si_v: int) -> bool:
                return bool(
                    (qi_v, si_v) not in neg_exc_fast
                    and float(direct_net_hit[qi_v, si_v]) >= -0.5
                    and float(core_or_block_net_hit[qi_v, si_v]) >= -0.5
                )

            for src_i, dst_j in sorted(global_dir_edges):
                has_src_poly = bool(s_polygons[src_i])
                for qi in range(nq):
                    if not (bool(sa_ok[qi, src_i]) and bool(sa_ok[qi, dst_j])):
                        continue
                    if not _src_not_hard_neg(qi, src_i):
                        continue
                    src_pos = _src_has_pos_scope(qi, src_i)
                    if src_i in orig_exc_sets[qi] and not src_pos:
                        continue
                    if not src_pos:
                        if has_src_poly and float(in_cited_loop[qi, src_i]) <= 0.5:
                            continue
                        if bool(valid_c[src_i]) and float(d_euc_qs[qi, src_i]) > 3200.0:
                            continue
                        if float(own_bnd_uncrossed[qi, src_i]) < 0.49:
                            continue
                    if (
                        (qi, dst_j) in neg_exc_fast
                        or float(direct_net_hit[qi, dst_j]) < -0.5
                        or float(core_or_block_net_hit[qi, dst_j]) < -0.5
                    ):
                        continue
                    public_site_edges.add((qi, src_i, dst_j))
                    if src_pos:
                        if (qi, dst_j) not in clause_cov_fast:
                            clause_cov_fast.add((qi, dst_j))
                            verified_clause_cov_pairs.append((qi, dst_j))
                        if (qi, src_i) in pos_lift_fast and (qi, dst_j) not in pos_lift_fast:
                            pos_lift_fast.add((qi, dst_j))
                            verified_pos_lift_pairs.append((qi, dst_j))

            if scoped_dir_rules:
                ways_by_nm_d = _get_ways_by_name(ways)
                brand_prefs_d = scoped_res["brand_prefixes"]
                q_parsed_cache = [
                    parse_site_scoped_specs(
                        site_own_names_list[qi],
                        fallback_group_name=site_fallback_groups[qi],
                        brand_prefixes=brand_prefs_d,
                        dynamic_stops=dynamic_stops,
                    )
                    for qi in range(nq)
                ]
                q_blk_stems_cache: list[set[str]] = []
                for qi in range(nq):
                    bs_q: set[str] = set()
                    for b_raw in site_block_lists[qi]:
                        bc = _clean_stem_token(b_raw, dynamic_stops)
                        if len(bc) >= 2 and bc not in dynamic_stops:
                            bs_q.add(bc)
                            if not bc.endswith(("社区", "街道", "村", "片区")):
                                bs_q.add(bc + "社区")
                                bs_q.add(bc + "村")
                    q_blk_stems_cache.append(bs_q)

                for sr in scoped_dir_rules:
                    src_i, dst_j = int(sr["src"]), int(sr["dst"])
                    sub_c = str(sr["sub_clause"])
                    sr_kind = str(sr.get("kind") or "")
                    c_pt_s = shapely.Point(camp_xy[src_i]) if bool(valid_c[src_i]) else None
                    _, dr_sub, _ = _extract_single_clause_roads_and_dirs(
                        sub_c,
                        named_geoms,
                        ways_by_name=ways_by_nm_d,
                        campus_pt=c_pt_s,
                        alias_to_main=alias_to_main,
                    )
                    dir_mask: np.ndarray | None = None
                    is_enclosed_dirs = False
                    if dr_sub:
                        axes_signs = {(int(ax), 1 if int(sg) >= 0 else -1) for _, ax, sg in dr_sub}
                        is_enclosed_dirs = bool(
                            len(axes_signs) >= 3
                            and (
                                ((0, 1) in axes_signs and (0, -1) in axes_signs)
                                or ((1, 1) in axes_signs and (1, -1) in axes_signs)
                            )
                        )
                        dir_mask = np.ones(nq, dtype=bool)
                        ref_pt_s = c_pt_s if c_pt_s is not None else shapely.Point(xy.mean(axis=0))
                        for rnm, ax, sg in dr_sub:
                            ext_key = f"{rnm}@scoped_ext"
                            if ext_key in road_delta_cache:
                                dx_s, dy_s, dist_s = road_delta_cache[ext_key]
                            else:
                                try:
                                    lg_s, _ = resolve_named_line([rnm], True, ways, ref_pt_s, alias_to_main)
                                except ValueError:
                                    lg_s = named_geoms[rnm]
                                sl_s = shapely.shortest_line(pts_geom, lg_s)
                                ca_s = shapely.get_coordinates(sl_s).reshape(nq, 2, 2)
                                dx_s = ca_s[:, 0, 0] - ca_s[:, 1, 0]
                                dy_s = ca_s[:, 0, 1] - ca_s[:, 1, 1]
                                dist_s = np.hypot(dx_s, dy_s)
                                road_delta_cache[ext_key] = (dx_s, dy_s, dist_s)
                            delta_s = dx_s if int(ax) == 0 else dy_s
                            dir_mask &= (dist_s <= float(LOCAL_NEIGHBOR_RADIUS_M)) & (
                                int(sg) * delta_s >= -float(ROAD_SETBACK_TOL_M)
                            )

                    sub_specs = parse_policy_clause_specs(
                        sub_c,
                        is_exclusion=False,
                        brand_prefixes=brand_prefs_d,
                        dynamic_stops=dynamic_stops,
                    )
                    non_road_specs = [
                        sp for sp in sub_specs if any(not st.endswith(_BARE_ROAD_SUFFIX_TUP) for st in sp.stems)
                    ]
                    lex_mask: np.ndarray | None = None
                    if non_road_specs:
                        target_stems = {
                            st for sp in non_road_specs for st in sp.stems if not st.endswith(_BARE_ROAD_SUFFIX_TUP)
                        }
                        lex_mask = np.zeros(nq, dtype=bool)
                        for qi in range(nq):
                            q_sps_i, is_br_i = q_parsed_cache[qi]
                            hit_own = bool(
                                q_sps_i
                                and not is_br_i
                                and (
                                    all(is_q_spec_strictly_covered(qsp, non_road_specs, is_bare_road_q=False) for qsp in q_sps_i)
                                    or any(
                                        _specs_have_compatible_overlap(qsp, psp)
                                        and any(not st.endswith(_BARE_ROAD_SUFFIX_TUP) for st in (qsp.stems & psp.stems))
                                        for qsp in q_sps_i
                                        for psp in non_road_specs
                                    )
                                )
                            )
                            hit_blk = bool(target_stems & q_blk_stems_cache[qi])
                            if hit_own or hit_blk:
                                lex_mask[qi] = True

                    if dir_mask is not None and lex_mask is not None:
                        q_hit = dir_mask & lex_mask
                    elif dir_mask is not None:
                        # Unbounded single/two-wall directional sub-clauses (e.g. `文一路以南`) must be intersected
                        # with `src_i`'s own bounded polygon, multi-directional subzone, or local non-excluded scope
                        src_pos_vec = np.array([_src_has_pos_scope(q_i, src_i) for q_i in range(nq)], dtype=bool)
                        src_elig_vec = np.array(
                            [(src_i not in orig_exc_sets[q_i]) or src_pos_vec[q_i] for q_i in range(nq)],
                            dtype=bool,
                        )
                        if is_enclosed_dirs:
                            q_hit = dir_mask & src_elig_vec
                        elif s_polygons[src_i]:
                            q_hit = dir_mask & src_elig_vec & ((in_cited_loop[:, src_i] > 0.5) | src_pos_vec)
                        elif s_dir_groups[src_i]:
                            q_hit = (
                                dir_mask
                                & src_elig_vec
                                & (
                                    ((dir_all_sat[:, src_i] > 0.5) & (own_bnd_uncrossed[:, src_i] >= 0.49) & (d_euc_qs[:, src_i] <= 1500.0))
                                    | src_pos_vec
                                )
                            )
                        else:
                            q_hit = (
                                dir_mask
                                & src_elig_vec
                                & (
                                    ((own_bnd_uncrossed[:, src_i] >= 0.49) & (d_euc_qs[:, src_i] <= float(REF_KERNEL_SCALE_M)))
                                    | src_pos_vec
                                )
                            )
                    elif lex_mask is not None:
                        q_hit = lex_mask
                    else:
                        q_hit = np.zeros(nq, dtype=bool)

                    for qi in np.flatnonzero(q_hit):
                        qi_i = int(qi)
                        if not (bool(sa_ok[qi_i, src_i]) and bool(sa_ok[qi_i, dst_j])):
                            continue
                        if sr_kind != "dual_entity" and not _src_not_hard_neg(qi_i, src_i):
                            continue
                        if (
                            (qi_i, dst_j) in neg_exc_fast
                            or float(direct_net_hit[qi_i, dst_j]) < -0.5
                            or float(core_or_block_net_hit[qi_i, dst_j]) < -0.5
                        ):
                            continue
                        public_site_edges.add((qi_i, src_i, dst_j))
                        if (qi_i, dst_j) not in clause_cov_fast:
                            clause_cov_fast.add((qi_i, dst_j))
                            verified_clause_cov_pairs.append((qi_i, dst_j))
                        if lex_mask is not None and bool(lex_mask[qi_i]):
                            core_or_block_net_hit[qi_i, dst_j] = max(float(core_or_block_net_hit[qi_i, dst_j]), 1.0)
                            if (qi_i, dst_j) not in pos_lift_fast:
                                pos_lift_fast.add((qi_i, dst_j))
                                verified_pos_lift_pairs.append((qi_i, dst_j))

        # Run full public exclusion stratification + directed co-zoning propagation on a working pack copy
        # BEFORE computing `elig_s`, `geotopo14_clean`, and competitive `geo_prior24` columns (`0` Module 1/2/3 mask drift)
        gp_probe = np.zeros((nq, ns, 24), dtype=np.float32)
        gp_probe[:, :, 6] = same_pol_qs
        gp_probe[:, :, 9] = same_admin
        gp_probe[:, :, 11] = in_cited_loop
        gp_probe[:, :, 13] = dir_all_sat
        gp_probe[:, :, 20] = osm_corridor
        gp_probe[:, :, 21] = direct_net_hit
        gp_probe[:, :, 22] = core_or_block_net_hit

        pk_work = dict(pk)
        pk_work["exc_sets"] = list(pk["exc_sets"])
        pk_work["site_edges_list"] = list(pk["site_edges_list"])
        pk_strat = stratify_public_exclusions(
            pk_work,
            gp_probe,
            extra_cozone_pairs=set(cozone_pairs),
            verified_pos_lift_pairs=verified_pos_lift_pairs,
            verified_neg_exc_pairs=verified_neg_exc_pairs,
            verified_clause_cov_pairs=verified_clause_cov_pairs,
        )
        _enforce_same_admin_exclusions_inplace(pk_strat, same_admin)
        pub_edges_sorted = [
            (qi_e, sa_e, sb_e)
            for qi_e, sa_e, sb_e in sorted(public_site_edges)
            if int(sa_e) not in pk_strat["exc_sets"][int(qi_e)]
        ]
        extra_lifted_d = _apply_public_site_edges_inplace(pk_strat, pub_edges_sorted, verified_neg_exc_pairs)

        all_lifted_d = (
            _extract_all_softened_pair_indices(pk_strat)
            + list(verified_pos_lift_pairs)
            + extra_lifted_d
        )
        pk_for_elig = pk_strat
        if pk_hard_anc is not pk:
            pk_anc_work = dict(pk_hard_anc)
            pk_anc_work["exc_sets"] = list(pk_hard_anc["exc_sets"])
            pk_anc_work["site_edges_list"] = list(pk_hard_anc["site_edges_list"])
            pk_anc_strat = stratify_public_exclusions(
                pk_anc_work,
                gp_probe,
                extra_cozone_pairs=set(cozone_pairs),
                verified_pos_lift_pairs=verified_pos_lift_pairs,
                verified_neg_exc_pairs=verified_neg_exc_pairs,
                verified_clause_cov_pairs=verified_clause_cov_pairs,
            )
            _enforce_same_admin_exclusions_inplace(pk_anc_strat, same_admin)
            extra_lifted_anc = _apply_public_site_edges_inplace(pk_anc_strat, pub_edges_sorted, verified_neg_exc_pairs)
            all_lifted_d.extend(_extract_all_softened_pair_indices(pk_anc_strat))
            all_lifted_d.extend(extra_lifted_anc)
            pk_for_elig = pk_anc_strat

        elig_s = _compute_synchronized_elig_s(
            pk_for_elig,
            same_admin,
            neural_d=nd,
            lifted_pairs=all_lifted_d,
        )
        nd_elig = _build_neural_elig_view(nd, elig_s)
        pk_gt_view = {**pk_for_elig, "exc_sets": [() for _ in range(nq)]}
        geotopo14_clean = extract_geotopo14_features(geotopo_bundle, pk_gt_view, nd_elig, use_roads=True)

        elig_c = elig_s & valid_c[None, :]
        in_adm_c = ((same_admin > 0.5) | _build_explicit_keep_mask(pk_strat, nq, ns)) & valid_c[None, :]
        fallback_ec = np.where(in_adm_c.any(axis=1, keepdims=True), in_adm_c, valid_c[None, :])
        eff_elig_c = np.where(elig_c.any(axis=1, keepdims=True), elig_c, fallback_ec)

        dt_el = np.where(eff_elig_c, d_comb_qs, 1e7)
        de_el = np.where(eff_elig_c, d_euc_qs, 1e7)
        min_dt = np.minimum(np.min(dt_el, axis=1, keepdims=True), 50000.0)
        min_de = np.minimum(np.min(de_el, axis=1, keepdims=True), 50000.0)
        bw_t = np.maximum(float(REF_KERNEL_SCALE_M), min_dt)
        bw_e = np.maximum(float(REF_KERNEL_SCALE_M), min_de)
        kt = np.where(eff_elig_c, np.exp(-np.minimum((dt_el - min_dt) / bw_t, 50.0)), 0.0)
        ke = np.where(eff_elig_c, np.exp(-np.minimum((de_el - min_de) / bw_e, 50.0)), 0.0)
        huff_topo = kt / np.maximum(kt.sum(axis=1, keepdims=True), 1e-12)
        huff_euc = ke / np.maximum(ke.sum(axis=1, keepdims=True), 1e-12)
        huff_diff = huff_topo - huff_euc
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
        vor_m1 = np.where(eff_elig_c & (riv1_d < 5e6), (riv1_d - dt_el) / np.maximum(dt_el + riv1_d, 1.0), 0.0)
        vor_m2 = np.where(eff_elig_c & (riv2_d < 5e6), (riv2_d - dt_el) / np.maximum(dt_el + riv2_d, 1.0), 0.0)

        same_encl_adv = _rival_gap(same_comp_encl.astype(np.float64), eff_elig_c)
        det_el = np.where(eff_elig_c, detour, 1e7)
        ord_det = np.argsort(det_el, axis=1, kind="stable")
        d0 = np.take_along_axis(det_el, ord_det[:, 0:1], axis=1)
        d1 = np.take_along_axis(det_el, ord_det[:, 1:2], axis=1) if ns >= 2 else d0
        riv_det = np.where(s_ar == ord_det[:, 0:1], d1, d0)
        detour_adv = np.where(eff_elig_c & (riv_det < 5e6), np.tanh((riv_det - det_el) / float(REF_KERNEL_SCALE_M)), 0.0)

        dir_rival_gap = _rival_gap(dir_local_sat.astype(np.float64), elig_s)
        idf_sch_gap = _rival_gap(idf_sch_id.astype(np.float64), elig_s)
        idf_pol_gap = _rival_gap(idf_pol_pos.astype(np.float64), elig_s)

        partner_max_huff = np.zeros((nq, ns), dtype=np.float32)
        if cozone_pairs:
            huff_elig = np.where(elig_s, huff_topo, 0.0).astype(np.float32)
            for si in range(ns):
                partners = np.flatnonzero(cozone_compat[si] > 0.5)
                if len(partners) > 0:
                    partner_max_huff[:, si] = np.where(
                        elig_s[:, si], np.max(huff_elig[:, partners], axis=1), 0.0
                    )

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
                core_or_block_net_hit.astype(np.float32),
                partner_max_huff.astype(np.float32),
            ],
            axis=-1,
        ).astype(np.float32)

        n_anc_eff = _compute_effective_school_anchor_counts(pk, pk_hard_anc, pk_hard_anc, nd)
        ref_col_meta_d = _detect_hself_reference_columns_algebraic(pk, pk_hard_anc, nd, device)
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
            "public_site_edges": pub_edges_sorted,
            "verified_pos_lift_pairs": sorted(set((int(q), int(s)) for q, s in verified_pos_lift_pairs)),
            "verified_neg_exc_pairs": sorted(set((int(q), int(s)) for q, s in verified_neg_exc_pairs)),
            "verified_clause_cov_pairs": sorted(set((int(q), int(s)) for q, s in verified_clause_cov_pairs)),
            "d_eff_qr_g1": d_eff_qr.astype(np.float32),
            "ref_col_meta": ref_col_meta_d,
            "vocab_size": v_sz,
            "n_polygons": sum(1 for ps in s_polygons if ps),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }

    rel_pair_map: dict[int, int] = {}
    rel_scale_lists: dict[int, list[float]] = collections.defaultdict(list)
    for d in districts:
        d_pairs = bundles[d]["ref_col_meta"].get("rel_censor_pairs", ())
        d_scales = bundles[d]["ref_col_meta"].get("rel_censor_scales", ())
        for idx_p, (rc, sc) in enumerate(d_pairs):
            rc_i, sc_i = int(rc), int(sc)
            rel_pair_map[rc_i] = sc_i
            rel_scale_lists[rc_i].append(float(d_scales[idx_p]) if idx_p < len(d_scales) else 1.0)
    union_rel_pairs: list[list[int]] = []
    union_rel_scales: list[float] = []
    for rc in sorted(rel_pair_map):
        sc = rel_pair_map[rc]
        med_scale = round(float(np.median(rel_scale_lists[rc])), 6)
        ok_all_d = True
        for d in districts:
            hs_d = np.asarray(neural_u[d]["h_self"], dtype=np.float64)
            rel_d = hs_d[:, :, sc] - np.max(hs_d[:, :, sc], axis=1, keepdims=True)
            if float(np.max(np.abs(hs_d[:, :, rc] - med_scale * rel_d))) >= 1e-3 * max(1.0, abs(med_scale)):
                ok_all_d = False
                break
        if ok_all_d:
            union_rel_pairs.append([rc, sc])
            union_rel_scales.append(med_scale)
    rel_pair_targets = {rc for rc, _ in union_rel_pairs}

    union_rel = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["rel_ok_cols"]} - rel_pair_targets)
    union_censor_std = sorted(
        {c for d in districts for c in bundles[d]["ref_col_meta"]["censor_std_cols"]} - set(union_rel) - rel_pair_targets
    )
    nonspatial_any = {c for d in districts for c in bundles[d]["ref_col_meta"]["nonspatial_cols"]}
    if districts:
        part_all_dists = set.intersection(*(set(bundles[d]["ref_col_meta"]["part_cols"]) for d in districts))
    else:
        part_all_dists = set()
    part_any = sorted(part_all_dists - set(union_rel) - rel_pair_targets)
    af_only_any = {c for d in districts for c in bundles[d]["ref_col_meta"].get("af_only_cols", ())} - set(union_rel) - rel_pair_targets
    union_shrink_std = sorted(set(union_censor_std) - nonspatial_any)
    union_af_zero = sorted(((set(union_censor_std) | af_only_any) - set(part_any)) | rel_pair_targets)

    union_vote_renorm = sorted(
        ({c for d in districts for c in bundles[d]["ref_col_meta"].get("vote_renorm_cols", ())} & set(union_censor_std))
        - set(part_any)
    )
    union_comm_vote = sorted(
        {c for d in districts for c in bundles[d]["ref_col_meta"].get("comm_vote_cols", ())} & set(union_censor_std)
    )
    union_comm_flag = sorted(
        {c for d in districts for c in bundles[d]["ref_col_meta"].get("comm_flag_cols", ())} - set(union_rel) - rel_pair_targets
    )
    union_ref_k = sorted(
        {c for d in districts for c in bundles[d]["ref_col_meta"].get("ref_k_cols", ())} - set(union_rel) - rel_pair_targets
    )
    union_log_ref_k = sorted(
        {c for d in districts for c in bundles[d]["ref_col_meta"].get("log_ref_k_cols", ())} - set(union_rel) - rel_pair_targets
    )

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
        "af_zero_baselines": [0.0 for _ in union_af_zero],
        "af_part_cols": part_any,
        "rel_ok_cols": union_rel,
        "rel_censor_pairs": union_rel_pairs,
        "rel_censor_scales": union_rel_scales,
        "vote_renorm_cols": union_vote_renorm,
        "comm_vote_cols": union_comm_vote,
        "comm_flag_cols": union_comm_flag,
        "ref_k_cols": union_ref_k,
        "log_ref_k_cols": union_log_ref_k,
    }
    for d in districts:
        bundles[d]["ref_col_meta"] = {**unified_meta, "_elig_s": bundles[d]["elig_s"]}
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
    clean_meta = {
        k: v for k, v in bundles[first_d]["ref_col_meta"].items() if not str(k).startswith("_")
    }
    meta_path.write_text(json.dumps(clean_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sha_map["public_bundles/ref_col_meta.json"] = sha256_file(meta_path)

    for d, bnd in bundles.items():
        coz_arr = np.asarray(bnd["cozone_pairs"], dtype=np.int32).reshape(-1, 2)
        pub_edges_arr = np.asarray(bnd.get("public_site_edges", ()), dtype=np.int32).reshape(-1, 3)
        pos_lift_arr = np.asarray(bnd.get("verified_pos_lift_pairs", ()), dtype=np.int32).reshape(-1, 2)
        neg_exc_arr = np.asarray(bnd.get("verified_neg_exc_pairs", ()), dtype=np.int32).reshape(-1, 2)
        clause_cov_arr = np.asarray(bnd.get("verified_clause_cov_pairs", ()), dtype=np.int32).reshape(-1, 2)
        extra_gt_kwargs: dict[str, np.ndarray] = {}
        if "geotopo_bundle" in bnd and isinstance(bnd["geotopo_bundle"], dict):
            gb = bnd["geotopo_bundle"]
            nr_gb = int(gb.get("nr", 0))
            extra_gt_kwargs["gt_nr"] = np.array([nr_gb], dtype=np.int32)
            if nr_gb > 0 and "d1_dp_base" in gb:
                extra_gt_kwargs["gt_d1_dp_base"] = np.asarray(gb["d1_dp_base"], dtype=np.float32)
                extra_gt_kwargs["gt_d1_dt_base"] = np.asarray(gb["d1_dt_base"], dtype=np.float32)
                extra_gt_kwargs["gt_d1_gp_base"] = np.asarray(gb["d1_gp_base"], dtype=np.float32)
                extra_gt_kwargs["gt_d1_gt_base"] = np.asarray(gb["d1_gt_base"], dtype=np.float32)
                extra_gt_kwargs["gt_sc_r_best_base"] = np.asarray(gb["sc_r_best_base"], dtype=np.float32)
        elif "geotopo_partb_cache" in bnd and isinstance(bnd["geotopo_partb_cache"], dict):
            pb = bnd["geotopo_partb_cache"]
            nr_pb = int(pb.get("nr", 0))
            extra_gt_kwargs["gt_nr"] = np.array([nr_pb], dtype=np.int32)
            if nr_pb > 0 and "d1_dp_base" in pb:
                extra_gt_kwargs["gt_d1_dp_base"] = np.asarray(pb["d1_dp_base"], dtype=np.float32)
                extra_gt_kwargs["gt_d1_dt_base"] = np.asarray(pb["d1_dt_base"], dtype=np.float32)
                extra_gt_kwargs["gt_d1_gp_base"] = np.asarray(pb["d1_gp_base"], dtype=np.float32)
                extra_gt_kwargs["gt_d1_gt_base"] = np.asarray(pb["d1_gt_base"], dtype=np.float32)
                extra_gt_kwargs["gt_sc_r_best_base"] = np.asarray(pb["sc_r_best_base"], dtype=np.float32)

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
                public_site_edges=pub_edges_arr,
                verified_pos_lift_pairs=pos_lift_arr,
                verified_neg_exc_pairs=neg_exc_arr,
                verified_clause_cov_pairs=clause_cov_arr,
                vocab_size=np.array([int(bnd["vocab_size"])], dtype=np.int32),
                n_polygons=np.array([int(bnd["n_polygons"])], dtype=np.int32),
                **extra_gt_kwargs,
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
            pub_edges_list = (
                [(int(q), int(a), int(b)) for q, a, b in z["public_site_edges"].tolist()]
                if "public_site_edges" in z
                else []
            )
            pos_lift_list = (
                [(int(a), int(b)) for a, b in z["verified_pos_lift_pairs"].tolist()]
                if "verified_pos_lift_pairs" in z
                else None
            )
            neg_exc_list = (
                [(int(a), int(b)) for a, b in z["verified_neg_exc_pairs"].tolist()]
                if "verified_neg_exc_pairs" in z
                else None
            )
            clause_cov_list = (
                [(int(a), int(b)) for a, b in z["verified_clause_cov_pairs"].tolist()]
                if "verified_clause_cov_pairs" in z
                else None
            )
            elig_d = z["elig_s"].astype(bool)
            partb_cache: dict[str, Any] | None = None
            if "gt_nr" in z:
                nr_z = int(z["gt_nr"][0])
                if nr_z == 0:
                    partb_cache = {"nr": 0}
                elif "gt_d1_dp_base" in z:
                    partb_cache = {
                        "nr": nr_z,
                        "d1_dp_base": z["gt_d1_dp_base"].astype(np.float32),
                        "d1_dt_base": z["gt_d1_dt_base"].astype(np.float32),
                        "d1_gp_base": z["gt_d1_gp_base"].astype(np.float32),
                        "d1_gt_base": z["gt_d1_gt_base"].astype(np.float32),
                        "sc_r_best_base": z["gt_sc_r_best_base"].astype(np.float32),
                    }
            bnd_d: dict[str, Any] = {
                "district": d,
                "geo_prior24": z["geo_prior24"].astype(np.float32),
                "geotopo14_clean": z["geotopo14_clean"].astype(np.float32),
                "elig_s": elig_d,
                "m_reach": z["m_reach"].astype(np.float32),
                "n_anc_eff": z["n_anc_eff"].astype(np.float32),
                "cozone_pairs": coz_list,
                "public_site_edges": pub_edges_list,
                "verified_pos_lift_pairs": pos_lift_list,
                "verified_neg_exc_pairs": neg_exc_list,
                "verified_clause_cov_pairs": clause_cov_list,
                "ref_col_meta": {**ref_col_meta, "_elig_s": elig_d},
                "vocab_size": int(z["vocab_size"][0]),
                "n_polygons": int(z["n_polygons"][0]),
            }
            if partb_cache is not None:
                bnd_d["geotopo_partb_cache"] = partb_cache
            bundles[d] = bnd_d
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
            bst.predict(dm, iteration_range=(0, int(best_it)), output_margin=True).reshape(nq_d, ns_d) - PACE_PRIOR_SHIFT
        ).astype(np.float32)
        del dm

    vh_pred: dict[str, np.ndarray] | None = None
    if va_hole_map is not None:
        vh_pred = {}
        for sd in sources:
            nv_d, ns_d, nf_d = va_hole_map[sd].shape
            dm = xgb.DMatrix(va_hole_map[sd].reshape(-1, nf_d), nthread=PACE_XGB_NTHREAD)
            vh_pred[sd] = (
                bst.predict(dm, iteration_range=(0, int(best_it)), output_margin=True).reshape(nv_d, ns_d) - PACE_PRIOR_SHIFT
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
                bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(n_v, s_v) - PACE_PRIOR_SHIFT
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
    include_hole: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    all_ds = [*sources, target]
    full_x: dict[str, np.ndarray] = {}
    full_at: dict[str, np.ndarray] = {}
    for d in all_ds:
        if precomputed_base is not None and d in precomputed_base:
            xb, at = precomputed_base[d]
        else:
            ft = build_gpu_task(neural_u[d], np.arange(len(packs_h[d]["coords"])), device)
            xb, at = extract_sync_ref_competitive_features(
                ft,
                bundles_by_d[d]["ref_col_meta"],
                device,
                elig_mask=bundles_by_d[d]["elig_s"],
            )
            del ft
        if use_geoprior_and_geotopo:
            xb = np.concatenate([xb, bundles_by_d[d]["geo_prior24"], bundles_by_d[d]["geotopo14_clean"]], axis=-1)
        full_x[d] = xb
        full_at[d] = at

    if not include_hole:
        return full_x, full_at, None

    va_tasks = {
        sd: build_gpu_task(neural_u[sd], src_sup[sd]["va_idx"], device, scope_mask=src_sup[sd]["scope_mask"])
        for sd in sources
    }
    va_hole_x: dict[str, np.ndarray] = {}
    for sd in sources:
        va_idx = src_sup[sd]["va_idx"]
        xh = extract_spatial_hole_ref_features(
            va_tasks[sd],
            bundles_by_d[sd]["ref_col_meta"],
            device,
            elig_mask=bundles_by_d[sd]["elig_s"][va_idx],
        )
        if use_geoprior_and_geotopo:
            gt_h = bundles_by_d[sd]["geotopo14_clean"][va_idx].copy()
            gt_h[:, :, 8:] = 0.0
            xh = np.concatenate([xh, bundles_by_d[sd]["geo_prior24"][va_idx], gt_h], axis=-1)
        va_hole_x[sd] = xh
    del va_tasks
    return full_x, full_at, va_hole_x


def _idx_array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.int64))
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def find_cross_district_overlap_rows(
    packs_h: dict[str, dict[str, Any]],
    source_district: str,
    held_out_districts: Sequence[str],
    radius_m: float = CROSS_DISTRICT_OVERLAP_RADIUS_M,
) -> np.ndarray:
    """Return sorted source row indices sharing a public estate group and <= `radius_m` with any held-out district.

    Uses strictly public `groups` and metric `coords` from `packs_h` (zero Gold or supervision reads).
    """
    if source_district not in packs_h:
        return np.zeros((0,), dtype=np.int64)
    pk_s = packs_h[source_district]
    groups_s = [str(g) for g in pk_s.get("groups", ())]
    coords_s = np.asarray(pk_s.get("coords", ()), dtype=np.float64)
    if not groups_s or coords_s.size == 0:
        return np.zeros((0,), dtype=np.int64)

    held_by_g: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    for hd in held_out_districts:
        if hd == source_district or hd not in packs_h:
            continue
        pk_h = packs_h[hd]
        groups_h = pk_h.get("groups", ())
        coords_h = np.asarray(pk_h.get("coords", ()), dtype=np.float64)
        if len(groups_h) == 0 or coords_h.size == 0:
            continue
        for qh, gh in enumerate(groups_h):
            held_by_g[str(gh)].append(coords_h[qh])

    if not held_by_g:
        return np.zeros((0,), dtype=np.int64)

    r2 = float(radius_m) ** 2
    drop_rows: list[int] = []
    for qs, gs in enumerate(groups_s):
        h_pts = held_by_g.get(gs)
        if not h_pts:
            continue
        cs = coords_s[qs]
        if any(float(np.sum((cs - ch) ** 2)) <= r2 for ch in h_pts):
            drop_rows.append(qs)
    return np.asarray(drop_rows, dtype=np.int64)


def purge_cross_district_source_supervision(
    src_sup: dict[str, dict[str, Any]],
    packs_h: dict[str, dict[str, Any]],
    held_out_districts: Sequence[str],
    *,
    radius_m: float = CROSS_DISTRICT_OVERLAP_RADIUS_M,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Return a purified copy of `src_sup` with cross-district same-estate rows removed from `tr_idx`/`va_idx`/`labels`/`bnd_pairs`."""
    purged_sup: dict[str, dict[str, Any]] = {}
    purged_map: dict[str, list[str]] = {}
    for sd, sup in src_sup.items():
        drop_rows = find_cross_district_overlap_rows(packs_h, sd, held_out_districts, radius_m=radius_m)
        if len(drop_rows) == 0:
            purged_sup[sd] = sup
            continue
        drop_set = set(int(x) for x in drop_rows.tolist())
        s2 = dict(sup)
        old_tr_idx = np.asarray(sup["tr_idx"], dtype=np.int64) if sup.get("tr_idx") is not None else None
        for key in ("tr_idx", "va_idx", "cal_idx"):
            if key in s2 and s2[key] is not None:
                arr = np.asarray(s2[key], dtype=np.int64)
                s2[key] = arr[~np.isin(arr, drop_rows)]
        if "labels" in s2 and s2["labels"] is not None:
            lbl = np.asarray(s2["labels"]).copy()
            lbl[drop_rows, :] = 0.0
            s2["labels"] = lbl
        if "bnd_pairs" in s2 and s2["bnd_pairs"] is not None:
            bp = np.asarray(s2["bnd_pairs"], dtype=np.int32)
            if bp.ndim == 2 and len(bp) > 0 and old_tr_idx is not None:
                old_to_new: dict[int, int] = {}
                new_pos = 0
                for old_pos, site_idx in enumerate(old_tr_idx.tolist()):
                    if int(site_idx) not in drop_set:
                        old_to_new[old_pos] = new_pos
                        new_pos += 1
                remapped = [
                    (old_to_new[int(a)], old_to_new[int(b)])
                    for a, b in bp
                    if int(a) in old_to_new and int(b) in old_to_new
                ]
                s2["bnd_pairs"] = (
                    np.asarray(remapped, dtype=np.int32)
                    if remapped
                    else np.zeros((0, 2), dtype=np.int32)
                )
        purged_sup[sd] = s2
        sids = packs_h[sd].get("site_ids", ())
        purged_map[sd] = [str(sids[r]) if r < len(sids) else str(r) for r in drop_rows.tolist()]
    return purged_sup, purged_map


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
    include_hole: bool = False,
) -> dict[str, Any]:
    all_ds = [*sources, target]
    branch_prefix = "sync_geo" if use_geoprior_and_geotopo else "sync_ref"
    tr_tasks = {
        sd: build_gpu_task(
            neural_u[sd],
            src_sup[sd]["tr_idx"],
            device,
            labels=src_sup[sd]["labels"],
            scope_mask=src_sup[sd]["scope_mask"],
            rk_or_ref_rows=src_sup[sd].get("rk_or_ref"),
        )
        for sd in sources
    }
    full_x, full_at, va_hole_x = _build_sync_eval_features(
        sources, target, packs_h, neural_u, bundles_by_d, src_sup, device,
        use_geoprior_and_geotopo=use_geoprior_and_geotopo,
        precomputed_base=precomputed_base,
        include_hole=include_hole,
    )

    clean_x_list, clean_y_list, clean_w_list = [], [], []
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        tr_idx = sup["tr_idx"]
        xb_tr_clean, _ = extract_sync_ref_competitive_features(
            tr_tasks[sd],
            bundles_by_d[sd]["ref_col_meta"],
            device,
            drop_mask_s=None,
            elig_mask=bundles_by_d[sd]["elig_s"][tr_idx],
        )
        if use_geoprior_and_geotopo:
            xb_tr_clean = np.concatenate(
                [xb_tr_clean, bundles_by_d[sd]["geo_prior24"][tr_idx], bundles_by_d[sd]["geotopo14_clean"][tr_idx]],
                axis=-1,
            )
        xc = xb_tr_clean[:, sm, :]
        yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
        clean_x_list.append(xc.reshape(-1, xc.shape[-1]))
        clean_y_list.append(yc)
        clean_w_list.append(np.where(yc > 0.5, PACE_POS_WEIGHT, 1.0).astype(np.float32))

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

            # Single synchronized school-dropout mask per (seed, district) shared 100% by xb_c and gt_c
            drop_mask_s = rng_s.random(s_len) < 0.30
            xb_c, _ = extract_sync_ref_competitive_features(
                tr_tasks[sd],
                bundles_by_d[sd]["ref_col_meta"],
                device,
                drop_mask_s=drop_mask_s,
                elig_mask=bundles_by_d[sd]["elig_s"][tr_idx],
            )
            if use_geoprior_and_geotopo:
                gt_c = _recompute_geotopo14_with_dropout(
                    bundles_by_d[sd],
                    packs_h[sd],
                    neural_u[sd],
                    drop_mask_s,
                )[tr_idx]
                xb_c = np.concatenate([xb_c, bundles_by_d[sd]["geo_prior24"][tr_idx], gt_c], axis=-1)

            x_sc = xb_c[:, sm, :]
            yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
            x_rows.append(x_sc.reshape(-1, x_sc.shape[-1]))
            y_rows.append(yc)
            w_rows.append(np.where(yc > 0.5, PACE_POS_WEIGHT, 1.0).astype(np.float32))

        ubj_p = (ckpt_fold_dir / f"{branch_prefix}_seed{int(seed)}.ubj") if ckpt_fold_dir is not None else None
        fp, vh, smeta = _train_and_predict_xgb_seed(
            seed, x_rows, y_rows, w_rows, sources, all_ds, packs_h, src_sup,
            full_x, va_hole_x, (120, 180, 240, 280, 320),
            save_ubj_path=ubj_p,
        )
        seed_metas.append(smeta)
        for d in all_ds:
            full_lgs_seeds[d].append(fp[d])
        if vh is not None:
            for sd in sources:
                vh_lgs_seeds[sd].append(vh[sd])
        del x_rows, y_rows, w_rows

    del tr_tasks, full_x, va_hole_x
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    flg = {d: np.mean(full_lgs_seeds[d], axis=0).astype(np.float32) for d in all_ds}
    vlg = (
        {sd: np.mean(vh_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources}
        if include_hole
        else None
    )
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
    include_hole: bool = False,
) -> dict[str, Any]:
    if xgb is None:
        raise ImportError("PACE-Zone tree scorer requires `xgboost` (`pip install -e .`).")
    all_ds = [*sources, target]
    full_x, full_at, va_hole_x = _build_sync_eval_features(
        sources, target, packs_h, neural_u, bundles_by_d, src_sup, device,
        use_geoprior_and_geotopo=use_geoprior_and_geotopo,
        precomputed_base=precomputed_base,
        include_hole=include_hole,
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
        for d in all_ds:
            full_lgs_seeds[d].append(fp[d])
        if vh is not None:
            for sd in sources:
                vh_lgs_seeds[sd].append(vh[sd])
        del bst

    del full_x, va_hole_x
    gc.collect()
    flg = {d: np.mean(full_lgs_seeds[d], axis=0).astype(np.float32) for d in all_ds}
    vlg = (
        {sd: np.mean(vh_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources}
        if include_hole
        else None
    )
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
                neural_u[d],
                np.arange(nq_d),
                bundles_by_d[d]["ref_col_meta"],
                device,
                geo_prior_sub=bundles_by_d[d]["geo_prior24"],
                elig_sub=bundles_by_d[d]["elig_s"],
            )
            camp_geod8 = bundles_by_d[d]["geotopo14_clean"][:, :, :8]
            full_x[d] = np.concatenate([x_af, camp_geod8], axis=-1).astype(np.float32)

    xs, ys, ws = [], [], []
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        tr_idx = sup["tr_idx"]
        rk_rows = sup.get("rk_or_ref")
        if rk_rows is not None:
            x_af_tr = extract_anchor_free_competitive_features(
                neural_u[sd],
                tr_idx,
                bundles_by_d[sd]["ref_col_meta"],
                device,
                geo_prior_sub=bundles_by_d[sd]["geo_prior24"][tr_idx],
                elig_sub=bundles_by_d[sd]["elig_s"][tr_idx],
                rk_or_ref_rows=rk_rows,
            )
            xc_full = np.concatenate([x_af_tr, bundles_by_d[sd]["geotopo14_clean"][tr_idx, :, :8]], axis=-1).astype(np.float32)
        else:
            xc_full = full_x[sd][tr_idx]
        xc = xc_full[:, sm, :]
        yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
        xs.append(xc.reshape(-1, xc.shape[-1]))
        ys.append(yc)
        ws.append(np.where(yc > 0.5, PACE_POS_WEIGHT, 1.0).astype(np.float32))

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
                neural_u[d],
                np.arange(nq_d),
                bundles_by_d[d]["ref_col_meta"],
                device,
                geo_prior_sub=bundles_by_d[d]["geo_prior24"],
                elig_sub=bundles_by_d[d]["elig_s"],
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
            (bst.predict(dm, iteration_range=(0, int(smeta["best_iteration"])), output_margin=True).reshape(nq_d, ns_d) - PACE_PRIOR_SHIFT).astype(np.float32)
        )
        del bst
    del dm
    return np.mean(preds, axis=0).astype(np.float32)


def _log1pexp_f64(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return np.where(xc > 15.0, xc, np.log1p(np.exp(xc)))


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def _masked_row_logsumexp(mat: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    has_any = np.any(mask, axis=1, keepdims=True)
    m_mat = np.where(mask, mat, -1e9)
    mx = np.where(has_any, np.max(m_mat, axis=1, keepdims=True), 0.0)
    ex = np.where(mask & has_any, np.exp(np.clip(m_mat - mx, -50.0, 0.0)), 0.0)
    s_ex = np.sum(ex, axis=1, keepdims=True)
    lse = np.where(has_any & (s_ex > 1e-30), mx + np.log(np.maximum(s_ex, 1e-30)), -1e9)
    probs = np.divide(ex, s_ex, out=np.zeros_like(ex), where=(s_ex > 1e-30))
    return lse, probs


def _set_nce_and_bce_loss_grad(
    lg: np.ndarray,
    y: np.ndarray,
    elig_scope: np.ndarray,
    row_w: np.ndarray,
    *,
    w_nce: float = 0.0,
    pos_weight: float = PACE_POS_WEIGHT,
) -> tuple[float, np.ndarray]:
    """Vectorized weighted BCE (+ optional Multi-Positive SoftCE when `w_nce > 0`) loss & exact gradient wrt `lg`."""
    mask_f = elig_scope.astype(np.float64)
    p = _sigmoid_f64(lg)
    w_elem = np.where(y > 0.5, pos_weight, 1.0) * mask_f
    bce_elem = np.where(y > 0.5, _log1pexp_f64(-lg), _log1pexp_f64(lg)) * w_elem
    row_bce = bce_elem.sum(axis=1) / 4.5
    grad_bce = (p - y) * w_elem * (row_w[:, None] / 4.5)
    if w_nce <= 0.0:
        return float(np.sum(row_w * row_bce)), grad_bce

    pos_mask = (y > 0.5) & elig_scope
    neg_mask = (y <= 0.5) & elig_scope
    pos_sum = pos_mask.sum(axis=1, keepdims=True).astype(np.float64)
    has_pos_neg = (pos_sum[:, 0] > 0.5) & np.any(neg_mask, axis=1)

    lse_neg, p_neg = _masked_row_logsumexp(lg, neg_mask)
    diff = np.clip(lse_neg - lg, -40.0, 40.0)
    neg_log_p_nc = _log1pexp_f64(diff)
    tgt = np.where(pos_mask, 1.0 / np.maximum(pos_sum, 1.0), 0.0)
    row_nce = np.where(has_pos_neg, (tgt * neg_log_p_nc).sum(axis=1), 0.0)

    in_clip = (lse_neg - lg > -40.0) & (lse_neg - lg < 40.0)
    sig_diff = np.where(in_clip, _sigmoid_f64(diff), 0.0)
    active_w = np.where(has_pos_neg, row_w * w_nce, 0.0)[:, None]
    g_pos = -active_w * tgt * sig_diff
    sum_sig_t = np.sum(tgt * sig_diff, axis=1, keepdims=True)
    g_neg = active_w * sum_sig_t * p_neg

    total_loss = float(np.sum(row_w * (row_bce + w_nce * row_nce)))
    total_grad = grad_bce + g_pos + g_neg
    return total_loss, total_grad


def compute_source_loso_oof_margins(
    seed: int | Sequence[int],
    sources: list[str],
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    n_seeds: int = 3,
    precomputed_base: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    precomputed_af: dict[str, np.ndarray] | None = None,
    loso_cache: dict[Any, Any] | None = None,
    include_sync_ref: bool = False,
    include_af: bool | None = None,
    include_hole: bool = False,
    held_out_outer: Sequence[str] = (),
) -> dict[str, dict[str, np.ndarray]]:
    """Compute cross-district 3-seed ensemble Leave-One-Source-Out OOF margins strictly within `sources`.

    Defaults to Pure Single-Tree mode (`include_af=False` unless `precomputed_af` is passed,
    `include_sync_ref=False`, `include_hole=False`, `n_seeds=3`), aligning `oof_lg` scale and
    ensemble variance with the 3-seed test-time `sync_geo` boosters without training `af_geo`.
    """
    if xgb is None:
        raise ImportError("PACE-Zone tree scorer requires `xgboost` (`pip install -e .`).")
    if len(sources) < 2:
        raise ValueError(f"Expected at least 2 source districts for LOSO cross-fitting, got {sources}")

    do_af = (precomputed_af is not None) if include_af is None else bool(include_af)
    if isinstance(seed, (list, tuple, np.ndarray)):
        seed_list = [int(s) for s in seed]
    else:
        seed_list = [int(seed) + k for k in range(max(1, int(n_seeds)))]
    if not seed_list:
        raise ValueError("`compute_source_loso_oof_margins` requires at least one seed.")
    cache = loso_cache if loso_cache is not None else {}

    clean_ref: dict[str, np.ndarray] = {}
    clean_geo: dict[str, np.ndarray] = {}
    clean_af: dict[str, np.ndarray] = {}
    tr_clean_ref: dict[str, np.ndarray] = {}
    tr_clean_geo: dict[str, np.ndarray] = {}
    tr_clean_af: dict[str, np.ndarray] = {}
    hole_ref: dict[str, np.ndarray] = {}
    hole_geo: dict[str, np.ndarray] = {}
    cens_ref_by_seed: dict[int, dict[str, np.ndarray]] = {si: {} for si in seed_list}
    cens_geo_by_seed: dict[int, dict[str, np.ndarray]] = {si: {} for si in seed_list}

    for sd in sources:
        nq_d = len(packs_h[sd]["coords"])
        if precomputed_base is not None and sd in precomputed_base:
            xb, _ = precomputed_base[sd]
        else:
            ft_b = build_gpu_task(neural_u[sd], np.arange(nq_d), device)
            xb, _ = extract_sync_ref_competitive_features(
                ft_b,
                bundles_by_d[sd]["ref_col_meta"],
                device,
                elig_mask=bundles_by_d[sd]["elig_s"],
            )
            del ft_b
        if include_sync_ref:
            clean_ref[sd] = xb
        clean_geo[sd] = np.concatenate([xb, bundles_by_d[sd]["geo_prior24"], bundles_by_d[sd]["geotopo14_clean"]], axis=-1)

        if do_af:
            if precomputed_af is not None and sd in precomputed_af:
                clean_af[sd] = precomputed_af[sd]
            else:
                x_af = extract_anchor_free_competitive_features(
                    neural_u[sd],
                    np.arange(nq_d),
                    bundles_by_d[sd]["ref_col_meta"],
                    device,
                    geo_prior_sub=bundles_by_d[sd]["geo_prior24"],
                    elig_sub=bundles_by_d[sd]["elig_s"],
                )
                clean_af[sd] = np.concatenate([x_af, bundles_by_d[sd]["geotopo14_clean"][:, :, :8]], axis=-1).astype(np.float32)

        tr_idx_sd = src_sup[sd]["tr_idx"]
        tr_sha_sd = _idx_array_sha256(tr_idx_sd)
        tck = ("tr_clean", sd, tr_sha_sd, bool(do_af))
        if tck not in cache:
            tr_idx = tr_idx_sd
            rk_rows = src_sup[sd].get("rk_or_ref")
            tr_tk_clean = build_gpu_task(
                neural_u[sd],
                tr_idx,
                device,
                labels=src_sup[sd]["labels"],
                scope_mask=src_sup[sd]["scope_mask"],
                rk_or_ref_rows=rk_rows,
            )
            xb_tr_c, _ = extract_sync_ref_competitive_features(
                tr_tk_clean,
                bundles_by_d[sd]["ref_col_meta"],
                device,
                drop_mask_s=None,
                elig_mask=bundles_by_d[sd]["elig_s"][tr_idx],
            )
            del tr_tk_clean
            xg_tr_c = np.concatenate(
                [xb_tr_c, bundles_by_d[sd]["geo_prior24"][tr_idx], bundles_by_d[sd]["geotopo14_clean"][tr_idx]],
                axis=-1,
            )
            xaf_tr_full: np.ndarray | None = None
            if do_af:
                if rk_rows is not None:
                    xaf_tr_c = extract_anchor_free_competitive_features(
                        neural_u[sd],
                        tr_idx,
                        bundles_by_d[sd]["ref_col_meta"],
                        device,
                        geo_prior_sub=bundles_by_d[sd]["geo_prior24"][tr_idx],
                        elig_sub=bundles_by_d[sd]["elig_s"][tr_idx],
                        rk_or_ref_rows=rk_rows,
                    )
                    xaf_tr_full = np.concatenate(
                        [xaf_tr_c, bundles_by_d[sd]["geotopo14_clean"][tr_idx, :, :8]],
                        axis=-1,
                    ).astype(np.float32)
                else:
                    xaf_tr_full = clean_af[sd][tr_idx]
            cache[tck] = (xb_tr_c, xg_tr_c, xaf_tr_full)
        xb_tr_cached, xg_tr_cached, xaf_tr_cached = cache[tck]
        if include_sync_ref:
            tr_clean_ref[sd] = xb_tr_cached
        tr_clean_geo[sd] = xg_tr_cached
        if do_af and xaf_tr_cached is not None:
            tr_clean_af[sd] = xaf_tr_cached

        if include_hole:
            hk = ("hole_x", sd)
            if hk not in cache:
                ft_h = build_gpu_task(neural_u[sd], np.arange(nq_d), device, scope_mask=src_sup[sd]["scope_mask"])
                xh = extract_spatial_hole_ref_features(
                    ft_h,
                    bundles_by_d[sd]["ref_col_meta"],
                    device,
                    elig_mask=bundles_by_d[sd]["elig_s"],
                )
                del ft_h
                gt_h = bundles_by_d[sd]["geotopo14_clean"].copy()
                gt_h[:, :, 8:] = 0.0
                cache[hk] = (xh, np.concatenate([xh, bundles_by_d[sd]["geo_prior24"], gt_h], axis=-1))
            xh_cached, xh_geo_cached = cache[hk]
            if include_sync_ref:
                hole_ref[sd] = xh_cached
            hole_geo[sd] = xh_geo_cached

        for seed_i in seed_list:
            ck = ("cens_tr", sd, tr_sha_sd, seed_i)
            if ck not in cache:
                tr_idx = tr_idx_sd
                tr_tk = build_gpu_task(
                    neural_u[sd],
                    tr_idx,
                    device,
                    labels=src_sup[sd]["labels"],
                    scope_mask=src_sup[sd]["scope_mask"],
                    rk_or_ref_rows=src_sup[sd].get("rk_or_ref"),
                )
                rng_s = np.random.default_rng(seed_i + 303)
                drop_mask_s = rng_s.random(int(xb.shape[1])) < 0.30
                xb_c, _ = extract_sync_ref_competitive_features(
                    tr_tk,
                    bundles_by_d[sd]["ref_col_meta"],
                    device,
                    drop_mask_s=drop_mask_s,
                    elig_mask=bundles_by_d[sd]["elig_s"][tr_idx],
                )
                del tr_tk
                gt_c = _recompute_geotopo14_with_dropout(
                    bundles_by_d[sd],
                    packs_h[sd],
                    neural_u[sd],
                    drop_mask_s,
                )[tr_idx]
                cache[ck] = (xb_c, np.concatenate([xb_c, bundles_by_d[sd]["geo_prior24"][tr_idx], gt_c], axis=-1))
            xc_cached, xc_geo_cached = cache[ck]
            if include_sync_ref:
                cens_ref_by_seed[seed_i][sd] = xc_cached
            cens_geo_by_seed[seed_i][sd] = xc_geo_cached

    def _fit_or_get_sub_ubj(
        branch_name: str,
        train_ds: list[str],
        sub_sup_map: dict[str, dict[str, Any]],
        eval_clean_map: dict[str, np.ndarray],
        tr_clean_map: dict[str, np.ndarray],
        cens_map: dict[str, np.ndarray] | None,
        it_grid: tuple[int, ...],
        seed_i: int,
    ) -> tuple[bytes, int]:
        sup_sig = tuple(
            (sd, _idx_array_sha256(sub_sup_map[sd]["tr_idx"]), _idx_array_sha256(sub_sup_map[sd]["va_idx"]))
            for sd in sorted(train_ds)
        )
        bk = ("pair_bst", branch_name, sup_sig, seed_i)
        if bk in cache:
            return cache[bk]

        x_rows, y_rows, w_rows = [], [], []
        for sd in train_ds:
            sup = sub_sup_map[sd]
            sm = sup["scope_mask"]
            tr_idx = sup["tr_idx"]
            base_tr_idx = src_sup[sd]["tr_idx"]
            keep_tr = np.isin(base_tr_idx, tr_idx) if len(tr_idx) != len(base_tr_idx) else slice(None)
            xc = tr_clean_map[sd][keep_tr][:, sm, :]
            yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
            wy = np.where(yc > 0.5, PACE_POS_WEIGHT, 1.0).astype(np.float32)
            x_rows.append(xc.reshape(-1, xc.shape[-1]))
            y_rows.append(yc)
            w_rows.append(wy)
        if cens_map is not None:
            for sd in train_ds:
                sup = sub_sup_map[sd]
                sm = sup["scope_mask"]
                tr_idx = sup["tr_idx"]
                base_tr_idx = src_sup[sd]["tr_idx"]
                keep_tr = np.isin(base_tr_idx, tr_idx) if len(tr_idx) != len(base_tr_idx) else slice(None)
                x_sc = cens_map[sd][keep_tr][:, sm, :]
                yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
                wy = np.where(yc > 0.5, PACE_POS_WEIGHT, 1.0).astype(np.float32)
                x_rows.append(x_sc.reshape(-1, x_sc.shape[-1]))
                y_rows.append(yc)
                w_rows.append(wy)

        dtr = xgb.DMatrix(
            np.concatenate(x_rows, axis=0),
            label=np.concatenate(y_rows, axis=0),
            weight=np.concatenate(w_rows, axis=0),
            nthread=PACE_XGB_NTHREAD,
        )
        del x_rows, y_rows, w_rows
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
                "seed": seed_i,
                "nthread": PACE_XGB_NTHREAD,
            },
            dtr,
            num_boost_round=320,
        )
        del dtr

        va_dmats = {
            sd: xgb.DMatrix(
                eval_clean_map[sd][sub_sup_map[sd]["va_idx"]].reshape(-1, eval_clean_map[sd].shape[-1]),
                nthread=PACE_XGB_NTHREAD,
            )
            for sd in train_ds
        }
        best_it, best_key = 320, None
        for it in it_grid:
            cur_va = {
                sd: (
                    bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(
                        len(sub_sup_map[sd]["va_idx"]), eval_clean_map[sd].shape[1]
                    )
                    - PACE_PRIOR_SHIFT
                ).astype(np.float32)
                for sd in train_ds
            }
            jv, prv = quick_val_jaccard(train_ds, packs_h, sub_sup_map, cur_va)
            rk = (round(jv, 6), round(prv, 6), -it)
            if best_key is None or rk > best_key:
                best_key, best_it = rk, it
        del va_dmats
        ubj_bytes = bytes(bst.save_raw("ubj"))
        del bst
        cache[bk] = (ubj_bytes, int(best_it))
        return ubj_bytes, int(best_it)

    def _pred_hold(ubj_bytes: bytes, best_it: int, x3d: np.ndarray) -> np.ndarray:
        nq_h, ns_h, nf_h = x3d.shape
        dm = xgb.DMatrix(x3d.reshape(-1, nf_h), nthread=PACE_XGB_NTHREAD)
        bst_u = xgb.Booster({"nthread": PACE_XGB_NTHREAD})
        bst_u.load_model(bytearray(ubj_bytes))
        out_m = (
            bst_u.predict(dm, iteration_range=(0, int(best_it)), output_margin=True).reshape(nq_h, ns_h) - PACE_PRIOR_SHIFT
        ).astype(np.float32)
        del bst_u, dm
        return out_m

    oof_ref: dict[str, np.ndarray] = {}
    oof_hole_ref: dict[str, np.ndarray] = {}
    oof_geo: dict[str, np.ndarray] = {}
    oof_hole_geo: dict[str, np.ndarray] = {}
    oof_af: dict[str, np.ndarray] = {}

    for s_hold in sources:
        sub_srcs = [s for s in sources if s != s_hold]
        sub_sup_map, _ = purge_cross_district_source_supervision(
            {s: src_sup[s] for s in sub_srcs},
            packs_h,
            [*held_out_outer, s_hold],
        )
        preds_ref_s: list[np.ndarray] = []
        preds_hole_ref_s: list[np.ndarray] = []
        preds_geo_s: list[np.ndarray] = []
        preds_hole_geo_s: list[np.ndarray] = []
        preds_af_s: list[np.ndarray] = []

        for seed_i in seed_list:
            if include_sync_ref:
                ubj_r, it_r = _fit_or_get_sub_ubj(
                    "sync_ref",
                    sub_srcs,
                    sub_sup_map,
                    clean_ref,
                    tr_clean_ref,
                    cens_ref_by_seed[seed_i],
                    (120, 180, 240, 280, 320),
                    seed_i,
                )
                preds_ref_s.append(_pred_hold(ubj_r, it_r, clean_ref[s_hold]))
                if include_hole:
                    preds_hole_ref_s.append(_pred_hold(ubj_r, it_r, hole_ref[s_hold]))

            ubj_g, it_g = _fit_or_get_sub_ubj(
                "sync_geo",
                sub_srcs,
                sub_sup_map,
                clean_geo,
                tr_clean_geo,
                cens_geo_by_seed[seed_i],
                (120, 180, 240, 280, 320),
                seed_i,
            )
            preds_geo_s.append(_pred_hold(ubj_g, it_g, clean_geo[s_hold]))
            if include_hole:
                preds_hole_geo_s.append(_pred_hold(ubj_g, it_g, hole_geo[s_hold]))

            if do_af:
                ubj_a, it_a = _fit_or_get_sub_ubj(
                    "af_geo",
                    sub_srcs,
                    sub_sup_map,
                    clean_af,
                    tr_clean_af,
                    None,
                    (100, 160, 220, 270, 320),
                    seed_i,
                )
                preds_af_s.append(_pred_hold(ubj_a, it_a, clean_af[s_hold]))

        if include_sync_ref:
            oof_ref[s_hold] = np.mean(preds_ref_s, axis=0).astype(np.float32)
            if include_hole:
                oof_hole_ref[s_hold] = np.mean(preds_hole_ref_s, axis=0).astype(np.float32)
        oof_geo[s_hold] = np.mean(preds_geo_s, axis=0).astype(np.float32)
        if include_hole:
            oof_hole_geo[s_hold] = np.mean(preds_hole_geo_s, axis=0).astype(np.float32)
        if do_af:
            oof_af[s_hold] = np.mean(preds_af_s, axis=0).astype(np.float32)

    gc.collect()
    out_oof: dict[str, dict[str, np.ndarray]] = {
        "oof_geo": oof_geo,
    }
    if do_af:
        out_oof["oof_af"] = oof_af
    if include_hole:
        out_oof["oof_hole_geo"] = oof_hole_geo
    if include_sync_ref:
        out_oof["oof_ref"] = oof_ref
        if include_hole:
            out_oof["oof_hole_ref"] = oof_hole_ref
    return out_oof


def fit_continuous_context_gate_lbfgs(
    sources: list[str],
    packs_h: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    ref_lg_by_sd: dict[str, np.ndarray] | None,
    geo_lg_by_sd: dict[str, np.ndarray],
    af_lg_by_sd: dict[str, np.ndarray],
    hole_ref_lg_by_sd: dict[str, np.ndarray] | None = None,
    hole_geo_lg_by_sd: dict[str, np.ndarray] | None = None,
    *,
    use_all_sup: bool = True,
    allow_candidate_gating: bool = False,
    hole_weight: float = 0.0,
    w_nce: float = 0.0,
    l2_reg: float = 0.15,
) -> dict[str, float]:
    """Learn continuous Minimal Pure 2-Tree reachability gate `tau0` (pure weighted BCE + L2,
    `hole_weight=0.0`, `w_nce=0.0`, zero `beta_geo`) via bounded `L-BFGS-B` with exact analytic gradients.
    """
    is_pure_2tree = ref_lg_by_sd is None
    eff_hole_w = float(hole_weight) if hole_geo_lg_by_sd is not None else 0.0
    m_hole_bnd = math.exp(-(SPATIAL_HOLE_RADIUS_KM * 1000.0) / float(REF_KERNEL_SCALE_M))
    blocks: list[dict[str, Any]] = []
    tot_w = 0.0

    for sd in sources:
        sup = src_sup[sd]
        pk = packs_h[sd]
        bnd = bundles_by_d[sd]
        if use_all_sup:
            q_pool = np.sort(np.concatenate([sup["tr_idx"], sup["va_idx"]]))
            row_sel = q_pool
        else:
            q_pool = sup["va_idx"]
            row_sel = np.arange(len(q_pool), dtype=int) if geo_lg_by_sd[sd].shape[0] == len(q_pool) else q_pool

        rk = np.array([bool(r["rule_known"] and r["rule_school_ids"]) for r in pk["rule_records"]])
        keep_mask = np.array([
            (not rk[int(q)]) and bool(np.any(sup["labels"][int(q)] > 0.5))
            for q in q_pool
        ], dtype=bool)
        if not np.any(keep_mask):
            continue

        unk_q = q_pool[keep_mask].astype(int)
        unk_rows = row_sel[keep_mask].astype(int)
        g_cnt = collections.Counter(str(pk["groups"][int(q)]) for q in unk_q)
        rw = np.array([1.0 / g_cnt[str(pk["groups"][int(q)])] for q in unk_q], dtype=np.float64)
        tot_w += float(rw.sum()) * (1.0 + eff_hole_w)

        elig = bnd["elig_s"][unk_q] & sup["scope_mask"][None, :]
        if "_public_cozone_pairs" in pk or "ref_col_meta" not in bnd:
            for ri, q in enumerate(unk_q):
                for s_ex in pk["exc_sets"][int(q)]:
                    if 0 <= int(s_ex) < elig.shape[1]:
                        elig[ri, int(s_ex)] = False
        elig = np.where(elig.sum(axis=1, keepdims=True) < 1, sup["scope_mask"][None, :], elig)

        y_u = (sup["labels"][unk_q] > 0.5).astype(np.float64)
        m_nat = np.clip(bnd["m_reach"][unk_q].astype(np.float64), 0.0, 1e6)
        m_hol = np.minimum(m_nat, m_hole_bnd)
        af_sub = af_lg_by_sd[sd][unk_rows].astype(np.float64)

        blk_item: dict[str, Any] = {
            "y": y_u,
            "elig": elig,
            "rw": rw,
            "m_nat": m_nat,
            "m_hol": m_hol,
            "geo_nat": geo_lg_by_sd[sd][unk_rows].astype(np.float64),
            "af": af_sub,
            "geo_hol": (
                hole_geo_lg_by_sd[sd][unk_rows].astype(np.float64)
                if eff_hole_w > 0.0 and hole_geo_lg_by_sd is not None
                else None
            ),
        }
        if allow_candidate_gating or not is_pure_2tree:
            n_anc = np.maximum(bnd["n_anc_eff"].astype(np.float64), 0.0)
            el_af = bnd["elig_s"][unk_q].astype(bool).copy()
            in_dist = (bnd["geo_prior24"][unk_q, :, 9] > 0.5).copy()
            exc_list_pk = pk.get("exc_sets")
            if exc_list_pk is not None:
                ns_blk = in_dist.shape[1]
                for ri, q in enumerate(unk_q):
                    for s_ex in exc_list_pk[int(q)]:
                        if 0 <= int(s_ex) < ns_blk:
                            el_af[ri, int(s_ex)] = False
                            in_dist[ri, int(s_ex)] = False
            el_in = el_af & in_dist
            eff_elig_af = np.where(
                el_in.any(axis=1, keepdims=True),
                el_in,
                np.where(el_af.any(axis=1, keepdims=True), el_af, True),
            )
            eff_elig_af = eff_elig_af & sup["scope_mask"][None, :]
            eff_elig_af = np.where(eff_elig_af.any(axis=1, keepdims=True), eff_elig_af, elig)
            blk_item["n_anc"] = n_anc
            blk_item["in_dist"] = in_dist
            blk_item["w_af"] = _softmax_over_elig(af_sub, eff_elig_af, temp=CAND_SOFTMAX_TEMP)
        if not is_pure_2tree:
            assert ref_lg_by_sd is not None
            blk_item["ref_nat"] = ref_lg_by_sd[sd][unk_rows].astype(np.float64)
            blk_item["ref_hol"] = (
                hole_ref_lg_by_sd[sd][unk_rows].astype(np.float64)
                if eff_hole_w > 0.0 and hole_ref_lg_by_sd is not None
                else None
            )
        blocks.append(blk_item)

    if is_pure_2tree:
        if not blocks or tot_w <= 1e-9:
            return {
                "tau0": 0.08,
                "tau_s": 0.20 if allow_candidate_gating else 0.0,
            }

        if not allow_candidate_gating:
            # Exact 1-scalar Minimal Pure 2-Tree `tau0` reduction
            u0_1d = np.array([math.log(0.08)], dtype=np.float64)
            reg_w_1d = np.array([0.25], dtype=np.float64)
            bounds_1d = [(math.log(0.025), math.log(0.45))]

            def _pure_loss_grad_1d(
                tau0: float,
                m_vec: np.ndarray,
                elig: np.ndarray,
                y: np.ndarray,
                rw_eff: np.ndarray,
                l_geo: np.ndarray,
                l_af: np.ndarray,
            ) -> tuple[float, float]:
                ratio_m = m_vec / tau0
                exp_m = np.exp(-np.minimum(ratio_m, 60.0))
                psi_q = 1.0 - exp_m
                dpsi_du0 = np.where(ratio_m < 60.0, -ratio_m * exp_m, 0.0)
                lg = psi_q[:, None] * l_geo + (1.0 - psi_q[:, None]) * l_af
                loss_b, g_lg = _set_nce_and_bce_loss_grad(lg, y, elig, rw_eff, w_nce=w_nce)
                g_gate = np.sum(g_lg * (l_geo - l_af), axis=1)
                return loss_b, float(np.sum(g_gate * dpsi_du0))

            def obj_and_grad_1d(u: np.ndarray) -> tuple[float, np.ndarray]:
                diff = u - u0_1d
                val = 0.5 * l2_reg * float(np.sum(reg_w_1d * diff * diff))
                grad = l2_reg * reg_w_1d * diff
                tau0 = math.exp(float(u[0]))
                data_val, g_u0 = 0.0, 0.0
                for blk in blocks:
                    ln, du0_n = _pure_loss_grad_1d(
                        tau0, blk["m_nat"], blk["elig"], blk["y"], blk["rw"], blk["geo_nat"], blk["af"]
                    )
                    data_val += ln
                    g_u0 += du0_n
                    if eff_hole_w > 0.0 and blk["geo_hol"] is not None:
                        lh, du0_h = _pure_loss_grad_1d(
                            tau0, blk["m_hol"], blk["elig"], blk["y"], blk["rw"] * eff_hole_w, blk["geo_hol"], blk["af"]
                        )
                        data_val += lh
                        g_u0 += du0_h
                val += data_val / tot_w
                grad[0] += g_u0 / tot_w
                return val, grad

            res_1d = minimize(
                obj_and_grad_1d,
                u0_1d,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds_1d,
                options={"maxiter": 80, "ftol": 1e-10},
            )
            return {
                "tau0": round(float(math.exp(float(res_1d.x[0]))), 6),
                "tau_s": 0.0,
            }

        # Pure 2-Tree with optional `tau_s` candidate gating (no `beta_geo`)
        u0_2d = np.array([math.log(0.08), 0.25], dtype=np.float64)
        reg_w_2d = np.array([0.25, 0.15], dtype=np.float64)
        bounds_2d = [(math.log(0.025), math.log(0.45)), (1e-3, 0.60)]

        def _pure_loss_grad_2d(
            tau0: float,
            tau_s: float,
            m_vec: np.ndarray,
            n_anc: np.ndarray,
            in_dist: np.ndarray,
            w_af: np.ndarray,
            elig: np.ndarray,
            y: np.ndarray,
            rw_eff: np.ndarray,
            l_geo: np.ndarray,
            l_af: np.ndarray,
        ) -> tuple[float, float, float]:
            ratio_m = m_vec / tau0
            exp_m = np.exp(-np.minimum(ratio_m, 60.0))
            psi_q = 1.0 - exp_m
            dpsi_du0 = np.where(ratio_m < 60.0, -ratio_m * exp_m, 0.0)
            ratio_s = n_anc / tau_s
            exp_s = np.exp(-np.minimum(ratio_s, 60.0))
            phi_s = (1.0 - exp_s)[None, :]
            dphi_dts = np.where(ratio_s < 60.0, -(ratio_s / tau_s) * exp_s, 0.0)[None, :]
            phi_qs = np.where(in_dist, phi_s, 1.0)
            dphi_qs_dts = np.where(in_dist, dphi_dts, 0.0)
            c_q = np.sum(w_af * phi_qs, axis=1)
            dc_dts = np.sum(w_af * dphi_qs_dts, axis=1)
            gate_q = psi_q * c_q
            dgate_du0 = dpsi_du0 * c_q
            dgate_dts = psi_q * dc_dts
            lg = gate_q[:, None] * l_geo + (1.0 - gate_q[:, None]) * l_af
            loss_b, g_lg = _set_nce_and_bce_loss_grad(lg, y, elig, rw_eff, w_nce=w_nce)
            g_gate = np.sum(g_lg * (l_geo - l_af), axis=1)
            return loss_b, float(np.sum(g_gate * dgate_du0)), float(np.sum(g_gate * dgate_dts))

        def obj_and_grad_2d(u: np.ndarray) -> tuple[float, np.ndarray]:
            diff = u - u0_2d
            val = 0.5 * l2_reg * float(np.sum(reg_w_2d * diff * diff))
            grad = l2_reg * reg_w_2d * diff
            tau0 = math.exp(float(u[0]))
            tau_s = float(u[1])
            data_val, g_u0, g_ts = 0.0, 0.0, 0.0
            for blk in blocks:
                ln, du0_n, dts_n = _pure_loss_grad_2d(
                    tau0, tau_s, blk["m_nat"], blk["n_anc"], blk["in_dist"], blk["w_af"],
                    blk["elig"], blk["y"], blk["rw"], blk["geo_nat"], blk["af"],
                )
                data_val += ln
                g_u0 += du0_n
                g_ts += dts_n
                if eff_hole_w > 0.0 and blk["geo_hol"] is not None:
                    lh, du0_h, dts_h = _pure_loss_grad_2d(
                        tau0, tau_s, blk["m_hol"], blk["n_anc"], blk["in_dist"], blk["w_af"],
                        blk["elig"], blk["y"], blk["rw"] * eff_hole_w, blk["geo_hol"], blk["af"],
                    )
                    data_val += lh
                    g_u0 += du0_h
                    g_ts += dts_h
            val += data_val / tot_w
            grad[0] += g_u0 / tot_w
            grad[1] += g_ts / tot_w
            return val, grad

        res_2d = minimize(
            obj_and_grad_2d,
            u0_2d,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds_2d,
            options={"maxiter": 80, "ftol": 1e-10},
        )
        return {
            "tau0": round(float(math.exp(float(res_2d.x[0]))), 6),
            "tau_s": round(float(res_2d.x[1]), 6),
        }

    if not blocks or tot_w <= 1e-9:
        return {
            "tau0": 0.08,
            "beta_geo": 0.55,
            "tau_s": 0.20 if allow_candidate_gating else 0.0,
        }

    u0 = np.array([math.log(0.08), 0.55, 0.25 if allow_candidate_gating else 0.0], dtype=np.float64)
    reg_w = np.array([0.25, 0.25, 0.15], dtype=np.float64)
    bounds = [
        (math.log(0.025), math.log(0.45)),
        (0.20, 1.0),
        (1e-3, 0.60) if allow_candidate_gating else (0.0, 0.0),
    ]

    def _block_loss_and_grad(
        tau0: float,
        beta: float,
        tau_s: float,
        m_vec: np.ndarray,
        n_anc: np.ndarray,
        in_dist: np.ndarray,
        w_af: np.ndarray,
        elig: np.ndarray,
        y: np.ndarray,
        rw_eff: np.ndarray,
        l_ref: np.ndarray,
        l_geo: np.ndarray,
        l_af: np.ndarray,
    ) -> tuple[float, float, float, float]:
        ratio_m = m_vec / tau0
        exp_m = np.exp(-np.minimum(ratio_m, 60.0))
        psi_q = 1.0 - exp_m
        dpsi_du0 = np.where(ratio_m < 60.0, -ratio_m * exp_m, 0.0)

        if allow_candidate_gating and tau_s > 0.0:
            ratio_s = n_anc / tau_s
            exp_s = np.exp(-np.minimum(ratio_s, 60.0))
            phi_s = (1.0 - exp_s)[None, :]
            dphi_dts = np.where(ratio_s < 60.0, -(ratio_s / tau_s) * exp_s, 0.0)[None, :]
            phi_qs = np.where(in_dist, phi_s, 1.0)
            dphi_qs_dts = np.where(in_dist, dphi_dts, 0.0)
            c_q = np.sum(w_af * phi_qs, axis=1)
            dc_dts = np.sum(w_af * dphi_qs_dts, axis=1)
            gate_q = psi_q * c_q
            dgate_du0 = dpsi_du0 * c_q
            dgate_dts = psi_q * dc_dts
        else:
            gate_q = psi_q
            dgate_du0 = dpsi_du0
            dgate_dts = np.zeros_like(psi_q)

        dense = (1.0 - beta) * l_ref + beta * l_geo
        lg = gate_q[:, None] * dense + (1.0 - gate_q[:, None]) * l_af
        loss_b, g_lg = _set_nce_and_bce_loss_grad(lg, y, elig, rw_eff, w_nce=w_nce)

        g_gate = np.sum(g_lg * (dense - l_af), axis=1)
        du0 = float(np.sum(g_gate * dgate_du0))
        dbeta = float(np.sum(g_lg * gate_q[:, None] * (l_geo - l_ref)))
        dts = float(np.sum(g_gate * dgate_dts)) if allow_candidate_gating else 0.0
        return loss_b, du0, dbeta, dts

    def obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        diff = u - u0
        val = 0.5 * l2_reg * float(np.sum(reg_w * diff * diff))
        grad = l2_reg * reg_w * diff

        tau0 = math.exp(float(u[0]))
        beta = float(u[1])
        tau_s = float(u[2]) if allow_candidate_gating else 0.0

        data_val = 0.0
        g_u0, g_beta, g_ts = 0.0, 0.0, 0.0
        for blk in blocks:
            ln, du0_n, db_n, dts_n = _block_loss_and_grad(
                tau0, beta, tau_s, blk["m_nat"], blk["n_anc"], blk["in_dist"], blk["w_af"],
                blk["elig"], blk["y"], blk["rw"], blk["ref_nat"], blk["geo_nat"], blk["af"],
            )
            data_val += ln
            g_u0 += du0_n
            g_beta += db_n
            g_ts += dts_n
            if eff_hole_w > 0.0 and blk["ref_hol"] is not None and blk["geo_hol"] is not None:
                lh, du0_h, db_h, dts_h = _block_loss_and_grad(
                    tau0, beta, tau_s, blk["m_hol"], blk["n_anc"], blk["in_dist"], blk["w_af"],
                    blk["elig"], blk["y"], blk["rw"] * eff_hole_w, blk["ref_hol"], blk["geo_hol"], blk["af"],
                )
                data_val += lh
                g_u0 += du0_h
                g_beta += db_h
                g_ts += dts_h

        val += data_val / tot_w
        grad[0] += g_u0 / tot_w
        grad[1] += g_beta / tot_w
        if allow_candidate_gating:
            grad[2] += g_ts / tot_w
        else:
            grad[2] = 0.0
        return val, grad

    res = minimize(obj_and_grad, u0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80, "ftol": 1e-10})
    uh = res.x
    return {
        "tau0": round(float(math.exp(float(uh[0]))), 6),
        "beta_geo": round(float(uh[1]), 6),
        "tau_s": round(float(uh[2]), 6) if allow_candidate_gating else 0.0,
    }


def calibrate_pace_scorer_on_sources(
    sources: list[str],
    target: str,
    tgt_queries: np.ndarray,
    packs_h: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    res_sync_ref_or_geo: dict[str, Any] | None = None,
    res_sync_geo: dict[str, Any] | None = None,
    res_af_geo: dict[str, Any] | None = None,
    *,
    res_sync_ref: dict[str, Any] | None = None,
    allow_candidate_gating: bool = False,
    enable_block_diffusion: bool = False,
    oof_margins: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Assemble Module-02 -> Module-03 calibrated margins on source districts.

    Default Pure Single-Tree path (`res_af_geo=None`, `res_sync_ref=None`):
      Passes the 3-seed synchronized school-censored `sync_geo` margins (`va_lg`, cross-source
      `oof_lg`, and held-out `tgt_lg`) directly to Module 03 with zero `af_geo`, zero `tau0`/`psi_q`
      gating, zero `beta_geo`, and `alpha_prop=0.0`.
    """
    _ = enable_block_diffusion
    if res_sync_geo is None and res_af_geo is None and res_sync_ref_or_geo is not None and res_sync_ref is None:
        # Pure Single-Tree 1-branch positional call: `(..., res_sync_geo, oof_margins=...)`
        eff_sync_ref = None
        eff_sync_geo = res_sync_ref_or_geo
        eff_af_geo = None
    elif res_af_geo is None and res_sync_ref_or_geo is not None and res_sync_geo is not None:
        # Legacy Pure 2-Tree 2-branch positional call: `(..., res_sync_geo, res_af_geo, ...)`
        eff_sync_ref = res_sync_ref
        eff_sync_geo = res_sync_ref_or_geo
        eff_af_geo = res_sync_geo
    else:
        eff_sync_ref = res_sync_ref if res_sync_ref is not None else res_sync_ref_or_geo
        eff_sync_geo = res_sync_geo
        eff_af_geo = res_af_geo

    if eff_sync_geo is None:
        raise ValueError("`calibrate_pace_scorer_on_sources` requires `res_sync_geo`.")

    all_ds = [*sources, target]

    if eff_sync_ref is None and eff_af_geo is None:
        # Pure Single-Tree `sync_geo` handoff: zero `af_geo`, zero `tau0`/`psi_q` gating
        psi_full = {d: np.ones(len(packs_h[d]["coords"]), dtype=np.float32) for d in all_ds}
        va_lg = {sd: eff_sync_geo["va_lg"][sd].astype(np.float32) for sd in sources}
        va_at: dict[str, np.ndarray | None] = {sd: None for sd in sources}
        oof_lg: dict[str, np.ndarray] | None = None
        if oof_margins is not None and "oof_geo" in oof_margins:
            oof_lg = {sd: oof_margins["oof_geo"][sd].astype(np.float32) for sd in sources}
        tgt_lg = eff_sync_geo["full_lg"][target][tgt_queries].astype(np.float32)
        return {
            "architecture": "pure_single_tree_sync_geo",
            "alpha_prop": 0.0,
            "psi_full": psi_full,
            "psi_va": {sd: psi_full[sd][src_sup[sd]["va_idx"]] for sd in sources},
            "psi_tgt": psi_full[target][tgt_queries],
            "va_lg": va_lg,
            "va_at": va_at,
            "oof_lg": oof_lg,
            "tgt_lg": tgt_lg,
            "tgt_at": None,
        }

    if eff_af_geo is None:
        raise ValueError("Legacy multi-branch mode in `calibrate_pace_scorer_on_sources` requires `res_af_geo`.")

    if eff_sync_ref is None:
        use_cand_gate = bool(allow_candidate_gating)
        if oof_margins is not None:
            gate_cfg = fit_continuous_context_gate_lbfgs(
                sources,
                packs_h,
                bundles_by_d,
                src_sup,
                None,
                oof_margins["oof_geo"],
                oof_margins["oof_af"],
                None,
                None,
                use_all_sup=True,
                allow_candidate_gating=use_cand_gate,
                hole_weight=0.0,
                w_nce=0.0,
            )
        else:
            gate_cfg = fit_continuous_context_gate_lbfgs(
                sources,
                packs_h,
                bundles_by_d,
                src_sup,
                None,
                eff_sync_geo["va_lg"],
                eff_af_geo["va_lg"],
                None,
                None,
                use_all_sup=False,
                allow_candidate_gating=use_cand_gate,
                hole_weight=0.0,
                w_nce=0.0,
            )

        best_tau0 = float(gate_cfg["tau0"])
        best_tau_s = float(gate_cfg.get("tau_s", 0.0)) if use_cand_gate else 0.0

        psi_full = {}
        psi_qs_full: dict[str, np.ndarray] = {}
        fused_full_raw: dict[str, np.ndarray] = {}
        for d in all_ds:
            p_cand_d, p_qs_d = compute_candidate_aware_psi(
                bundles_by_d[d]["m_reach"],
                best_tau0,
                eff_af_geo["full_lg"][d],
                bundles_by_d[d]["elig_s"],
                bundles_by_d[d]["n_anc_eff"],
                best_tau_s,
                same_admin=bundles_by_d[d]["geo_prior24"][:, :, 9],
                exc_sets=packs_h[d].get("exc_sets"),
            )
            psi_full[d] = p_cand_d
            psi_qs_full[d] = p_qs_d
            pd = p_cand_d[:, None]
            fused_full_raw[d] = (
                pd * eff_sync_geo["full_lg"][d] + (1.0 - pd) * eff_af_geo["full_lg"][d]
            ).astype(np.float32)

        va_lg = {}
        va_at = {}
        for sd in sources:
            va_idx = src_sup[sd]["va_idx"]
            p_va = np.clip(psi_full[sd][va_idx].astype(np.float64), 0.0, 1.0)[:, None]
            dense_va_nat = eff_sync_geo["va_lg"][sd].astype(np.float64)
            af_va = eff_af_geo["va_lg"][sd].astype(np.float64)
            va_lg[sd] = (p_va * dense_va_nat + (1.0 - p_va) * af_va).astype(np.float32)
            va_at[sd] = None

        oof_lg = None
        if oof_margins is not None:
            oof_lg = {}
            for sd in sources:
                if best_tau_s > 1e-6:
                    p_oof_vec, _ = compute_candidate_aware_psi(
                        bundles_by_d[sd]["m_reach"],
                        best_tau0,
                        oof_margins["oof_af"][sd],
                        bundles_by_d[sd]["elig_s"],
                        bundles_by_d[sd]["n_anc_eff"],
                        best_tau_s,
                        same_admin=bundles_by_d[sd]["geo_prior24"][:, :, 9],
                        exc_sets=packs_h[sd].get("exc_sets"),
                    )
                    p_oof_sd = np.clip(p_oof_vec.astype(np.float64), 0.0, 1.0)[:, None]
                else:
                    p_oof_sd = np.clip(psi_full[sd].astype(np.float64), 0.0, 1.0)[:, None]
                oof_lg[sd] = (
                    p_oof_sd * oof_margins["oof_geo"][sd].astype(np.float64)
                    + (1.0 - p_oof_sd) * oof_margins["oof_af"][sd].astype(np.float64)
                ).astype(np.float32)

        tgt_lg = fused_full_raw[target][tgt_queries]
        tgt_at = None

        return {
            "tau0": best_tau0,
            "tau_s": best_tau_s,
            "alpha_prop": 0.0,
            "psi_full": psi_full,
            "psi_qs_full": psi_qs_full,
            "psi_va": {sd: psi_full[sd][src_sup[sd]["va_idx"]] for sd in sources},
            "psi_tgt": psi_full[target][tgt_queries],
            "va_lg": va_lg,
            "va_at": va_at,
            "oof_lg": oof_lg,
            "tgt_lg": tgt_lg,
            "tgt_at": tgt_at,
        }

    # Legacy 3-branch path (when `eff_sync_ref` is explicitly provided)
    if oof_margins is not None and "oof_ref" in oof_margins and "oof_hole_ref" in oof_margins:
        gate_cfg = fit_continuous_context_gate_lbfgs(
            sources,
            packs_h,
            bundles_by_d,
            src_sup,
            oof_margins["oof_ref"],
            oof_margins["oof_geo"],
            oof_margins["oof_af"],
            oof_margins["oof_hole_ref"],
            oof_margins["oof_hole_geo"],
            use_all_sup=True,
            allow_candidate_gating=False,
        )
    else:
        gate_cfg = fit_continuous_context_gate_lbfgs(
            sources,
            packs_h,
            bundles_by_d,
            src_sup,
            eff_sync_ref["va_lg"],
            eff_sync_geo["va_lg"],
            eff_af_geo["va_lg"],
            eff_sync_ref["va_hole_lg"],
            eff_sync_geo["va_hole_lg"],
            use_all_sup=False,
            allow_candidate_gating=False,
        )

    best_tau0 = float(gate_cfg["tau0"])
    best_beta = float(gate_cfg["beta_geo"])
    best_tau_s = 0.0

    psi_full = {}
    psi_qs_full = {}
    fused_full_raw = {}
    for d in all_ds:
        p_cand_d, p_qs_d = compute_candidate_aware_psi(
            bundles_by_d[d]["m_reach"],
            best_tau0,
            eff_af_geo["full_lg"][d],
            bundles_by_d[d]["elig_s"],
            bundles_by_d[d]["n_anc_eff"],
            best_tau_s,
            same_admin=bundles_by_d[d]["geo_prior24"][:, :, 9],
        )
        psi_full[d] = p_cand_d
        psi_qs_full[d] = p_qs_d
        dense_d = (1.0 - best_beta) * eff_sync_ref["full_lg"][d] + best_beta * eff_sync_geo["full_lg"][d]
        pd = p_cand_d[:, None]
        fused_full_raw[d] = (pd * dense_d + (1.0 - pd) * eff_af_geo["full_lg"][d]).astype(np.float32)

    va_lg, va_at = {}, {}
    for sd in sources:
        va_idx = src_sup[sd]["va_idx"]
        p_va = np.clip(psi_full[sd][va_idx].astype(np.float64), 0.0, 1.0)[:, None]
        dense_va_nat = (1.0 - best_beta) * eff_sync_ref["va_lg"][sd].astype(np.float64) + best_beta * eff_sync_geo["va_lg"][sd].astype(np.float64)
        dense_va_hol = (1.0 - best_beta) * eff_sync_ref["va_hole_lg"][sd].astype(np.float64) + best_beta * eff_sync_geo["va_hole_lg"][sd].astype(np.float64)
        af_va = eff_af_geo["va_lg"][sd].astype(np.float64)
        lg_va_nat = p_va * dense_va_nat + (1.0 - p_va) * af_va
        lg_va_hol = p_va * dense_va_hol + (1.0 - p_va) * af_va
        w_hole_va = 1.0 - p_va
        va_lg[sd] = ((1.0 - w_hole_va) * lg_va_nat + w_hole_va * lg_va_hol).astype(np.float32)
        va_at[sd] = (eff_sync_ref["va_at"][sd] * p_va).astype(np.float32)

    oof_lg = None
    if oof_margins is not None and "oof_ref" in oof_margins:
        oof_lg = {}
        for sd in sources:
            p_oof_sd = np.clip(psi_full[sd].astype(np.float64), 0.0, 1.0)[:, None]
            dense_oof = (
                (1.0 - best_beta) * oof_margins["oof_ref"][sd].astype(np.float64)
                + best_beta * oof_margins["oof_geo"][sd].astype(np.float64)
            )
            oof_lg[sd] = (
                p_oof_sd * dense_oof + (1.0 - p_oof_sd) * oof_margins["oof_af"][sd].astype(np.float64)
            ).astype(np.float32)

    tgt_lg = fused_full_raw[target][tgt_queries]
    p_tgt = np.clip(psi_full[target][tgt_queries], 0.0, 1.0)[:, None]
    tgt_at = (eff_sync_ref["full_at"][target][tgt_queries] * p_tgt).astype(np.float32)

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
        "oof_lg": oof_lg,
        "tgt_lg": tgt_lg,
        "tgt_at": tgt_at,
    }


def build_void_pruned_pack_copy(u_pack: dict[str, Any], psi_vec: np.ndarray | None = None) -> dict[str, Any]:
    """Prune reference neighbors beyond the physical `3 * REF_KERNEL_SCALE_M` (`1800 m`) horizon (zero step cliff)."""
    _ = psi_vec
    u_pack.setdefault("_feas_cache", {})
    u_pack.setdefault("_obs_tuple_cache", {})
    u_pack.setdefault("_nb_cache", {})
    out = {k: v for k, v in u_pack.items() if not k.startswith("_")}
    out["_feas_cache"] = u_pack["_feas_cache"]
    out["_obs_tuple_cache"] = u_pack["_obs_tuple_cache"]
    if "_public_cozone_pairs" in u_pack:
        out["_public_cozone_pairs"] = u_pack["_public_cozone_pairs"]
    if "_public_directed_edges_by_q" in u_pack:
        out["_public_directed_edges_by_q"] = u_pack["_public_directed_edges_by_q"]

    xy = np.asarray(u_pack["coords"], dtype=np.float64)
    u_xy = np.asarray(u_pack["unit_xy"], dtype=np.float64)
    if len(u_xy) == 0:
        out["_nb_cache"] = u_pack["_nb_cache"]
        return out

    d_qu = cdist(xy, u_xy)
    far_mask = d_qu > VOID_REF_CUTOFF_EUC_M
    if not np.any(far_mask):
        out["_nb_cache"] = u_pack["_nb_cache"]
        return out

    uw_all = np.asarray(u_pack["unit_weights_all"], dtype=np.float32).copy()
    uw_all[far_mask] = 0.0
    out["unit_weights_all"] = uw_all

    if "unit_weights_by_k" in u_pack and u_pack["unit_weights_by_k"] is not None:
        new_by_k = {}
        for k_val, mat_k in u_pack["unit_weights_by_k"].items():
            mk = np.asarray(mat_k, dtype=np.float32).copy()
            mk[far_mask] = 0.0
            new_by_k[k_val] = mk
        out["unit_weights_by_k"] = new_by_k

    no_close = uw_all.sum(axis=1) <= 1e-6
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
    psi_target_full: np.ndarray | None = None,
    extra_cozone_pairs: Any = None,
) -> dict[str, Any]:
    """Build void-pruned, co-zoning-attached target pack for fast `--mode reload` decoding."""
    pruned = build_void_pruned_pack_copy(ph_target_pack, psi_target_full)
    return _prepare_pace_hard_pack_copy(pruned, extra_cozone_pairs)


def calibrate_pace_g1_decoder(
    g1_pair_or_ph: tuple[dict[str, dict], dict[str, dict]] | dict[str, dict],
    psi_full: dict[str, np.ndarray] | None,
    src_sup: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
    va_lg: dict[str, np.ndarray],
    va_at: dict[str, np.ndarray | None],
    *,
    extra_cozone_by_d: dict[str, Any] | None = None,
    oof_lg: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Streamlined Module-03 calibration on locked `hard` policy channel (`(1.0, 0.0)` two-tier anchor pool)."""
    ph_map = g1_pair_or_ph[1] if isinstance(g1_pair_or_ph, tuple) and len(g1_pair_or_ph) == 2 else g1_pair_or_ph
    pruned_ph = {
        d: build_void_pruned_pack_copy(ph_map[d], None if psi_full is None else psi_full.get(d))
        for d in ph_map
    }
    sup_attached = attach_source_val_preds(src_sup, sources, va_lg, va_at)
    if oof_lg is not None:
        for sd in sources:
            sup_sd = sup_attached[sd]
            cal_idx = np.sort(np.unique(np.concatenate([sup_sd["tr_idx"], sup_sd["va_idx"]]).astype(int)))
            sup_sd["cal_idx"] = cal_idx
            sup_sd["mean_lg"] = oof_lg[sd][cal_idx]
            sup_sd["mean_at"] = None
    return calibrate_pace_hard_decoder(
        pruned_ph,
        sup_attached,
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
