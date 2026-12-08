"""Clean Zero-Hardcoding Policy Clause, Road Boundary & Co-Zoning Parser (`policy_clause_parser.py`).

Eliminates Module-01 policy text parsing bugs across all cities with zero city-specific constants
and zero Gold access:
  1. `canonicalize_zh_numerals`: Normalizes uppercase/variant Chinese numerals (`壹->一`, `贰->二`, ...,
     `〇->零`), aligning estate/road homographs such as `天健壹平方英里` vs `天健一平方英里`.
  2. `split_positive_and_exclusion_clauses`: Balanced in-place parenthetical/bracket exclusion parser
     (`（不含...）`, `(不包含...)`, `【不含...】`, `（...除外）`, `（除...外）`, mixed `[...除外；含：...]`,
     and `慢城（包括一、二、三期，不含来座山）`) + comma/semicolon-granular `...除外` / `不属...` /
     inline `不含...` splitting without amputating downstream positive estates or directional clauses.
  3. `extract_policy_dividers_clean` & `extract_school_roads_dirs_and_polygons`: Colon-less prefix
     (`东至德雅路`, `北至永香路`), conjoined/unpunctuated suffix (`和顺路及龙柏路以南`, `赤新路以北曙光路以西`),
     and arrow/dash enclosure loop (`Road1→Road2→Road3以内/合围/范围内的`) compiler backed by
     `policy_road_resolver.py` alias/homonym resolution with zero city-specific river lists.
  4. `extract_public_cozoning_pairs`: Extracts explicit public co-zoning, dual-zone (`双学区`),
     shared-scope (`共享招生地段`), voluntary-choice (`可根据意愿选择`), and identical-scope school
     pairs into symmetric index pairs and an `(ns, ns)` compatibility matrix for Module 02 & Module 03.
"""
from __future__ import annotations

import collections
import csv
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from .policy_road_resolver import (
    CAMPUS_LOOP_TOL_M,
    LOCAL_NEIGHBOR_RADIUS_M,
    MAX_ROAD_SURFACE_OVERLAP,
    MIN_BLOCK_EROSION_M,
    MIN_ENCLOSED_AREA_M2,
    OPPOSITE_DIR,
    ROAD_SETBACK_TOL_M,
    ROAD_SURFACE_HALF_WIDTH_M,
    SPLIT_CONJ_RE,
    _try_close_open_chain_via_divider,
    build_polygon_from_ordered_sides,
    clean_road_candidates,
    compile_policy_branch,
    find_open_boundary_paths,
    find_valid_boundary_cycles,
    is_general_regional_branch,
    parse_directional_side_specs,
    preprocess_policy_branch,
    resolve_named_line,
)
from .audit_guard import _ALLOWED_CITIES, REPO_ROOT, read_json
from .spatial_barrier import (
    VALID_DIVIDER_SUFFIX,
    extract_policy_salient_dividers,
    recover_exact_campus_xy_from_pack,
)

_ZH_NUMERAL_TABLE = str.maketrans({
    "壹": "一",
    "贰": "二",
    "叁": "三",
    "肆": "四",
    "伍": "五",
    "陆": "六",
    "柒": "七",
    "捌": "八",
    "玖": "九",
    "拾": "十",
    "〇": "零",
})

_OPEN_TO_KIND = {"(": "paren", "（": "paren", "[": "sq", "【": "sq"}
_CLOSE_TO_KIND = {")": "paren", "）": "paren", "]": "sq", "】": "sq"}

_EXC_ANY_RE = re.compile(r"(?:不含|不包含|不包括|除外|不属|除[^，,；;。（）()\[\]【】]+?外)")
_EXC_START_RE = re.compile(r"^\s*(?:不含|不包含|不包括|不属)")
_EXC_CIRCUMFIX_RE = re.compile(r"^\s*除(.+?)外\s*$")
_EXC_END_RE = re.compile(r"(?:除外|(?<!之)以外)\s*$")
_POS_RESTART_RE = re.compile(r"(?:(?:^|[；;，,])\s*(?:含|包括|包含)(?!有))")
_INLINE_NOINC_RE = re.compile(r"(不含|不包含|不包括)")
_INLINE_CHU_WAI_RE = re.compile(r"除([^，,；;。（）()\[\]【】]+?)外(?:的|之)?")

_GENERIC_SCHOOL_ALIASES: frozenset[str] = frozenset({
    "小学", "学校", "中学", "实验小学", "实验学校", "中心小学", "中心学校",
    "第一小学", "第二小学", "第三小学", "第四小学", "第五小学",
    "第六小学", "第七小学", "第八小学", "第九小学", "第十小学",
    "外国语学校", "外国语小学", "附属小学", "附属学校", "九年一贯制学校",
    "小学部", "初中部", "本部", "东校区", "西校区", "南校区", "北校区",
})

_COZONE_PRED_RE = re.compile(
    r"(?:共享(?:区域|招生地段|学区|招生范围|片区)?|实行双学区|为双学区|共同学区|联合划片|联合招生|共同招生|随机派位学区"
    r"|可根据意愿选择|可自愿选择|可以选择到|可选择到|可选择报读|也可选择)"
)
_COZONE_SKIP_SENT_RE = re.compile(
    r"(?:非[\u4e00-\u9fa5]{0,4}户籍|借址|搬迁|调剂|第五类生源|原居民子女|原[\u4e00-\u9fa5]{1,14}(?:小学|学校)(?:的)?(?:招生|学区))"
)
_SCOPE_OVERLAY_RE = re.compile(
    r"(?:(?:^|[，,；;。：:、和与及为属含即\s])(?!原)[\u4e00-\u9fa5]{2,14}(?:小学|学校)(?:[、和与及](?!原)[\u4e00-\u9fa5]{2,14}(?:小学|学校))*的?(?:招生范围|招生地段|学区范围)"
    r"|(?:^|[1-9.、：:\s])(?!原)[\u4e00-\u9fa5]{2,10}(?:小学|学校)[^，,；;。]{1,14}区域内适龄儿童)"
)


def canonicalize_zh_numerals(s: str) -> str:
    """Canonicalize financial/variant Chinese numerals (`壹->一`, `贰->二`, ..., `〇->零`)."""
    if not s:
        return ""
    return str(s).translate(_ZH_NUMERAL_TABLE)


def _split_top_level(text: str, seps: str) -> list[str]:
    """Split `text` on any delimiter char in `seps` only at bracket nesting depth 0."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in _OPEN_TO_KIND:
            depth += 1
            buf.append(ch)
        elif ch in _CLOSE_TO_KIND:
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch in seps:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _is_exclusion_subclause(sub: str) -> bool:
    s = sub.strip()
    if not s:
        return False
    if _EXC_START_RE.search(s) or _EXC_END_RE.search(s) or _EXC_CIRCUMFIX_RE.match(s):
        return True
    if "不属" in s:
        return True
    return False


def _search_inline_noinc_top_level(text: str) -> re.Match[str] | None:
    """Find the first `不含|不包含|不包括` occurring at bracket nesting depth 0."""
    depth_at: list[int] = []
    depth = 0
    for ch in text:
        if ch in _OPEN_TO_KIND:
            depth += 1
        depth_at.append(depth)
        if ch in _CLOSE_TO_KIND:
            depth = max(0, depth - 1)
    for m in _INLINE_NOINC_RE.finditer(text):
        if depth_at[m.start()] == 0:
            return m
    return None


def _strip_inline_chu_wai_top_level(cs: str, neg_parts: list[str]) -> str:
    """Peel inline `除...外` exclusions at bracket nesting depth 0 while keeping surrounding positive text."""
    depth_at: list[int] = []
    depth = 0
    for ch in cs:
        if ch in _OPEN_TO_KIND:
            depth += 1
        depth_at.append(depth)
        if ch in _CLOSE_TO_KIND:
            depth = max(0, depth - 1)

    kept_spans: list[str] = []
    last = 0
    for m in _INLINE_CHU_WAI_RE.finditer(cs):
        if depth_at[m.start()] != 0:
            continue
        exc_body = m.group(1).strip()
        if not exc_body or exc_body in {"此", "此之", "外"}:
            continue
        kept_spans.append(cs[last : m.start()])
        neg_parts.append(f"除{exc_body}外")
        last = m.end()
    if last == 0:
        return cs
    kept_spans.append(cs[last:])
    return "".join(kept_spans).strip()


def _peel_bracket_exclusions(src: str, neg_parts: list[str]) -> str:
    """Recursively peel balanced bracket exclusions without tearing outer brackets on inner `（不含...）`."""
    outer_chars: list[str] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch not in _OPEN_TO_KIND:
            outer_chars.append(ch)
            i += 1
            continue

        # Scan balanced top-level bracket span (supporting mixed fullwidth/ASCII pairs like `（...)`)
        stack = [_OPEN_TO_KIND[ch]]
        j = i + 1
        while j < n and stack:
            cj = src[j]
            if cj in _OPEN_TO_KIND:
                stack.append(_OPEN_TO_KIND[cj])
            elif cj in _CLOSE_TO_KIND:
                kd = _CLOSE_TO_KIND[cj]
                if stack[-1] == kd:
                    stack.pop()
                elif kd in stack:
                    while stack and stack[-1] != kd:
                        stack.pop()
                    if stack:
                        stack.pop()
            j += 1

        if stack:
            outer_chars.append(ch)
            i += 1
            continue

        open_ch = src[i]
        close_ch = src[j - 1]
        inner = src[i + 1 : j - 1]
        inner_s = inner.strip()

        if not _EXC_ANY_RE.search(inner_s):
            outer_chars.append(src[i:j])
        elif (
            (_EXC_START_RE.search(inner_s) and not _POS_RESTART_RE.search(inner_s))
            or _EXC_CIRCUMFIX_RE.match(inner_s)
            or (_EXC_END_RE.search(inner_s) and not _POS_RESTART_RE.search(inner_s) and "；" not in inner_s and ";" not in inner_s)
        ):
            neg_parts.append(inner_s)
        else:
            # Mixed or nested bracket (e.g. `[...联兴街、格塘一巷（不含和兴街）；一村路以东]` or `慢城（包括一、二、三期，不含来座山）`)
            inner_peeled = _peel_bracket_exclusions(inner_s, neg_parts)
            kept_in_bracket: list[str] = []
            for m_seg in _split_top_level(inner_peeled, "；;"):
                sub_kept: list[str] = []
                for c_seg in _split_top_level(m_seg, "，,"):
                    cs = c_seg.strip()
                    if not cs:
                        continue
                    if _is_exclusion_subclause(cs):
                        neg_parts.append(cs)
                        continue
                    cs = _strip_inline_chu_wai_top_level(cs, neg_parts)
                    if not cs:
                        continue
                    m_in = _search_inline_noinc_top_level(cs)
                    if m_in:
                        left_p = cs[: m_in.start()].strip(" ，,、")
                        right_n = cs[m_in.start() :].strip()
                        if left_p:
                            sub_kept.append(left_p)
                        if right_n:
                            neg_parts.append(right_n)
                    else:
                        sub_kept.append(cs)
                if sub_kept:
                    kept_in_bracket.append("，".join(sub_kept))
            if kept_in_bracket:
                outer_chars.append(f"{open_ch}{'；'.join(kept_in_bracket)}{close_ch}")

        i = j
    return "".join(outer_chars)


def split_positive_and_exclusion_clauses(text: str) -> tuple[str, str]:
    """Split a policy text into `(pos_text, neg_text)` without amputating clauses after `（不含...）`."""
    if not text or not str(text).strip():
        return "", ""

    neg_parts: list[str] = []
    outer_str = _peel_bracket_exclusions(str(text), neg_parts)
    pos_clauses: list[str] = []

    for major in _split_top_level(outer_str, "；;。\n"):
        major_s = major.strip()
        if not major_s:
            continue
        pos_subs: list[str] = []
        for sub in _split_top_level(major_s, "，,"):
            cs = sub.strip()
            if not cs:
                continue
            if _EXC_START_RE.search(cs) or _EXC_END_RE.search(cs) or _EXC_CIRCUMFIX_RE.match(cs) or "不属" in cs:
                neg_parts.append(cs)
                continue
            cs = _strip_inline_chu_wai_top_level(cs, neg_parts)
            if not cs:
                continue
            m_in = _search_inline_noinc_top_level(cs)
            if m_in:
                left_p = cs[: m_in.start()].strip(" 、：:")
                right_n = cs[m_in.start() :].strip()
                if left_p:
                    pos_subs.append(left_p)
                if right_n:
                    neg_parts.append(right_n)
            else:
                pos_subs.append(cs)
        if pos_subs:
            joined_sub = "，".join(pos_subs)
            joined_sub = re.sub(r"[、，,]{2,}", lambda m: m.group(0)[-1], joined_sub)
            joined_sub = joined_sub.strip(" ，,、")
            if joined_sub:
                pos_clauses.append(joined_sub)

    pos_out = "；".join(pos_clauses)
    neg_out = "；".join(p.strip() for p in neg_parts if p and p.strip())
    return pos_out, neg_out


def extract_policy_dividers_clean(
    policy_texts: list[str],
    osm_names: set[str],
    alias_to_main: dict[str, set[str]] | None = None,
) -> dict[str, int]:
    """Count public policy boundary citations per OSM divider road/waterway/rail with zero city hardcoding."""
    if not osm_names or not policy_texts:
        return {}
    alias_to_main = alias_to_main or {}
    clean_osm = {
        nm for nm in osm_names
        if len(nm) >= 2 and nm.endswith(VALID_DIVIDER_SUFFIX) and nm not in {"街道", "道路", "路线"}
    }
    if not clean_osm:
        return {}

    counts = extract_policy_salient_dividers(policy_texts, clean_osm)

    def _credit(nm: str, inc: int = 1) -> None:
        if nm in clean_osm:
            counts[nm] = counts.get(nm, 0) + inc

    if alias_to_main:
        joined_blob = "\n".join(t for t in policy_texts if t)
        active_aliases = {al for al in alias_to_main if al in joined_blob}
        if active_aliases:
            alias_hits = extract_policy_salient_dividers(policy_texts, active_aliases)
            for al_nm in sorted(alias_hits):
                c_al = alias_hits[al_nm]
                for m_nm in sorted(alias_to_main[al_nm]):
                    if m_nm not in counts:
                        _credit(m_nm, c_al)

    sorted_clean_osm = sorted(clean_osm)
    for txt in policy_texts:
        if not txt:
            continue

        # Railway naming equivalence (`京广铁路 -> 京广线`, `广深铁路 -> 广深线`)
        for m_r in re.finditer(
            r"([\u4e00-\u9fa5]{2,6}?)(?:铁路|高铁)(?!(?:宿舍|小区|花园|新村|大院|社区|学校|小学|中学))",
            txt,
        ):
            stem = re.sub(r"^.*?(?:[东西南北][至起抵临达止]|[沿由自从及与和])", "", m_r.group(1))
            if len(stem) >= 2 and (stem + "铁路") not in clean_osm and (stem + "高铁") not in clean_osm:
                for nm in sorted_clean_osm:
                    if nm.startswith(stem) and nm.endswith("线"):
                        _credit(nm, 1)

        # Bidirectional road-type equivalence (`五一路 <-> 五一大道`, `福龙大道 <-> 福龙路`, `南坪快速路 <-> 南坪快速`)
        for m_t in re.finditer(
            r"([\u4e00-\u9fa5]{2,6}?)(大道|快速路|高架路|高速路|快速|高架|环线|路|街)"
            r"(?:延伸段|延长段|延长线|[东西南北中]段|[一二三四]段)?"
            r"(?:以[东西南北内]|[东西南北][侧面边岸]|为界|合围|围合|围成|以内|[—\-→、和与及])",
            txt,
        ):
            stem, suf = m_t.group(1), m_t.group(2)
            # Strip any leading directional preposition captured inside `stem` without amputating `五和`/`和平`
            stem_cand = re.sub(r"^.*?(?:[东西南北][至起抵临达止]|[沿由自从及与])", "", stem)
            if len(stem_cand) > 2 and stem_cand.startswith("和"):
                stem_cand = stem_cand[1:]
            stem = stem_cand
            if len(stem) < 2:
                continue
            full_nm = stem + suf
            if full_nm in clean_osm:
                continue
            alt_cands: list[str] = []
            if suf == "大道":
                alt_cands.extend([stem + "路", *[f"{stem}{d}路" for d in ("东", "西", "南", "北", "中")]])
            elif suf == "路":
                stem_nd = re.sub(r"[东西南北中]$", "", stem)
                alt_cands.extend([stem + "大道", stem + "街", stem_nd + "大道", stem_nd + "路"])
            elif suf == "街":
                alt_cands.append(stem + "路")
            elif suf in ("快速路", "高架路", "高速路"):
                alt_cands.append(stem + suf[:-1])
            elif suf in ("快速", "高架"):
                alt_cands.extend([stem + suf + "路", stem + "路", stem + "大道"])
            elif suf == "环线":
                alt_cands.extend([stem + "环", stem + "环路"])

            matched_alt = False
            for ac in alt_cands:
                if ac in clean_osm:
                    _credit(ac, 1)
                    matched_alt = True
            if not matched_alt and suf in ("大道", "路", "街") and not stem.endswith(("东", "西", "南", "北", "中")):
                splits = [f"{stem}{d}{suf}" for d in ("东", "西", "南", "北", "中", "一", "二", "三") if f"{stem}{d}{suf}" in clean_osm]
                if len(splits) >= 2:
                    for sp in splits:
                        _credit(sp, 1)

    return counts


def _resolve_road_key_in_geoms(
    raw_token: str,
    named_geoms: dict[str, shapely.Geometry],
    *,
    ways_by_name: dict[str, list[dict[str, Any]]] | None = None,
    campus_pt: Point | None = None,
    alias_to_main: dict[str, set[str]] | None = None,
) -> str | None:
    """Resolve a policy road phrase to a canonical key in `named_geoms` (populating union/alias keys when needed)."""
    cands, ext = clean_road_candidates(raw_token)
    if not cands:
        return None
    alias_to_main = alias_to_main or {}

    if ways_by_name is not None and campus_pt is not None:
        sub_ways = _select_candidate_ways(cands, ways_by_name, alias_to_main)
        if sub_ways:
            try:
                geom, info = resolve_named_line(cands, ext, sub_ways, campus_pt, alias_to_main)
                lbl = str(info["resolved"]).replace("+", "/")
                cx_tag = f"{int(round(campus_pt.x))}_{int(round(campus_pt.y))}"
                if "/" not in lbl and lbl in named_geoms and not ext:
                    # If OSM had distant homonymous segments merged into `named_geoms[lbl]`, prefer campus-local key
                    g_all = named_geoms[lbl]
                    if g_all.distance(campus_pt) + 1.0 < geom.distance(campus_pt) or geom.length >= 0.70 * g_all.length:
                        return lbl
                    local_lbl = f"{lbl}@{cx_tag}"
                    named_geoms[local_lbl] = geom
                    return local_lbl
                if ext:
                    key = f"{lbl}/延长线@{cx_tag}"
                    named_geoms[key] = geom
                    return key
                parts_lbl = [p for p in lbl.split("/") if p]
                if len(parts_lbl) >= 2 and all(p in named_geoms for p in parts_lbl):
                    g_union_all = shapely.unary_union([named_geoms[p] for p in parts_lbl])
                    if g_union_all.distance(campus_pt) + 1.0 < geom.distance(campus_pt) or geom.length >= 0.70 * g_union_all.length:
                        named_geoms.setdefault(lbl, g_union_all)
                        return lbl
                    local_lbl = f"{lbl}@{cx_tag}"
                    named_geoms[local_lbl] = geom
                    return local_lbl
                named_geoms.setdefault(lbl, geom)
                return lbl
            except ValueError:
                pass

    # Geometry-dict fallback (when `ways` is omitted or campus is outside `max_campus_dist_m`)
    atomic_keys = [k for k in named_geoms if "/" not in k and "@" not in k]
    atomic_set = set(atomic_keys)
    for opt in cands:
        if opt in atomic_set:
            return opt
        if opt in alias_to_main:
            hits = sorted(m for m in alias_to_main[opt] if m in atomic_set)
            if hits:
                key = "/".join(hits)
                if key not in named_geoms:
                    named_geoms[key] = shapely.unary_union([named_geoms[h] for h in hits])
                return key
        m_sec = re.match(r"^(.+?)(?:东段|西段|南段|北段|中段|一段|二段|三段)$", opt)
        if m_sec and m_sec.group(1) in atomic_set:
            return m_sec.group(1)

        m_ring_pat = re.match(r"^([一二三四五]环)(?:线|路)?$", opt)
        if m_ring_pat:
            rk = m_ring_pat.group(1)
            ring_cands = (
                {f"{d}{rk}" for d in ("东", "西", "南", "北")}
                | {f"{d}{rk}路" for d in ("东", "西", "南", "北")}
                | {rk, f"{rk}路", f"{rk}线"}
            )
            r_hits = sorted(k for k in ring_cands if k in atomic_set)
            if r_hits:
                key = "/".join(r_hits)
                if key not in named_geoms:
                    named_geoms[key] = shapely.unary_union([named_geoms[h] for h in r_hits])
                return key

        for suf in ("大道", "路", "街", "道"):
            if opt.endswith(suf) and len(opt) >= len(suf) + 2:
                st = opt[: -len(suf)]
                if not st.endswith(("东", "西", "南", "北", "中")):
                    t_hits = sorted(
                        f"{st}{d}{suf}" for d in ("东", "西", "南", "北", "中", "一", "二", "三")
                        if f"{st}{d}{suf}" in atomic_set
                    )
                    if len(t_hits) >= 2 or (len(t_hits) == 1 and t_hits[0].endswith(("一路", "二路"))):
                        key = "/".join(t_hits)
                        if key not in named_geoms:
                            named_geoms[key] = shapely.unary_union([named_geoms[h] for h in t_hits])
                        return key
                break

        equiv: list[str] = []
        if opt.endswith("大道") and len(opt) >= 4:
            st = opt[:-2]
            equiv.extend([st + "路", *[f"{st}{d}路" for d in ("东", "西", "南", "北", "中")]])
        elif opt.endswith("路") and len(opt) >= 3:
            st = opt[:-1]
            st_nd = re.sub(r"[东西南北中]$", "", st)
            equiv.extend([st + "大道", st + "街", st_nd + "路", st_nd + "大道"])
        elif opt.endswith("街") and len(opt) >= 3:
            equiv.append(opt[:-1] + "路")
        elif opt.endswith(("高架", "快速", "高速")):
            equiv.extend([opt + "路", opt[:-2] + "路", opt[:-2] + "大道"])
        elif opt.endswith(("快速路", "高速路", "高架路")):
            equiv.append(opt[:-1])
        elif opt.endswith("环线"):
            equiv.extend([opt[:-1], opt[:-1] + "路"])

        eq_hits = [e for e in equiv if e in atomic_set]
        if eq_hits:
            key = "/".join(sorted(set(eq_hits)))
            if key not in named_geoms:
                named_geoms[key] = shapely.unary_union([named_geoms[h] for h in sorted(set(eq_hits))])
            return key

        m_rail = re.match(r"^(.+?)(?:铁路|高铁)$", opt)
        if m_rail:
            rs = m_rail.group(1)
            rl_hits = sorted(k for k in atomic_keys if "/" not in k and k.startswith(rs) and k.endswith("线"))
            if rl_hits:
                key = "/".join(rl_hits)
                if key not in named_geoms:
                    named_geoms[key] = shapely.unary_union([named_geoms[h] for h in rl_hits])
                return key

        suf_hits = [k for k in atomic_keys if k.endswith(opt)]
        if suf_hits:
            if campus_pt is not None:
                return min(suf_hits, key=lambda k: float(named_geoms[k].distance(campus_pt)))
            if len(suf_hits) == 1:
                return suf_hits[0]

    return None


def _compile_extended_branch_polygon(
    branch_text: str,
    ways: list[dict[str, Any]],
    campus_xy: np.ndarray,
    alias_to_main: dict[str, set[str]] | None = None,
    *,
    divider_ways: list[dict[str, Any]] | None = None,
) -> Polygon | None:
    """Compile a policy branch into a validated `Polygon`, extending `compile_policy_branch` to 12+ side & `范围内的` loops."""
    if not is_general_regional_branch(branch_text):
        return None
    eff_div_ways = divider_ways if divider_ways is not None else ways
    try:
        poly, info = compile_policy_branch(
            branch_text, ways, campus_xy, alias_to_main, divider_ways=eff_div_ways
        )
        if info.get("campus_inside", False) or poly.buffer(CAMPUS_LOOP_TOL_M).covers(Point(campus_xy)):
            return poly
    except ValueError:
        pass

    campus = Point(campus_xy)
    cleaned, _ = preprocess_policy_branch(branch_text)
    cleaned = re.split(r"(?:主要楼盘|包括|包含|含以下)[:：]", cleaned)[0]

    # Extended ordered perimeter (>10 sides)
    side_specs, _, _ = parse_directional_side_specs(branch_text)
    has_ordered = ("→" in cleaned) or bool(re.search(r"以[东西南北]\s*(?:—|--)", cleaned))
    if has_ordered and len(side_specs) > 10:
        resolved_sides = []
        ok = True
        for sub_cands, dr in side_specs:
            geoms_s, metas_s = [], []
            for cands, ext in sub_cands:
                try:
                    g, info = resolve_named_line(cands, ext, ways, campus, alias_to_main)
                    geoms_s.append(g)
                    metas_s.append({**info, "direction": dr})
                except ValueError:
                    pass
            if not geoms_s:
                ok = False
                break
            u_g = shapely.unary_union(geoms_s) if len(geoms_s) > 1 else geoms_s[0]
            resolved_sides.append((u_g, metas_s, dr))
        if ok and len(resolved_sides) >= 4:
            try:
                poly, info = build_polygon_from_ordered_sides(resolved_sides, campus)
                if info.get("campus_inside", False) or poly.buffer(CAMPUS_LOOP_TOL_M).covers(campus):
                    return poly
            except ValueError:
                pass
            closed_ext = _try_close_open_chain_via_divider(
                resolved_sides, eff_div_ways, campus, allow_major=True
            )
            if closed_ext is not None:
                return closed_ext[0]

    # Extended arrow/dash loop ending in `范围内的` / `以内` / `合围` / `围成`
    m_loop = re.search(
        r"([^。；;\n：:]{6,180}?)(?:围成区域|围成的区域|围合区域|围合范围内|围合的|合围区域|合围范围|合围|以内区域|以内范围|以内|范围内的)",
        cleaned,
    )
    if m_loop and (("→" in m_loop.group(1)) or ("--" in m_loop.group(1)) or ("围" in m_loop.group(0))):
        loop_phrase = m_loop.group(1).strip()
        loop_phrase = re.sub(r"^.*?(?:社区|村)[^。；;\n]*?及", "", loop_phrase).strip()
        loop_phrase = re.sub(r"^(?:\d+[.、]|由)", "", loop_phrase).strip()
        is_arrow = ("→" in loop_phrase) or ("--" in loop_phrase)
        parts = [p.strip() for p in re.split(r"(?:→|--|—|-|、|，|,|以及|及|和|与)+", loop_phrase) if p.strip()]
        loop_sides = []
        for p in parts:
            cands, ext = clean_road_candidates(p)
            if not cands:
                continue
            try:
                g, info = resolve_named_line(cands, ext, ways, campus, alias_to_main)
                loop_sides.append((g, [{**info, "direction": None}], None))
            except ValueError:
                if cands[0].endswith(("桥", "江口", "路口", "桥头")) or cands[0].endswith("段"):
                    continue
                loop_sides = []
                break
        if 3 <= len(loop_sides) <= 14:
            orders = [loop_sides] if is_arrow else find_valid_boundary_cycles(loop_sides)
            for cand_order in orders:
                try:
                    poly, info = build_polygon_from_ordered_sides(cand_order, campus)
                    if info.get("campus_inside", False) or poly.buffer(CAMPUS_LOOP_TOL_M).covers(campus):
                        return poly
                except ValueError:
                    continue
            open_orders_l = [loop_sides] if is_arrow else find_open_boundary_paths(loop_sides)
            for op_l in open_orders_l[:4]:
                closed_l = _try_close_open_chain_via_divider(
                    op_l, eff_div_ways, campus, allow_major=bool(is_arrow and len(loop_sides) >= 5)
                )
                if closed_l is not None:
                    return closed_l[0]

    return None


_NAMED_WAYS_CACHE: dict[int, tuple[int, dict[str, list[dict[str, Any]]]]] = {}
_DIVIDER_WAYS_CACHE: dict[int, tuple[int, list[dict[str, Any]], np.ndarray]] = {}
_STEM_STRIP_RE = re.compile(
    r"(?:延伸段|延长段|延长线|东段|西段|南段|北段|中段|一段|二段|三段)?$"
)
_COMPOUND_TYPE_STRIP_RE = re.compile(
    r"(?:大道|快速路|高速路|高架路|快速|高速|高架|环线|环路|东路|西路|南路|北路|中路|一路|二路|三路|路|街|道|铁路|高铁)$"
)
_TYPE_STRIP_RE = re.compile(
    r"(?:大道|快速路|高速路|高架路|快速|高速|高架|环线|环路|路|街|道|铁路|高铁)$"
)


def _get_ways_by_name(ways: list[dict[str, Any]] | None) -> dict[str, list[dict[str, Any]]] | None:
    """Group non-tunnel named `ways` by `name` once per `ways` list instance (`500x` faster `resolve_named_line`)."""
    if ways is None:
        return None
    key = id(ways)
    cached = _NAMED_WAYS_CACHE.get(key)
    if cached is not None and cached[0] == len(ways):
        return cached[1]
    by_nm: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for w in ways:
        if bool(w.get("tunnel", False)):
            continue
        nm = str(w.get("name") or "").strip()
        if nm and len(w.get("xy", ())) >= 2:
            by_nm[nm].append(w)
    res = dict(by_nm)
    if len(_NAMED_WAYS_CACHE) > 8:
        _NAMED_WAYS_CACHE.clear()
    _NAMED_WAYS_CACHE[key] = (len(ways), res)
    return res


def _get_local_divider_ways(
    ways: list[dict[str, Any]] | None,
    campus_xy: np.ndarray,
    radius_m: float = 6000.0,
) -> list[dict[str, Any]]:
    """Return non-tunnel `river`/`rail`/`major` ways within `radius_m` bbox of `campus_xy`."""
    if ways is None:
        return []
    key = id(ways)
    cached = _DIVIDER_WAYS_CACHE.get(key)
    if cached is None or cached[0] != len(ways):
        div_list: list[dict[str, Any]] = []
        bboxes: list[tuple[float, float, float, float]] = []
        for w in ways:
            if bool(w.get("tunnel", False)):
                continue
            cls = str(w.get("cls") or "")
            if cls not in ("river", "rail", "major"):
                continue
            nm = str(w.get("name") or "").strip()
            xy_w = w.get("xy", ())
            if not nm or len(xy_w) < 2:
                continue
            arr = np.asarray(xy_w, dtype=np.float64)
            div_list.append(w)
            bboxes.append((float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())))
        bbox_arr = np.asarray(bboxes, dtype=np.float64) if bboxes else np.zeros((0, 4), dtype=np.float64)
        if len(_DIVIDER_WAYS_CACHE) > 8:
            _DIVIDER_WAYS_CACHE.clear()
        cached = (len(ways), div_list, bbox_arr)
        _DIVIDER_WAYS_CACHE[key] = cached

    _, div_list, bbox_arr = cached
    if len(div_list) == 0:
        return []
    cx, cy = float(campus_xy[0]), float(campus_xy[1])
    r = float(radius_m)
    hit = np.flatnonzero(
        (bbox_arr[:, 0] <= cx + r)
        & (bbox_arr[:, 2] >= cx - r)
        & (bbox_arr[:, 1] <= cy + r)
        & (bbox_arr[:, 3] >= cy - r)
    )
    return [div_list[int(i)] for i in hit]


def _select_candidate_ways(
    cands: list[str],
    ways_by_name: dict[str, list[dict[str, Any]]],
    alias_to_main: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Select the exact subset of `ways` whose names can match `cands` under any rule of `resolve_named_line`."""
    alias_to_main = alias_to_main or {}
    substrings: set[str] = set()
    exact_targets: set[str] = set()
    for opt in cands:
        if not opt:
            continue
        substrings.add(opt)
        exact_targets.update(alias_to_main.get(opt, ()))
        for m_rg in re.finditer(r"[一二三四五]环", opt):
            substrings.add(m_rg.group(0))
        base = _STEM_STRIP_RE.sub("", opt).strip()
        if len(base) >= 2:
            substrings.add(base)
        stem = _COMPOUND_TYPE_STRIP_RE.sub("", base).strip()
        if len(stem) < 2:
            stem = _TYPE_STRIP_RE.sub("", base).strip()
        if len(stem) >= 2:
            substrings.add(stem)

    out: list[dict[str, Any]] = []
    for nm, wlist in ways_by_name.items():
        if nm in exact_targets or any(sub in nm for sub in substrings):
            out.extend(wlist)
    return out


def _road_distinct_stem(rkey: str) -> str:
    """Normalize a resolved road key to a canonical trunk stem for distinct-road counting."""
    base = rkey.split("@", 1)[0].strip()
    parts = [p for p in base.split("/") if p and p != "延长线"]
    first = parts[0] if parts else base
    s = _STEM_STRIP_RE.sub("", first).strip()
    s_no_type = _TYPE_STRIP_RE.sub("", s).strip()
    if len(s_no_type) >= 2:
        if len(s_no_type) >= 3 and s_no_type[-1] in "东西南北中":
            return s_no_type[:-1]
        return s_no_type
    return s


def _canonical_road_conflict_tokens(rkey: str, axis: int) -> set[str]:
    """Build canonical road tokens on `axis` so `车站北路` and `车站中/北/南路` share conflict keys
    without falsely colliding parallel corridors (`东二环` vs `西二环`, `建设一路` vs `建设二路`)."""
    base = rkey.split("@", 1)[0].strip()
    parts = [p for p in base.split("/") if p and p != "延长线"] or [base]
    longitudinal_dirs = "南北中" if int(axis) == 0 else "东西中"
    tokens: set[str] = set()
    for p in parts:
        p_clean = _STEM_STRIP_RE.sub("", p).strip()
        if not p_clean:
            continue
        tokens.add(p_clean)
        m_rd = re.match(r"^(.+?)(大道|路|街|道)$", p_clean)
        if m_rd and len(m_rd.group(1)) >= 2:
            st = m_rd.group(1)
            tokens.add(f"{st}#rd")
            if len(st) >= 3 and st[-1] in longitudinal_dirs:
                tokens.add(f"{st[:-1]}#rd")
    return tokens or {base}


def _extract_single_clause_roads_and_dirs(
    clause_text: str,
    work_geoms: dict[str, shapely.Geometry],
    *,
    ways_by_name: dict[str, list[dict[str, Any]]] | None = None,
    campus_pt: Point | None = None,
    alias_to_main: dict[str, set[str]] | None = None,
) -> tuple[set[str], list[tuple[str, int, int]], list[str]]:
    """Extract `(cited_set, dir_rules, raw_cands)` from one positive clause without cross-clause truncation."""
    cleaned_branch, _ = preprocess_policy_branch(clause_text)
    cleaned_head = re.split(r"(?:主要楼盘|包括|包含|含以下)[:：]", cleaned_branch)[0]
    if not cleaned_head.strip():
        return set(), [], []

    cited_set: set[str] = set()
    dir_rules: list[tuple[str, int, int]] = []
    seen_dir: set[tuple[str, int, int]] = set()
    raw_cands: list[str] = []

    def _add_dir(rkey: str, axis: int, sign: int) -> None:
        cited_set.add(rkey)
        tup = (rkey, int(axis), int(sign))
        if tup not in seen_dir:
            seen_dir.add(tup)
            dir_rules.append(tup)

    # 1. Suffix directional clauses (`<phrase>以[东西南北]`, `<phrase>[东西南北]侧/面/边`, including conjoined & unpunctuated)
    dir_to_ax_sign_sfx = {"东": (0, 1), "西": (0, -1), "南": (1, -1), "北": (1, 1)}
    for m_sfx in re.finditer(
        r"([^，,；;。\n→：:]+?)(?:(?:以|之)([东西南北])|([东西南北])[侧面边岸])",
        cleaned_head,
    ):
        phrase = m_sfx.group(1).strip(" 、-—")
        d_ch = m_sfx.group(2) or m_sfx.group(3)
        if not phrase or d_ch not in dir_to_ax_sign_sfx:
            continue
        ax, sg = dir_to_ax_sign_sfx[d_ch]
        parts = [p.strip() for p in SPLIT_CONJ_RE.split(phrase) if p.strip()]
        for p in parts:
            if re.search(r"(?:\d+号|\d+栋|\d+幢|单号|双号)$", p):
                continue
            raw_cands.extend(clean_road_candidates(p)[0])
            rk = _resolve_road_key_in_geoms(
                p, work_geoms, ways_by_name=ways_by_name, campus_pt=campus_pt, alias_to_main=alias_to_main
            )
            if rk is not None:
                _add_dir(rk, ax, sg)

    # 2. Inverted-polarity prefix clauses (`东至德雅路`, `南至龙岗大道、东至向银路`, `东北至广达路、广宁路和广安路`)
    dir_to_ax_sign_pref = {"东": (0, -1), "西": (0, 1), "南": (1, 1), "北": (1, -1)}
    for m_pref in re.finditer(
        r"(?<![以东西南北])([东西南北]{1,2}(?:[和与及][东西南北]{1,2})?)[至起抵临达止][:：\s]*([^；;。\n，,→]+?)"
        r"(?=(?:[、\s]+(?=[东西南北]{1,2}(?:[和与及][东西南北]{1,2})?[至起抵临达止]))|[；;。\n，,→]|$)",
        cleaned_head,
    ):
        d_tok = m_pref.group(1)
        axes_signs = [dir_to_ax_sign_pref[c] for c in d_tok if c in dir_to_ax_sign_pref]
        if not axes_signs:
            continue
        phrase = m_pref.group(2).strip(" 、-—")
        parts = [p.strip() for p in SPLIT_CONJ_RE.split(phrase) if p.strip()]
        for p in parts:
            p_clean = re.sub(r"(?:以[东西南北]|[东西南北][侧面边岸]).*$", "", p).strip()
            if not p_clean or re.search(r"(?:\d+号|\d+栋|\d+幢|单号|双号)$", p_clean):
                continue
            raw_cands.extend(clean_road_candidates(p_clean)[0])
            rk = _resolve_road_key_in_geoms(
                p_clean, work_geoms, ways_by_name=ways_by_name, campus_pt=campus_pt, alias_to_main=alias_to_main
            )
            if rk is not None:
                for ax, sg in axes_signs:
                    _add_dir(rk, ax, sg)

    # 3. Arrow/dash/enumeration enclosure road chains (`Road1→Road2→Road3以内/范围内/合围/围成`)
    for m_lp in re.finditer(
        r"([^。；;\n：:]{4,180}?)(?:围成区域|围成的区域|围合区域|围合范围内|围合的|合围区域|合围范围|合围|围成|以内区域|以内范围|以内|范围内的|范围)",
        cleaned_head,
    ):
        lp = m_lp.group(1).strip()
        if not (("→" in lp) or ("--" in lp) or ("围" in m_lp.group(0)) or ("以内" in m_lp.group(0))):
            continue
        lp = re.sub(r"^.*?(?:社区|村)[^。；;\n]*?及", "", lp).strip()
        for tok in re.split(r"(?:→|--|—|-|、|，|,|以及|及|和|与)+", lp):
            tok = tok.strip()
            if not tok or re.search(r"(?:\d+号|\d+栋|\d+幢|单号|双号)$", tok):
                continue
            raw_cands.extend(clean_road_candidates(tok)[0])
            rk = _resolve_road_key_in_geoms(
                tok, work_geoms, ways_by_name=ways_by_name, campus_pt=campus_pt, alias_to_main=alias_to_main
            )
            if rk is not None:
                cited_set.add(rk)

    # 4. Fast direct divider scan restricted to atomic candidate keys actually present in `cleaned_head`
    present_keys = {k for k in work_geoms if "/" not in k and "@" not in k and k in cleaned_head}
    if present_keys:
        div_hits = extract_policy_salient_dividers([cleaned_head], present_keys)
        for k in sorted(div_hits):
            cited_set.add(k)
            raw_cands.append(k)
    if alias_to_main:
        for al_nm, m_set in sorted(alias_to_main.items()):
            if al_nm in cleaned_head:
                for m_nm in sorted(m_set):
                    if m_nm in work_geoms and "/" not in m_nm and "@" not in m_nm:
                        cited_set.add(m_nm)
                        raw_cands.append(m_nm)

    return cited_set, dir_rules, raw_cands


def _extend_line_endpoints_m(line_geom: shapely.Geometry, ext_m: float = 900.0) -> shapely.Geometry:
    """Extend free endpoints of LineString parts by `ext_m` meters along their terminal chord tangents."""
    parts = [p for p in shapely.get_parts(line_geom) if p.geom_type == "LineString" and len(p.coords) >= 2]
    if not parts:
        return line_geom
    out: list[shapely.Geometry] = []
    for ln in parts:
        c = np.asarray(ln.coords, dtype=np.float64)
        for idx0, idx1, at_start in ((0, min(len(c) - 1, 3), True), (len(c) - 1, max(0, len(c) - 4), False)):
            v = c[idx0] - c[idx1]
            nrm = float(np.linalg.norm(v))
            if nrm > 1.0:
                u = v / nrm
                new_pt = c[idx0] + u * ext_m
                c = np.vstack([new_pt, c]) if at_start else np.vstack([c, new_pt])
        out.append(shapely.LineString(c))
    return shapely.unary_union(out) if len(out) > 1 else out[0]


def _face_satisfies_dir_rules(
    face: Polygon,
    dir_checks: list[tuple[shapely.Geometry, int, int]],
    tol_m: float = 5.0,
) -> bool:
    """Return True iff `face`'s interior representative point satisfies all `(road_geom, axis, sign)` half-planes."""
    if not dir_checks:
        return True
    rep_pt = face.representative_point()
    for lg, ax, sg in dir_checks:
        ca = shapely.get_coordinates(shapely.shortest_line(rep_pt, lg))
        delta = float(ca[0, 0] - ca[1, 0]) if int(ax) == 0 else float(ca[0, 1] - ca[1, 1])
        if int(sg) * delta < -float(tol_m):
            return False
    return True


def extract_school_roads_dirs_and_polygons(
    pos_text: str,
    named_geoms: dict[str, shapely.Geometry],
    *,
    ways: list[dict[str, Any]] | None = None,
    campus_xy: np.ndarray | None = None,
    valid_campus: bool = False,
    alias_to_main: dict[str, set[str]] | None = None,
    district_name: str | None = None,
    admin_district_poly: shapely.Geometry | None = None,
    admin_town_polys: dict[str, shapely.Geometry] | None = None,
    all_district_campus_pts: shapely.Geometry | np.ndarray | None = None,
) -> tuple[list[str], list[tuple[str, int, int]], list[Polygon]]:
    """Extract `(cited_roads, dir_rules, polygons)` from positive school policy text without mutating `named_geoms`."""
    if not pos_text or (not named_geoms and not ways and not admin_town_polys):
        return [], [], []

    pos_only, _ = split_positive_and_exclusion_clauses(pos_text)
    if not pos_only:
        return [], [], []

    base_only = {k: v for k, v in named_geoms.items() if "/" not in k and "@" not in k}
    work_geoms: dict[str, shapely.Geometry] = dict(base_only) if base_only else dict(named_geoms)

    ways_by_name = _get_ways_by_name(ways)
    campus_pt = Point(campus_xy) if (valid_campus and campus_xy is not None) else None

    raw_branches = [
        b.strip()
        for b in re.split(r"[；;。\n]+|(?=(?:^|\s)[1-9][.、])", pos_only)
        if b and b.strip()
    ]

    cited_set: set[str] = set()
    general_cited_set: set[str] = set()
    general_branch_specs: list[tuple[set[str], list[tuple[str, int, int]]]] = []
    dir_rules: list[tuple[str, int, int]] = []
    seen_dir: set[tuple[str, int, int]] = set()
    branch_raw_cands: list[str] = []

    for br in raw_branches:
        c_set, c_dirs, c_raw = _extract_single_clause_roads_and_dirs(
            br,
            work_geoms,
            ways_by_name=ways_by_name,
            campus_pt=campus_pt,
            alias_to_main=alias_to_main,
        )
        cited_set.update(c_set)
        if is_general_regional_branch(br):
            general_cited_set.update(c_set)
            b_stems = {_road_distinct_stem(nm) for nm in c_set if nm in work_geoms and _road_distinct_stem(nm)}
            general_branch_specs.append((b_stems, _filter_intra_subzone_step_conflicts(c_dirs)))
        for tup in c_dirs:
            if tup not in seen_dir:
                seen_dir.add(tup)
                dir_rules.append(tup)
        branch_raw_cands.extend(c_raw)

    cited_sorted = sorted(cited_set)

    # 5A. Validated closed road-chain polygons (`buffer(-MIN_BLOCK_EROSION_M).area >= MIN_ENCLOSED_AREA_M2`)
    polygons: list[Polygon] = []
    if ways_by_name is not None and valid_campus and campus_xy is not None and (len(dir_rules) >= 3 or len(cited_sorted) >= 3):
        school_sub_ways = _select_candidate_ways(branch_raw_cands, ways_by_name, alias_to_main)
        local_div_ways = _get_local_divider_ways(ways, campus_xy)
        if school_sub_ways:
            seen_areas: list[float] = []
            for br in raw_branches:
                if not any(kw in br for kw in ("以东", "以西", "以南", "以北", "至", "→", "--", "围", "以内", "范围内的")):
                    continue
                poly = _compile_extended_branch_polygon(
                    br, school_sub_ways, campus_xy, alias_to_main, divider_ways=local_div_ways
                )
                if poly is not None and float(shapely.area(shapely.buffer(poly, -MIN_BLOCK_EROSION_M))) >= MIN_ENCLOSED_AREA_M2:
                    a = float(poly.area)
                    if not any(abs(a - prev_a) / max(a, prev_a, 1.0) < 0.02 for prev_a in seen_areas):
                        polygons.append(poly)
                        seen_areas.append(a)
            if not polygons and len(raw_branches) > 1 and is_general_regional_branch(pos_only):
                poly = _compile_extended_branch_polygon(
                    pos_only, school_sub_ways, campus_xy, alias_to_main, divider_ways=local_div_ways
                )
                if poly is not None and float(shapely.area(shapely.buffer(poly, -MIN_BLOCK_EROSION_M))) >= MIN_ENCLOSED_AREA_M2:
                    polygons.append(poly)

    # 5B. Tightened `polygonize` fallback: requires general regional scope, valid campus within `CAMPUS_LOOP_TOL_M`,
    #     `>= 3` stem-distinct roads, directional half-plane consistency, and asphalt overlap `<= MAX_ROAD_SURFACE_OVERLAP`.
    general_cited_sorted = sorted(general_cited_set)
    if not polygons and campus_pt is not None and len(general_cited_sorted) >= 3:
        stem_geom_pairs: list[tuple[str, shapely.Geometry]] = [
            (_road_distinct_stem(nm), work_geoms[nm])
            for nm in general_cited_sorted
            if nm in work_geoms
        ]
        distinct_all_stems = {st for st, _ in stem_geom_pairs if st}
        branch_dir_checks: list[tuple[set[str], list[tuple[shapely.Geometry, int, int]]]] = [
            (
                b_stems,
                [(work_geoms[rnm], int(ax), int(sg)) for rnm, ax, sg in b_dirs if rnm in work_geoms],
            )
            for b_stems, b_dirs in general_branch_specs
            if b_dirs
        ]
        if len(stem_geom_pairs) >= 3 and len(distinct_all_stems) >= 3:
            loop_lines = [g for _, g in stem_geom_pairs]
            road_surface_18 = shapely.unary_union(
                [shapely.buffer(g, ROAD_SURFACE_HALF_WIDTH_M) for g in loop_lines]
            )
            for buf_m in (ROAD_SURFACE_HALF_WIDTH_M, 45.0):
                road_union = (
                    road_surface_18
                    if buf_m == ROAD_SURFACE_HALF_WIDTH_M
                    else shapely.unary_union([shapely.buffer(g, buf_m) for g in loop_lines])
                )
                snapped = shapely.boundary(road_union)
                cand_polys: list[Polygon] = []
                for p in shapely.get_parts(shapely.polygonize([snapped])):
                    if not isinstance(p, Polygon):
                        continue
                    p_area = float(shapely.area(p))
                    if not (MIN_ENCLOSED_AREA_M2 <= p_area <= 4.0e7):
                        continue
                    if float(shapely.area(shapely.intersection(p, road_union))) > MAX_ROAD_SURFACE_OVERLAP * p_area:
                        continue
                    p_full = shapely.buffer(p, buf_m)
                    if not isinstance(p_full, Polygon):
                        continue
                    p_full_area = float(shapely.area(p_full))
                    if p_full_area <= 0.0:
                        continue
                    if (
                        float(shapely.area(shapely.intersection(p_full, road_surface_18)))
                        > MAX_ROAD_SURFACE_OVERLAP * p_full_area
                    ):
                        continue
                    if float(shapely.area(shapely.buffer(p_full, -MIN_BLOCK_EROSION_M))) < MIN_ENCLOSED_AREA_M2:
                        continue
                    touching_stems = {
                        st
                        for st, g in stem_geom_pairs
                        if st and float(shapely.distance(p_full, g)) <= buf_m + 20.0
                    }
                    if len(touching_stems) < 3:
                        continue
                    if branch_dir_checks:
                        if not any(
                            len(touching_stems & b_stems) >= min(3, len(b_stems))
                            and _face_satisfies_dir_rules(p_full, b_dchecks)
                            for b_stems, b_dchecks in branch_dir_checks
                            if b_dchecks
                        ):
                            continue
                    cand_polys.append(p_full)
                if not cand_polys:
                    continue
                containing = [
                    p for p in cand_polys if shapely.covers(shapely.buffer(p, CAMPUS_LOOP_TOL_M), campus_pt)
                ]
                if containing:
                    polygons.append(
                        min(
                            containing,
                            key=lambda p: (0 if shapely.covers(p, campus_pt) else 1, float(shapely.area(p))),
                        )
                    )
                    break

    # 5C. Admin-boundary-closed 2/3-wall regional polygons (`admin_boundaries.json.gz`: `<2..3 roads> + <区/街道/镇>区域内`)
    if not polygons and campus_pt is not None and ways is not None and (admin_district_poly is not None or admin_town_polys):
        town_map = admin_town_polys or {}
        d_short = re.sub(r"[区县市]$", "", str(district_name or ""))
        for br in raw_branches:
            if not is_general_regional_branch(br) or "部分" in br or any(k in br for k in ("村", "社区")):
                continue
            if not re.search(r"(?:区域|范围|片区|辖区)内?", br):
                continue
            _, br_dirs, _ = _extract_single_clause_roads_and_dirs(
                br, work_geoms, ways_by_name=ways_by_name, campus_pt=campus_pt, alias_to_main=alias_to_main
            )
            br_dirs_clean = _filter_intra_subzone_step_conflicts(br_dirs)
            if not (2 <= len(br_dirs_clean) <= 3):
                continue
            matched_adm: list[shapely.Geometry] = []
            for tnm, tg in town_map.items():
                t_stem = re.sub(r"(?:街道|镇|乡)$", "", tnm)
                if tnm in br or (
                    len(t_stem) >= 2
                    and re.search(rf"{re.escape(t_stem)}[，,、]?(?:[\u4e00-\u9fa5]{{2,4}})?(?:街道|镇|乡)", br)
                ):
                    matched_adm.append(tg)
            if not matched_adm and admin_district_poly is not None and len(d_short) >= 2:
                if (district_name and district_name in br) or f"{d_short}区域" in br or f"{d_short}范围" in br:
                    matched_adm.append(admin_district_poly)
            if not matched_adm:
                continue
            p_adm = shapely.unary_union(matched_adm) if len(matched_adm) > 1 else matched_adm[0]
            if not shapely.covers(shapely.buffer(p_adm, 120.0), campus_pt):
                continue
            rlines: list[shapely.Geometry] = []
            r_orig: list[shapely.Geometry] = []
            r_dir_checks: list[tuple[shapely.Geometry, int, int]] = []
            for rnm, ax, sg in br_dirs_clean:
                try:
                    lg, _ = resolve_named_line([rnm], True, ways, campus_pt, alias_to_main)
                except ValueError:
                    lg = work_geoms.get(rnm)
                if lg is not None:
                    r_orig.append(lg)
                    rlines.append(_extend_line_endpoints_m(lg, 900.0))
                    r_dir_checks.append((lg, int(ax), int(sg)))
            if len(rlines) != len(br_dirs_clean):
                continue
            noded = shapely.unary_union([shapely.boundary(p_adm), *rlines])
            faces = [
                f
                for f in shapely.get_parts(shapely.polygonize([noded]))
                if isinstance(f, Polygon)
                and MIN_ENCLOSED_AREA_M2 <= float(f.area) <= 3.5e7
                and float(shapely.area(shapely.intersection(f, p_adm))) >= 0.95 * float(f.area)
                and shapely.covers(shapely.buffer(f, 80.0), campus_pt)
                and all(float(shapely.distance(f, lg0)) <= 80.0 for lg0 in r_orig)
                and _face_satisfies_dir_rules(f, r_dir_checks)
            ]
            if faces:
                best_f = min(
                    faces,
                    key=lambda p: (0 if shapely.covers(p, campus_pt) else 1, float(p.area)),
                )
                if float(shapely.area(shapely.buffer(best_f, -MIN_BLOCK_EROSION_M))) >= MIN_ENCLOSED_AREA_M2:
                    polygons.append(best_f)

    # 5D. Whole-town monopoly school polygon (`admin_level=8`: `<镇/乡/街道>(?:所辖各行政村|辖区|范围内的户籍生)`)
    if not polygons and not dir_rules and campus_pt is not None and admin_town_polys and all_district_campus_pts is not None:
        m_tw = re.match(
            r"^(?:学校所在教育服务区范围[:：]?|本校教育服务区范围[:：]?|教育服务区范围[:：]?)?"
            r"[\u4e00-\u9fa5]{0,8}?([\u4e00-\u9fa5]{2,6}(?:镇|乡|街道))(?:所辖各行政村|辖区|范围内的户籍生)[^；。]*$",
            pos_only.strip(),
        )
        if m_tw and "除外" not in pos_only and "不含" not in pos_only and "部分" not in pos_only:
            tnm = m_tw.group(1)
            if tnm in admin_town_polys:
                tg = admin_town_polys[tnm]
                n_sch_in_tw = int(np.sum(shapely.contains(shapely.buffer(tg, 100.0), all_district_campus_pts)))
                if n_sch_in_tw == 1 and shapely.contains(shapely.buffer(tg, 200.0), campus_pt):
                    for part_p in shapely.get_parts(tg):
                        if isinstance(part_p, Polygon) and float(part_p.area) >= MIN_ENCLOSED_AREA_M2:
                            polygons.append(part_p)

    return cited_sorted, dir_rules, polygons


_SUBZONE_SPLIT_RE = re.compile(
    r"[。\n]+|(?=(?:^|[；;\s])(?:[1-9][.、]|[（(][一二三四五六七八九十1-9][）)]|"
    r"[一二三四五六七八九十]+、|范围[一二三四1-4]|片区[一二三四1-4]|单校划片|多校联动))"
)


def _filter_intra_subzone_step_conflicts(drules: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Remove stepped-jog connector roads that appear with both `+1` and `-1` inside one single sub-zone."""
    if len(drules) <= 1:
        return drules
    signs_by_ca: dict[tuple[str, int], set[int]] = collections.defaultdict(set)
    toks_per_rule: list[set[str]] = []
    for rnm, ax, sg in drules:
        ctoks = _canonical_road_conflict_tokens(rnm, int(ax))
        toks_per_rule.append(ctoks)
        for ct in ctoks:
            signs_by_ca[(ct, int(ax))].add(int(sg))
    seen: set[tuple[str, int, int]] = set()
    cleaned: list[tuple[str, int, int]] = []
    for (rnm, ax, sg), ctoks in zip(drules, toks_per_rule):
        if any(len(signs_by_ca[(ct, int(ax))]) >= 2 for ct in ctoks):
            continue
        tup = (rnm, int(ax), int(sg))
        if tup not in seen:
            seen.add(tup)
            cleaned.append(tup)
    return cleaned


def _is_bounded_subzone_group(
    drules: list[tuple[str, int, int]],
    geoms_map: dict[str, shapely.Geometry],
) -> bool:
    """Return True iff `drules` bounds both axes (`0` and `1`) or forms a genuine non-inverted two-sided strip."""
    if len(drules) < 2:
        return False
    axes = {int(ax) for _, ax, _ in drules}
    if 0 in axes and 1 in axes:
        return True
    for ax in (0, 1):
        pos_roads = [rnm for rnm, a, sg in drules if int(a) == ax and int(sg) > 0]
        neg_roads = [rnm for rnm, a, sg in drules if int(a) == ax and int(sg) < 0]
        if not pos_roads or not neg_roads:
            continue
        for rp in pos_roads:
            tp = _canonical_road_conflict_tokens(rp, ax)
            gp = geoms_map.get(rp)
            for rn in neg_roads:
                if tp & _canonical_road_conflict_tokens(rn, ax):
                    continue
                gn = geoms_map.get(rn)
                if gp is None or gn is None or gp.is_empty or gn.is_empty:
                    continue
                cp = float(gp.centroid.x if ax == 0 else gp.centroid.y)
                cn = float(gn.centroid.x if ax == 0 else gn.centroid.y)
                if cp + ROAD_SETBACK_TOL_M < cn:
                    return True
    return False


_EXPLICIT_MULTIZONE_RE = re.compile(r"范围[一二三四1-4]|片区[一二三四1-4]|(?=.*单校划片)(?=.*多校联动)", re.DOTALL)


def extract_school_subzone_dir_groups(
    pos_clauses: list[str],
    named_geoms: dict[str, shapely.Geometry],
    *,
    ways: list[dict[str, Any]] | None = None,
    campus_xy: np.ndarray | None = None,
    valid_campus: bool = False,
    alias_to_main: dict[str, set[str]] | None = None,
) -> list[list[tuple[str, int, int]]]:
    """Extract disjunctive (`OR`) sub-zone groups of conjunctive (`AND`) directional rules for one school.

    1. Resolves each clause independently (preventing earlier `包括：` clauses from truncating later entries)
       on an isolated base-geometry map before registering final needed road keys.
    2. Detects opposite-sign `(road_stem, axis)` conflicts across canonical road tokens (`车站北路` vs `车站路`).
    3. Enforces a strict dual-axis / two-sided boundedness gate on multi-zone `OR` lists so attached
       single-direction estate qualifiers (`洪山路以南的藏珑小区`) never pollute whole-district scores.
    """
    valid_clauses = [c.strip() for c in pos_clauses if c and c.strip()]
    if not valid_clauses or (not named_geoms and not ways):
        return []

    base_only = {k: v for k, v in named_geoms.items() if "/" not in k and "@" not in k}
    local_geoms: dict[str, shapely.Geometry] = dict(base_only) if base_only else dict(named_geoms)
    ways_by_name = _get_ways_by_name(ways)
    campus_pt = Point(campus_xy) if (valid_campus and campus_xy is not None) else None

    chunk_seg_rules: list[list[list[tuple[str, int, int]]]] = []
    flat_dr: list[tuple[str, int, int]] = []
    seen_flat: set[tuple[str, int, int]] = set()

    for p_clause in valid_clauses:
        pos_c, _ = split_positive_and_exclusion_clauses(p_clause)
        if not pos_c:
            continue
        for chunk in _SUBZONE_SPLIT_RE.split(pos_c):
            chunk_s = chunk.strip(" ；;。\n\t")
            if not chunk_s:
                continue
            segs_dr: list[list[tuple[str, int, int]]] = []
            for seg in re.split(r"[；;]+", chunk_s):
                seg_s = seg.strip()
                if not seg_s:
                    continue
                _, dr_seg, _ = _extract_single_clause_roads_and_dirs(
                    seg_s,
                    local_geoms,
                    ways_by_name=ways_by_name,
                    campus_pt=campus_pt,
                    alias_to_main=alias_to_main,
                )
                if dr_seg:
                    segs_dr.append(dr_seg)
                    for tup in dr_seg:
                        if tup not in seen_flat:
                            seen_flat.add(tup)
                            flat_dr.append(tup)
            if segs_dr:
                chunk_seg_rules.append(segs_dr)

    if not flat_dr:
        return []

    flat_signs: dict[tuple[str, int], set[int]] = collections.defaultdict(set)
    for rnm, ax, sg in flat_dr:
        for ct in _canonical_road_conflict_tokens(rnm, int(ax)):
            flat_signs[(ct, int(ax))].add(int(sg))
    has_global_conflict = any(len(sgs) >= 2 for sgs in flat_signs.values())
    joined_pos = "；".join(valid_clauses)
    has_explicit_multizone = bool(_EXPLICIT_MULTIZONE_RE.search(joined_pos))

    # Also detect separate dual-axis-bounded entries/chunks that repeat wall directions (disjoint 4-wall boxes)
    bounded_chunk_dirs: list[set[tuple[int, int]]] = []
    for segs_dr in chunk_seg_rules:
        ch_flat = [t for seg in segs_dr for t in seg]
        if {int(ax) for _, ax, _ in ch_flat} == {0, 1}:
            bounded_chunk_dirs.append({(int(ax), int(sg)) for _, ax, sg in ch_flat})
    has_multi_bounded_chunks = (
        len(bounded_chunk_dirs) >= 2
        and any(
            bool(bounded_chunk_dirs[i] & bounded_chunk_dirs[j])
            for i in range(len(bounded_chunk_dirs))
            for j in range(i + 1, len(bounded_chunk_dirs))
        )
    )

    if not has_global_conflict and not has_explicit_multizone and not has_multi_bounded_chunks:
        final_groups = [flat_dr]
    else:
        raw_groups: list[list[tuple[str, int, int]]] = []
        for segs_dr in chunk_seg_rules:
            cur_grp: list[tuple[str, int, int]] = []
            cur_ca_signs: dict[tuple[str, int], int] = {}
            cur_dirs: set[tuple[int, int]] = set()
            for dr_seg in segs_dr:
                seg_ax_signs = {(int(ax), int(sg)) for _, ax, sg in dr_seg}
                has_ra_conflict = any(
                    (ct, int(ax)) in cur_ca_signs and cur_ca_signs[(ct, int(ax))] != int(sg)
                    for rnm, ax, sg in dr_seg
                    for ct in _canonical_road_conflict_tokens(rnm, int(ax))
                )
                can_merge = not cur_grp or (not has_ra_conflict and not (seg_ax_signs & cur_dirs))
                if not can_merge:
                    cleaned_g = _filter_intra_subzone_step_conflicts(cur_grp)
                    if cleaned_g:
                        raw_groups.append(cleaned_g)
                    cur_grp = []
                    cur_ca_signs = {}
                    cur_dirs = set()

                cur_grp.extend(dr_seg)
                for rnm, ax, sg in dr_seg:
                    for ct in _canonical_road_conflict_tokens(rnm, int(ax)):
                        cur_ca_signs.setdefault((ct, int(ax)), int(sg))
                cur_dirs |= seg_ax_signs

            cleaned_last = _filter_intra_subzone_step_conflicts(cur_grp)
            if cleaned_last:
                raw_groups.append(cleaned_last)

        dedup_groups: list[list[tuple[str, int, int]]] = []
        seen_keys: set[tuple[tuple[str, int, int], ...]] = set()
        for g in raw_groups:
            gk = tuple(sorted(g))
            if gk and gk not in seen_keys:
                seen_keys.add(gk)
                dedup_groups.append(g)

        if len(dedup_groups) > 1 or has_global_conflict:
            bounded_groups = [g for g in dedup_groups if _is_bounded_subzone_group(g, local_geoms)]
            if bounded_groups:
                final_groups = bounded_groups
            else:
                cleaned_flat = _filter_intra_subzone_step_conflicts(flat_dr)
                final_groups = [cleaned_flat] if cleaned_flat else []
        else:
            final_groups = dedup_groups

    for grp in final_groups:
        for rnm, _, _ in grp:
            if rnm not in named_geoms and rnm in local_geoms:
                named_geoms[rnm] = local_geoms[rnm]
    return final_groups


_PROV_PREFIX_RE = re.compile(r"^[\u4e00-\u9fa5]{2,8}?(?:省|自治区|特别行政区)")
_VALID_SCH_TAIL = (
    "小学", "学校", "中学", "附小", "一小", "二小", "三小", "四小", "五小",
    "六小", "七小", "八小", "九小", "十小", "本部", "校区", "学部",
)


def _build_school_aliases_for_cozoning(
    raw_name: str,
    city_zh: str,
    district: str,
) -> tuple[set[str], set[str]]:
    """Generate unambiguous school aliases and campus-stem fallbacks without province/city hardcoding."""
    nm = re.sub(r"\s+", "", canonicalize_zh_numerals(raw_name))
    if not nm:
        return set(), set()

    nm_norm = nm.replace("(", "（").replace(")", "）")
    aliases: set[str] = {nm, nm_norm}

    # Un-parenthesized concatenation (e.g. `龙华区实验学校（小学部）` -> `龙华区实验学校小学部`)
    unparen_concat = nm_norm.replace("（", "").replace("）", "").strip()
    if len(unparen_concat) >= 3:
        aliases.add(unparen_concat)

    # Strip parenthetical qualifiers (`实验学校（北校区）` -> `实验学校`)
    no_paren = re.sub(r"（[^（）]*）", "", nm_norm).strip()
    if len(no_paren) >= 3:
        aliases.add(no_paren)

    # Education-group tail school name (`深圳中学龙岗学校（集团）兰著学校` -> `兰著学校`)
    for src_s in (nm_norm, no_paren):
        for m_grp in re.finditer(
            r"(?:（集团）|教育集团)([\u4e00-\u9fa5]{2,14}(?:小学|学校|中学|实验小学|外国语小学|附属小学)(?:（[^（）]*）|小学部)?)$",
            src_s,
        ):
            tail = m_grp.group(1)
            aliases.add(tail)
            tail_np = re.sub(r"（[^（）]*）", "", tail).strip()
            if len(tail_np) >= 3:
                aliases.add(tail_np)

    # Strip generic provincial / municipal / district administrative prefixes iteratively
    admin_prefs: list[str] = []
    if city_zh:
        c_base = city_zh.rstrip("市")
        admin_prefs.extend([f"{c_base}市", c_base])
    if district:
        d_base = district.rstrip("区县市")
        admin_prefs.extend([district, f"{d_base}区", d_base])

    ordered_prefs = sorted(set(admin_prefs), key=lambda x: (-len(x), x))
    expanded = set(aliases)
    for al in sorted(aliases):
        cur = al
        changed = True
        while changed:
            changed = False
            m_prov = _PROV_PREFIX_RE.match(cur)
            if m_prov and len(cur) - m_prov.end() >= 3:
                nxt_p = cur[m_prov.end() :]
                if nxt_p.endswith(_VALID_SCH_TAIL):
                    expanded.add(nxt_p)
                    cur = nxt_p
                    changed = True
                    continue
            for pref in ordered_prefs:
                if pref and cur.startswith(pref) and len(cur) - len(pref) >= 3:
                    nxt = cur[len(pref) :]
                    if nxt.endswith(_VALID_SCH_TAIL):
                        expanded.add(nxt)
                        cur = nxt
                        changed = True
                        break
    aliases |= expanded

    # Standard Chinese university/college/middle-school-affiliated primary abbreviation
    for al in sorted(aliases):
        m_univ = re.match(r"^([\u4e00-\u9fa5]{2,8})大学附属小学$", al)
        if m_univ:
            ustem = m_univ.group(1)
            aliases.add(f"{ustem}大附小")
            aliases.add(f"{ustem}附小")
            if len(ustem) >= 4:
                aliases.add(f"{ustem[2:]}大附小")
                aliases.add(f"{ustem[2:]}附小")
        m_col = re.match(r"^([\u4e00-\u9fa5]{1,8}(?:学院|师范|中学))附属小学$", al)
        if m_col:
            aliases.add(f"{m_col.group(1)}附小")

    aliases = {a for a in aliases if len(a) >= 3 and a not in _GENERIC_SCHOOL_ALIASES}

    fallback_stems: set[str] = set()
    if "（本部）" in nm_norm or "校区）" in nm_norm:
        for a in sorted(aliases):
            if a.endswith(("小学", "学校")) and "（" not in a:
                fallback_stems.add(a)

    return aliases, fallback_stems


_GEO_ANCHOR_TOK_RE = re.compile(
    r"[\u4e00-\u9fa5]{1,8}(?:大道|东路|西路|南路|北路|中路|路|街|巷|弄|河|江|溪|涌|港|渠|社区|行政村|村)"
)


def _extract_school_campus_dir(raw_name: str) -> str:
    nm = str(raw_name or "").replace("(", "（").replace(")", "）")
    if "本部" in nm or "本校区" in nm:
        return "本"
    m_c = re.search(r"([东西南北])校区", nm)
    return m_c.group(1) if m_c else ""


def _stem_campus_mention_matches_owner(
    mod_dir: str,
    owner_campus_dir: str,
    sent_txt: str,
    owner_pos_txt: str,
) -> bool:
    """Prevent binding `<stem><dir>校区` to a conflicting directional campus or an unrelated `本部`."""
    if not mod_dir or mod_dir == owner_campus_dir:
        return True
    if owner_campus_dir in ("东", "西", "南", "北") and mod_dir != owner_campus_dir:
        return False
    if owner_campus_dir == "本" and mod_dir in ("东", "西", "南", "北"):
        if not owner_pos_txt:
            return False
        s_toks = set(_GEO_ANCHOR_TOK_RE.findall(sent_txt))
        o_toks = set(_GEO_ANCHOR_TOK_RE.findall(owner_pos_txt))
        return bool(s_toks & o_toks)
    return True


def extract_public_cozoning_pairs(
    school_ids: list[str],
    policy_csv: dict[str, list[dict[str, str]]],
    schools_csv: dict[str, dict[str, str]],
    district: str,
) -> tuple[set[tuple[int, int]], np.ndarray]:
    """Extract symmetric public co-zoning school index pairs and an `(ns, ns)` compatibility matrix."""
    ns = len(school_ids)
    compat = np.zeros((ns, ns), dtype=np.float32)
    cozone_pairs: set[tuple[int, int]] = set()
    if ns < 2:
        return cozone_pairs, compat

    aliases_by_i: dict[int, set[str]] = {}
    stems_by_i: dict[int, set[str]] = {}
    campus_dir_by_i: dict[int, str] = {}
    in_dist_indices: list[int] = []

    for i, sid in enumerate(school_ids):
        srec = schools_csv.get(str(sid), {})
        s_dist = str(srec.get("district") or district)
        if district and s_dist != district:
            continue
        in_dist_indices.append(i)
        s_nm = str(srec.get("name") or "")
        als, sts = _build_school_aliases_for_cozoning(
            s_nm,
            str(srec.get("city") or ""),
            district,
        )
        aliases_by_i[i] = als
        stems_by_i[i] = sts
        campus_dir_by_i[i] = _extract_school_campus_dir(s_nm)

    alias_owners: dict[str, list[int]] = collections.defaultdict(list)
    stem_owners: dict[str, list[int]] = collections.defaultdict(list)
    for i in in_dist_indices:
        for a in sorted(aliases_by_i[i]):
            alias_owners[a].append(i)
        for st in sorted(stems_by_i[i]):
            stem_owners[st].append(i)

    unique_alias = {a: v[0] for a, v in alias_owners.items() if len(v) == 1}
    unique_stem = {st: v[0] for st, v in stem_owners.items() if len(v) == 1}
    sorted_aliases = sorted(unique_alias, key=lambda x: (-len(x), x))
    sorted_stems = sorted(unique_stem, key=lambda x: (-len(x), x))

    def _link(i_idx: int, j_idx: int) -> None:
        if i_idx != j_idx and 0 <= i_idx < ns and 0 <= j_idx < ns:
            cozone_pairs.add((i_idx, j_idx))
            cozone_pairs.add((j_idx, i_idx))
            compat[i_idx, j_idx] = 1.0
            compat[j_idx, i_idx] = 1.0

    pos_by_i: dict[int, str] = {}
    full_norm_to_schools: dict[str, list[int]] = collections.defaultdict(list)
    dual_tagged_entities: dict[str, set[int]] = collections.defaultdict(set)

    for i in in_dist_indices:
        sid = str(school_ids[i])
        p_rows = policy_csv.get(sid, [])
        if not p_rows:
            continue

        raw_joined = "；".join(str(r.get("text") or "").strip() for r in p_rows if str(r.get("text") or "").strip())
        if not raw_joined:
            continue
        raw_canon = canonicalize_zh_numerals(raw_joined)
        full_norm = re.sub(r"\s+", "", raw_canon)
        if len(full_norm) >= 10:
            full_norm_to_schools[full_norm].append(i)

        pos_parts_i: list[str] = []
        for r in p_rows:
            t_raw = canonicalize_zh_numerals(str(r.get("text") or ""))
            p_str, _ = split_positive_and_exclusion_clauses(t_raw)
            if p_str:
                pos_parts_i.append(p_str)
        pos_by_i[i] = "。".join(pos_parts_i)

    for i, pos_txt in pos_by_i.items():
        for m_grp_dual in re.finditer(
            r"([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)[（(]([^（）()]{2,30})[）)]\s*[（(]双(?:学区)?[）)]",
            pos_txt,
        ):
            for sub_ent in re.split(r"[、，,；;/]+", m_grp_dual.group(2)):
                se = sub_ent.strip()
                if len(se) >= 2:
                    dual_tagged_entities[se].add(i)
        for m_de in re.finditer(r"(?<![）)])([\u4e00-\u9fa5A-Za-z0-9]{2,12})[（(]双(?:学区)?[）)]", pos_txt):
            dual_tagged_entities[m_de.group(1)].add(i)

        for sent in re.split(r"[。；;\n]+", pos_txt):
            sent_s = sent.strip()
            if not sent_s or _COZONE_SKIP_SENT_RE.search(sent_s):
                continue
            if not (_COZONE_PRED_RE.search(sent_s) or _SCOPE_OVERLAY_RE.search(sent_s)):
                continue

            occupied: list[tuple[int, int]] = []
            for al in sorted_aliases:
                j = unique_alias[al]
                for m in re.finditer(re.escape(al), sent_s):
                    sp = (m.start(), m.end())
                    if not al.endswith("校区"):
                        m_tr = re.match(r"^[（(]?\s*([东西南北本]?)校区[）)]?", sent_s[sp[1] :])
                        if m_tr:
                            if not _stem_campus_mention_matches_owner(
                                m_tr.group(1), campus_dir_by_i.get(j, ""), sent_s, pos_by_i.get(j, "")
                            ):
                                continue
                            sp = (sp[0], sp[1] + m_tr.end())
                    if any(not (sp[1] <= o[0] or sp[0] >= o[1]) for o in occupied):
                        continue
                    occupied.append(sp)
                    if j != i:
                        _link(i, j)

            for st in sorted_stems:
                j = unique_stem[st]
                for m in re.finditer(re.escape(st) + r"([东西南北本]?)校区", sent_s):
                    sp = (m.start(), m.end())
                    if any(not (sp[1] <= o[0] or sp[0] >= o[1]) for o in occupied):
                        continue
                    if not _stem_campus_mention_matches_owner(
                        m.group(1), campus_dir_by_i.get(j, ""), sent_s, pos_by_i.get(j, "")
                    ):
                        continue
                    occupied.append(sp)
                    if j != i:
                        _link(i, j)

    # Link schools explicitly tagged with `<Entity>（双学区）` to partner schools naming `<Entity>`
    for ent, owners in dual_tagged_entities.items():
        holders = set(owners)
        pat_ent = re.compile(r"(?<![\u4e00-\u9fa5])" + re.escape(ent) + r"(?![\u4e00-\u9fa5])")
        for j, ptxt in pos_by_i.items():
            if pat_ent.search(ptxt):
                holders.add(j)
        if 2 <= len(holders) <= 4:
            hl = sorted(holders)
            for a_i in range(len(hl)):
                for b_i in range(a_i + 1, len(hl)):
                    _link(hl[a_i], hl[b_i])

    # Link in-district schools sharing an identical non-trivial public enrollment scope
    for idxs in full_norm_to_schools.values():
        if len(idxs) >= 2:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    _link(idxs[a_i], idxs[b_i])

    return cozone_pairs, compat


_WHOLE_DUAL_SYM_RE = re.compile(r"(?:实行双学区|为双学区|是双学区|属双学区)")
_VOLUNTARY_CHOICE_RE = re.compile(r"(?:可根据意愿选择|可自愿选择|可以选择到|可选择到|可选择报读)")


def extract_public_cozoning_directives(
    school_ids: list[str],
    policy_csv: dict[str, list[dict[str, str]]],
    schools_csv: dict[str, dict[str, str]],
    district: str,
) -> tuple[set[tuple[int, int]], np.ndarray, set[tuple[int, int]], list[dict[str, Any]]]:
    """Extract symmetric co-zoning pairs, compatibility matrix, whole-zone directed edges `(src, dst)`,
    and scoped directed implication rules `{"src", "dst", "sub_clause", "kind"}` from public policies."""
    cozone_pairs, compat = extract_public_cozoning_pairs(school_ids, policy_csv, schools_csv, district)
    ns = len(school_ids)
    global_edges: set[tuple[int, int]] = set()
    scoped_rules: list[dict[str, Any]] = []
    seen_scoped: set[tuple[int, int, str]] = set()
    if ns < 2:
        return cozone_pairs, compat, global_edges, scoped_rules

    aliases_by_i: dict[int, set[str]] = {}
    stems_by_i: dict[int, set[str]] = {}
    campus_dir_by_i: dict[int, str] = {}
    in_dist_indices: list[int] = []
    for i, sid in enumerate(school_ids):
        srec = schools_csv.get(str(sid), {})
        s_dist = str(srec.get("district") or district)
        if district and s_dist != district:
            continue
        in_dist_indices.append(i)
        s_nm = str(srec.get("name") or "")
        als, sts = _build_school_aliases_for_cozoning(
            s_nm,
            str(srec.get("city") or ""),
            district,
        )
        aliases_by_i[i] = als
        stems_by_i[i] = sts
        campus_dir_by_i[i] = _extract_school_campus_dir(s_nm)

    alias_owners: dict[str, list[int]] = collections.defaultdict(list)
    stem_owners: dict[str, list[int]] = collections.defaultdict(list)
    for i in in_dist_indices:
        for a in sorted(aliases_by_i[i]):
            alias_owners[a].append(i)
        for st in sorted(stems_by_i[i]):
            stem_owners[st].append(i)

    unique_alias = {a: v[0] for a, v in alias_owners.items() if len(v) == 1}
    unique_stem = {st: v[0] for st, v in stem_owners.items() if len(v) == 1}
    sorted_aliases = sorted(unique_alias, key=lambda x: (-len(x), x))
    sorted_stems = sorted(unique_stem, key=lambda x: (-len(x), x))

    def _link_sym(a_i: int, b_i: int) -> None:
        if a_i != b_i and 0 <= a_i < ns and 0 <= b_i < ns:
            cozone_pairs.add((a_i, b_i))
            cozone_pairs.add((b_i, a_i))
            compat[a_i, b_i] = 1.0
            compat[b_i, a_i] = 1.0

    def _add_scoped(src_i: int, dst_j: int, sub_c: str, kind: str) -> None:
        sc_norm = sub_c.strip()
        if src_i == dst_j or not sc_norm:
            return
        key = (int(src_i), int(dst_j), sc_norm)
        if key not in seen_scoped:
            seen_scoped.add(key)
            scoped_rules.append({"src": int(src_i), "dst": int(dst_j), "sub_clause": sc_norm, "kind": kind})

    dual_tagged_entities: dict[str, set[int]] = collections.defaultdict(set)
    pos_by_i: dict[int, str] = {}

    for i in in_dist_indices:
        sid = str(school_ids[i])
        p_rows = policy_csv.get(sid, [])
        if not p_rows:
            continue
        pos_parts_i: list[str] = []
        for r in p_rows:
            t_raw = canonicalize_zh_numerals(str(r.get("text") or ""))
            p_str, _ = split_positive_and_exclusion_clauses(t_raw)
            if p_str:
                pos_parts_i.append(p_str)
        pos_by_i[i] = "。".join(pos_parts_i)

    def _find_mentions(text_s: str, full_sent_s: str | None = None) -> list[tuple[int, int, int]]:
        ctx_s = full_sent_s if full_sent_s is not None else text_s
        hits: list[tuple[int, int, int]] = []
        occupied: list[tuple[int, int]] = []
        for al in sorted_aliases:
            j = unique_alias[al]
            for m in re.finditer(re.escape(al), text_s):
                sp = (m.start(), m.end())
                if not al.endswith("校区"):
                    m_tr = re.match(r"^[（(]?\s*([东西南北本]?)校区[）)]?", text_s[sp[1] :])
                    if m_tr:
                        if not _stem_campus_mention_matches_owner(
                            m_tr.group(1), campus_dir_by_i.get(j, ""), ctx_s, pos_by_i.get(j, "")
                        ):
                            continue
                        sp = (sp[0], sp[1] + m_tr.end())
                if any(not (sp[1] <= o[0] or sp[0] >= o[1]) for o in occupied):
                    continue
                occupied.append(sp)
                hits.append((sp[0], sp[1], j))
        for st in sorted_stems:
            j = unique_stem[st]
            for m in re.finditer(re.escape(st) + r"([东西南北本]?)校区", text_s):
                sp = (m.start(), m.end())
                if any(not (sp[1] <= o[0] or sp[0] >= o[1]) for o in occupied):
                    continue
                if not _stem_campus_mention_matches_owner(
                    m.group(1), campus_dir_by_i.get(j, ""), ctx_s, pos_by_i.get(j, "")
                ):
                    continue
                occupied.append(sp)
                hits.append((sp[0], sp[1], j))
        hits.sort(key=lambda t: t[0])
        return hits

    for i, pos_txt in pos_by_i.items():
        for m_grp_dual in re.finditer(
            r"([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)[（(]([^（）()]{2,30})[）)]\s*[（(]双(?:学区)?[）)]",
            pos_txt,
        ):
            for sub_ent in re.split(r"[、，,；;/]+", m_grp_dual.group(2)):
                se = sub_ent.strip()
                if len(se) >= 2:
                    dual_tagged_entities[se].add(i)
        for m_de in re.finditer(r"(?<![）)])([\u4e00-\u9fa5A-Za-z0-9]{2,12})[（(]双(?:学区)?[）)]", pos_txt):
            dual_tagged_entities[m_de.group(1)].add(i)

        for sent in re.split(r"[。；;\n]+", pos_txt):
            sent_s = sent.strip()
            if not sent_s or _COZONE_SKIP_SENT_RE.search(sent_s) or _EXC_ANY_RE.search(sent_s):
                continue
            mentions = _find_mentions(sent_s, sent_s)
            other_schools = [j for _, _, j in mentions if j != i]

            if _WHOLE_DUAL_SYM_RE.search(sent_s) and other_schools:
                if not re.search(r"(?:社区|行政村|村|以[东西南北]|号|幢|栋).*?(?:实行双学区|为双学区|是双学区|属双学区)", sent_s):
                    for j in other_schools:
                        _link_sym(i, j)
                        global_edges.add((i, j))
                        global_edges.add((j, i))

            m_vol = _VOLUNTARY_CHOICE_RE.search(sent_s)
            if m_vol and other_schools:
                for j in other_schools:
                    _link_sym(i, j)
                after_vol = sent_s[m_vol.end() :]
                after_mentions = [j for _, _, j in _find_mentions(after_vol, sent_s)]
                before_vol = sent_s[: m_vol.start()]
                before_mentions = _find_mentions(before_vol, sent_s)
                before_other = [(s0, e0, j) for s0, e0, j in before_mentions if j != i]
                after_other = [dst_j for dst_j in after_mentions if dst_j != i]
                if (i in after_mentions or not after_mentions) and before_other:
                    for s0, _, j in before_other:
                        left_ctx = before_vol[:s0]
                        is_paren_equiv = bool(re.search(r"[（(]\s*$", left_ctx))
                        n_dir_walls = len(parse_directional_side_specs(left_ctx)[0])
                        if is_paren_equiv or n_dir_walls >= 4 or not left_ctx.strip(" ，,、1234567890.。"):
                            global_edges.add((j, i))
                        else:
                            sub_c = re.sub(r"的?$", "", left_ctx).strip(" ，,、（(")
                            _add_scoped(j, i, sub_c, "voluntary_subscope")
                if after_other and (i not in after_mentions or not before_other):
                    for dst_j in after_other:
                        sub_c = before_vol.strip(" （(，,、")
                        if not sub_c or re.fullmatch(r"(?:本学区|本校学区|辖区内)?(?:适龄儿童|户籍生|常住户口)", sub_c):
                            global_edges.add((i, dst_j))
                        else:
                            _add_scoped(i, dst_j, sub_c, "voluntary_note_subscope")

            elif not m_vol and _SCOPE_OVERLAY_RE.search(sent_s) and other_schools:
                for s0, s1, j in mentions:
                    if j == i:
                        continue
                    _link_sym(i, j)
                    rem = (sent_s[:s0] + " " + sent_s[s1:]).strip(" 1234567890.、，,。")
                    if re.search(r"以[东西南北]|社区|村", rem):
                        _add_scoped(j, i, rem, "scope_overlay_subscope")

    for ent, owners in dual_tagged_entities.items():
        holders = set(owners)
        pat_ent = re.compile(r"(?<![\u4e00-\u9fa5])" + re.escape(ent) + r"(?![\u4e00-\u9fa5])")
        for j, ptxt in pos_by_i.items():
            if pat_ent.search(ptxt):
                holders.add(j)
        if 2 <= len(holders) <= 4:
            hl = sorted(holders)
            for a_i in range(len(hl)):
                for b_i in range(a_i + 1, len(hl)):
                    _link_sym(hl[a_i], hl[b_i])
                    _add_scoped(hl[a_i], hl[b_i], ent, "dual_entity")
                    _add_scoped(hl[b_i], hl[a_i], ent, "dual_entity")

    return cozone_pairs, compat, global_edges, scoped_rules


# ---------------------------------------------------------------------------
# Unified Multi-Slot Sub-Scope & House-Number Three-Valued Parser (v7)
# ---------------------------------------------------------------------------

ScopedNameSpec = collections.namedtuple(
    "ScopedNameSpec",
    [
        "stems",                  # frozenset[str]
        "phases",                 # frozenset[int]
        "zones",                  # frozenset[str]
        "buildings",              # frozenset[str]
        "door_specs",             # tuple[tuple[int | None, int | None, str], ...]
        "has_unknown_narrowing",  # bool
        "is_provisional",         # bool
    ],
)

_ROMAN_TO_INT: dict[str, int] = {
    "Ⅰ": 1, "Ⅱ": 2, "Ⅲ": 3, "Ⅳ": 4, "Ⅴ": 5, "Ⅵ": 6, "Ⅶ": 7, "Ⅷ": 8, "Ⅸ": 9, "Ⅹ": 10,
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10,
}

_ZH_DIGIT_VAL: dict[str, int] = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}

_ROAD_DOOR_SUFFIX_TUP: tuple[str, ...] = (
    "大道", "东路", "西路", "南路", "北路", "中路", "支路", "辅路", "环路", "公路",
    "路", "街", "巷", "弄", "堤", "里",
)
_BARE_ROAD_SUFFIX_TUP: tuple[str, ...] = (
    "大道", "东路", "西路", "南路", "北路", "中路", "支路", "辅路", "环路", "公路",
    "路", "街", "巷", "弄", "堤",
)
_ESTATE_ENTITY_TAIL_TUP: tuple[str, ...] = (
    "花园", "佳园", "家园", "雅苑", "名苑", "华庭", "豪庭", "锦园", "御园", "公馆",
    "大厦", "广场", "山庄", "别墅", "新村", "小区", "公寓", "宿舍", "大院", "国际",
    "中心", "城", "苑", "园", "庭", "府", "居", "阁", "轩", "湾", "郡", "院", "楼",
)
_BRAND_REJECT_SUFFIX_TUP: tuple[str, ...] = (
    "省", "市", "区", "县", "镇", "乡", "街道", "社区", "村", "路", "街", "道", "巷",
    "弄", "小学", "学校", "中学", "大学", "学院", "医院", "公园", "银行", "局", "厅",
    "院", "厂", "所", "处", "站", "公司", "宿舍", "大院", "花园", "小区", "大厦", "广场",
)
_DOT_BRAND_SCAN_RE = re.compile(
    r"(?:^|[；;，,、。：:\s（(\[【“\"'/—\-0-9.]|包括|包含|含|不含|不包含|不包括|除)"
    r"([\u4e00-\u9fa5]{2,4})[·•](?=[\u4e00-\u9fa5]{2,})"
)
_POS_BOUNDARY_LEFT_SCAN_RE = re.compile(
    r"(?:[东西南北]{1,2}[至起抵临达止]|[至抵临达止]|沿|起于|止于|起自)$"
)
_POS_BOUNDARY_RIGHT_SCAN_RE = re.compile(
    r"^(?:[（(\[【][^）)\]】]*[）)\]】])?\s*(?:[-—~～至][^，,；;。]{0,18}?)?"
    r"(?:以[东西南北内]|之[东西南北]|(?!(?:[东西南北][侧面边]\s*(?:单号|双号|\d+号)))[东西南北][侧面边岸]|为界|一线|"
    r"(?:所)?(?:围成|围合|合围)|通道以[东西南北]|交汇处|交叉口|路口)"
)
_PROVISIONAL_PAREN_RE = re.compile(r"^(?:暂定|过渡|在建|待建|暂划|暂招|今年暂定|\d{4}年暂定)$")
_INLINE_TRANSITION_RE = re.compile(r"(?:住宅小区|商品房|住宅|楼盘)?\d{4}年暂在[^，,；;。（）()\[\]【】]*过渡")
_ALIAS_LEAD_RE = re.compile(r"^(?:其中部分房产称为|部分房产称为|又名|原名|曾用名|现名|俗称|即|亦称|简称)[:：\s]*")
_NON_SYNONYM_PAREN_KW = (
    "含", "不含", "除外", "不包括", "除", "期", "栋", "幢", "座", "单元", "单号", "双号",
    "门面", "商铺", "商业", "办公", "居民", "户籍", "户口", "子女", "生源",
    "安置", "拆迁", "分房", "街道", "社区", "村", "片区", "范围", "区域", "规划", "延长",
    "延伸", "双学区", "共享", "选择", "过渡", "暂定", "在建", "待建", "部分", "原本地",
    "小学", "学校", "中学",
)
_GENERIC_BARE_PAREN_TYPES: frozenset[str] = frozenset({
    "公寓", "单身公寓", "商务公寓", "商住楼", "宿舍", "单位宿舍", "住宅", "商品房",
    "商铺", "门面", "商业", "写字楼", "办公楼", "办公", "别墅", "高层", "多层",
})
_NON_SUBPARCEL_CHENG_SUFFIXES: tuple[str, ...] = (
    "新城", "老城", "古城", "商城", "大学城", "科学城", "生态城", "世纪城", "太阳城", "商业城",
)
_NARROWING_TAIL_RE = re.compile(
    r"(?:的)?(?:非深户生|非户籍生|非本市户籍[\u4e00-\u9fa5]{0,6}|原本地居民|本地居民|原居民子女|"
    r"村民子女|第五类生源|部分住宅|部分住户|部分区域|部分房产|部分散户)$"
)
_ENUM_ETC_TAIL_RE = re.compile(
    r"等(?:住宅小区|商品房|花园|小区|楼盘|大厦|住宅|区域|片区|范围|住户)?$"
)
_GENERIC_TRAILING_DESC_RE = re.compile(
    r"(?:的)?(?:适龄儿童少年|适龄儿童|常住户籍居民|常住户口居民|户籍居民|居民住宅|住宅小区|商品房住宅|商品房|"
    r"院内住宅|院内宿舍|原职工宿舍|职工宿舍|原有宿舍|原宿舍|业主子女|居民子女|职工子女|子弟|住户|住宅|楼盘)+$"
)
_SUFFIX_ALIGN_ESTATE_TUP: tuple[str, ...] = (
    "国际公寓", "花园", "家园", "佳园", "嘉园", "华庭", "华府", "名苑", "雅苑",
    "豪庭", "锦园", "御园", "公馆", "山庄", "大厦", "公寓", "宿舍", "大院",
    "新村", "府", "苑",
)
_CLAUSE_TOP_SPLIT_RE = re.compile(r"(?:^|(?<=[；;。\r\n]))\s*(?=[1-9][.、](?!\d))")
_STRICT_ONLY_PAREN_RE = re.compile(r"[（(\[【]\s*(?:仅含|只含|仅包括|只包括|仅限|限于)[:：\s]*([^（）()\[\]【】]+)[）)\]】]")
_NARROWED_CLAUSE_KW_RE = re.compile(
    r"(?:仅含|只含|仅包括|只包括|仅限|社区部分|部分村组|下列村组|单位宿舍|企事业单位|村民子女|村村民|第五类生源|原居民子女)"
)


def parse_zh_or_arabic_int(tok: str) -> int | None:
    """Parse an Arabic, Chinese (`一..九十九`), or Roman (`I..X`) positive integer."""
    s = canonicalize_zh_numerals(str(tok or "")).strip()
    if not s:
        return None
    if s.startswith("第") and len(s) > 1:
        s = s[1:].strip()
    if s in _ROMAN_TO_INT:
        return _ROMAN_TO_INT[s]
    if s.upper() in _ROMAN_TO_INT:
        return _ROMAN_TO_INT[s.upper()]
    if s.isdigit():
        v = int(s)
        return v if v >= 0 else None
    if all(c in _ZH_DIGIT_VAL or c == "十" for c in s):
        if s == "十":
            return 10
        if "十" in s:
            left, right = s.split("十", 1)
            tens = 1 if not left else _ZH_DIGIT_VAL.get(left, -1)
            ones = 0 if not right else _ZH_DIGIT_VAL.get(right, -1)
            if tens < 0 or ones < 0:
                return None
            return tens * 10 + ones
        val = 0
        for ch in s:
            d = _ZH_DIGIT_VAL.get(ch, -1)
            if d < 0:
                return None
            val = val * 10 + d
        return val
    return None


def extract_dot_brand_prefixes(
    public_texts: Iterable[str],
    dynamic_stops: set[str] | frozenset[str] = frozenset(),
) -> frozenset[str]:
    """Extract 2-4 Chinese-character developer brand prefixes attested before `·`/`•` in public corpus."""
    brands: set[str] = set()
    for raw in public_texts:
        if not raw:
            continue
        norm = canonicalize_zh_numerals(str(raw))
        for m in _DOT_BRAND_SCAN_RE.finditer(norm):
            cand = m.group(1).strip()
            if (
                2 <= len(cand) <= 4
                and cand not in dynamic_stops
                and not cand.endswith(_BRAND_REJECT_SUFFIX_TUP)
                and not any(k in cand for k in ("社区", "街道", "小学", "学校", "中学", "花园", "小区", "宿舍"))
            ):
                brands.add(cand)
    return frozenset(brands)


def _is_valid_synonym_inner(al_c: str) -> bool:
    if not al_c or len(al_c) < 2:
        return False
    if al_c in _GENERIC_BARE_PAREN_TYPES:
        return False
    return not any(k in al_c for k in _NON_SYNONYM_PAREN_KW)


def _clean_stem_token(raw: str, dynamic_stops: set[str] | frozenset[str] = frozenset()) -> str:
    s = canonicalize_zh_numerals(str(raw or "")).strip()
    s = re.sub(r"[\s·•“”\"'《》〈〉]+", "", s)
    s = re.sub(r"^(?:包括|包含|含以下|其中|即|含)[:：\s]*", "", s)
    for _ in range(2):
        s_etc = _ENUM_ETC_TAIL_RE.sub("", s)
        if len(re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]", s_etc)) >= 2:
            s = s_etc
        s = _NARROWING_TAIL_RE.sub("", s)
        s = _GENERIC_TRAILING_DESC_RE.sub("", s)
    ordered_stops = sorted(dynamic_stops, key=lambda x: (-len(x), x))
    for dst in ordered_stops:
        if len(dst) >= 3 and dst.endswith(("市", "区", "县")) and s.startswith(dst) and len(s) - len(dst) >= 3:
            s = s[len(dst) :]
            break
    return s.strip(" ，,、；;。：:-—/（）()[]【】")


def _expand_stem_variants(
    base_stem: str,
    *,
    brand_prefixes: frozenset[str] = frozenset(),
    conflicting_debranded_stems: frozenset[str] = frozenset(),
    dynamic_stops: set[str] | frozenset[str] = frozenset(),
) -> set[str]:
    """Build safe stem variants without stripping distinguishing entity suffixes (`花园` vs `佳园`)."""
    st = _clean_stem_token(base_stem, dynamic_stops)
    if len(st) < 2 or st.isdigit():
        return set()
    out: set[str] = {st}

    # City-bare prefix alignment (`长沙奥林匹克花园` -> `奥林匹克花园`, `长沙粮贸大厦` -> `粮贸大厦`)
    # NEVER strips district-bare stems (`天心`/`芙蓉`/`龙岗`/`光明`) so `天心饲料公司宿舍` never becomes `饲料公司宿舍`!
    for dst in dynamic_stops:
        if len(dst) >= 2 and not dst.endswith(("市", "区", "县")) and f"{dst}市" in dynamic_stops:
            if st.startswith(dst) and len(st) - len(dst) >= 4:
                rem_c = st[len(dst) :]
                if not rem_c.startswith(("银行", "农村", "农商", "理工", "大学", "学院", "师范", "医科", "铁路", "一中")):
                    out.add(rem_c)

    # `原<Community/Village>` -> `<Community/Village>` (`原综合场社区` -> `综合场社区`)
    if st.startswith("原") and st.endswith(("社区", "村")) and len(st) >= 4:
        out.add(st[1:])

    # `X小区` <-> `X` only when `len(X) >= 3` and `X` is a concrete proper name (never `花园` <-> `佳园`)
    for cur_xq in list(out):
        if cur_xq.endswith("小区") and len(cur_xq) - 2 >= 3:
            core_xq = cur_xq[:-2]
            if (
                core_xq not in dynamic_stops
                and not core_xq.isdigit()
                and parse_zh_or_arabic_int(core_xq) is None
                and not core_xq.endswith(("第一", "第二", "第三", "第四", "第五", "安置"))
            ):
                out.add(core_xq)

    # Generic sub-parcel / Latin-series dual stem:
    # 1) `<ChineseProject(>=3 chars)><LatinSeries(2..10 chars)>` -> keep full & Chinese base stem
    # 2) `<ChineseMegaProject(>=4 chars)><SubParcelChar>城` -> keep full & mega-project base stem
    m_lat_tail = re.match(r"^([\u4e00-\u9fa5]{3,})[A-Za-z]{2,10}$", st)
    if m_lat_tail and m_lat_tail.group(1) not in dynamic_stops:
        out.add(m_lat_tail.group(1))
    if (
        re.fullmatch(r"[\u4e00-\u9fa5]{6,}", st)
        and st.endswith("城")
        and not st.endswith(_NON_SUBPARCEL_CHENG_SUFFIXES)
    ):
        pre_c = st[:-2]
        if (
            len(pre_c) >= 4
            and pre_c not in dynamic_stops
            and not pre_c.endswith(_BRAND_REJECT_SUFFIX_TUP)
        ):
            out.add(pre_c)

    # Attested dot-brand prefix stripping (`五矿万境水岸` -> `万境水岸`), requiring >=4 Chinese chars remaining & zero conflict
    if brand_prefixes:
        for cur in list(out):
            for br in brand_prefixes:
                if cur.startswith(br):
                    rem = cur[len(br) :]
                    zh_cnt = len(re.findall(r"[\u4e00-\u9fa5]", rem))
                    if (
                        zh_cnt >= 4
                        and rem not in dynamic_stops
                        and rem not in conflicting_debranded_stems
                    ):
                        out.add(rem)
                        if rem.endswith("小区") and len(rem) - 2 >= 4:
                            out.add(rem[:-2])
    return {x for x in out if len(x) >= 2 and x not in dynamic_stops}


def _expand_int_span(a_tok: str, b_tok: str, max_span: int = 200) -> set[int]:
    va = parse_zh_or_arabic_int(a_tok)
    vb = parse_zh_or_arabic_int(b_tok)
    if va is None or vb is None or va <= 0 or vb < va or (vb - va) > max_span:
        return set()
    return set(range(va, vb + 1))


def _expand_phase_expr(expr: str) -> set[int]:
    """Expand phase expressions like `一期`, `一、二、三期`, `7-8期`, `II期`."""
    s = canonicalize_zh_numerals(expr).strip()
    s = re.sub(r"^(?:包括|包含|含|第)", "", s).strip()
    if s.endswith("期"):
        s = s[:-1].strip()
    if not s:
        return set()
    out: set[int] = set()
    for part in re.split(r"[、，,及和与/]+", s):
        p = part.strip()
        if not p:
            continue
        if p.endswith("期"):
            p = p[:-1].strip()
        if p.startswith("第") and len(p) > 1:
            p = p[1:].strip()
        m_rng = re.match(r"^([A-Za-zⅠ-Ⅹ0-9一二两三四五六七八九十]+)\s*(?:—|——|-|~|～|至)\s*([A-Za-zⅠ-Ⅹ0-9一二两三四五六七八九十]+)$", p)
        if m_rng:
            out.update(_expand_int_span(m_rng.group(1), m_rng.group(2), max_span=30))
        else:
            v = parse_zh_or_arabic_int(p)
            if v is not None and 1 <= v <= 30:
                out.add(v)
    return out


def _normalize_zone_token(tok: str) -> set[str]:
    """Normalize zone tokens (`南区`->`{'南区'}`, `D3区`->`{'D3'}`, `B2E2`->`{'B2E2'}`, `ABCD区`->`{'A','B','C','D'}`, `5片`->`{'5片'}`)."""
    s = canonicalize_zh_numerals(tok).strip()
    if not s:
        return set()
    if s.endswith("片") and len(s) >= 2:
        v_p = parse_zh_or_arabic_int(s[:-1].strip())
        if v_p is not None and 1 <= v_p <= 30:
            return {f"{v_p}片"}
        return set()
    if s.endswith("组团"):
        s = s[:-2].strip()
    elif s.endswith("区") and len(s) >= 2:
        core = s[:-1].strip()
        if core in {"东", "西", "南", "北", "中"}:
            return {f"{core}区"}
        v_zh = parse_zh_or_arabic_int(core)
        if v_zh is not None and 1 <= v_zh <= 30:
            return {f"{v_zh}区"}
        s = core
    if s in {"东", "西", "南", "北", "中"}:
        return {f"{s}区"}
    v_n = parse_zh_or_arabic_int(s)
    if v_n is not None and 1 <= v_n <= 30:
        return {f"{v_n}区"}
    su = s.upper()
    # Multi-letter concatenated zone (`ABCD` in `银港水晶城ABCD区`): strictly ascending distinct zone letters,
    # inherently excluding English brand/series words without any hardcoded word list.
    if re.fullmatch(r"[A-HJ-Z]{2,6}", su) and all(su[k] < su[k + 1] for k in range(len(su) - 1)):
        return set(su)
    if re.fullmatch(r"[A-Z]\d{0,2}(?:[A-Z]\d{1,2})*", su):
        return {su}
    return set()


def _expand_zone_expr(expr: str) -> set[str]:
    """Expand zone expressions (`D1区-D5区`, `C2、C3、B2E2、E4、E6、E7区`, `东、西区`, `ABCD区`, `1—4片`, `1、2、3片`)."""
    s = canonicalize_zh_numerals(expr).strip()
    s = re.sub(r"^(?:包括|包含|含)", "", s).strip()
    if not s:
        return set()
    is_pian = s.endswith("片")
    out: set[str] = set()
    for part in re.split(r"[、，,及和与/]+", s):
        p = part.strip()
        if not p:
            continue
        if is_pian:
            p_core = p[:-1].strip() if p.endswith("片") else p
            m_pr = re.match(r"^([0-9一二两三四五六七八九十]+)\s*(?:—|——|-|~|～|至)\s*([0-9一二两三四五六七八九十]+)$", p_core)
            if m_pr:
                for k in _expand_int_span(m_pr.group(1), m_pr.group(2), max_span=30):
                    out.add(f"{k}片")
                continue
            vp = parse_zh_or_arabic_int(p_core)
            if vp is not None and 1 <= vp <= 30:
                out.add(f"{vp}片")
            continue
        m_num_z = re.match(r"^([0-9一二两三四五六七八九十]+)区?\s*(?:—|——|-|~|～|至)\s*([0-9一二两三四五六七八九十]+)区?$", p)
        if m_num_z and s.endswith("区"):
            for k in _expand_int_span(m_num_z.group(1), m_num_z.group(2), max_span=30):
                out.add(f"{k}区")
            continue
        m_az = re.match(r"^([A-Za-z])(\d{1,2})(?:区|组团)?\s*(?:—|——|-|~|～|至)\s*([A-Za-z])?(\d{1,2})(?:区|组团)?$", p)
        if m_az:
            p1, n1, p2, n2 = m_az.group(1).upper(), int(m_az.group(2)), (m_az.group(3) or m_az.group(1)).upper(), int(m_az.group(4))
            if p1 == p2 and 0 <= n2 - n1 <= 50:
                for k in range(n1, n2 + 1):
                    out.add(f"{p1}{k}")
                continue
        m_let = re.match(r"^([A-Za-z])(?:区|组团)?\s*(?:—|——|-|~|～|至)\s*([A-Za-z])(?:区|组团)?$", p)
        if m_let:
            c1, c2 = ord(m_let.group(1).upper()), ord(m_let.group(2).upper())
            if 0 <= c2 - c1 <= 10:
                for c in range(c1, c2 + 1):
                    out.add(chr(c))
                continue
        out.update(_normalize_zone_token(p))
    return out


def _expand_building_expr(expr: str) -> set[str]:
    """Expand building expressions preserving letter prefixes (`A1－A9栋`, `1—21栋`, `2栋—8栋`, `第一、第二两栋`, `A、B两栋`)."""
    s = canonicalize_zh_numerals(expr).strip()
    s = re.sub(r"^(?:包括|包含|含)", "", s).strip()
    s = re.sub(r"两[栋幢座]$", "栋", s)
    if s.endswith(("栋", "幢", "座", "号楼")):
        s = re.sub(r"(?:号楼|栋|幢|座)$", "", s).strip()
    if not s:
        return set()
    out: set[str] = set()
    active_alpha = ""
    for part in re.split(r"[、，,及和与/]+", s):
        p = part.strip()
        if not p:
            continue
        p = re.sub(r"(?:两)?(?:号楼|栋|幢|座)$", "", p).strip()
        if p.startswith("第") and len(p) > 1:
            p = p[1:].strip()
        m_ar = re.match(
            r"^([A-Za-z]?)(\d{1,3})(?:号楼|栋|幢|座)?\s*(?:—|——|－|-|~|～|至)\s*([A-Za-z]?)(\d{1,3})(?:号楼|栋|幢|座)?$",
            p,
        )
        if m_ar:
            a1 = m_ar.group(1).upper() or active_alpha
            a2 = m_ar.group(3).upper() or a1
            n1, n2 = int(m_ar.group(2)), int(m_ar.group(4))
            if a1 == a2 and 0 <= n2 - n1 <= 300:
                active_alpha = a1
                for k in range(n1, n2 + 1):
                    out.add(f"{a1}{k}")
                continue
        m_single_a = re.match(r"^([A-Za-z])(\d{1,3})$", p)
        if m_single_a:
            active_alpha = m_single_a.group(1).upper()
            out.add(f"{active_alpha}{int(m_single_a.group(2))}")
            continue
        if re.fullmatch(r"[A-Za-z]", p):
            out.add(p.upper())
            continue
        v = parse_zh_or_arabic_int(p)
        if v is not None and 1 <= v <= 500:
            out.add(f"{active_alpha}{v}" if active_alpha else str(v))
    return out


def _road_stem_variants(road_name: str, dynamic_stops: set[str] | frozenset[str] = frozenset()) -> frozenset[str]:
    r = _clean_stem_token(road_name, dynamic_stops)
    if len(r) < 2:
        return frozenset()
    out = {r}
    # Align stacked `<RoadType><巷|弄>` (`r[:-1]` already ends with a road suffix in `_BARE_ROAD_SUFFIX_TUP`),
    # without conflating distinct parallel suffixes (`建湘路` vs `建湘巷`).
    if len(r) >= 4 and r[-1] in ("巷", "弄") and r[:-1].endswith(_BARE_ROAD_SUFFIX_TUP):
        out.add(r[:-1])
    # Align `芙蓉中路一段` -> keep `芙蓉中路一段` and base `芙蓉中路`
    m_sec = re.match(r"^(.+?(?:大道|东路|西路|南路|北路|中路|路|街))(?:[一二三四五1-5]段)$", r)
    if m_sec and len(m_sec.group(1)) >= 3:
        out.add(m_sec.group(1))
    return frozenset(out)


def _parse_door_tail_specs(tail_raw: str) -> tuple[tuple[tuple[int | None, int | None, str], ...], bool]:
    """Parse door numbers/ranges/parity from a road's tail text -> `(door_specs, has_unknown_narrowing)`."""
    t = canonicalize_zh_numerals(tail_raw).strip()
    if not t:
        return (), False

    has_unk = False
    if re.search(r"[东西南北][侧面边岸]|门面|[口桥]——|[口桥]—|[口桥]-|段内", t):
        has_unk = True

    if re.search(r"(?:所有|全部)门牌号?", t):
        return ((1, None, "any"),), has_unk

    # Detect global parity if only one parity appears in the whole tail
    has_odd_kw = "单号" in t
    has_even_kw = "双号" in t
    default_par = "odd" if (has_odd_kw and not has_even_kw) else ("even" if (has_even_kw and not has_odd_kw) else "any")

    specs: list[tuple[int | None, int | None, str]] = []
    # Split into parity-coherent chunks when both 单号 and 双号 appear (`单号：105—227，双号：102—162` or `1号——407号（单号）220——476号（双号）`)
    chunks: list[tuple[str, str]] = []
    if has_odd_kw and has_even_kw:
        # Prefix style: `单号...双号...`
        pos_odd = t.find("单号")
        pos_even = t.find("双号")
        # Check if suffix style `...（单号）...（双号）`
        suf_matches = list(re.finditer(r"([^单双]+?)[（(]?\s*(单号|双号)\s*[）)]?", t))
        if suf_matches and not re.match(r"^[（(：:\s]*(?:单号|双号)", t):
            for sm in suf_matches:
                chunks.append((sm.group(1), "odd" if sm.group(2) == "单号" else "even"))
        else:
            for m_p in re.finditer(r"(单号|双号)[:：\s]*([^单双]+)", t):
                chunks.append((m_p.group(2), "odd" if m_p.group(1) == "单号" else "even"))
    else:
        chunks.append((t, default_par))

    for ch_txt, par in chunks:
        used_spans: list[tuple[int, int]] = []
        # 1. Open-ended `136号以上的双号` / `136号以上`
        for m_up in re.finditer(r"(\d+)(?:-\d+|附\d+)?\s*号?\s*(?:及)?以上", ch_txt):
            lo = int(m_up.group(1))
            specs.append((lo, None, par))
            used_spans.append(m_up.span())
        # 2. Ranges `105—227`, `271至387-1号`, `1号—233号`
        for m_rg in re.finditer(
            r"(\d+)(?:-\d+|附\d+)?\s*号?\s*(?:——|—|－|--|-|~|～|至)\s*(\d+)(?:-\d+|附\d+)?\s*号?",
            ch_txt,
        ):
            sp = m_rg.span()
            if any(not (sp[1] <= u0 or sp[0] >= u1) for u0, u1 in used_spans):
                continue
            lo, hi = int(m_rg.group(1)), int(m_rg.group(2))
            if lo <= hi:
                specs.append((lo, hi, par))
                used_spans.append(sp)
        # 3. Discrete house numbers (`2、4号`, `2号和4号`, `115号`)
        #    Require either `号` nearby or pure number list under road-door context
        for m_list in re.finditer(r"(?<!\d)(\d+(?:-\d+|附\d+)?(?:\s*[、和与及]\s*\d+(?:-\d+|附\d+)?)*)\s*号", ch_txt):
            sp = m_list.span()
            if any(not (sp[1] <= u0 or sp[0] >= u1) for u0, u1 in used_spans):
                continue
            for n_str in re.findall(r"\d+(?:-\d+|附\d+)?", m_list.group(1)):
                v = int(re.match(r"^\d+", n_str).group(0))
                eff_p = par if par != "any" else ("odd" if v % 2 == 1 else "even")
                specs.append((v, v, eff_p))
            used_spans.append(sp)

    if not specs and (has_odd_kw or has_even_kw):
        if has_odd_kw and not has_even_kw:
            specs.append((None, None, "odd"))
            has_unk = True
        elif has_even_kw and not has_odd_kw:
            specs.append((None, None, "even"))
            has_unk = True

    dedup: list[tuple[int | None, int | None, str]] = []
    for item in specs:
        if item not in dedup:
            dedup.append(item)
    return tuple(dedup), has_unk


def _split_conjoined_entity_phrase(item: str) -> list[str]:
    """Split `A和B` / `A及B` / `A以及B` only when joining two distinct proper entities without tearing `春和景园`/`润和国际广场`."""
    parts_yiji = [p.strip() for p in item.split("以及") if p.strip()]
    out: list[str] = []
    for seg in parts_yiji:
        # Match `和` / `及` where left side ends with an entity/subscope word (len >= 3) and right side len >= 3
        m_he = re.match(
            r"^(.{2,30}?(?:小区|花园|佳园|家园|雅苑|名苑|华庭|豪庭|公馆|大厦|广场|山庄|新村|公寓|"
            r"宿舍|大院|疗养院|干休所|研究所|学院|大学|公司|安置房|世界|苑|府|城|期|区|栋|幢))[和及](.{3,40})$",
            seg,
        )
        if m_he and not re.match(r"^(?:的|内|其|周边|附近|以[东西南北]|[东西南北]向|[0-9一二三四五六七八九十]+[期区片栋幢号])", m_he.group(2)):
            out.append(m_he.group(1).strip())
            out.extend(_split_conjoined_entity_phrase(m_he.group(2).strip()))
        else:
            out.append(seg)
    return out


def _strip_clause_lead_qualifiers(seg: str) -> tuple[str, bool]:
    """Strip leading numbering, `包括：`, directional modifiers (`二环线以东的...`), or admin possessives (`东风路社区的...`).
    Returns `(cleaned_seg, had_narrowing_modifier)`."""
    s = seg.strip(" ，,、；;。\r\n\t")
    had_mod = False
    s = re.sub(r"^(?:[（(][一二三四五六七八九十0-9]+[）)]|[0-9]{1,2}[.、]|[一二三四五六七八九十]+、)\s*", "", s)
    s = re.sub(
        r"^(?:主要小区[、，,]?楼盘或单位宿舍包括|主要楼盘或单位宿舍包括|主要小区或楼盘包括|主要楼盘包括|主要小区包括|"
        r"(?:下列|以下)单位在学区范围内的原有宿舍|包括以下[\u4e00-\u9fa5]{1,6}|含以下[\u4e00-\u9fa5]{1,6}|"
        r"下列[\u4e00-\u9fa5]{1,4}|包括|包含|含以下|其中|即|含)[:：\s]*",
        "",
        s,
    ).strip()

    # Strip directional lead modifier before `的` (`二环线以东的美利新世界`, `人民路以南的东湖村`, `时代阳光大道以北、韶山路以东（洞井商贸城）的居民住宅`)
    m_dir_de = re.match(
        r"^.+?(?:以[东西南北内]|之[东西南北]|[东西南北][侧面边岸]|两侧)(?:[（(]([^（）()]+)[）)])?(?:范围内)?的(.{2,})$",
        s,
    )
    if m_dir_de:
        par_note, tail_de = (m_dir_de.group(1) or "").strip(), m_dir_de.group(2).strip()
        # Handle `韶山路以东（洞井商贸城）的居民住宅` where the entity name sits inside the paren before `的居民住宅`!
        if par_note and tail_de in {"居民住宅", "住宅", "住户", "适龄儿童", "户籍居民"}:
            s = par_note
        else:
            s = tail_de
        had_mod = True

    # Iteratively strip admin/compound possessive prefixes (`37号庭院内的王家垅社区的汽电宿舍1—9栋`, `三联村（广深铁路以东部分区域）：含祺润家园`,
    # `合围区域内以下小区或楼盘：恒大雅苑`)
    changed = True
    while changed:
        changed = False
        m_adm = re.match(
            r"^.+?(?:街道办事处|街道|社区|行政村|自然村|村|居委会|村委会|片区|庭院|范围|区域)"
            r"(?:[（(\[【][^（）()\[\]【】]*[）)\]】])?"
            r"(?:(?:中|内)?(?:以下[\u4e00-\u9fa5（）()、或]{1,12})?(?:的|：|:)|(?:中|内)的?)\s*(.{2,})$",
            s,
        )
        if m_adm:
            cand = m_adm.group(1).strip()
            if not re.match(r"^(?:原本地居民|本地居民|适龄儿童|所有企事业|村民子女|第五类|非深户)", cand):
                s = re.sub(r"^(?:包括|包含|含以下[\u4e00-\u9fa5]{0,4}|含)[:：\s]*", "", cand).strip()
                changed = True
    return s, had_mod


def _peel_entity_subscopes(
    raw_entity: str,
    *,
    brand_prefixes: frozenset[str] = frozenset(),
    conflicting_debranded_stems: frozenset[str] = frozenset(),
    dynamic_stops: set[str] | frozenset[str] = frozenset(),
) -> tuple[frozenset[str], frozenset[int], frozenset[str], frozenset[str], bool]:
    """Peel trailing building/zone/phase qualifiers right-to-left from one entity phrase.
    Returns `(stems, phases, zones, buildings, has_unknown_narrowing)`."""
    s = canonicalize_zh_numerals(raw_entity).strip()
    has_unk = False
    for _ in range(2):
        s_etc = _ENUM_ETC_TAIL_RE.sub("", s).strip()
        if len(re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]", s_etc)) >= 2:
            s = s_etc
        if _NARROWING_TAIL_RE.search(s):
            has_unk = True
            s = _NARROWING_TAIL_RE.sub("", s).strip()
        s = _GENERIC_TRAILING_DESC_RE.sub("", s).strip()
    if re.search(r"(?:及片内单位宿舍|及院内宿舍)$", s):
        s = re.sub(r"(?:及片内单位宿舍|及院内宿舍)$", "", s).strip()
    if re.search(r"(?:部分|局部|片区|以[东西南北]|[东西南北]侧)$", s) and not s.endswith(("东区", "西区", "南区", "北区", "中区")):
        has_unk = True
        s = re.sub(r"(?:部分|局部)$", "", s).strip()

    phases: set[int] = set()
    zones: set[str] = set()
    buildings: set[str] = set()

    for _ in range(4):
        prev = s
        # 1. Trailing building expression (`A1－A9栋`, `1—21栋`, `2栋—8栋`, `B12栋`, `第一、第二两栋`)
        m_bld = re.match(
            r"^(.{2,}?)((?:第?[A-Za-z0-9一二两三四五六七八九十]+(?:号楼|栋|幢|座)?\s*(?:[、———－\-~～至及和与]\s*第?[A-Za-z0-9一二两三四五六七八九十]+(?:两)?(?:号楼|栋|幢|座)?)+\s*(?:两)?(?:号楼|栋|幢|座)?)|(?:第?[A-Za-z]?\d{1,3}(?:号楼|栋|幢|座))|(?:第?[一二两三四五六七八九十]+(?:两)?(?:栋|幢|座)))$",
            s,
        )
        if m_bld and m_bld.group(2).endswith(("栋", "幢", "座", "号楼")):
            b_set = _expand_building_expr(m_bld.group(2))
            if b_set:
                buildings.update(b_set)
                s = m_bld.group(1).strip(" ，,、：:-—")
                continue

        # 2. Trailing explicit zone/group (`D1区-D5区`, `E7区`, `B2E2区`, `ABCD区`, `南区`, `E组团`, `1—4片`, `5片`)
        m_zn = re.match(
            r"^(.{2,}?)((?:[A-Za-z0-9一二两三四五六七八九十]{1,4}(?:区|组团|片)?\s*(?:[、———－\-~～至]\s*[A-Za-z0-9一二两三四五六七八九十]{1,4}(?:区|组团|片)?)+\s*(?:区|组团|片))|(?:[A-Za-z]{1,6}(?:区|组团))|(?:[A-Za-z]\d{1,2}(?:[A-Za-z]\d{1,2})*(?:区|组团))|(?:[东西南北中一二三四五六七八九十1-9]区)|(?:[0-9一二两三四五六七八九十]{1,2}片))$",
            s,
        )
        if m_zn:
            cand_head = m_zn.group(1).strip()
            z_raw = m_zn.group(2).strip()
            # For `片` (`桔园小区1..8片`, `国庆新村1—4片`), require >=3 Chinese chars in `cand_head` so `火炬二片` stays intact
            pian_ok = (not z_raw.endswith("片")) or (len(re.findall(r"[\u4e00-\u9fa5]", cand_head)) >= 3)
            # Never strip district names (`开福区`, `龙岗区`) or generic `小区`/`社区`/`片区`/`安置区`
            if pian_ok and not cand_head.endswith(("小", "社", "片", "学", "服务", "工业", "开发", "高新", "风景", "实验")):
                z_set = _expand_zone_expr(z_raw)
                if z_set:
                    zones.update(z_set)
                    s = cand_head.strip(" ，,、：:-—")
                    continue

        # 3. Trailing phase expression (`一、二、三期`, `7-8期`, `第一期`, `二期`, `II期`)
        m_ph = re.match(
            r"^(.{2,}?)((?:第?[A-Za-zⅠ-Ⅹ0-9一二两三四五六七八九十]+期?\s*(?:[、———－\-~～至]\s*第?[A-Za-zⅠ-Ⅹ0-9一二两三四五六七八九十]+)+\s*期)|(?:第?[A-Za-zⅠ-Ⅹ0-9一二两三四五六七八九十]+期))$",
            s,
        )
        if m_ph:
            p_set = _expand_phase_expr(m_ph.group(2))
            if p_set:
                phases.update(p_set)
                s = m_ph.group(1).strip(" ，,、：:-—")
                continue

        # 4. Trailing plot code without `区` on >=3-Chinese-char stem (`北辰三角洲C3`, `科大景园A`, `北辰三角洲B2E2`)
        m_bare_z = re.match(r"^(.+?[\u4e00-\u9fa5])([A-HJ-Z]\d{0,2}|B\dE\d)$", s)
        if m_bare_z and len(re.findall(r"[\u4e00-\u9fa5]", m_bare_z.group(1))) >= 3:
            z_set = _normalize_zone_token(m_bare_z.group(2))
            if z_set:
                zones.update(z_set)
                s = m_bare_z.group(1).strip()
                continue

        if s == prev:
            break

    stems = _expand_stem_variants(
        s,
        brand_prefixes=brand_prefixes,
        conflicting_debranded_stems=conflicting_debranded_stems,
        dynamic_stops=dynamic_stops,
    )
    return frozenset(stems), frozenset(phases), frozenset(zones), frozenset(buildings), has_unk


def _is_bare_subscope_token(tok: str) -> tuple[frozenset[int], frozenset[str], frozenset[str], str | None] | None:
    """If `tok` has NO estate stem of its own (e.g., `二期`, `七期（璞悦山）`, `C3`, `B2E2`, `E7区`, `B1-B19栋`, `46—49栋`),
    return `(phases, zones, buildings, paren_alias_or_None)`; else return `None`."""
    s = canonicalize_zh_numerals(tok).strip()
    if not s:
        return None
    alias_inner: str | None = None
    m_par = re.match(r"^([^（）()\[\]【】]+?)[（(\[【]([^（）()\[\]【】]+)[）)\]】]$", s)
    if m_par:
        head_cand, inner_cand = m_par.group(1).strip(), m_par.group(2).strip()
        inner_clean = _ALIAS_LEAD_RE.sub("", inner_cand).strip()
        if _is_valid_synonym_inner(inner_clean):
            s = head_cand
            alias_inner = inner_clean

    # `一期2栋` style combined bare phase + building
    m_pb = re.match(r"^(第?[0-9一二两三四五六七八九十Ⅰ-Ⅹ]+期)\s*([A-Za-z0-9一二两三四五六七八九十—\-~至、]+(?:号楼|栋|幢|座))$", s)
    if m_pb:
        ps = _expand_phase_expr(m_pb.group(1))
        bs = _expand_building_expr(m_pb.group(2))
        if ps and bs:
            return frozenset(ps), frozenset(), frozenset(bs), alias_inner

    if s.endswith("期"):
        ps = _expand_phase_expr(s)
        if ps:
            return frozenset(ps), frozenset(), frozenset(), alias_inner
    if s.endswith(("栋", "幢", "座", "号楼")):
        bs = _expand_building_expr(s)
        if bs:
            return frozenset(), frozenset(), frozenset(bs), alias_inner
    if re.fullmatch(r"(?:[A-Za-z]\d{0,2}(?:[A-Za-z]\d{1,2})*(?:区|组团)?|[东西南北中]区|[0-9一二两三四五六七八九十]{1,2}片)", s):
        zs = _expand_zone_expr(s)
        if zs:
            return frozenset(), frozenset(zs), frozenset(), alias_inner
    return None


def parse_site_scoped_specs(
    own_names: Iterable[str],
    *,
    fallback_group_name: str | None = None,
    brand_prefixes: frozenset[str] = frozenset(),
    conflicting_debranded_stems: frozenset[str] = frozenset(),
    dynamic_stops: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[ScopedNameSpec], bool]:
    """Parse site-side names into `(q_specs, is_bare_road_site)`.

    Coarse `fallback_group_name` (`kaifu:project:恒大御景天下`) is ONLY used when none of `own_names`
    carries any phase/zone/building/door sub-scope (v7 Section 3.1 rule 2).
    """
    raw_clean_entries: list[str] = []
    seen_e: set[str] = set()
    for nm in own_names:
        c = canonicalize_zh_numerals(str(nm or "")).strip()
        if c and c not in seen_e:
            seen_e.add(c)
            raw_clean_entries.append(c)

    parsed_entries: list[ScopedNameSpec] = []
    bare_road_flags: list[bool] = []

    def _parse_one_site_name(nm: str) -> tuple[ScopedNameSpec | None, bool]:
        s = _INLINE_TRANSITION_RE.sub("（暂定）", nm).strip()
        is_prov = False
        extra_aliases: list[str] = []

        def _site_paren_repl(m: re.Match[str]) -> str:
            nonlocal is_prov
            inner = m.group(1).strip()
            if _PROVISIONAL_PAREN_RE.match(inner):
                is_prov = True
                return ""
            al_c = _ALIAS_LEAD_RE.sub("", inner).strip()
            if _is_valid_synonym_inner(al_c):
                extra_aliases.append(al_c)
                return ""
            return ""

        s_no_par = re.sub(r"[（(\[【]([^（）()\[\]【】]+)[）)\]】]", _site_paren_repl, s).strip()
        if not s_no_par:
            return None, False

        # 1. Check `<Road><Num>号` site name (`幸福桥巷163号`, `藩城堤巷60号`, `车站北路316号`, `蔡锷北路387-1号`)
        m_door = re.match(
            r"^(.+?(?:大道|东路|西路|南路|北路|中路|支路|辅路|环路|公路|路|街|巷|弄|堤|里))\s*(\d+)(?:-\d+|附\d+)?\s*号(.*)$",
            s_no_par,
        )
        if m_door:
            rd_nm, num_s, rest = m_door.group(1).strip(), m_door.group(2), m_door.group(3).strip()
            if not rest or rest in {"院", "大院", "宿舍", "住宅", "小区"}:
                n_val = int(num_s)
                par = "odd" if (n_val % 2 == 1) else "even"
                r_stems = set(_road_stem_variants(rd_nm, dynamic_stops))
                # Also keep full surface name (e.g., `东风路七条巷115号` or `东风路232号`) in case policy names it verbatim
                full_cl = _clean_stem_token(s_no_par, dynamic_stops)
                if len(full_cl) >= 3:
                    r_stems.add(full_cl)
                return ScopedNameSpec(
                    stems=frozenset(r_stems),
                    phases=frozenset(),
                    zones=frozenset(),
                    buildings=frozenset(),
                    door_specs=((n_val, n_val, par),),
                    has_unknown_narrowing=False,
                    is_provisional=is_prov,
                ), False

        # 2. Check bare road site (`华夏路`, `藩城堤巷`), excluding digit-prefixed estate aliases like `80后街`
        c_bare = _clean_stem_token(s_no_par, dynamic_stops)
        if (
            len(c_bare) >= 2
            and c_bare.endswith(_BARE_ROAD_SUFFIX_TUP)
            and not re.match(r"^\d", c_bare)
            and not any(k in c_bare for k in ("花园", "小区", "大厦", "广场", "宿舍", "大院", "公馆", "新村", "市场", "学校", "小学", "中学", "医院"))
        ):
            r_stems = _road_stem_variants(c_bare, dynamic_stops)
            if r_stems:
                return ScopedNameSpec(
                    stems=r_stems,
                    phases=frozenset(),
                    zones=frozenset(),
                    buildings=frozenset(),
                    door_specs=(),
                    has_unknown_narrowing=False,
                    is_provisional=is_prov,
                ), True

        # 3. Standard estate / building / phase / zone site
        stems, phases, zones, blds, has_unk = _peel_entity_subscopes(
            s_no_par,
            brand_prefixes=brand_prefixes,
            conflicting_debranded_stems=conflicting_debranded_stems,
            dynamic_stops=dynamic_stops,
        )
        all_stems = set(stems)
        for al in extra_aliases:
            al_st, _, _, _, _ = _peel_entity_subscopes(
                al,
                brand_prefixes=brand_prefixes,
                conflicting_debranded_stems=conflicting_debranded_stems,
                dynamic_stops=dynamic_stops,
            )
            all_stems.update(al_st)
        if not all_stems:
            return None, False
        return ScopedNameSpec(
            stems=frozenset(all_stems),
            phases=phases,
            zones=zones,
            buildings=blds,
            door_specs=(),
            has_unknown_narrowing=has_unk,
            is_provisional=is_prov,
        ), False

    for nm in raw_clean_entries:
        sp, is_br = _parse_one_site_name(nm)
        if sp is not None:
            parsed_entries.append(sp)
            bare_road_flags.append(is_br)

    has_any_subscope = any(
        bool(sp.phases or sp.zones or sp.buildings or sp.door_specs)
        for sp in parsed_entries
    )
    if not has_any_subscope and fallback_group_name:
        g_sp, g_br = _parse_one_site_name(fallback_group_name)
        if g_sp is not None:
            if parsed_entries:
                # Merge fallback project stem into primary spec without creating a phantom multi-phase object
                p0 = parsed_entries[0]
                parsed_entries[0] = p0._replace(stems=frozenset(p0.stems | g_sp.stems))
            else:
                parsed_entries.append(g_sp)
                bare_road_flags.append(g_br)

    # Collapse duplicate / synonym entries that represent the exact same `(phases, zones, buildings, door_specs)`;
    # drop generic ancillary office label (`万悦山办公楼`) when sibling residential phases (`宏发万悦山一期/二期`) exist at same coord.
    if len(parsed_entries) > 1 and has_any_subscope:
        filtered = [
            sp for sp in parsed_entries
            if bool(sp.phases or sp.zones or sp.buildings or sp.door_specs)
            or not any(st.endswith(("办公楼", "写字楼", "商铺", "商业", "车库")) for st in sp.stems)
        ]
        if filtered:
            parsed_entries = filtered

    merged_by_scope: dict[tuple[frozenset[int], frozenset[str], frozenset[str], tuple[Any, ...]], ScopedNameSpec] = {}
    for sp in parsed_entries:
        # If an un-scoped alias entry (`万科城` from `buildings.json`) coexists with a scoped primary (`万科城二期B区`),
        # attach its extra stems onto the scoped entry instead of diluting the sub-scope!
        if has_any_subscope and not (sp.phases or sp.zones or sp.buildings or sp.door_specs):
            placed = False
            for k_sc, ex_sp in list(merged_by_scope.items()):
                if ex_sp.stems & sp.stems or any(a in b or b in a for a in sp.stems for b in ex_sp.stems):
                    merged_by_scope[k_sc] = ex_sp._replace(stems=frozenset(ex_sp.stems | sp.stems))
                    placed = True
            if placed:
                continue
        key = (sp.phases, sp.zones, sp.buildings, sp.door_specs)
        if key in merged_by_scope:
            prev_sp = merged_by_scope[key]
            merged_by_scope[key] = prev_sp._replace(
                stems=frozenset(prev_sp.stems | sp.stems),
                has_unknown_narrowing=bool(prev_sp.has_unknown_narrowing and sp.has_unknown_narrowing),
                is_provisional=bool(prev_sp.is_provisional or sp.is_provisional),
            )
        else:
            merged_by_scope[key] = sp

    final_specs = list(merged_by_scope.values())
    is_bare_road_site = bool(final_specs and all(bare_road_flags))
    return final_specs, is_bare_road_site


def _extract_top_level_bracket_spans(src: str) -> list[tuple[int, int, str]]:
    """Return `(start_idx, end_idx, inner_text)` for balanced `(...) / （...） / [...] / 【...】` spans at depth 0."""
    spans: list[tuple[int, int, str]] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch not in _OPEN_TO_KIND:
            i += 1
            continue
        stack = [_OPEN_TO_KIND[ch]]
        j = i + 1
        while j < n and stack:
            cj = src[j]
            if cj in _OPEN_TO_KIND:
                stack.append(_OPEN_TO_KIND[cj])
            elif cj in _CLOSE_TO_KIND:
                kd = _CLOSE_TO_KIND[cj]
                if stack[-1] == kd:
                    stack.pop()
                elif kd in stack:
                    while stack and stack[-1] != kd:
                        stack.pop()
                    if stack:
                        stack.pop()
            j += 1
        if not stack:
            spans.append((i, j, src[i + 1 : j - 1]))
            i = j
        else:
            i += 1
    return spans


def parse_policy_clause_specs(
    clause_text: str,
    *,
    is_exclusion: bool = False,
    brand_prefixes: frozenset[str] = frozenset(),
    conflicting_debranded_stems: frozenset[str] = frozenset(),
    dynamic_stops: set[str] | frozenset[str] = frozenset(),
) -> list[ScopedNameSpec]:
    """Parse one positive or negative policy clause into a list of `ScopedNameSpec` records."""
    if not clause_text or not str(clause_text).strip():
        return []

    text = canonicalize_zh_numerals(str(clause_text)).strip()
    if not is_exclusion:
        norm_segs: list[str] = []
        for _seg_tr in _split_top_level(text, "；;。\n"):
            _sb_tr = re.sub(r"^[0-9]{1,2}[.、]\s*", "", _seg_tr.strip()).strip()
            _m_tr = _CLAUSE_INLINE_TRANSITION_TARGET_RE.match(_sb_tr)
            if _m_tr and _m_tr.group(1).strip():
                norm_segs.append(f"[{_m_tr.group(1).strip()}]（暂定）")
            else:
                norm_segs.append(_INLINE_TRANSITION_RE.sub("（暂定）", _seg_tr))
        text = "；".join(norm_segs)
    else:
        text = _INLINE_TRANSITION_RE.sub("（暂定）", text)
    if is_exclusion:
        text = re.sub(r"^\s*(?:不含|不包含|不包括|不属(?:于)?|除去|除)[:：\s]*", "", text)
        text = re.sub(r"(?:不属于招生范围|不属招生范围|不在此列|除外|以外|外)\s*$", "", text).strip()

    specs_out: list[ScopedNameSpec] = []

    def _emit_illustrative_brackets(seg_str: str, force_prov: bool = False, force_unk: bool = False) -> None:
        if is_exclusion or not seg_str:
            return
        s_trim = seg_str.strip(" ，,、；;。")
        for sp0, sp1, inner_b in _extract_top_level_bracket_spans(s_trim):
            in_s = inner_b.strip()
            if not in_s or _EXC_ANY_RE.search(in_s):
                continue
            if re.match(r"^(?:包括|包含|含)[:：\s]*", in_s):
                _emit_from_phrase_list(in_s, inherited_stem="", force_prov=force_prov, force_unk=force_unk)
            elif re.match(r"^即[:：\s]*", in_s) and sp1 == len(s_trim) and s_trim[:sp0].strip().endswith(("片区", "区域", "范围")):
                _emit_from_phrase_list(in_s, inherited_stem="", force_prov=force_prov, force_unk=force_unk)

    def _is_boundary_or_regional_phrase(seg_str: str) -> bool:
        s_t = seg_str.strip()
        if not s_t:
            return True
        # Strip trailing balanced brackets when checking if the base head is a boundary/regional phrase
        # (`新安路以北的合围区域（含...）`, `良白路围合的片区（即...）`, `宝丽路（...）以南片区（含...）`)
        s_base = s_t
        spans_t = _extract_top_level_bracket_spans(s_base)
        while spans_t and spans_t[-1][1] == len(s_base) and spans_t[-1][0] > 0:
            s_base = s_base[: spans_t[-1][0]].strip()
            spans_t = _extract_top_level_bracket_spans(s_base)
        if not s_base:
            return False
        if re.search(r"以[东西南北]片区|(?:围成|围合|合围)(?:的)?(?:区域|范围|片区)?$", s_base):
            return True
        if _POS_BOUNDARY_LEFT_SCAN_RE.search(s_base[:3]) or re.match(r"^[东西南北]{1,2}[至起抵临达止]", s_base):
            return True
        if _POS_BOUNDARY_RIGHT_SCAN_RE.search(s_base) or re.search(
            r"(?:以[东西南北内]|之[东西南北]|(?!(?:[东西南北][侧面边]\s*(?:单号|双号|\d+号)))[东西南北][侧面边岸]|为界|一线)$",
            s_base,
        ):
            return True
        return False

    def _emit_from_phrase_list(
        phrase_blob: str,
        inherited_stem: str = "",
        force_prov: bool = False,
        force_unk: bool = False,
    ) -> None:
        active_stem = inherited_stem
        for major_seg in _split_top_level(phrase_blob, "；;。\r\n"):
            ms = major_seg.strip()
            if not ms:
                continue

            # If clause has `（仅含A、B、C）` / `（只含...）`, ONLY emit the strict inner list for this segment!
            strict_only_m = _STRICT_ONLY_PAREN_RE.search(ms)
            if strict_only_m and not is_exclusion:
                _emit_from_phrase_list(strict_only_m.group(1), inherited_stem="", force_prov=force_prov, force_unk=force_unk)
                continue

            # Split top-level entity-list colon lead-ins BEFORE comma splitting!
            # Examples:
            #   `沙湖桥街182号—198号（沙湖桥街门面双号）包括：兴通园、金达家园...`
            #   `...合围区域内以下小区或楼盘：恒大雅苑，圣爵菲斯...`
            #   `1.东方半岛社区（...），含以下花园：龙园意境华府...`
            #   `2.三联村（广深铁路以东部分区域）：含祺润家园...`
            #   `湘江世纪城（含...社区部分苑）：湘江豪庭...`
            #   `建湘村社区：1-42栋、46—49栋...`
            colon_parts = _split_top_level(ms, "：:")
            if len(colon_parts) == 2:
                c_left, c_right = colon_parts[0].strip(), colon_parts[1].strip()
                if (
                    c_left
                    and c_right
                    and not re.search(r"[东西南北]{1,2}[至起抵临达止]$", c_left)
                    and not c_left.endswith(_ROAD_DOOR_SUFFIX_TUP)
                    and not re.search(r"(?:单号|双号)$", c_left)
                ):
                    # Check `...）包括` / `...含以下花园` mid-segment lead-in
                    m_mid_inc = re.match(
                        r"^(.+?[）)\]】])\s*(?:主要楼盘包括|主要小区包括|包括|包含|含以下[\u4e00-\u9fa5]{0,6}|含)$",
                        c_left,
                    )
                    if m_mid_inc:
                        _emit_from_phrase_list(m_mid_inc.group(1), inherited_stem="", force_prov=force_prov, force_unk=force_unk)
                        _emit_from_phrase_list(c_right, inherited_stem="", force_prov=force_prov, force_unk=force_unk)
                        continue
                    # Pure list lead-in (`...合围区域内以下小区或楼盘`, `以下单位在学区范围内的原有宿舍`, `东方半岛社区（...），含以下花园`)
                    if re.search(
                        r"(?:包括|包含|含以下[\u4e00-\u9fa5]{0,6}|以下[\u4e00-\u9fa5（）()、或]{1,16}|原有宿舍|学区)$",
                        c_left,
                    ):
                        # If `c_left` had an earlier comma-separated positive part (`东方半岛社区（...），含以下花园`), emit earlier comma parts too
                        left_commas = _split_top_level(c_left, "，,")
                        if len(left_commas) > 1:
                            _emit_from_phrase_list("，".join(left_commas[:-1]), inherited_stem="", force_prov=force_prov, force_unk=force_unk)
                        _emit_from_phrase_list(c_right, inherited_stem="", force_prov=force_prov, force_unk=force_unk)
                        continue
                    # `<Community/Estate>（...）：<SubList>` (`2.三联村（广深铁路以东部分区域）：含祺润家园`, `建湘村社区：1-42栋`, `湘江世纪城（...）：湘江豪庭`)
                    if c_left.endswith(("社区", "村", "街道", "）", ")", "]", "】")):
                        left_clean, _ = _strip_clause_lead_qualifiers(c_left)
                        left_no_par = re.sub(r"[（(\[【][^（）()\[\]【】]*[）)\]】]", "", left_clean).strip()
                        inh_c = _clean_stem_token(left_no_par, dynamic_stops) if "," not in left_no_par and "，" not in left_no_par and "、" not in left_no_par else ""
                        # Emit left container with `force_unk=True` (since narrowed by `: SubList`) unless `c_right` starts with bare subscopes
                        first_r = _split_top_level(c_right, "、，,")[0].strip()
                        if _is_bare_subscope_token(first_r) is None:
                            _emit_from_phrase_list(c_left, inherited_stem="", force_prov=force_prov, force_unk=True)
                        _emit_from_phrase_list(c_right, inherited_stem=inh_c, force_prov=force_prov, force_unk=force_unk)
                        continue

            # Check cross-road house-number span (`五一西路928号——碧湾街6号`, `湘江中路515号——中山西路357号`)
            m_cross = re.match(
                r"^(?:包括[:：\s]*)?([\u4e00-\u9fa5]{2,12}?(?:大道|东路|西路|南路|北路|中路|支路|路|街|巷|弄|堤|里))\s*"
                r"(\d+(?:-\d+)?)\s*号?\s*(?:——|—|－|--|-|~|～|至)\s*"
                r"([\u4e00-\u9fa5]{2,12}?(?:大道|东路|西路|南路|北路|中路|支路|路|街|巷|弄|堤|里))\s*"
                r"(\d+(?:-\d+)?)\s*号?\s*$",
                ms,
            )
            if m_cross and m_cross.group(1) != m_cross.group(3):
                for r_nm in (m_cross.group(1), m_cross.group(3)):
                    rst = _road_stem_variants(r_nm, dynamic_stops)
                    if rst:
                        specs_out.append(ScopedNameSpec(rst, frozenset(), frozenset(), frozenset(), (), True, force_prov))
                continue

            # Check road + `的所有门牌号` (`教育街、巡道街的所有门牌号`, `又一村的所有门牌号`)
            m_all_doors = re.match(r"^(?:包括[:：\s]*)?([^：:（）()\[\]【】]+?)的?(?:所有|全部)门牌号?$", ms)
            if m_all_doors:
                for r_tok in re.split(r"[、，,和与及]+", m_all_doors.group(1)):
                    rst = _road_stem_variants(r_tok.strip(), dynamic_stops)
                    if rst:
                        specs_out.append(
                            ScopedNameSpec(rst, frozenset(), frozenset(), frozenset(), ((1, None, "any"),), bool(force_unk), force_prov)
                        )
                continue

            comma_segs = _split_top_level(ms, "，,")
            active_road_for_comma: frozenset[str] = frozenset()

            for c_seg in comma_segs:
                cs_raw = c_seg.strip()
                if not cs_raw:
                    continue

                # Only skip whole `cs_raw` if it has NO top-level `、` list of sibling items
                top_dun_raw = [x.strip() for x in _split_top_level(cs_raw, "、") if x.strip()]
                if len(top_dun_raw) <= 1 and _is_boundary_or_regional_phrase(cs_raw):
                    _emit_illustrative_brackets(cs_raw, force_prov=force_prov, force_unk=force_unk)
                    continue

                cs_stripped, had_lead_mod = _strip_clause_lead_qualifiers(cs_raw)
                if not cs_stripped:
                    continue

                dun_items_check = [x.strip() for x in _split_top_level(cs_stripped, "、") if x.strip()]
                if len(dun_items_check) <= 1 and _is_boundary_or_regional_phrase(cs_stripped):
                    _emit_illustrative_brackets(cs_stripped, force_prov=force_prov, force_unk=force_unk)
                    continue

                # Check road + door tail ONLY when there are no non-door proper estate items after `、`
                # (prevents `湘春路53号（省妇幼保健院）、馨域大厦、财富中心` from swallowing `馨域大厦`!)
                tail_dun_are_doors = all(
                    bool(re.match(r"^(?:单号|双号|\d+)", x)) for x in dun_items_check[1:]
                )
                m_rd_door = None
                if tail_dun_are_doors:
                    m_rd_door = re.match(
                        r"^([\u4e00-\u9fa5]{2,14}?(?:大道|东路|西路|南路|北路|中路|支路|辅路|环路|公路|路|街|巷|弄|堤|里)"
                        r"(?:[一二三四五1-5]段)?)\s*"
                        r"([（(：:\s]*(?:(?:[东西南北][侧面边]\s*)?(?:单号|双号)|[\u4e00-\u9fa5]{0,8}口\s*(?:——|—|-)|"
                        r"[\u4e00-\u9fa5]{0,6}口?\d+(?:-\d+|附\d+)?\s*(?:号|——|—|－|-|~|～|至|、)).*)$",
                        cs_stripped,
                    )
                    if not m_rd_door:
                        m_rd_door = re.match(
                            r"^([\u4e00-\u9fa5]{2,8}?)\s*(\d+\s*(?:——|—|－|-|~|～|至)\s*\d+\s*号.*)$",
                            cs_stripped,
                        )
                if m_rd_door:
                    r_name_raw, d_tail = m_rd_door.group(1).strip(), m_rd_door.group(2).strip()
                    # Check if `d_tail` has a proper alias paren like `1号（佳兆业新都汇家园）`
                    extra_door_alias: str | None = None
                    m_da = re.match(r"^(\d+(?:-\d+|附\d+)?\s*号)\s*[（(\[【]([^（）()\[\]【】]+)[）)\]】]\s*$", d_tail)
                    if m_da:
                        d_tail = m_da.group(1)
                        al_in = _ALIAS_LEAD_RE.sub("", m_da.group(2).strip()).strip()
                        if _is_valid_synonym_inner(al_in):
                            extra_door_alias = al_in
                    elif d_tail.startswith(("（", "(", "[", "【")) and d_tail.endswith(("）", ")", "]", "】")):
                        d_tail = d_tail[1:-1].strip()
                    d_specs, d_unk = _parse_door_tail_specs(d_tail)
                    if d_specs or d_unk:
                        rst = set(_road_stem_variants(r_name_raw, dynamic_stops))
                        if len(d_specs) == 1 and d_specs[0][0] is not None and d_specs[0][0] == d_specs[0][1] and not d_unk:
                            rst.add(_clean_stem_token(f"{r_name_raw}{d_specs[0][0]}号", dynamic_stops))
                        r_fset = frozenset(rst)
                        active_road_for_comma = r_fset
                        specs_out.append(
                            ScopedNameSpec(r_fset, frozenset(), frozenset(), frozenset(), d_specs, bool(d_unk or force_unk), force_prov)
                        )
                        if extra_door_alias:
                            st_da, ph_da, zn_da, bl_da, unk_da = _peel_entity_subscopes(
                                extra_door_alias,
                                brand_prefixes=brand_prefixes,
                                conflicting_debranded_stems=conflicting_debranded_stems,
                                dynamic_stops=dynamic_stops,
                            )
                            if st_da:
                                specs_out.append(
                                    ScopedNameSpec(st_da, ph_da, zn_da, bl_da, (), bool(unk_da or force_unk), force_prov)
                                )
                        continue

                # Continuation of same road's door specs after comma (`双号2号和4号、14-68号` after `学宫街单号1-73号`)
                if active_road_for_comma and re.match(r"^(?:单号|双号|\d+\s*(?:——|—|-|至)\s*\d+\s*号)", cs_stripped):
                    d_specs2, d_unk2 = _parse_door_tail_specs(cs_stripped)
                    if d_specs2:
                        specs_out.append(
                            ScopedNameSpec(
                                active_road_for_comma, frozenset(), frozenset(), frozenset(), d_specs2, bool(d_unk2 or force_unk), force_prov
                            )
                        )
                        continue
                else:
                    active_road_for_comma = frozenset()

                # Split `、` enumeration at bracket depth 0 while tracking `active_stem` for shared-stem omitted sub-scopes!
                dun_items = _split_top_level(cs_stripped, "、")
                idx_di = 0
                while idx_di < len(dun_items):
                    raw_it = dun_items[idx_di].strip()
                    idx_di += 1
                    if not raw_it:
                        continue

                    # Combine consecutive bare phase/zone/building lookahead tokens like `山语城一` + `二` + `三期`,
                    # `北辰三角洲C2` + `...` + `E7区`, or `桔园小区1` + `2` + `3` + `4` + `6` + `8片`!
                    if (
                        idx_di < len(dun_items)
                        and not any(bch in raw_it for bch in "（()）[]【】")
                        and not raw_it.endswith(("期", "区", "组团", "片", "栋", "幢", "座", "号"))
                    ):
                        j_la = idx_di
                        chain = [raw_it]
                        merged_chain = False
                        while j_la < len(dun_items):
                            nxt_la = dun_items[j_la].strip()
                            if any(bch in nxt_la for bch in "（()）[]【】"):
                                break
                            # Strip trailing generic desc on last chain element (`桔园小区1、...、8片居民住宅及片内单位宿舍`)
                            nxt_clean = _GENERIC_TRAILING_DESC_RE.sub("", re.sub(r"(?:及片内单位宿舍|及院内宿舍)$", "", nxt_la)).strip()
                            chain.append(nxt_clean)
                            if (
                                nxt_clean.endswith(("期", "栋", "幢", "座"))
                                or re.search(r"[A-Za-z0-9东西南北中]区$", nxt_clean)
                                or re.search(r"[0-9一二两三四五六七八九十]片$", nxt_clean)
                            ):
                                mids = chain[1:-1]
                                tail_tok = chain[-1]
                                if tail_tok.endswith("期") and all(parse_zh_or_arabic_int(x.rstrip("期")) is not None for x in mids):
                                    m_c0 = re.match(r"^(.*?)([0-9一二两三四五六七八九十Ⅰ-Ⅹ]+)$", chain[0])
                                    if m_c0 and (m_c0.group(1) or active_stem):
                                        stem_p = m_c0.group(1) or active_stem
                                        ph_expr = "、".join([m_c0.group(2), *mids, tail_tok])
                                        raw_it = f"{stem_p}{ph_expr}"
                                        idx_di = j_la + 1
                                        merged_chain = True
                                    break
                                if tail_tok.endswith("片") and all(parse_zh_or_arabic_int(x.rstrip("片")) is not None for x in mids):
                                    m_p0 = re.match(r"^(.+?[\u4e00-\u9fa5])([0-9一二两三四五六七八九十]+)$", chain[0])
                                    if m_p0 and len(re.findall(r"[\u4e00-\u9fa5]", m_p0.group(1))) >= 3:
                                        stem_pn = m_p0.group(1)
                                        pn_expr = "、".join([m_p0.group(2), *mids, tail_tok])
                                        raw_it = f"{stem_pn}{pn_expr}"
                                        idx_di = j_la + 1
                                        merged_chain = True
                                    break
                                if re.search(r"[A-Za-z0-9]区$", tail_tok) and all(_normalize_zone_token(x) for x in mids):
                                    m_z0 = re.match(r"^(.+?[\u4e00-\u9fa5])([A-Za-z]\d{0,2}(?:[A-Za-z]\d{1,2})*)$", chain[0])
                                    if m_z0:
                                        stem_z = m_z0.group(1)
                                        z_all = set(_normalize_zone_token(m_z0.group(2)))
                                        for xm in mids:
                                            z_all.update(_normalize_zone_token(xm))
                                        z_all.update(_expand_zone_expr(tail_tok))
                                        stems_z = _expand_stem_variants(
                                            stem_z,
                                            brand_prefixes=brand_prefixes,
                                            conflicting_debranded_stems=conflicting_debranded_stems,
                                            dynamic_stops=dynamic_stops,
                                        )
                                        if stems_z and z_all:
                                            active_stem = stem_z
                                            specs_out.append(
                                                ScopedNameSpec(
                                                    frozenset(stems_z), frozenset(), frozenset(z_all), frozenset(), (), bool(force_unk), force_prov
                                                )
                                            )
                                            idx_di = j_la + 1
                                            merged_chain = True
                                    break
                                if tail_tok.endswith(("栋", "幢", "座")) and all(
                                    re.fullmatch(r"[A-Za-z]?\d{1,3}|[一二两三四五六七八九十]+", x.rstrip("栋幢座")) for x in mids
                                ):
                                    m_b0 = re.match(r"^(.*?)([A-Za-z]?\d{1,3}|第?[一二两三四五六七八九十]+)$", chain[0])
                                    if m_b0 and (m_b0.group(1) or active_stem):
                                        stem_b = m_b0.group(1) or active_stem
                                        b_expr = "、".join([m_b0.group(2), *mids, tail_tok])
                                        raw_it = f"{stem_b}{b_expr}"
                                        idx_di = j_la + 1
                                        merged_chain = True
                                    break
                            j_la += 1
                        if merged_chain and raw_it.startswith(chain[0]) and len(chain) > 1 and raw_it == chain[0]:
                            continue

                    for sub_it in _split_conjoined_entity_phrase(raw_it):
                        it_s, _ = _strip_clause_lead_qualifiers(sub_it)
                        if not it_s:
                            continue
                        if _is_boundary_or_regional_phrase(it_s):
                            _emit_illustrative_brackets(it_s, force_prov=force_prov, force_unk=force_unk)
                            continue

                        # Peel item-level narrowing/provisional/generic tails BEFORE outer-bracket inspection
                        # (`[国都花园、...]的非深户生`, `嘉福长安郡（融信澜悦）住宅2026年暂在该校过渡`,
                        #  `林勘院（金福苑）院内宿舍`, `佳兆业四季佳苑（滨江四季）小区`, `友谊商城（东友星座）部分住宅`)
                        it_prov = force_prov
                        item_unk = force_unk
                        suffix_xq_after_par = False
                        for _ in range(3):
                            prev_it = it_s
                            s_etc_i = _ENUM_ETC_TAIL_RE.sub("", it_s).strip()
                            if len(re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]", s_etc_i)) >= 2:
                                it_s = s_etc_i
                            if _NARROWING_TAIL_RE.search(it_s):
                                item_unk = True
                                it_s = _NARROWING_TAIL_RE.sub("", it_s).strip()
                            it_s = _GENERIC_TRAILING_DESC_RE.sub("", it_s).strip()
                            if re.search(r"[）)\]】]小区$", it_s):
                                suffix_xq_after_par = True
                                it_s = it_s[:-2].strip()
                            sp_check = _extract_top_level_bracket_spans(it_s)
                            if sp_check and sp_check[-1][1] == len(it_s) and _PROVISIONAL_PAREN_RE.match(sp_check[-1][2].strip()):
                                it_prov = True
                                it_s = it_s[: sp_check[-1][0]].strip()
                            if it_s == prev_it:
                                break
                        if not it_s:
                            continue

                        # Check single `<Road><Num>号（<Alias/Unit>）` item inside a `、` list (`龙岗大道1号（佳兆业新都汇家园）`, `湘春路53号（省妇幼保健院）`)
                        m_item_rd = re.match(
                            r"^([\u4e00-\u9fa5]{2,14}?(?:大道|东路|西路|南路|北路|中路|支路|辅路|环路|公路|路|街|巷|弄|堤|里))"
                            r"\s*(\d+)(?:-\d+|附\d+)?\s*号(?:\s*[（(\[【]([^（）()\[\]【】]+)[）)\]】])?$",
                            it_s,
                        )
                        if m_item_rd:
                            rn_i, num_i, al_i = m_item_rd.group(1).strip(), int(m_item_rd.group(2)), (m_item_rd.group(3) or "").strip()
                            rst_i = set(_road_stem_variants(rn_i, dynamic_stops))
                            rst_i.add(_clean_stem_token(f"{rn_i}{num_i}号", dynamic_stops))
                            specs_out.append(
                                ScopedNameSpec(
                                    frozenset(rst_i),
                                    frozenset(),
                                    frozenset(),
                                    frozenset(),
                                    ((num_i, num_i, "odd" if num_i % 2 == 1 else "even"),),
                                    bool(item_unk),
                                    it_prov,
                                )
                            )
                            if al_i:
                                al_ic = _ALIAS_LEAD_RE.sub("", al_i).strip()
                                if _is_valid_synonym_inner(al_ic):
                                    st_ai, ph_ai, zn_ai, bl_ai, unk_ai = _peel_entity_subscopes(
                                        al_ic,
                                        brand_prefixes=brand_prefixes,
                                        conflicting_debranded_stems=conflicting_debranded_stems,
                                        dynamic_stops=dynamic_stops,
                                    )
                                    if st_ai:
                                        specs_out.append(
                                            ScopedNameSpec(st_ai, ph_ai, zn_ai, bl_ai, (), bool(unk_ai or item_unk), it_prov)
                                        )
                            continue

                        # Check bare sub-scope inheriting `active_stem` (`二期`, `七期（璞悦山）`, `B1-B19栋`, `46—49栋`)
                        bare_sub = _is_bare_subscope_token(it_s)
                        if bare_sub is not None and active_stem:
                            b_ph, b_zn, b_bl, b_alias = bare_sub
                            inh_stems = _expand_stem_variants(
                                active_stem,
                                brand_prefixes=brand_prefixes,
                                conflicting_debranded_stems=conflicting_debranded_stems,
                                dynamic_stops=dynamic_stops,
                            )
                            if inh_stems:
                                specs_out.append(
                                    ScopedNameSpec(frozenset(inh_stems), b_ph, b_zn, b_bl, (), bool(item_unk), it_prov)
                                )
                            if b_alias:
                                al_st = _expand_stem_variants(
                                    b_alias,
                                    brand_prefixes=brand_prefixes,
                                    conflicting_debranded_stems=conflicting_debranded_stems,
                                    dynamic_stops=dynamic_stops,
                                )
                                if al_st:
                                    specs_out.append(
                                        ScopedNameSpec(frozenset(al_st), frozenset(), frozenset(), frozenset(), (), bool(item_unk), it_prov)
                                    )
                            continue

                        # Check balanced outer bracket `<Head>(<Inner>)` / `<Head>[<Inner>]` / `[<Inner>]`
                        it_spans = _extract_top_level_bracket_spans(it_s)
                        if len(it_spans) == 1 and it_spans[0][1] == len(it_s):
                            sp_s, _, inner_raw = it_spans[0]
                            head_p = it_s[:sp_s].strip()
                            inner_p = inner_raw.strip()
                            if suffix_xq_after_par and head_p and not head_p.endswith("小区"):
                                head_p = f"{head_p}小区"

                            # Case 0: Headless bracket group (`[国都花园、...、佳兆业壹都汇]` after peeling `的非深户生`)
                            if not head_p:
                                _emit_from_phrase_list(inner_p, inherited_stem="", force_prov=it_prov, force_unk=item_unk)
                                continue

                            if _PROVISIONAL_PAREN_RE.match(inner_p):
                                it_prov = True
                                it_s = head_p
                            else:
                                # 1) Pure phase / zone / building narrowing inside brackets (`一、二期`, `7-8期`, `6-7区`, `D1区-D5区`, `1、2栋`, `包括一、二、三期`)
                                inner_strip_inc = re.sub(r"^(?:包括|包含|含)[:：\s]*", "", inner_p).strip()
                                p_try = _expand_phase_expr(inner_strip_inc) if inner_strip_inc.endswith("期") else set()
                                z_try = _expand_zone_expr(inner_strip_inc) if (not p_try and re.search(r"(?:区|组团|片)$", inner_strip_inc)) else set()
                                b_try = _expand_building_expr(inner_strip_inc) if (not p_try and not z_try and inner_strip_inc.endswith(("栋", "幢", "座", "号楼"))) else set()
                                if p_try or z_try or b_try:
                                    st_h, ph_h, zn_h, bl_h, unk_h = _peel_entity_subscopes(
                                        head_p,
                                        brand_prefixes=brand_prefixes,
                                        conflicting_debranded_stems=conflicting_debranded_stems,
                                        dynamic_stops=dynamic_stops,
                                    )
                                    # Guard `紫荆花园住宅A、B栋（2栋）` where `（2栋）` is a building count note on an already-scoped `A、B栋`
                                    eff_bl = bl_h if (len(bl_h) >= 2 and len(b_try) == 1 and next(iter(b_try)).isdigit()) else (bl_h | b_try)
                                    if st_h:
                                        active_stem = _clean_stem_token(head_p, dynamic_stops)
                                        specs_out.append(
                                            ScopedNameSpec(
                                                st_h,
                                                frozenset(ph_h | p_try),
                                                frozenset(zn_h | z_try),
                                                frozenset(eff_bl),
                                                (),
                                                bool(unk_h or item_unk),
                                                it_prov,
                                            )
                                        )
                                    continue

                                # 2) Nested or multi-item sub-estate / sub-phase enumeration (`大芬社区[含：...]`,
                                #    `平南社区（九州家园、榭丽花园...）`, `万科第五园小区（万科第五园一期、二期...）`, `奥林匹克花园（含贡一贡二贡三）`)
                                is_status_or_cozone_note = any(
                                    k in inner_p for k in ("共享", "双学区", "选择", "招生", "学区", "小学", "学校", "中学", "过渡", "暂定", "分房", "拆迁", "户籍", "居民")
                                )
                                head_clean = _clean_stem_token(head_p, dynamic_stops)
                                head_core = head_clean[:-2] if (head_clean.endswith("小区") and len(head_clean) > 4) else head_clean
                                is_admin_or_region_head = head_clean.endswith(("社区", "村", "街道", "片区", "区域", "范围", "南端", "北端", "东端", "西端"))
                                if not is_status_or_cozone_note and (
                                    "、" in inner_p or "，" in inner_p or "," in inner_p or re.match(r"^(?:含|包括|包含|即)[:：\s]*", inner_p)
                                ):
                                    st_h, ph_h, zn_h, bl_h, unk_h = _peel_entity_subscopes(
                                        head_p,
                                        brand_prefixes=brand_prefixes,
                                        conflicting_debranded_stems=conflicting_debranded_stems,
                                        dynamic_stops=dynamic_stops,
                                    )
                                    if re.match(r"^(?:含|包括|包含)", inner_p):
                                        if st_h:
                                            # Concrete estate `奥林匹克花园（含贡一贡二贡三）` / `王家垅1—21栋（含...）` keeps its own spec;
                                            # community/area `大芬社区[含：...]` / `马安堂社区（含...）` gets `has_unknown_narrowing=True` (Case 3B block hit only)
                                            specs_out.append(
                                                ScopedNameSpec(
                                                    st_h, ph_h, zn_h, bl_h, (),
                                                    bool(unk_h or item_unk or is_admin_or_region_head),
                                                    it_prov,
                                                )
                                            )
                                        _emit_from_phrase_list(
                                            inner_p,
                                            inherited_stem="" if is_admin_or_region_head else head_core,
                                            force_prov=it_prov,
                                            force_unk=item_unk,
                                        )
                                        continue
                                    # Non-`含` multi-item list (`平南社区（九州家园、榭丽花园、东方明珠、东方瑞景苑）` or `万科第五园小区（万科第五园一期、二期...）`)
                                    if is_admin_or_region_head and st_h:
                                        specs_out.append(ScopedNameSpec(st_h, ph_h, zn_h, bl_h, (), True, it_prov))
                                    _emit_from_phrase_list(
                                        inner_p,
                                        inherited_stem="" if is_admin_or_region_head else head_core,
                                        force_prov=it_prov,
                                        force_unk=item_unk,
                                    )
                                    continue

                                # 3) Street-address qualifier inside parens (`人造板厂宿舍（新河北堤1号）`)
                                m_addr_in = re.match(
                                    r"^([\u4e00-\u9fa5]{2,12}?(?:大道|东路|西路|南路|北路|中路|路|街|巷|弄|堤|里))\s*(\d+)(?:-\d+)?\s*号$",
                                    inner_p,
                                )
                                if m_addr_in:
                                    st_h, ph_h, zn_h, bl_h, _ = _peel_entity_subscopes(
                                        head_p,
                                        brand_prefixes=brand_prefixes,
                                        conflicting_debranded_stems=conflicting_debranded_stems,
                                        dynamic_stops=dynamic_stops,
                                    )
                                    if st_h:
                                        specs_out.append(
                                            ScopedNameSpec(st_h, ph_h, zn_h, frozenset(bl_h | {inner_p}), (), bool(item_unk), it_prov)
                                        )
                                    n_ad = int(m_addr_in.group(2))
                                    rst_ad = _road_stem_variants(m_addr_in.group(1), dynamic_stops)
                                    if rst_ad:
                                        specs_out.append(
                                            ScopedNameSpec(
                                                rst_ad, frozenset(), frozenset(), frozenset(),
                                                ((n_ad, n_ad, "odd" if n_ad % 2 == 1 else "even"),), bool(item_unk), it_prov,
                                            )
                                        )
                                    continue

                                # 4) Synonym / alias parens (`翡翠星光园（又名80后街）`, `龙威花园（龙威豪庭）`, `省高院宿舍（天平公寓）`, `滨江美寓（其中部分房产称为滨江丽园）`)
                                al_cand = _ALIAS_LEAD_RE.sub("", inner_p).strip()
                                is_partial_alias = inner_p.startswith(("其中部分", "部分房产"))
                                is_explicit_alias = (al_cand != inner_p) and not is_partial_alias
                                if al_cand and (is_explicit_alias or _is_valid_synonym_inner(al_cand)):
                                    st_h, ph_h, zn_h, bl_h, unk_h = _peel_entity_subscopes(
                                        head_p,
                                        brand_prefixes=brand_prefixes,
                                        conflicting_debranded_stems=conflicting_debranded_stems,
                                        dynamic_stops=dynamic_stops,
                                    )
                                    st_a, _, _, _, _ = _peel_entity_subscopes(
                                        al_cand,
                                        brand_prefixes=brand_prefixes,
                                        conflicting_debranded_stems=conflicting_debranded_stems,
                                        dynamic_stops=dynamic_stops,
                                    )
                                    if is_partial_alias:
                                        if st_h:
                                            specs_out.append(ScopedNameSpec(st_h, ph_h, zn_h, bl_h, (), bool(unk_h or item_unk), it_prov))
                                        if st_a:
                                            specs_out.append(ScopedNameSpec(st_a, ph_h, zn_h, bl_h, (), True, it_prov))
                                    else:
                                        merged_st = frozenset(st_h | st_a)
                                        if merged_st:
                                            active_stem = _clean_stem_token(head_p, dynamic_stops)
                                            specs_out.append(ScopedNameSpec(merged_st, ph_h, zn_h, bl_h, (), bool(unk_h or item_unk), it_prov))
                                    continue

                                # 5) Status / household / location / co-zoning note (`承翰来座山（布吉街道）`, `远洋新干线（此楼盘为...共享招生地段）`,
                                #    `荷韵园小区（拆迁安置的原本地居民且有分房单）`)
                                has_narrow_note = any(k in inner_p for k in ("部分", "居民", "户籍", "分房", "拆迁", "子弟", "商铺"))
                                st_h, ph_h, zn_h, bl_h, unk_h = _peel_entity_subscopes(
                                    head_p,
                                    brand_prefixes=brand_prefixes,
                                    conflicting_debranded_stems=conflicting_debranded_stems,
                                    dynamic_stops=dynamic_stops,
                                )
                                if st_h:
                                    specs_out.append(
                                        ScopedNameSpec(st_h, ph_h, zn_h, bl_h, (), bool(unk_h or item_unk or has_narrow_note), it_prov)
                                    )
                                continue

                        # Plain entity item (`万科第五园一期`, `太阳雨家园`, `沁园小区A1－A9栋`, `五园社区`)
                        it_no_par = re.sub(r"[（(\[【][^（）()\[\]【】]*[）)\]】]", "", it_s).strip()
                        st_e, ph_e, zn_e, bl_e, unk_e = _peel_entity_subscopes(
                            it_no_par,
                            brand_prefixes=brand_prefixes,
                            conflicting_debranded_stems=conflicting_debranded_stems,
                            dynamic_stops=dynamic_stops,
                        )
                        if st_e:
                            if ph_e or zn_e or bl_e:
                                raw_tr = it_no_par
                                for pat_tr in (
                                    r"(?:第?[A-Za-z0-9一二两三四五六七八九十]+(?:[、———－\-~～至][A-Za-z0-9一二两三四五六七八九十]+)*(?:号楼|栋|幢|座))$",
                                    r"(?:[A-Za-z0-9东西南北中一二两三四五六七八九十]+(?:[、———－\-~～至][A-Za-z0-9一二两三四五六七八九十]+)*(?:区|组团|片))$",
                                    r"(?:第?[A-Za-zⅠ-Ⅹ0-9一二两三四五六七八九十]+(?:[、———－\-~～至]第?[A-Za-zⅠ-Ⅹ0-9一二两三四五六七八九十]+)*期)$",
                                ):
                                    raw_tr = re.sub(pat_tr, "", raw_tr).strip()
                                if len(_clean_stem_token(raw_tr, dynamic_stops)) >= 2:
                                    active_stem = _clean_stem_token(raw_tr, dynamic_stops)
                            else:
                                active_stem = _clean_stem_token(it_no_par, dynamic_stops)
                            specs_out.append(ScopedNameSpec(st_e, ph_e, zn_e, bl_e, (), bool(unk_e or item_unk), it_prov))

    _emit_from_phrase_list(text)
    return specs_out


def _parity_matches(p_a: str, p_b: str) -> bool:
    return p_a == "any" or p_b == "any" or p_a == p_b


def _door_interval_covers(
    q_door: tuple[int | None, int | None, str],
    p_doors: Iterable[tuple[int | None, int | None, str]],
) -> bool:
    """Return True iff concrete query door interval `q_door` is completely covered by `p_doors`."""
    q_lo, q_hi, q_par = q_door
    if q_lo is None or q_hi is None:
        return False
    # Single house number (99.9% of door queries)
    if q_lo == q_hi:
        n = int(q_lo)
        n_par = "odd" if (n % 2 == 1) else "even"
        for p_lo, p_hi, p_par in p_doors:
            if p_lo is None:
                continue
            if n < int(p_lo):
                continue
            if p_hi is not None and n > int(p_hi):
                continue
            if _parity_matches(p_par, n_par):
                return True
        return False

    # Query door range `[q_lo, q_hi]` (check every integer in span if <= 500)
    if q_hi - q_lo <= 500:
        nums = [
            n for n in range(int(q_lo), int(q_hi) + 1)
            if _parity_matches(q_par, "odd" if n % 2 == 1 else "even")
        ]
        if not nums:
            return False
        p_list = list(p_doors)
        return all(_door_interval_covers((n, n, "odd" if n % 2 == 1 else "even"), p_list) for n in nums)
    return False


def _door_intervals_disjoint(
    q_doors: tuple[tuple[int | None, int | None, str], ...],
    p_doors: tuple[tuple[int | None, int | None, str], ...],
) -> bool:
    """Return True iff non-empty `q_doors` and `p_doors` have zero integer overlap under parity."""
    if not q_doors or not p_doors:
        return False
    for q_lo, q_hi, q_par in q_doors:
        lo1 = 1 if q_lo is None else int(q_lo)
        hi1 = 10**9 if q_hi is None else int(q_hi)
        eff_q_par = q_par
        if q_lo is not None and q_hi is not None and q_lo == q_hi and eff_q_par == "any":
            eff_q_par = "odd" if (int(q_lo) % 2 == 1) else "even"
        for p_lo, p_hi, p_par in p_doors:
            if not _parity_matches(eff_q_par, p_par):
                continue
            lo2 = 1 if p_lo is None else int(p_lo)
            hi2 = 10**9 if p_hi is None else int(p_hi)
            lo = max(lo1, lo2)
            hi = min(hi1, hi2)
            if lo > hi:
                continue
            req_par = p_par if eff_q_par == "any" else eff_q_par
            if req_par == "any":
                return False
            # At least one integer in `[lo, hi]` with parity `req_par`
            if lo < hi:
                return False
            if (lo % 2 == 1 and req_par == "odd") or (lo % 2 == 0 and req_par == "even"):
                return False
    return True


def is_q_spec_strictly_covered(
    q_spec: ScopedNameSpec,
    p_specs: Iterable[ScopedNameSpec],
    *,
    is_bare_road_q: bool = False,
) -> bool:
    """Check whether a single query sub-object `q_spec` is strictly covered (`has_unknown_narrowing == False`)
    by `p_specs` (including same-school non-cross-product union over phases, zones, buildings, or doors)."""
    if q_spec.has_unknown_narrowing:
        return False
    matched = [p for p in p_specs if not p.has_unknown_narrowing and bool(q_spec.stems & p.stems)]
    if not matched:
        return False

    if q_spec.door_specs:
        # Verbatim whole-address stem match (e.g., `东风路232号` in `不含东风路232号`)
        for p in matched:
            if not p.door_specs and not p.phases and not p.zones and not p.buildings:
                if any(re.search(r"\d+号$", st) for st in (q_spec.stems & p.stems)):
                    return True
        union_doors = [d for p in matched for d in p.door_specs]
        if not union_doors:
            return False
        return all(_door_interval_covers(qd, union_doors) for qd in q_spec.door_specs)

    if is_bare_road_q:
        # Bare road query (`华夏路`) is strictly covered ONLY by `所有门牌号` `(1, None, "any")`
        for p in matched:
            if (1, None, "any") in p.door_specs:
                return True
        return False

    est_p = [p for p in matched if not p.door_specs]
    if not est_p:
        return False

    for p in est_p:
        ph_ok = (not p.phases) or (bool(q_spec.phases) and q_spec.phases <= p.phases)
        zn_ok = (not p.zones) or (bool(q_spec.zones) and q_spec.zones <= p.zones)
        bl_ok = (not p.buildings) or (bool(q_spec.buildings) and q_spec.buildings <= p.buildings)
        if ph_ok and zn_ok and bl_ok:
            return True

    # Same-school union across single-dimension sub-scopes (no cross-product across `一期2栋` + `二期3栋`)
    if q_spec.phases and not q_spec.zones and not q_spec.buildings:
        u_ph: set[int] = set()
        for p in est_p:
            if p.phases and not p.zones and not p.buildings:
                u_ph.update(p.phases)
        if u_ph and q_spec.phases <= u_ph:
            return True

    if q_spec.zones and not q_spec.phases and not q_spec.buildings:
        u_zn: set[str] = set()
        for p in est_p:
            if p.zones and not p.phases and not p.buildings:
                u_zn.update(p.zones)
        if u_zn and q_spec.zones <= u_zn:
            return True

    if q_spec.buildings and not q_spec.phases and not q_spec.zones:
        u_bl: set[str] = set()
        for p in est_p:
            if p.buildings and not p.phases and not p.zones:
                u_bl.update(p.buildings)
        if u_bl and q_spec.buildings <= u_bl:
            return True

    return False


def _specs_have_compatible_overlap(
    q_spec: ScopedNameSpec,
    p_spec: ScopedNameSpec,
) -> bool:
    """Return True iff `q_spec` and `p_spec` share a stem AND have no explicit phase/zone/building/door conflict."""
    if not (q_spec.stems & p_spec.stems):
        return False
    if q_spec.door_specs and p_spec.door_specs:
        return not _door_intervals_disjoint(q_spec.door_specs, p_spec.door_specs)
    if q_spec.door_specs and not p_spec.door_specs:
        # A concrete `<Road><Num>号` query only overlaps an estate spec if they share the exact `<Road><Num>号` stem
        # or `p_spec` is a cross-road unknown-narrowing span (`五一西路928号——碧湾街6号`)
        if p_spec.has_unknown_narrowing:
            return True
        return any(re.search(r"\d+号$", st) for st in (q_spec.stems & p_spec.stems))
    if p_spec.door_specs and not q_spec.door_specs:
        # Policy has door numbers (`华夏路2-306双号`), query has no door number (`华夏路`) -> compatible road overlap
        return True
    if q_spec.phases and p_spec.phases and q_spec.phases.isdisjoint(p_spec.phases):
        return False
    if q_spec.zones and p_spec.zones and q_spec.zones.isdisjoint(p_spec.zones):
        return False
    if q_spec.buildings and p_spec.buildings and q_spec.buildings.isdisjoint(p_spec.buildings):
        return False
    return True


def split_school_independent_clauses(raw_texts: Iterable[str]) -> list[str]:
    """Split school policy texts into deduplicated independent clauses `C_1..C_m` at top-level bracket depth 0."""
    clauses: list[str] = []
    seen_sigs: set[str] = set()
    for raw in raw_texts:
        if not raw:
            continue
        t = canonicalize_zh_numerals(str(raw)).strip()
        if not t:
            continue
        # Insert newline before top-level `1. / 2. / 1、 / 2、` markers
        t_marked = _CLAUSE_TOP_SPLIT_RE.sub("\n", t)
        for seg in _split_top_level(t_marked, "；;。\r\n"):
            s = seg.strip()
            s_body = re.sub(r"^[0-9]{1,2}[.、]\s*", "", s).strip()
            sig = re.sub(r"[^\w\u4e00-\u9fff]", "", s_body)
            if sig and sig not in seen_sigs:
                seen_sigs.add(sig)
                clauses.append(s)
    return clauses


def _count_stated_directional_walls(road_head: str) -> int:
    """Count directional boundary wall phrases stated in `road_head` (including unresolved railway/park/lake walls)."""
    cnt = 0
    for m_s in re.finditer(r"([^，,；;。\n→：:]+?)(?:(?:以|之)[东西南北]|[东西南北][侧面边岸])", road_head):
        ph = m_s.group(1).strip(" 、-—")
        if ph and not re.search(r"(?:\d+号|\d+栋|\d+幢|单号|双号)$", ph):
            cnt += max(1, len([x for x in SPLIT_CONJ_RE.split(ph) if x.strip()]))
    for m_p in re.finditer(
        r"(?<![以东西南北])([东西南北]{1,2}(?:[和与及][东西南北]{1,2})?)[至起抵临达止][:：\s]*([^；;。\n，,→]+?)"
        r"(?=(?:[、\s]+(?=[东西南北]{1,2}(?:[和与及][东西南北]{1,2})?[至起抵临达止]))|[；;。\n，,→]|$)",
        road_head,
    ):
        d_tok = m_p.group(1)
        cnt += max(1, sum(1 for c in d_tok if c in "东西南北"))
    return cnt


def is_unrestricted_regional_enclosure_clause(raw_clause: str, pos_clause: str) -> bool:
    """Return True iff `raw_clause` grants general residential eligibility across a bounded road region
    (allowing illustrative `(包括...)` examples after `合围区域`, while rejecting `仅含...`, `社区部分`,
    standalone `包括：...` lists, `单位宿舍`/`村民子女`, and `<路名>以东的<具体小区>` modifiers)."""
    if not pos_clause or not pos_clause.strip():
        return False
    if not is_general_regional_branch(raw_clause):
        return False
    if _NARROWED_CLAUSE_KW_RE.search(raw_clause) or _STRICT_ONLY_PAREN_RE.search(raw_clause):
        return False
    cleaned, _ = preprocess_policy_branch(pos_clause)
    road_head = re.split(r"(?:主要小区|主要楼盘|包括|包含|含以下)[:：]", cleaned)[0].strip(" ，,、；;。")
    if not road_head:
        return False
    if re.match(r"^(?:[0-9]{1,2}[.、]\s*)?(?:包括|包含|含)[:：\s]", pos_clause.strip()):
        return False
    for m_de in re.finditer(r"(?:以[东西南北内]|之[东西南北]|[东西南北][侧面边岸]|两侧)的", road_head):
        tail_de = road_head[m_de.end() :].lstrip()
        if not re.match(
            r"^(?:[\u4e00-\u9fa5]{1,12}?(?:街道|镇|乡|新区|园区|片区|辖区)(?:[、，,和与及][\u4e00-\u9fa5]{1,12}?(?:街道|镇|乡|新区|园区|片区|辖区))*)?\s*(?:区域|范围|片区|辖区|地段|常住户口|户籍|适龄)",
            tail_de,
        ):
            return False
    if re.search(r"(?:以[东西南北内]|[东西南北][侧面边岸])\s*[：:]", road_head):
        return False
    if not any(kw in road_head for kw in ("以东", "以西", "以南", "以北", "至", "→", "--", "围", "以内", "范围内的")):
        return False
    return True


def compute_clause_verified_geometric_coverage(
    raw_clause: str,
    pos_clause: str,
    pts_geom: np.ndarray,
    named_geoms: dict[str, shapely.Geometry],
    *,
    ways: list[dict[str, Any]] | None = None,
    campus_xy: np.ndarray | None = None,
    valid_campus: bool = False,
    alias_to_main: dict[str, set[str]] | None = None,
    road_delta_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    cutoff_m: float = 1800.0,
) -> np.ndarray:
    """Return boolean mask `(nq,)` of queries genuinely covered by `raw_clause` as an unrestricted regional enclosure."""
    nq = len(pts_geom)
    cov = np.zeros(nq, dtype=bool)
    if nq == 0 or not is_unrestricted_regional_enclosure_clause(raw_clause, pos_clause):
        return cov

    # 1. Validated closed road-loop polygon (`in_cited_loop_j == +1`)
    _, _, polys = extract_school_roads_dirs_and_polygons(
        pos_clause,
        named_geoms,
        ways=ways,
        campus_xy=campus_xy,
        valid_campus=valid_campus,
        alias_to_main=alias_to_main,
    )
    if polys:
        u_poly = shapely.unary_union(polys) if len(polys) > 1 else polys[0]
        cov |= np.asarray(shapely.contains(shapely.buffer(u_poly, float(ROAD_SETBACK_TOL_M)), pts_geom), dtype=bool)
        return cov

    # 2. Bounded directional sub-zone with ALL stated walls resolved (or all 4 cardinal sides bounded)
    base_only = {k: v for k, v in named_geoms.items() if "/" not in k and "@" not in k}
    local_geoms: dict[str, shapely.Geometry] = dict(base_only) if base_only else dict(named_geoms)
    ways_by_name = _get_ways_by_name(ways)
    campus_pt = Point(campus_xy) if (valid_campus and campus_xy is not None) else None

    cleaned_b, _ = preprocess_policy_branch(pos_clause)
    road_head = re.split(r"(?:主要小区|主要楼盘|包括|包含|含以下)[:：]", cleaned_b)[0]
    _, raw_dr, _ = _extract_single_clause_roads_and_dirs(
        road_head,
        local_geoms,
        ways_by_name=ways_by_name,
        campus_pt=campus_pt,
        alias_to_main=alias_to_main,
    )
    drules = _filter_intra_subzone_step_conflicts(raw_dr)
    if not _is_bounded_subzone_group(drules, local_geoms):
        return cov

    stated_walls = _count_stated_directional_walls(road_head)
    covered_ax_signs = {(int(ax), int(sg)) for _, ax, sg in drules}
    all_four_sides = len(covered_ax_signs) == 4
    if stated_walls > len(raw_dr) and not all_four_sides:
        # Unresolved missing boundary wall (e.g. `铁路以西` / `火车站广场以北` in `燕山小学` clause 2) -> do not claim whole-box cover
        return cov

    sub_ok = np.ones(nq, dtype=bool)
    tol = float(ROAD_SETBACK_TOL_M)
    lim = float(cutoff_m)
    for rnm, ax, sg in drules:
        if road_delta_cache is not None and rnm in road_delta_cache:
            dx, dy, dist_r = road_delta_cache[rnm]
        else:
            lg = local_geoms.get(rnm)
            if lg is None:
                return np.zeros(nq, dtype=bool)
            sl = shapely.shortest_line(pts_geom, lg)
            ca = shapely.get_coordinates(sl).reshape(nq, 2, 2)
            dx = ca[:, 0, 0] - ca[:, 1, 0]
            dy = ca[:, 0, 1] - ca[:, 1, 1]
            dist_r = np.hypot(dx, dy)
            if road_delta_cache is not None:
                road_delta_cache[rnm] = (dx, dy, dist_r)
        delta = dx if int(ax) == 0 else dy
        sub_ok &= (dist_r <= lim) & (int(sg) * delta >= -tol)
        if not np.any(sub_ok):
            break
    return sub_ok


def compile_district_scoped_naming_priors(
    site_own_names_list: list[list[str]],
    site_fallback_groups: list[str | None],
    site_block_lists: list[list[str]],
    school_raw_clause_lists: list[list[str]],
    same_admin: np.ndarray,
    *,
    public_brand_corpus: Iterable[str] = (),
    dynamic_stops: set[str] | frozenset[str] = frozenset(),
    pts_geom: np.ndarray | None = None,
    named_geoms: dict[str, shapely.Geometry] | None = None,
    ways: list[dict[str, Any]] | None = None,
    camp_xy: np.ndarray | None = None,
    valid_c: np.ndarray | None = None,
    s_admin_in_dist: np.ndarray | None = None,
    alias_to_main: dict[str, set[str]] | None = None,
    road_delta_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    cutoff_m: float = 1800.0,
) -> dict[str, Any]:
    """Compute three-valued `(direct_net_hit, core_or_block_net_hit)` in `{-1.0, 0.0, +1.0}`
    plus `verified_pos_lift_pairs`, `verified_neg_exc_pairs`, and `verified_clause_cov_pairs` for one district."""
    nq = len(site_own_names_list)
    ns = len(school_raw_clause_lists)
    direct_net_hit = np.zeros((nq, ns), dtype=np.float32)
    core_or_block_net_hit = np.zeros((nq, ns), dtype=np.float32)
    verified_pos_lift_pairs: list[tuple[int, int]] = []
    verified_neg_exc_pairs: list[tuple[int, int]] = []
    verified_clause_cov_pairs: list[tuple[int, int]] = []

    if nq == 0 or ns == 0:
        return {
            "direct_net_hit": direct_net_hit,
            "core_or_block_net_hit": core_or_block_net_hit,
            "verified_pos_lift_pairs": verified_pos_lift_pairs,
            "verified_neg_exc_pairs": verified_neg_exc_pairs,
            "verified_clause_cov_pairs": verified_clause_cov_pairs,
            "brand_prefixes": frozenset(),
        }

    brand_prefixes = extract_dot_brand_prefixes(public_brand_corpus, dynamic_stops)

    # Detect any in-district de-branded stem collisions (`BrandA+X` vs `BrandB+X`) so distinct projects never merge
    debrand_owners: dict[str, set[str]] = collections.defaultdict(set)
    for nms in site_own_names_list:
        for nm in nms:
            c = _clean_stem_token(nm, dynamic_stops)
            # Strip trailing phase/zone/bldg superficially for collision check
            c_base = re.sub(r"(?:第?[A-Za-zⅠ-Ⅹ0-9一二两三四五六七八九十]+(?:期|区|组团|栋|幢|座))+$", "", c)
            for br in brand_prefixes:
                if c_base.startswith(br):
                    rem = c_base[len(br) :]
                    if len(re.findall(r"[\u4e00-\u9fa5]", rem)) >= 4:
                        debrand_owners[rem].add(c_base)
    # Also check un-prefixed distinct stems in district (`X` already exists alongside `BrandA+X`? No: `万境水岸` in policy vs `五矿万境水岸` in site IS the target match! Only block if `BrandA+X` and `BrandB+X` both exist!)
    conflicting_debranded = frozenset(rem for rem, fulls in debrand_owners.items() if len(fulls) >= 2)

    in_dist_s_mask = (
        np.asarray(s_admin_in_dist, dtype=bool)
        if s_admin_in_dist is not None
        else np.any(np.asarray(same_admin, dtype=np.float32) > 0.5, axis=0)
    )

    # 1. Pre-parse all schools' clauses
    s_clause_pos: list[list[list[ScopedNameSpec]]] = []
    s_clause_neg: list[list[list[ScopedNameSpec]]] = []
    s_clause_raw: list[list[str]] = []
    s_clause_pos_str: list[list[str]] = []
    s_all_pos: list[list[ScopedNameSpec]] = []
    s_all_neg: list[list[ScopedNameSpec]] = []
    s_geom_cov_cache: dict[tuple[int, int], np.ndarray] = {}

    pos_schools_by_stem: dict[str, set[int]] = collections.defaultdict(set)
    neg_schools_by_stem: dict[str, set[int]] = collections.defaultdict(set)
    cand_schools_by_stem: dict[str, set[int]] = collections.defaultdict(set)

    for si in range(ns):
        clauses = split_school_independent_clauses(school_raw_clause_lists[si])
        c_pos_list: list[list[ScopedNameSpec]] = []
        c_neg_list: list[list[ScopedNameSpec]] = []
        c_raw_list: list[str] = []
        c_pstr_list: list[str] = []
        flat_p: list[ScopedNameSpec] = []
        flat_n: list[ScopedNameSpec] = []

        for raw_c in clauses:
            p_str, n_str = split_positive_and_exclusion_clauses(raw_c)
            p_sps = parse_policy_clause_specs(
                p_str,
                is_exclusion=False,
                brand_prefixes=brand_prefixes,
                conflicting_debranded_stems=conflicting_debranded,
                dynamic_stops=dynamic_stops,
            ) if p_str else []
            n_sps = parse_policy_clause_specs(
                n_str,
                is_exclusion=True,
                brand_prefixes=brand_prefixes,
                conflicting_debranded_stems=conflicting_debranded,
                dynamic_stops=dynamic_stops,
            ) if n_str else []
            c_raw_list.append(raw_c)
            c_pstr_list.append(p_str)
            c_pos_list.append(p_sps)
            c_neg_list.append(n_sps)
            flat_p.extend(p_sps)
            flat_n.extend(n_sps)

        s_clause_raw.append(c_raw_list)
        s_clause_pos_str.append(c_pstr_list)
        s_clause_pos.append(c_pos_list)
        s_clause_neg.append(c_neg_list)
        s_all_pos.append(flat_p)
        s_all_neg.append(flat_n)

        for sp in flat_p:
            for st in sp.stems:
                cand_schools_by_stem[st].add(si)
                if bool(in_dist_s_mask[si]):
                    pos_schools_by_stem[st].add(si)
        for sp in flat_n:
            for st in sp.stems:
                cand_schools_by_stem[st].add(si)
                if bool(in_dist_s_mask[si]):
                    neg_schools_by_stem[st].add(si)

    def _get_clause_geom_cov(si: int, cj: int) -> np.ndarray:
        key = (si, cj)
        if key not in s_geom_cov_cache:
            if pts_geom is None or named_geoms is None or not bool(in_dist_s_mask[si]):
                s_geom_cov_cache[key] = np.zeros(nq, dtype=bool)
            else:
                v_c = bool(valid_c[si]) if valid_c is not None else False
                c_xy = camp_xy[si] if (camp_xy is not None and v_c) else None
                s_geom_cov_cache[key] = compute_clause_verified_geometric_coverage(
                    s_clause_raw[si][cj],
                    s_clause_pos_str[si][cj],
                    pts_geom,
                    named_geoms,
                    ways=ways,
                    campus_xy=c_xy,
                    valid_campus=v_c,
                    alias_to_main=alias_to_main,
                    road_delta_cache=road_delta_cache,
                    cutoff_m=cutoff_m,
                )
        return s_geom_cov_cache[key]

    # 2. Pre-parse all sites & build district-uniqueness-verified `<BareStem> <-> <BareStem><EntitySuffix>` map
    #    (Never strips suffixes on two different suffixed names, so `鑫天花园` vs `鑫天佳园` stays strictly disjoint!)
    site_parsed_list: list[tuple[list[ScopedNameSpec], bool]] = []
    all_site_stems: set[str] = set()
    for qi in range(nq):
        q_sps_i, is_br_i = parse_site_scoped_specs(
            site_own_names_list[qi],
            fallback_group_name=site_fallback_groups[qi],
            brand_prefixes=brand_prefixes,
            conflicting_debranded_stems=conflicting_debranded,
            dynamic_stops=dynamic_stops,
        )
        site_parsed_list.append((q_sps_i, is_br_i))
        if not is_br_i:
            for sp_i in q_sps_i:
                if not sp_i.door_specs:
                    all_site_stems.update(sp_i.stems)

    all_policy_stems = set(cand_schools_by_stem.keys())
    all_dist_stems = all_site_stems | all_policy_stems

    unambig_ext_map: dict[str, set[str]] = collections.defaultdict(set)
    ambig_ext_map: dict[str, frozenset[str]] = {}
    comm_ext_map: dict[str, str] = {}

    for b_st in sorted(all_dist_stems):
        if (
            len(re.findall(r"[\u4e00-\u9fa5]", b_st)) < 3
            or b_st in dynamic_stops
            or b_st.endswith(_ROAD_DOOR_SUFFIX_TUP)
            or b_st.endswith(("社区", "街道", "村", "片区", "小学", "学校", "中学"))
        ):
            continue
        ext_est = {
            f"{b_st}{suf}"
            for suf in _SUFFIX_ALIGN_ESTATE_TUP
            if f"{b_st}{suf}" in all_dist_stems
        }
        if len(ext_est) == 1:
            ext_only = next(iter(ext_est))
            both_in_pol = (b_st in all_policy_stems) and (ext_only in all_policy_stems)
            owners_b = pos_schools_by_stem.get(b_st, set()) | neg_schools_by_stem.get(b_st, set())
            owners_e = pos_schools_by_stem.get(ext_only, set()) | neg_schools_by_stem.get(ext_only, set())
            if both_in_pol and owners_b and owners_e and owners_b.isdisjoint(owners_e):
                ambig_ext_map[b_st] = frozenset(ext_est)
            else:
                unambig_ext_map[b_st].add(ext_only)
                unambig_ext_map[ext_only].add(b_st)
        elif len(ext_est) >= 2:
            ambig_ext_map[b_st] = frozenset(ext_est)
        elif f"{b_st}社区" in all_policy_stems:
            comm_ext_map[b_st] = f"{b_st}社区"

    # 3. Evaluate each site against candidate schools sharing any stem or block token
    sa_bool = np.asarray(same_admin, dtype=np.float32) > 0.5
    local_rd_cache = road_delta_cache if road_delta_cache is not None else {}
    if road_delta_cache is None:
        road_delta_cache = local_rd_cache

    for qi in range(nq):
        raw_q_specs, is_bare_road = site_parsed_list[qi]
        if raw_q_specs and not is_bare_road and unambig_ext_map:
            q_specs = [
                qsp._replace(
                    stems=frozenset(
                        qsp.stems
                        | {
                            ext_s
                            for st in qsp.stems
                            for ext_s in unambig_ext_map.get(st, ())
                        }
                    )
                )
                if not qsp.door_specs
                else qsp
                for qsp in raw_q_specs
            ]
        else:
            q_specs = raw_q_specs

        q_ambig_targets: set[str] = set()
        q_comm_targets: set[str] = set()
        if q_specs and not is_bare_road:
            for qsp in q_specs:
                if not qsp.door_specs:
                    for st in qsp.stems:
                        if st in ambig_ext_map:
                            q_ambig_targets.update(ambig_ext_map[st])
                        if st in comm_ext_map:
                            q_comm_targets.add(comm_ext_map[st])

        blk_stems: set[str] = set()
        for b_raw in site_block_lists[qi]:
            bc = _clean_stem_token(b_raw, dynamic_stops)
            if len(bc) >= 2 and bc not in dynamic_stops:
                blk_stems.add(bc)
                if bc.endswith("社区") and len(bc) - 2 >= 2 and (bc[:-2] + "社区") == bc:
                    blk_stems.add(bc[:-2] + "社区")
                elif not bc.endswith(("社区", "街道", "村", "片区")) and len(bc) >= 2:
                    blk_stems.add(bc + "社区")
                    blk_stems.add(bc + "片区")

        cand_s: set[int] = set()
        for qsp in q_specs:
            for st in qsp.stems:
                cand_s.update(cand_schools_by_stem.get(st, ()))
        for ast in q_ambig_targets:
            cand_s.update(cand_schools_by_stem.get(ast, ()))
        for cst in q_comm_targets:
            cand_s.update(cand_schools_by_stem.get(cst, ()))
        for bst in blk_stems:
            cand_s.update(cand_schools_by_stem.get(bst, ()))

        if not cand_s:
            continue

        is_general_estate_q = bool(
            q_specs
            and not is_bare_road
            and all(not (sp.phases or sp.zones or sp.buildings or sp.door_specs) for sp in q_specs)
        )

        for si in sorted(cand_s):
            p_all = s_all_pos[si]
            n_all = s_all_neg[si]

            # --- Step A: Check Case 1 (Clause-level explicit exclusion vs other clauses' whole-clause coverage) ---
            if q_specs and n_all and not is_bare_road:
                exc_clause_idxs: set[int] = set()
                for ck, n_ck in enumerate(s_clause_neg[si]):
                    if n_ck and all(is_q_spec_strictly_covered(qsp, n_ck, is_bare_road_q=False) for qsp in q_specs):
                        exc_clause_idxs.add(ck)

                if exc_clause_idxs:
                    other_pos_cov = False
                    other_geom_cov = False
                    n_clauses_si = len(s_clause_raw[si])
                    for cj in range(n_clauses_si):
                        if cj in exc_clause_idxs:
                            continue
                        p_cj = s_clause_pos[si][cj]
                        if p_cj and all(is_q_spec_strictly_covered(qsp, p_cj, is_bare_road_q=False) for qsp in q_specs):
                            other_pos_cov = True
                            break
                        if _get_clause_geom_cov(si, cj)[qi]:
                            other_geom_cov = True

                    if other_pos_cov:
                        direct_net_hit[qi, si] = 1.0
                        core_or_block_net_hit[qi, si] = 1.0
                        if bool(sa_bool[qi, si]):
                            verified_pos_lift_pairs.append((qi, si))
                        continue
                    if other_geom_cov:
                        # Local exclusion stays in `C_k`; whole-school naming stays `(0, 0)` and passes coverage to selector
                        direct_net_hit[qi, si] = 0.0
                        core_or_block_net_hit[qi, si] = 0.0
                        if bool(sa_bool[qi, si]):
                            verified_clause_cov_pairs.append((qi, si))
                        continue

                    # Genuine whole-school Case 1 exclusion: `(-1, -1)`
                    direct_net_hit[qi, si] = -1.0
                    core_or_block_net_hit[qi, si] = -1.0
                    if bool(sa_bool[qi, si]):
                        verified_neg_exc_pairs.append((qi, si))
                    continue

            # --- Step B: Check Case 2 (Strict positive subset `Q <= Pos(s)` with `has_unknown_narrowing == False`) ---
            if q_specs and p_all and all(
                is_q_spec_strictly_covered(qsp, p_all, is_bare_road_q=is_bare_road) for qsp in q_specs
            ):
                direct_net_hit[qi, si] = 1.0
                core_or_block_net_hit[qi, si] = 1.0
                if bool(sa_bool[qi, si]) and not is_bare_road:
                    verified_pos_lift_pairs.append((qi, si))
                continue

            # --- Step C: Check compatible overlap on `q_specs` (Case 3A vs Case 3B vs Case 4) ---
            overlapping_p: list[ScopedNameSpec] = []
            if q_specs and p_all:
                for qsp in q_specs:
                    for psp in p_all:
                        if _specs_have_compatible_overlap(qsp, psp):
                            overlapping_p.append(psp)

            if overlapping_p:
                # Case 3A: Site gives only general estate name, policy narrows by phase/zone/building,
                #          `si` is the unique in-district school mentioning that stem, and 0 schools exclude that stem!
                if is_general_estate_q and bool(sa_bool[qi, si]):
                    is_case_3a = False
                    for qsp in q_specs:
                        for psp in overlapping_p:
                            if psp.door_specs or psp.has_unknown_narrowing:
                                continue
                            if not (psp.phases or psp.zones or psp.buildings):
                                continue
                            shared_sts = qsp.stems & psp.stems
                            for st in shared_sts:
                                if st.endswith(_BARE_ROAD_SUFFIX_TUP):
                                    continue
                                pos_owners = pos_schools_by_stem.get(st, set())
                                neg_owners = neg_schools_by_stem.get(st, set())
                                if pos_owners == {si} and not neg_owners:
                                    is_case_3a = True
                                    break
                            if is_case_3a:
                                break
                        if is_case_3a:
                            break
                    if is_case_3a:
                        direct_net_hit[qi, si] = 1.0
                        core_or_block_net_hit[qi, si] = 1.0
                        continue

                # Otherwise compatible with ambiguity -> Case 3B `(0, +1)`
                direct_net_hit[qi, si] = 0.0
                core_or_block_net_hit[qi, si] = 1.0
                continue

            # --- Step D: Check `<Bare> -> <Bare>社区` (`大水坑` -> `大水坑社区`), multi-suffix ambiguity (`红星国际`), or `blk_stems` ---
            if q_comm_targets and is_general_estate_q and p_all:
                comm_ps = [psp for psp in p_all if not psp.door_specs and bool(q_comm_targets & psp.stems)]
                if comm_ps:
                    if any(not psp.has_unknown_narrowing and not (psp.phases or psp.zones or psp.buildings) for psp in comm_ps):
                        direct_net_hit[qi, si] = 1.0
                        core_or_block_net_hit[qi, si] = 1.0
                    else:
                        direct_net_hit[qi, si] = 0.0
                        core_or_block_net_hit[qi, si] = 1.0
                    continue

            if q_ambig_targets and p_all:
                amb_hit = any(
                    bool(q_ambig_targets & psp.stems)
                    and not psp.door_specs
                    and all(
                        (not qsp.phases or not psp.phases or not qsp.phases.isdisjoint(psp.phases))
                        and (not qsp.zones or not psp.zones or not qsp.zones.isdisjoint(psp.zones))
                        and (not qsp.buildings or not psp.buildings or not qsp.buildings.isdisjoint(psp.buildings))
                        for qsp in q_specs
                    )
                    for psp in p_all
                )
                if amb_hit:
                    direct_net_hit[qi, si] = 0.0
                    core_or_block_net_hit[qi, si] = 1.0
                    continue

            if blk_stems and p_all:
                blk_hit = any(bool(blk_stems & psp.stems) and not psp.door_specs for psp in p_all)
                if blk_hit:
                    direct_net_hit[qi, si] = 0.0
                    core_or_block_net_hit[qi, si] = 1.0
                    continue

            # Case 4: `(0, 0)`
            direct_net_hit[qi, si] = 0.0
            core_or_block_net_hit[qi, si] = 0.0

    return {
        "direct_net_hit": direct_net_hit,
        "core_or_block_net_hit": core_or_block_net_hit,
        "verified_pos_lift_pairs": verified_pos_lift_pairs,
        "verified_neg_exc_pairs": verified_neg_exc_pairs,
        "verified_clause_cov_pairs": verified_clause_cov_pairs,
        "brand_prefixes": brand_prefixes,
    }


# ---------------------------------------------------------------------------
# Wave-2 Zero-Leakage Inline Transition, Borrowed-Campus Carve-Out,
# Sub-Scope Qualification & Inverted-Stem Estate-Overlap Analyzer (`Mod1CpR1`)
# ---------------------------------------------------------------------------

_SCHOOL_BORROW_HEADER_RE = re.compile(
    r"[（(\[【][^）)\]】]*(?:暂在|借址|借用|寄宿于|在)\s*([^）)\]】，,；;。]+?)\s*(?:过渡|办学|借址办学|招生|校区过渡)[^）)\]】]*[）)\]】]"
)
_SCHOOL_FORMER_CAMPUS_RE = re.compile(
    r"[（(\[【]\s*原\s*([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)\s*(?:校区|小学|学校)\s*[）)\]】]"
)
_CLAUSE_INLINE_TRANSITION_TARGET_RE = re.compile(
    r"^(.*?)(?:住宅小区|商品房|住宅|楼盘|业主子女|适龄儿童)?\s*(?:\d{4}年|今年|本年度|目前|现阶段)?\s*(?:暂在|借址|委托)\s*([^，,；;。（）()\[\]【】]+?)\s*(?:过渡|办学|代招)\s*$"
)
_SELF_SCHOOL_PRONOUNS: frozenset[str] = frozenset({"该校", "本校", "我校区", "我校", "本校区", "该校区"})
_GENERIC_NON_PROPER_ESTATE_STEMS: frozenset[str] = frozenset({
    "住宅小区", "商品房小区", "安置小区", "农民安置房", "拆迁安置房", "保障房小区",
    "职工宿舍", "单位宿舍", "家属宿舍", "教师公寓", "人才公寓", "单身公寓", "商务公寓",
    "居民住宅", "院内宿舍", "院内住宅", "原有宿舍", "国际公寓", "花园小区",
})
_PREFIX_DISQUALIFY_RE = re.compile(
    r"(?:不含|不包含|不包括|除外|东至|西至|南至|北至|以东|以西|以南|以北|社区|街道|行政村)"
)
_POS_ADM_BOUNDARY_LEFT_RE = re.compile(
    r"(?:[东西南北]{1,2}[至起抵临达止]|[至抵临达止]|沿|起于|止于|起自)$"
)
_POS_ADM_VALID_LEFT_DELIM_RE = re.compile(
    r"(?:^|[；;，,、。：:\s（(\[【“\"'/—\-0-9.]|包括|包含|含|即|及|与|和|以及|招收|覆盖|辖|内|的|"
    r"街道办事处|街道|社区|片区|镇|乡|行政村|自然村|村)$"
)
_POS_ADM_BOUNDARY_RIGHT_RE = re.compile(
    r"^(?:[（(][^）)]*[）)])?\s*(?:[-—~～至][^，,；;。]{0,18}?)?"
    r"(?:以[东西南北内]|之[东西南北]|[东西南北][侧面边岸]|为界|一线|"
    r"(?:所)?(?:围成|围合|合围)|通道以[东西南北]|交汇处|交叉口|路口)"
)
_POS_ADM_NARROW_DOOR_RIGHT_RE = re.compile(
    r"^[（(：:\s]*(?:单号|双号|\d+[—\-~至]\d+|\d+号)"
)


def _clean_zh_alnum(s: str) -> str:
    return re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", canonicalize_zh_numerals(str(s or "")))


def _norm_public_school_name_clean(s: str) -> str:
    s_norm = canonicalize_zh_numerals(str(s or "")).strip()
    s_norm = re.sub(r"[（(][^）)]*(?:原|现|过渡|公办|民办|小学部|校区)[^）)]*[）)]", "", s_norm)
    return re.sub(r"[\s·•（）()]", "", s_norm)


def _text_alnum_sig_clean(s: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", canonicalize_zh_numerals(str(s or "")))


def _match_positive_admission_mention_safe(pos_raw: str, cand_names: set[str] | list[str]) -> float:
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
            if _POS_ADM_BOUNDARY_LEFT_RE.search(left_ctx):
                continue
            if _POS_ADM_BOUNDARY_RIGHT_RE.search(right_ctx):
                continue
            if idx > 0 and not _POS_ADM_VALID_LEFT_DELIM_RE.search(left_ctx):
                continue
            if cand.endswith(("路", "街", "道", "巷", "弄")) and _POS_ADM_NARROW_DOOR_RIGHT_RE.search(right_ctx):
                continue
            return 1.0
    return 0.0


def extract_inline_transition_clause_targets(
    pos_clause_text: str,
    *,
    brand_prefixes: frozenset[str] = frozenset(),
    conflicting_debranded_stems: frozenset[str] = frozenset(),
    dynamic_stops: set[str] | frozenset[str] = frozenset(),
) -> list[tuple[list[ScopedNameSpec], str]]:
    """Parse multi-item `<EstateList>2026年暂在<TargetSchool>过渡` subclauses before `_INLINE_TRANSITION_RE`
    strips the target school name or truncates enumeration items before the final `、` separator."""
    if not pos_clause_text or not str(pos_clause_text).strip():
        return []
    p_norm = canonicalize_zh_numerals(str(pos_clause_text)).strip()
    out: list[tuple[list[ScopedNameSpec], str]] = []
    for seg in re.split(r"[；;。\r\n]+", p_norm):
        seg_body = re.sub(r"^[0-9]{1,2}[.、]\s*", "", seg.strip()).strip()
        if not seg_body:
            continue
        m_tr = _CLAUSE_INLINE_TRANSITION_TARGET_RE.match(seg_body)
        if not m_tr:
            continue
        est_list_str, target_mention = m_tr.group(1).strip(), m_tr.group(2).strip()
        if not est_list_str or not target_mention:
            continue
        tr_specs = parse_policy_clause_specs(
            est_list_str,
            is_exclusion=False,
            brand_prefixes=brand_prefixes,
            conflicting_debranded_stems=conflicting_debranded_stems,
            dynamic_stops=dynamic_stops,
        )
        if tr_specs:
            tr_specs_prov = [sp._replace(is_provisional=True) for sp in tr_specs]
            out.append((tr_specs_prov, target_mention))
    return out


def _resolve_school_mention_in_district(
    mention_raw: str,
    school_ids: list[str],
    schools_csv: dict[str, dict[str, str]],
    raw_schools_by_id: dict[str, dict[str, Any]],
    district: str,
    exclude_si: int = -1,
) -> int | None:
    """Resolve a generic school/campus mention (e.g. from `在<Host>过渡` or `借址<Host>`) to an in-district school index."""
    m_clean = _norm_public_school_name_clean(mention_raw)
    m_clean = re.sub(r"^(?:原|现|新)", "", m_clean).strip()
    if len(m_clean) < 2 or m_clean in _SELF_SCHOOL_PRONOUNS:
        return None

    cands: list[tuple[int, int]] = []
    for si, sid in enumerate(school_ids):
        if si == exclude_si:
            continue
        sr = schools_csv.get(sid, {})
        if sr.get("district") and sr["district"] != district:
            continue
        names_si: list[str] = []
        if sr.get("name"):
            names_si.append(str(sr["name"]))
        rs = raw_schools_by_id.get(sid, {})
        for k in ("school_name", "campus_name", "general_school_name"):
            if rs.get(k):
                names_si.append(str(rs[k]))
        best_score = 0
        for nm in names_si:
            nc = _norm_public_school_name_clean(nm)
            nc_full = _clean_zh_alnum(nm)
            for target_n in (nc, nc_full):
                if not target_n:
                    continue
                if m_clean == target_n:
                    best_score = max(best_score, 100)
                elif len(m_clean) >= 3 and (m_clean in target_n or target_n in m_clean):
                    best_score = max(best_score, 50 + min(len(m_clean), len(target_n)))
                else:
                    m_no_sch = re.sub(r"(?:小学部|小学|学校|教育集团)", "", m_clean)
                    t_no_sch = re.sub(r"(?:小学部|小学|学校|教育集团)", "", target_n)
                    if len(m_no_sch) >= 4 and (m_no_sch == t_no_sch or m_no_sch in t_no_sch):
                        best_score = max(best_score, 40 + len(m_no_sch))
        if best_score > 0:
            cands.append((best_score, si))

    if not cands:
        return None
    cands.sort(key=lambda x: (-x[0], x[1]))
    if len(cands) >= 2 and cands[0][0] == cands[1][0]:
        return None
    return cands[0][1]


def _merge_public_tabular_catalog_dir(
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


def _build_enriched_school_clauses_clean(
    repo_root: Path,
    city_key: str,
    district: str,
    school_ids: list[str],
    schools_csv: dict[str, dict[str, str]],
    policy_csv: dict[str, list[dict[str, str]]],
    *,
    include_map_scope_text: bool = True,
) -> tuple[list[str], list[list[str]], list[dict[str, Any]]]:
    """Enrich `policy.csv` with whitelisted `data/{city}/raw/{district}/policy.json` fields."""
    p_path = repo_root / "data" / city_key / "raw" / district / "policy.json"
    raw_by_sid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    raw_policy_rows: list[dict[str, Any]] = []
    if p_path.is_file():
        doc = read_json(p_path)
        rows = doc.get("schools", []) if isinstance(doc, dict) else doc
        raw_policy_rows = list(rows)
        dist_schools = {sid: sr for sid, sr in schools_csv.items() if sr.get("district") == district}
        by_col = {
            int(sr["column_index"]): sid
            for sid, sr in dist_schools.items()
            if str(sr.get("column_index", "")).lstrip("-").isdigit()
        }
        by_nm: dict[str, list[str]] = collections.defaultdict(list)
        for sid, sr in dist_schools.items():
            by_nm[_norm_public_school_name_clean(sr.get("name", ""))].append(sid)

        for row in rows:
            sid = str(row.get("school_id", ""))
            if sid not in dist_schools:
                raw_nm = str(row.get("school_name_normalized") or row.get("school_name") or "")
                cands_nm = by_nm.get(_norm_public_school_name_clean(raw_nm), [])
                if len(cands_nm) == 1:
                    sid = cands_nm[0]
                elif int(row.get("column_index", -1)) in by_col:
                    sid = by_col[int(row.get("column_index", -1))]
                else:
                    raw_blob = _text_alnum_sig_clean(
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
                        clauses = [_text_alnum_sig_clean(p["text"]) for p in policy_csv.get(c_sid, []) if p.get("text")]
                        if clauses and sum(map(len, clauses)) >= 20 and all(c in raw_blob for c in clauses):
                            cands.append(c_sid)
                    sid = cands[0] if len(cands) == 1 else ""
            if sid:
                raw_by_sid[sid].append(row)

    s_pos_out: list[str] = []
    s_raw_clauses: list[list[str]] = []
    scope_fields = (
        ("policy_text", "scope_transcribed", "map_scope_text")
        if include_map_scope_text
        else ("policy_text", "scope_transcribed")
    )
    for sid in school_ids:
        base_texts = [
            canonicalize_zh_numerals(str(pr.get("text") or ""))
            for pr in policy_csv.get(sid, [])
            if pr.get("text")
        ]
        seen_sigs = {_text_alnum_sig_clean(t) for t in base_texts if _text_alnum_sig_clean(t)}
        all_texts = list(base_texts)

        for r_row in raw_by_sid.get(sid, ()):
            for fk in scope_fields:
                v = canonicalize_zh_numerals(str(r_row.get(fk) or "")).strip()
                sg = _text_alnum_sig_clean(v)
                if sg and all(sg not in ex_sg for ex_sg in seen_sigs):
                    all_texts.append(v)
                    seen_sigs.add(sg)
            for nk in ("named_list_text", "named_list_text_verbatim"):
                nv = canonicalize_zh_numerals(str(r_row.get(nk) or "")).strip()
                sg = _text_alnum_sig_clean(nv)
                if sg and all(sg not in ex_sg for ex_sg in seen_sigs):
                    all_texts.append(f"主要楼盘包括：{nv}")
                    seen_sigs.add(sg)
            for it in r_row.get("independent_texts") or ():
                if isinstance(it, dict):
                    st = canonicalize_zh_numerals(str(it.get("scope_text") or "")).strip()
                    sg = _text_alnum_sig_clean(st)
                    if sg and all(sg not in ex_sg for ex_sg in seen_sigs):
                        all_texts.append(st)
                        seen_sigs.add(sg)

        s_raw_clauses.append(all_texts)
        pos_parts = []
        for t in all_texts:
            p_sub, _ = split_positive_and_exclusion_clauses(t)
            if p_sub:
                pos_parts.append(p_sub)
        s_pos_out.append("；".join(pos_parts))

    return s_pos_out, s_raw_clauses, raw_policy_rows


class PublicDistrictRuleAnalyzer:
    """Zero-leakage, zero-hardcoding public syntactic & geometric rule analyzer with inverted-stem index
    and in-memory `(city_key, district)` caching (`< 3s` cold across all 12 districts; auto-skips synthetic test packs)."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
        self._base_catalogs: dict[str, Any] | None = None
        self._city_catalogs_cache: dict[str, dict[str, Any]] = {}
        self._city_ctx_cache: dict[str, tuple[str, str, tuple[str, ...]] | None] = {}
        self._district_static_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _get_base_catalogs(self) -> dict[str, Any]:
        if self._base_catalogs is None:
            schools_csv: dict[str, dict[str, str]] = {}
            sites_csv: dict[tuple[str, str], dict[str, str]] = {}
            policy_csv: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
            _merge_public_tabular_catalog_dir(
                self.repo_root / "data" / "tabular_catalog", schools_csv, sites_csv, policy_csv
            )
            self._base_catalogs = {
                "schools_csv": schools_csv,
                "sites_csv": sites_csv,
                "policy_csv": policy_csv,
            }
        return self._base_catalogs

    def _get_city_catalogs(self, city_key: str) -> dict[str, Any]:
        if city_key in self._city_catalogs_cache:
            return self._city_catalogs_cache[city_key]
        base = self._get_base_catalogs()
        schools_csv = dict(base["schools_csv"])
        sites_csv = dict(base["sites_csv"])
        policy_csv = collections.defaultdict(list, {k: list(v) for k, v in base["policy_csv"].items()})
        city_cat_dir = self.repo_root / "data" / city_key / "tabular_catalog"
        if (city_cat_dir / "schools.csv").is_file():
            _merge_public_tabular_catalog_dir(city_cat_dir, schools_csv, sites_csv, policy_csv)
        cat = {"schools_csv": schools_csv, "sites_csv": sites_csv, "policy_csv": policy_csv}
        self._city_catalogs_cache[city_key] = cat
        return cat

    def discover_city_context(self, district: str) -> tuple[str, str, tuple[str, ...]] | None:
        """Dynamically locate `(city_key, city_name_zh, city_districts)` strictly within whitelisted `_ALLOWED_CITIES`.
        Returns `None` for synthetic unit-test districts (e.g. `"D"`, `"测试区"`)."""
        d_str = str(district or "").strip()
        if not d_str:
            return None
        if d_str in self._city_ctx_cache:
            return self._city_ctx_cache[d_str]

        matched_ck: str | None = None
        for ck in sorted(_ALLOWED_CITIES):
            raw_d = self.repo_root / "data" / ck / "raw" / d_str
            if (raw_d / "sites.json").is_file() and (raw_d / "buildings.json").is_file():
                matched_ck = ck
                break
        if matched_ck is None:
            self._city_ctx_cache[d_str] = None
            return None

        cat = self._get_city_catalogs(matched_ck)
        schools_csv = cat["schools_csv"]
        city_zh = ""
        for sr in schools_csv.values():
            if sr.get("district") == d_str and sr.get("city"):
                city_zh = str(sr["city"]).strip()
                break
        if not city_zh:
            city_zh = matched_ck

        raw_city_dir = self.repo_root / "data" / matched_ck / "raw"
        city_districts = tuple(
            sub.name
            for sub in sorted(raw_city_dir.iterdir(), key=lambda p: p.name)
            if sub.is_dir() and (sub / "sites.json").is_file() and (sub / "buildings.json").is_file()
        )
        res = (matched_ck, city_zh, city_districts)
        self._city_ctx_cache[d_str] = res
        return res

    def get_district_analysis(
        self,
        district: str,
        pk: dict[str, Any],
        bnd: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Return public syntactic/geometric analysis & `est_only_cbnh` matrix, or `None` for synthetic packs."""
        if not all(k in pk for k in ("site_ids", "school_ids", "rule_records", "inc_sets", "exc_sets", "pol_mat", "valid_camp")):
            return None
        ctx = self.discover_city_context(district)
        if ctx is None:
            return None
        ck, city_zh, districts = ctx

        school_ids = [str(s) for s in pk["school_ids"]]
        site_ids = [str(s) for s in pk["site_ids"]]
        nq, ns = len(site_ids), len(school_ids)
        if nq == 0 or ns == 0:
            return None
        gp = np.asarray(bnd["geo_prior24"], dtype=np.float32)
        if gp.shape[:2] != (nq, ns):
            return None

        in_dist_s = tuple(bool(x) for x in np.any(gp[:, :, 9] > 0.5, axis=0).tolist())
        cache_key = (ck, district, nq, ns, site_ids[0], site_ids[-1], school_ids[0], school_ids[-1], in_dist_s)

        static_ana = self._district_static_cache.get(cache_key)
        if static_ana is None:
            raw_city_dir = self.repo_root / "data" / ck / "raw"
            raw_sites_list = read_json(raw_city_dir / district / "sites.json")
            raw_sites = {str(r["site_id"]): r for r in raw_sites_list if r.get("site_id") is not None}
            if not any(sid in raw_sites for sid in site_ids):
                return None

            cat = self._get_city_catalogs(ck)
            schools_csv = cat["schools_csv"]
            sites_csv = cat["sites_csv"]
            policy_csv = cat["policy_csv"]

            raw_schools_by_id: dict[str, dict[str, Any]] = {}
            sp_json = raw_city_dir / district / "schools.json"
            if sp_json.is_file():
                sdoc = read_json(sp_json)
                sitems = sdoc["schools"] if isinstance(sdoc, dict) and "schools" in sdoc else sdoc
                for sr in sitems:
                    sid_k = str(sr.get("school_id") or sr.get("id") or "")
                    if sid_k:
                        raw_schools_by_id[sid_k] = sr

            s_pos_raw, s_raw_clauses, raw_policy_rows = _build_enriched_school_clauses_clean(
                self.repo_root,
                ck,
                district,
                school_ids,
                schools_csv,
                policy_csv,
                include_map_scope_text=True,
            )

            dynamic_stops = {
                city_zh,
                f"{city_zh.rstrip('市')}市",
                city_zh.rstrip("市"),
                district,
                district.rstrip("区县市"),
                *(str(x).rstrip("区县市") for x in districts),
                *(str(x) for x in districts),
            } - {""}

            raw_blds = read_json(raw_city_dir / district / "buildings.json")
            base_brand_corpus: list[str] = [t for cl in s_raw_clauses for t in cl if ("·" in t or "•" in t)]
            for (dk, _), srow in sites_csv.items():
                if dk == district:
                    nm_s = srow.get("name") or ""
                    if "·" in nm_s or "•" in nm_s:
                        base_brand_corpus.append(str(nm_s))
            brands_est_cbnh = extract_dot_brand_prefixes(base_brand_corpus, dynamic_stops)

            full_brand_corpus = list(base_brand_corpus)
            for rec in raw_sites_list:
                for fk in ("name", "building_name"):
                    v_fk = rec.get(fk)
                    if v_fk and ("·" in str(v_fk) or "•" in str(v_fk)):
                        full_brand_corpus.append(str(v_fk))
            for rec in raw_blds:
                for fk in ("building_name", "building_name_original"):
                    v_fk = rec.get(fk)
                    if v_fk and ("·" in str(v_fk) or "•" in str(v_fk)):
                        full_brand_corpus.append(str(v_fk))
            brand_prefixes = extract_dot_brand_prefixes(full_brand_corpus, dynamic_stops)

            bld_by_id = {str(b["building_id"]): b for b in raw_blds if b.get("building_id")}
            bld_by_cgrp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            bld_by_name: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for b in raw_blds:
                if b.get("coordinate_group_id"):
                    bld_by_cgrp[str(b["coordinate_group_id"])].append(b)
                if b.get("building_name"):
                    bld_by_name[str(b["building_name"])].append(b)

            site_own_lists: list[list[str]] = []
            site_fb_groups: list[str | None] = []
            q_specs_list: list[tuple[list[ScopedNameSpec], bool]] = []
            q_surface_cands: list[list[str]] = []
            for sid in site_ids:
                sr = raw_sites.get(sid, {})
                raw_own: list[str] = []
                seen_raw_own: set[str] = set()

                def _push_raw(val: Any) -> None:
                    if val:
                        sv = str(val)
                        if sv not in seen_raw_own:
                            seen_raw_own.add(sv)
                            raw_own.append(sv)

                fb_g: str | None = None
                if (district, sid) in sites_csv:
                    _push_raw(sites_csv[(district, sid)].get("name"))
                for k in ("name", "building_name"):
                    _push_raw(sr.get(k))
                for k in ("building_names", "coordinate_group_building_names"):
                    for x in sr.get(k) or ():
                        _push_raw(x)
                gid_s = str(sr.get("group_id") or "")
                if ":project:" in gid_s:
                    fb_g = canonicalize_zh_numerals(gid_s.split(":project:", 1)[1])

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
                        _push_raw(br.get(bk))
                    for al in br.get("building_name_aliases") or ():
                        _push_raw(al)
                    for al_o in br.get("aliases") or ():
                        if isinstance(al_o, dict):
                            _push_raw(al_o.get("name"))
                        elif isinstance(al_o, str):
                            _push_raw(al_o)

                own_l = [canonicalize_zh_numerals(x) for x in raw_own]

                site_own_lists.append(own_l)
                site_fb_groups.append(fb_g)
                q_sps, is_br = parse_site_scoped_specs(
                    own_l,
                    fallback_group_name=fb_g,
                    brand_prefixes=brand_prefixes,
                    dynamic_stops=dynamic_stops,
                )
                q_specs_list.append((q_sps, is_br))
                surf = sorted({_clean_zh_alnum(x) for x in own_l if len(_clean_zh_alnum(x)) >= 2}, key=lambda s: (-len(s), s))
                q_surface_cands.append(surf)

            camp_xy: np.ndarray | None = None
            valid_c = np.asarray(pk["valid_camp"], dtype=bool)

            # 1. Borrowed-campus schools (`s_guest -> s_host`) & former-campus stems (`(原XX校区)`)
            borrowed_guest_to_host: dict[int, int | None] = {}
            former_campus_stems_by_s: dict[int, set[str]] = collections.defaultdict(set)
            for si, sid in enumerate(school_ids):
                if not in_dist_s[si]:
                    continue
                hdr_blobs: list[str] = []
                if sid in schools_csv and schools_csv[sid].get("name"):
                    hdr_blobs.append(str(schools_csv[sid]["name"]))
                rs = raw_schools_by_id.get(sid, {})
                for k in ("school_name", "campus_name", "remarks", "note"):
                    if rs.get(k):
                        hdr_blobs.append(str(rs[k]))
                s_norm_target = _norm_public_school_name_clean(schools_csv.get(sid, {}).get("name", ""))
                for pr in raw_policy_rows:
                    if str(pr.get("school_id", "")) == sid or (
                        s_norm_target and _norm_public_school_name_clean(str(pr.get("school_name", ""))) == s_norm_target
                    ):
                        for k in ("school_name", "remarks", "note"):
                            if pr.get(k):
                                hdr_blobs.append(str(pr[k]))

                host_idx: int | None = None
                is_borrowed = False
                for hb in hdr_blobs:
                    hb_norm = canonicalize_zh_numerals(hb)
                    for m_fc in _SCHOOL_FORMER_CAMPUS_RE.finditer(hb_norm):
                        fc_st = _clean_zh_alnum(m_fc.group(1))
                        if len(fc_st) >= 3 and fc_st not in dynamic_stops:
                            former_campus_stems_by_s[si].add(fc_st)
                    m_bh = _SCHOOL_BORROW_HEADER_RE.search(hb_norm)
                    if m_bh:
                        is_borrowed = True
                        host_cand = _resolve_school_mention_in_district(
                            m_bh.group(1), school_ids, schools_csv, raw_schools_by_id, district, exclude_si=si
                        )
                        if host_cand is not None:
                            host_idx = host_cand
                if is_borrowed and host_idx is None and bool(valid_c[si]):
                    if camp_xy is None:
                        camp_xy = recover_exact_campus_xy_from_pack(pk)
                    co_cands = [
                        sj
                        for sj in range(ns)
                        if sj != si
                        and in_dist_s[sj]
                        and bool(valid_c[sj])
                        and float(np.hypot(camp_xy[si, 0] - camp_xy[sj, 0], camp_xy[si, 1] - camp_xy[sj, 1])) <= 60.0
                    ]
                    if len(co_cands) == 1:
                        host_idx = co_cands[0]
                if is_borrowed:
                    borrowed_guest_to_host[si] = host_idx

            # 2. Inline transition clauses & positive/negative clause specs + inverted stem index for `R1` `est_only_cbnh`
            s_pos_specs_nonprov: list[list[ScopedNameSpec]] = [[] for _ in range(ns)]
            s_pos_specs_prov: list[list[ScopedNameSpec]] = [[] for _ in range(ns)]
            s_pos_specs_all: list[list[ScopedNameSpec]] = [[] for _ in range(ns)]
            s_neg_specs_all: list[list[ScopedNameSpec]] = [[] for _ in range(ns)]
            inline_transition_hits: list[tuple[int, int]] = []
            stem_to_school_psps: dict[str, list[tuple[int, ScopedNameSpec]]] = collections.defaultdict(list)

            # Inverted index for query stems on inline transitions
            q_by_nonroad_stem: dict[str, list[int]] = collections.defaultdict(list)
            for qi, (q_sps, is_br) in enumerate(q_specs_list):
                if q_sps and not is_br:
                    for st in {st for sp in q_sps for st in sp.stems}:
                        q_by_nonroad_stem[st].append(qi)

            for si in range(ns):
                if not in_dist_s[si]:
                    continue
                for raw_c in split_school_independent_clauses(s_raw_clauses[si]):
                    p_str, n_str = split_positive_and_exclusion_clauses(raw_c)
                    if n_str:
                        s_neg_specs_all[si].extend(
                            parse_policy_clause_specs(
                                n_str, is_exclusion=True, brand_prefixes=brand_prefixes, dynamic_stops=dynamic_stops
                            )
                        )
                    if not p_str:
                        continue
                    for tr_specs, target_mention in extract_inline_transition_clause_targets(
                        p_str, brand_prefixes=brand_prefixes, dynamic_stops=dynamic_stops
                    ):
                        if target_mention in _SELF_SCHOOL_PRONOUNS:
                            host_si: int | None = si
                        else:
                            host_si = _resolve_school_mention_in_district(
                                target_mention, school_ids, schools_csv, raw_schools_by_id, district
                            )
                        if host_si is not None:
                            cand_qis: set[int] = set()
                            for tsp in tr_specs:
                                for tst in tsp.stems:
                                    cand_qis.update(q_by_nonroad_stem.get(tst, ()))
                            for qi in sorted(cand_qis):
                                q_sps, is_br = q_specs_list[qi]
                                if q_sps and not is_br and all(
                                    is_q_spec_strictly_covered(qsp, tr_specs, is_bare_road_q=False) for qsp in q_sps
                                ):
                                    inline_transition_hits.append((qi, host_si))

                    p_sps = parse_policy_clause_specs(
                        p_str,
                        is_exclusion=False,
                        brand_prefixes=brand_prefixes,
                        dynamic_stops=dynamic_stops,
                    )
                    for sp in p_sps:
                        s_pos_specs_all[si].append(sp)
                        if sp.is_provisional:
                            s_pos_specs_prov[si].append(sp)
                        else:
                            s_pos_specs_nonprov[si].append(sp)

                    extra_brands = tuple(brand_prefixes - brands_est_cbnh)
                    p_sps_est = (
                        p_sps
                        if (not extra_brands or not any(eb in p_str for eb in extra_brands))
                        else parse_policy_clause_specs(
                            p_str,
                            is_exclusion=False,
                            brand_prefixes=brands_est_cbnh,
                            dynamic_stops=dynamic_stops,
                        )
                    )
                    for psp in p_sps_est:
                        if psp.door_specs:
                            continue
                        for st in psp.stems:
                            if not st.endswith(_BARE_ROAD_SUFFIX_TUP) and not st.endswith(("社区", "街道", "村", "片区")):
                                stem_to_school_psps[st].append((si, psp))

            est_only_cbnh = np.zeros((nq, ns), dtype=bool)
            extra_brands_q = tuple(brand_prefixes - brands_est_cbnh)
            for qi in range(nq):
                if not extra_brands_q or not any(
                    eb in nm_q
                    for nm_q in (*site_own_lists[qi], *( [site_fb_groups[qi]] if site_fb_groups[qi] else [] ))
                    for eb in extra_brands_q
                ):
                    q_sps_e, is_br_e = q_specs_list[qi]
                else:
                    q_sps_e, is_br_e = parse_site_scoped_specs(
                        site_own_lists[qi],
                        fallback_group_name=site_fb_groups[qi],
                        brand_prefixes=brands_est_cbnh,
                        dynamic_stops=dynamic_stops,
                    )
                if not q_sps_e or is_br_e:
                    continue
                for qsp in q_sps_e:
                    for st in qsp.stems:
                        for si, psp in stem_to_school_psps.get(st, ()):
                            if not est_only_cbnh[qi, si] and _specs_have_compatible_overlap(qsp, psp):
                                est_only_cbnh[qi, si] = True

            # 3. Dotless 2..4-char Developer-Prefix Alignment (unique owner & zero negative collision)
            policy_proper_stems: dict[str, set[int]] = collections.defaultdict(set)
            neg_policy_stems: set[str] = set()
            for si in range(ns):
                if not in_dist_s[si]:
                    continue
                for nsp in s_neg_specs_all[si]:
                    neg_policy_stems.update(nsp.stems)
                for psp in s_pos_specs_nonprov[si]:
                    if psp.door_specs or psp.has_unknown_narrowing or psp.phases or psp.zones or psp.buildings:
                        continue
                    for st in psp.stems:
                        if (
                            len(re.findall(r"[\u4e00-\u9fa5]", st)) >= 4
                            and st.endswith(_ESTATE_ENTITY_TAIL_TUP)
                            and not st.endswith(_BARE_ROAD_SUFFIX_TUP)
                            and st not in _GENERIC_NON_PROPER_ESTATE_STEMS
                            and st not in dynamic_stops
                        ):
                            policy_proper_stems[st].add(si)

            prefixed_owners_by_pst: dict[str, set[str]] = collections.defaultdict(set)
            site_pst_matches: list[tuple[int, str]] = []
            for qi in range(nq):
                q_sps, is_br = q_specs_list[qi]
                if is_br or not q_sps:
                    continue
                if any(bool(sp.phases or sp.zones or sp.buildings or sp.door_specs or sp.has_unknown_narrowing) for sp in q_sps):
                    continue
                q_sts = {st for sp in q_sps for st in sp.stems}
                for qst in q_sts:
                    for pref_len in (2, 3, 4):
                        if len(qst) >= pref_len + 4:
                            pst = qst[pref_len:]
                            if pst in policy_proper_stems:
                                pref = qst[:pref_len]
                                if (
                                    re.fullmatch(r"[\u4e00-\u9fa5]{2,4}", pref)
                                    and not _PREFIX_DISQUALIFY_RE.search(pref)
                                    and pref not in dynamic_stops
                                ):
                                    prefixed_owners_by_pst[pst].add(qst)
                                    site_pst_matches.append((qi, pst))

            dotless_prefix_pos_pairs: set[tuple[int, int]] = set()
            for qi, pst in site_pst_matches:
                if len(prefixed_owners_by_pst[pst]) == 1 and pst not in neg_policy_stems:
                    owners_si = policy_proper_stems[pst]
                    if len(owners_si) == 1:
                        dotless_prefix_pos_pairs.add((qi, next(iter(owners_si))))

            borrowed_host_carveout_pairs: set[tuple[int, int, int]] = set()
            for s_guest, s_host in borrowed_guest_to_host.items():
                if s_host is None:
                    continue
                host_fc_stems = former_campus_stems_by_s.get(s_host, set())
                for qi in range(nq):
                    q_sps, is_br = q_specs_list[qi]
                    if is_br or not q_sps:
                        continue
                    q_sts = {st for sp in q_sps for st in sp.stems}
                    if (qi, s_host) in dotless_prefix_pos_pairs or bool(q_sts & host_fc_stems):
                        borrowed_host_carveout_pairs.add((qi, s_guest, s_host))

            static_ana = {
                "city_key": ck,
                "borrowed_guest_to_host": borrowed_guest_to_host,
                "borrowed_host_carveout_pairs": borrowed_host_carveout_pairs,
                "dotless_prefix_pos_pairs": dotless_prefix_pos_pairs,
                "inline_transition_hits": sorted(set(inline_transition_hits)),
                "est_only_cbnh": est_only_cbnh,
                "q_specs_list": q_specs_list,
                "q_surface_cands": q_surface_cands,
                "s_pos_raw": s_pos_raw,
                "s_pos_specs_all": s_pos_specs_all,
                "s_pos_specs_nonprov": s_pos_specs_nonprov,
                "s_pos_specs_prov": s_pos_specs_prov,
            }
            self._district_static_cache[cache_key] = static_ana

        # Evaluate per-`(q, si)` syntactic qualifiers on current `pk["rule_records"]`
        ks_provisional_only: set[tuple[int, int]] = set()
        ks_subscope_narrowed: set[tuple[int, int]] = set()
        ks_boundary_only_mention: set[tuple[int, int]] = set()
        q_specs_l = static_ana["q_specs_list"]
        q_surf_l = static_ana["q_surface_cands"]
        s_pos_raw_l = static_ana["s_pos_raw"]
        s_all_l = static_ana["s_pos_specs_all"]
        s_nonprov_l = static_ana["s_pos_specs_nonprov"]
        s_prov_l = static_ana["s_pos_specs_prov"]
        by_s = {s: i for i, s in enumerate(school_ids)}

        for q in range(nq):
            rr = pk["rule_records"][q]
            if not (rr.get("rule_known") and rr.get("rule_school_ids")):
                continue
            q_sps, is_br = q_specs_l[q]
            q_stems = {st for sp in q_sps for st in sp.stems if not st.endswith(_BARE_ROAD_SUFFIX_TUP)}
            surf_cands = q_surf_l[q]
            for s_id in rr["rule_school_ids"]:
                si = by_s.get(str(s_id))
                if si is None:
                    continue
                all_p = s_all_l[si]
                nonprov_p = s_nonprov_l[si]
                prov_p = s_prov_l[si]
                strictly_cov_nonprov = bool(
                    q_sps and nonprov_p and all(is_q_spec_strictly_covered(qsp, nonprov_p, is_bare_road_q=is_br) for qsp in q_sps)
                )
                strictly_cov_all = bool(
                    q_sps and all_p and all(is_q_spec_strictly_covered(qsp, all_p, is_bare_road_q=is_br) for qsp in q_sps)
                )
                if not strictly_cov_nonprov and any(bool(psp.stems & q_stems) for psp in prov_p):
                    ks_provisional_only.add((q, si))
                if not strictly_cov_all and q_stems:
                    stem_hits = [psp for psp in all_p if bool(psp.stems & q_stems)]
                    if stem_hits and all(
                        bool(psp.has_unknown_narrowing or psp.phases or psp.zones or psp.buildings or psp.door_specs)
                        for psp in stem_hits
                    ):
                        ks_subscope_narrowed.add((q, si))
                if not strictly_cov_all and surf_cands and s_pos_raw_l[si]:
                    pos_clean = _clean_zh_alnum(s_pos_raw_l[si])
                    appeared_raw = any(len(c) >= 3 and c in pos_clean for c in surf_cands)
                    if appeared_raw and _match_positive_admission_mention_safe(s_pos_raw_l[si], surf_cands) < 0.5:
                        ks_boundary_only_mention.add((q, si))

        return {
            "borrowed_guest_to_host": static_ana["borrowed_guest_to_host"],
            "borrowed_host_carveout_pairs": static_ana["borrowed_host_carveout_pairs"],
            "dotless_prefix_pos_pairs": static_ana["dotless_prefix_pos_pairs"],
            "inline_transition_hits": static_ana["inline_transition_hits"],
            "est_only_cbnh": static_ana["est_only_cbnh"],
            "ks_provisional_only": ks_provisional_only,
            "ks_subscope_narrowed": ks_subscope_narrowed,
            "ks_boundary_only_mention": ks_boundary_only_mention,
        }


_DEFAULT_PUBLIC_RULE_ANALYZER: PublicDistrictRuleAnalyzer | None = None


def get_public_district_rule_analyzer() -> PublicDistrictRuleAnalyzer:
    global _DEFAULT_PUBLIC_RULE_ANALYZER
    if _DEFAULT_PUBLIC_RULE_ANALYZER is None:
        _DEFAULT_PUBLIC_RULE_ANALYZER = PublicDistrictRuleAnalyzer()
    return _DEFAULT_PUBLIC_RULE_ANALYZER
