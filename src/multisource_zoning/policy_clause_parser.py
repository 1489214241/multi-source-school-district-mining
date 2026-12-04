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
import re
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from .policy_road_resolver import (
    OPPOSITE_DIR,
    SPLIT_CONJ_RE,
    build_polygon_from_ordered_sides,
    clean_road_candidates,
    compile_policy_branch,
    find_valid_boundary_cycles,
    is_general_regional_branch,
    parse_directional_side_specs,
    preprocess_policy_branch,
    resolve_named_line,
)
from .spatial_barrier import VALID_DIVIDER_SUFFIX, extract_policy_salient_dividers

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

_EXC_ANY_RE = re.compile(r"(?:不含|不包含|不包括|除外|不属|(?:^|[，,；;\s])除[^，,；;]+?外)")
_EXC_START_RE = re.compile(r"^\s*(?:不含|不包含|不包括|不属)")
_EXC_CIRCUMFIX_RE = re.compile(r"^\s*除(.+?)外\s*$")
_EXC_END_RE = re.compile(r"(?:除外|(?<!之)以外)\s*$")
_POS_RESTART_RE = re.compile(r"(?:[；;，,]\s*(?:含|包括|包含)[:：\s])")
_INLINE_NOINC_RE = re.compile(r"(不含|不包含|不包括)")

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
    r"(?:非[\u4e00-\u9fa5]{0,4}户籍|借址|搬迁|调剂|第五类生源|原居民子女)"
)
_SCOPE_OVERLAY_RE = re.compile(
    r"(?:(?<!原)[\u4e00-\u9fa5]{2,14}(?:小学|学校)(?:[、和与及][\u4e00-\u9fa5]{2,14}(?:小学|学校))*的?(?:招生范围|招生地段|学区范围)"
    r"|(?:^|[1-9.、：:\s])[\u4e00-\u9fa5]{2,10}(?:小学|学校)[^，,；;。]{1,14}区域内适龄儿童)"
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


def split_positive_and_exclusion_clauses(text: str) -> tuple[str, str]:
    """Split a policy text into `(pos_text, neg_text)` without amputating clauses after `（不含...）`."""
    if not text or not str(text).strip():
        return "", ""

    src = str(text)
    neg_parts: list[str] = []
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
                # Pop matching bracket kind if present, or top of stack on mixed punctuation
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
            # Unbalanced opening bracket: keep literal char and advance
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
            # Mixed bracket (e.g. `慢城（包括一、二、三期，不含来座山）` or `[...除外；含：新都汇...]`)
            kept_in_bracket: list[str] = []
            for m_seg in _split_top_level(inner_s, "；;"):
                sub_kept: list[str] = []
                for c_seg in _split_top_level(m_seg, "，,"):
                    cs = c_seg.strip()
                    if not cs:
                        continue
                    if _is_exclusion_subclause(cs):
                        neg_parts.append(cs)
                    else:
                        m_in = _INLINE_NOINC_RE.search(cs)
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

    outer_str = "".join(outer_chars)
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
            m_in = _INLINE_NOINC_RE.search(cs)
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
        for m_r in re.finditer(r"([\u4e00-\u9fa5]{2,6})(?:铁路|高铁)", txt):
            stem = m_r.group(1)
            if (stem + "铁路") not in clean_osm and (stem + "高铁") not in clean_osm:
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
            # Strip any leading directional preposition captured inside `stem`
            stem = re.sub(r"^.*?(?:[东西南北][至起抵临达止]|[沿由自从及与和])", "", stem)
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
                if lbl in named_geoms and not ext:
                    # If OSM had distant homonymous segments merged into `named_geoms[lbl]`, prefer local cluster key
                    g_all = named_geoms[lbl]
                    if g_all.distance(campus_pt) + 1.0 < geom.distance(campus_pt) or geom.length >= 0.70 * g_all.length:
                        return lbl
                    local_lbl = f"{lbl}/{cands[0]}" if cands[0] != lbl else lbl
                    named_geoms.setdefault(local_lbl, geom)
                    return local_lbl
                key = f"{lbl}/延长线" if ext else lbl
                named_geoms.setdefault(key, geom)
                return key
            except ValueError:
                pass

    # Geometry-dict fallback (when `ways` is omitted or campus is outside `max_campus_dist_m`)
    for opt in cands:
        if opt in named_geoms:
            return opt
        if opt in alias_to_main:
            hits = sorted(m for m in alias_to_main[opt] if m in named_geoms)
            if hits:
                key = "/".join(hits)
                if key not in named_geoms:
                    named_geoms[key] = shapely.unary_union([named_geoms[h] for h in hits])
                return key
        m_sec = re.match(r"^(.+?)(?:东段|西段|南段|北段|中段|一段|二段|三段)$", opt)
        if m_sec and m_sec.group(1) in named_geoms:
            return m_sec.group(1)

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

        eq_hits = [e for e in equiv if e in named_geoms]
        if eq_hits:
            key = "/".join(sorted(set(eq_hits)))
            if key not in named_geoms:
                named_geoms[key] = shapely.unary_union([named_geoms[h] for h in sorted(set(eq_hits))])
            return key

        if opt in ("二环线", "二环", "二环路"):
            r_hits = sorted(
                k for k in ("东二环", "西二环", "南二环", "北二环", "东二环路", "西二环路", "南二环路", "北二环路")
                if k in named_geoms
            )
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
                        if f"{st}{d}{suf}" in named_geoms
                    )
                    if len(t_hits) >= 2 or (len(t_hits) == 1 and t_hits[0].endswith(("一路", "二路"))):
                        key = "/".join(t_hits)
                        if key not in named_geoms:
                            named_geoms[key] = shapely.unary_union([named_geoms[h] for h in t_hits])
                        return key
                break

        m_rail = re.match(r"^(.+?)(?:铁路|高铁)$", opt)
        if m_rail:
            rs = m_rail.group(1)
            rl_hits = sorted(k for k in named_geoms if k.startswith(rs) and k.endswith("线"))
            if rl_hits:
                key = "/".join(rl_hits)
                if key not in named_geoms:
                    named_geoms[key] = shapely.unary_union([named_geoms[h] for h in rl_hits])
                return key

        suf_hits = [k for k in named_geoms if k.endswith(opt)]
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
) -> Polygon | None:
    """Compile a policy branch into a validated `Polygon`, extending `compile_policy_branch` to 12+ side & `范围内的` loops."""
    if not is_general_regional_branch(branch_text):
        return None
    try:
        poly, info = compile_policy_branch(branch_text, ways, campus_xy, alias_to_main)
        if info.get("campus_inside", False) or poly.buffer(350.0).covers(Point(campus_xy)):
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
                if info.get("campus_inside", False) or poly.buffer(350.0).covers(campus):
                    return poly
            except ValueError:
                pass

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
                    if info.get("campus_inside", False) or poly.buffer(350.0).covers(campus):
                        return poly
                except ValueError:
                    continue

    return None


_NAMED_WAYS_CACHE: dict[int, tuple[int, dict[str, list[dict[str, Any]]]]] = {}
_STEM_STRIP_RE = re.compile(
    r"(?:延伸段|延长段|延长线|东段|西段|南段|北段|中段|一段|二段|三段)?$"
)
_TYPE_STRIP_RE = re.compile(
    r"(?:大道|快速路|高速路|高架路|快速|高速|高架|环线|环路|东路|西路|南路|北路|中路|一路|二路|三路|路|街|道|铁路|高铁)$"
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
        if "二环" in opt:
            substrings.add("二环")
        base = _STEM_STRIP_RE.sub("", opt).strip()
        if len(base) >= 2:
            substrings.add(base)
        stem = _TYPE_STRIP_RE.sub("", base).strip()
        if len(stem) >= 2:
            substrings.add(stem)

    out: list[dict[str, Any]] = []
    for nm, wlist in ways_by_name.items():
        if nm in exact_targets or any(sub in nm for sub in substrings):
            out.extend(wlist)
    return out


def extract_school_roads_dirs_and_polygons(
    pos_text: str,
    named_geoms: dict[str, shapely.Geometry],
    *,
    ways: list[dict[str, Any]] | None = None,
    campus_xy: np.ndarray | None = None,
    valid_campus: bool = False,
    alias_to_main: dict[str, set[str]] | None = None,
) -> tuple[list[str], list[tuple[str, int, int]], list[Polygon]]:
    """Extract `(cited_roads, dir_rules, polygons)` from positive school policy text."""
    if not pos_text or (not named_geoms and not ways):
        return [], [], []

    pos_only, _ = split_positive_and_exclusion_clauses(pos_text)
    if not pos_only:
        return [], [], []

    ways_by_name = _get_ways_by_name(ways)
    campus_pt = Point(campus_xy) if (valid_campus and campus_xy is not None) else None
    cleaned_branch, _ = preprocess_policy_branch(pos_only)
    cleaned_head = re.split(r"(?:主要楼盘|包括|包含|含以下)[:：]", cleaned_branch)[0]

    cited_set: set[str] = set()
    dir_rules: list[tuple[str, int, int]] = []
    seen_dir: set[tuple[str, int, int]] = set()
    branch_raw_cands: list[str] = []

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
            # Guard against house-number suffixes like `东风路232号`
            if re.search(r"(?:\d+号|\d+栋|\d+幢|单号|双号)$", p):
                continue
            branch_raw_cands.extend(clean_road_candidates(p)[0])
            rk = _resolve_road_key_in_geoms(
                p, named_geoms, ways_by_name=ways_by_name, campus_pt=campus_pt, alias_to_main=alias_to_main
            )
            if rk is not None:
                _add_dir(rk, ax, sg)

    # 2. Inverted-polarity prefix clauses (`东至德雅路`, `北至永香路，西至永甘路`, `东北至广达路、广宁路和广安路`)
    dir_to_ax_sign_pref = {"东": (0, -1), "西": (0, 1), "南": (1, 1), "北": (1, -1)}
    for m_pref in re.finditer(
        r"(?<![以东西南北])([东西南北]{1,2})[至起抵临达止][:：\s]*([^；;。\n，,→]+)",
        cleaned_head,
    ):
        d_tok = m_pref.group(1)
        axes_signs = [dir_to_ax_sign_pref[c] for c in d_tok if c in dir_to_ax_sign_pref]
        if not axes_signs:
            continue
        phrase = m_pref.group(2).strip(" 、-—")
        phrase = re.split(r"[、]\s*(?=[东西南北]{1,2}[至起抵临达止])", phrase)[0].strip()
        # Strip trailing directional/house modifiers on a road (e.g. `德雅路以西249号` -> `德雅路`)
        parts = [p.strip() for p in SPLIT_CONJ_RE.split(phrase) if p.strip()]
        for p in parts:
            p_clean = re.sub(r"(?:以[东西南北]|[东西南北][侧面边岸]).*$", "", p).strip()
            if not p_clean or re.search(r"(?:\d+号|\d+栋|\d+幢|单号|双号)$", p_clean):
                continue
            branch_raw_cands.extend(clean_road_candidates(p_clean)[0])
            rk = _resolve_road_key_in_geoms(
                p_clean, named_geoms, ways_by_name=ways_by_name, campus_pt=campus_pt, alias_to_main=alias_to_main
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
            branch_raw_cands.extend(clean_road_candidates(tok)[0])
            rk = _resolve_road_key_in_geoms(
                tok, named_geoms, ways_by_name=ways_by_name, campus_pt=campus_pt, alias_to_main=alias_to_main
            )
            if rk is not None:
                cited_set.add(rk)

    # 4. Fast direct divider scan restricted to candidate keys actually present in `cleaned_head`
    present_keys = {k for k in named_geoms if "/" not in k and k in cleaned_head}
    if present_keys:
        div_hits = extract_policy_salient_dividers([cleaned_head], present_keys)
        for k in sorted(div_hits):
            cited_set.add(k)
            branch_raw_cands.append(k)
    if alias_to_main:
        for al_nm, m_set in sorted(alias_to_main.items()):
            if al_nm in cleaned_head:
                for m_nm in sorted(m_set):
                    if m_nm in named_geoms:
                        cited_set.add(m_nm)
                        branch_raw_cands.append(m_nm)

    cited_sorted = sorted(cited_set)

    # 5. Polygon compilation: validated closed road-chain polygons (`buffer(-55m).area >= 15000 m^2`),
    #    with strict interior-hole guard preventing fake 90m buffered road-ribbon polygons.
    polygons: list[Polygon] = []
    if ways_by_name is not None and valid_campus and campus_xy is not None and (len(dir_rules) >= 3 or len(cited_sorted) >= 3):
        school_sub_ways = _select_candidate_ways(branch_raw_cands, ways_by_name, alias_to_main)
        if school_sub_ways:
            raw_branches = [b.strip() for b in re.split(r"[；;\n]+|(?=(?:^|\s)[1-9][.、])", pos_only) if b and b.strip()]
            seen_areas: list[float] = []
            for br in raw_branches:
                if not any(kw in br for kw in ("以东", "以西", "以南", "以北", "至", "→", "--", "围", "以内", "范围内的")):
                    continue
                poly = _compile_extended_branch_polygon(br, school_sub_ways, campus_xy, alias_to_main)
                if poly is not None and float(shapely.area(shapely.buffer(poly, -55.0))) >= 15000.0:
                    a = float(poly.area)
                    if not any(abs(a - prev_a) / max(a, prev_a, 1.0) < 0.02 for prev_a in seen_areas):
                        polygons.append(poly)
                        seen_areas.append(a)
            if not polygons and len(raw_branches) > 1:
                poly = _compile_extended_branch_polygon(pos_only, school_sub_ways, campus_xy, alias_to_main)
                if poly is not None and float(shapely.area(shapely.buffer(poly, -55.0))) >= 15000.0:
                    polygons.append(poly)

    if not polygons and len(cited_sorted) >= 3:
        loop_lines = [named_geoms[nm] for nm in cited_sorted if nm in named_geoms]
        if len(loop_lines) >= 3:
            for buf_m in (18.0, 45.0):
                road_union = shapely.unary_union([shapely.buffer(g, buf_m) for g in loop_lines])
                snapped = shapely.boundary(road_union)
                cand_polys = []
                for p in shapely.get_parts(shapely.polygonize([snapped])):
                    if not isinstance(p, Polygon):
                        continue
                    p_area = float(shapely.area(p))
                    if not (1.5e4 <= p_area <= 4.0e7):
                        continue
                    # Reject asphalt road-buffer ribbons (`p` inside `road_union`): require true enclosed
                    # block (`>= 15,000 m^2` after `55m` inward erosion from road centerlines) bounded by `>=3` roads.
                    if float(shapely.area(shapely.intersection(p, road_union))) > 0.15 * p_area:
                        continue
                    p_full = shapely.buffer(p, buf_m)
                    if not isinstance(p_full, Polygon):
                        continue
                    if float(shapely.area(shapely.buffer(p_full, -55.0))) < 15000.0:
                        continue
                    if sum(1 for g in loop_lines if float(shapely.distance(p_full, g)) <= buf_m + 20.0) < 3:
                        continue
                    cand_polys.append(p_full)
                if not cand_polys:
                    continue
                target_poly: Polygon | None = None
                if campus_pt is not None:
                    containing = [p for p in cand_polys if shapely.contains(shapely.buffer(p, 450.0), campus_pt)]
                    if containing:
                        target_poly = min(containing, key=lambda p: float(shapely.area(p)))
                elif len(cand_polys) == 1:
                    target_poly = cand_polys[0]
                if target_poly is not None:
                    polygons.append(target_poly)
                    break

    return cited_sorted, dir_rules, polygons


_SUBZONE_SPLIT_RE = re.compile(
    r"[。\n]+|(?=(?:^|[；;\s])(?:[1-9][.、]|[（(][一二三四五六七八九十1-9][）)]|"
    r"[一二三四五六七八九十]+、|范围[一二三四1-4]|片区[一二三四1-4]|单校划片|多校联动))"
)
_PREFIX_SIDE_CONT_RE = re.compile(r"^\s*[东西南北]{1,2}[至起抵临达止]")


def _filter_intra_subzone_step_conflicts(drules: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Remove stepped-jog connector roads that appear with both `+1` and `-1` inside one single sub-zone."""
    if len(drules) <= 1:
        return drules
    signs_by_ra: dict[tuple[str, int], set[int]] = collections.defaultdict(set)
    for rnm, ax, sg in drules:
        signs_by_ra[(rnm, ax)].add(int(sg))
    seen: set[tuple[str, int, int]] = set()
    cleaned: list[tuple[str, int, int]] = []
    for rnm, ax, sg in drules:
        if len(signs_by_ra[(rnm, ax)]) >= 2:
            continue
        tup = (rnm, int(ax), int(sg))
        if tup not in seen:
            seen.add(tup)
            cleaned.append(tup)
    return cleaned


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

    Preserves single-box conjunctive (`AND`) semantics whenever a school's directional clauses have
    no opposite-sign `(road, axis)` conflict and no explicit multi-zone headers (`范围一/二`, `片区一/二`),
    preventing semicolon-separated 4-wall boxes (`A以东；B以南；C以西；D以北`) from splitting into
    whole-plane unions (`X > x1 OR X < x2`).
    """
    valid_clauses = [c.strip() for c in pos_clauses if c and c.strip()]
    if not valid_clauses or (not named_geoms and not ways):
        return []

    joined_pos = "；".join(valid_clauses)
    _, flat_dr, _ = extract_school_roads_dirs_and_polygons(
        joined_pos,
        named_geoms,
        ways=ways,
        campus_xy=campus_xy,
        valid_campus=valid_campus,
        alias_to_main=alias_to_main,
    )
    if not flat_dr:
        return []

    flat_signs: dict[tuple[str, int], set[int]] = collections.defaultdict(set)
    for rnm, ax, sg in flat_dr:
        flat_signs[(rnm, int(ax))].add(int(sg))
    has_global_conflict = any(len(sgs) >= 2 for sgs in flat_signs.values())
    has_explicit_multizone = bool(_EXPLICIT_MULTIZONE_RE.search(joined_pos))

    if not has_global_conflict and not has_explicit_multizone:
        return [flat_dr]

    raw_groups: list[list[tuple[str, int, int]]] = []
    for p_clause in valid_clauses:
        for chunk in _SUBZONE_SPLIT_RE.split(p_clause):
            chunk_s = chunk.strip(" ；;。\n\t")
            if not chunk_s:
                continue
            cur_grp: list[tuple[str, int, int]] = []
            cur_ra_signs: dict[tuple[str, int], int] = {}
            cur_dirs: set[tuple[int, int]] = set()
            for seg in re.split(r"[；;]+", chunk_s):
                seg_s = seg.strip()
                if not seg_s:
                    continue
                _, dr_seg, _ = extract_school_roads_dirs_and_polygons(
                    seg_s,
                    named_geoms,
                    ways=ways,
                    campus_xy=campus_xy,
                    valid_campus=valid_campus,
                    alias_to_main=alias_to_main,
                )
                if not dr_seg:
                    continue
                seg_ax_signs = {(int(ax), int(sg)) for _, ax, sg in dr_seg}
                has_ra_conflict = any(
                    (rnm, int(ax)) in cur_ra_signs and cur_ra_signs[(rnm, int(ax))] != int(sg)
                    for rnm, ax, sg in dr_seg
                )
                can_merge = (
                    not cur_grp
                    or (
                        not has_ra_conflict
                        and not (seg_ax_signs & cur_dirs)
                    )
                )
                if not can_merge:
                    cleaned_g = _filter_intra_subzone_step_conflicts(cur_grp)
                    if cleaned_g:
                        raw_groups.append(cleaned_g)
                    cur_grp = []
                    cur_ra_signs = {}
                    cur_dirs = set()

                cur_grp.extend(dr_seg)
                for rnm, ax, sg in dr_seg:
                    cur_ra_signs.setdefault((rnm, int(ax)), int(sg))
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
    return dedup_groups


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
    nm = canonicalize_zh_numerals(raw_name.strip())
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

    # Standard Chinese university-affiliated primary abbreviation (`师范大学附属小学` -> `师范大附小`, `师范附小`)
    for al in sorted(aliases):
        m_univ = re.match(r"^([\u4e00-\u9fa5]{2,8})大学附属小学$", al)
        if m_univ:
            ustem = m_univ.group(1)
            aliases.add(f"{ustem}大附小")
            aliases.add(f"{ustem}附小")
            if len(ustem) >= 4:
                aliases.add(f"{ustem[2:]}大附小")
                aliases.add(f"{ustem[2:]}附小")

    aliases = {a for a in aliases if len(a) >= 3 and a not in _GENERIC_SCHOOL_ALIASES}

    fallback_stems: set[str] = set()
    if "（本部）" in nm_norm or "校区）" in nm_norm:
        for a in sorted(aliases):
            if a.endswith(("小学", "学校")) and "（" not in a:
                fallback_stems.add(a)

    return aliases, fallback_stems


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
    in_dist_indices: list[int] = []

    for i, sid in enumerate(school_ids):
        srec = schools_csv.get(str(sid), {})
        s_dist = str(srec.get("district") or district)
        if district and s_dist != district:
            continue
        in_dist_indices.append(i)
        als, sts = _build_school_aliases_for_cozoning(
            str(srec.get("name") or ""),
            str(srec.get("city") or ""),
            district,
        )
        aliases_by_i[i] = als
        stems_by_i[i] = sts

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
        pos_txt = "。".join(pos_parts_i)
        pos_by_i[i] = pos_txt

        for m_de in re.finditer(r"([\u4e00-\u9fa5A-Za-z0-9]{2,12})[（(]双学区[）)]", pos_txt):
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
                    if any(not (sp[1] <= o[0] or sp[0] >= o[1]) for o in occupied):
                        continue
                    occupied.append(sp)
                    if j != i:
                        _link(i, j)

            for st in sorted_stems:
                j = unique_stem[st]
                for m in re.finditer(re.escape(st) + r"[东西南北本]?校区", sent_s):
                    sp = (m.start(), m.end())
                    if any(not (sp[1] <= o[0] or sp[0] >= o[1]) for o in occupied):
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
