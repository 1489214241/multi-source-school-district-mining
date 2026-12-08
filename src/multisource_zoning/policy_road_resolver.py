"""Unified Zero-Hardcoding Policy Road-Name Resolver & Boundary Compiler (`policy_road_resolver.py`).

Resolves policy road/rail/waterway names and compiles closed enrollment boundaries across cities
strictly from archived public OSM geometries (`osm_lines.pkl`, `roads_osm.json`) and public policy text
(`0` Gold access, `0` hardcoded city/river/province names):

1. Dual-Syntax Directional Parsing:
   - Suffix clauses (`<Road>以[东西南北]`, including conjoined `A和B以南`, `A与B以北`, `A、B以北` and stepped `A-B-C以南`);
   - Inverted-polarity prefix clauses (`[东西南北][至起抵临达止]：<Road>`, where `"东至 R"` means inward = `"西"`).
2. Generic Road/Rail/Waterway Name Resolution:
   - Local subdistrict-prefixed road disambiguation (`龙华人民路` 200m from campus preferred over distant homonymous `人民路` 6.3km away) + connected-cluster filtering;
   - Bidirectional road-type equivalence (`福龙大道 <-> 福龙路`, `五一路 <-> 五一大道`, `南坪快速路 <-> 南坪快速`, `东二环线 <-> 东二环`, `通菜街 <-> 通菜路`);
   - Cardinal & numbered trunk unions (`远大路 -> 远大一路+远大二路`, `二环线 -> 东/南/西/北二环`);
   - Official railway line conventions (`京广铁路 -> 京广线`, `厦深铁路 -> 杭深线` via archived `roads_osm.json` `old_name`/`alt_name`);
   - Section-modifier stripping (`芙蓉中路一段 -> 芙蓉中路`, `人民路延伸段 -> 人民路`).
3. Minimum-Gap Adjacency Cycle Search (`3 <= k <= 10` sides) & Generic Waterway Embankment Bridging:
   - Solves non-cyclic `4..10`-sided orthogonal/staircase boundaries and `围成区域 / 围合区域 / 合围区域 / 以内区域` loops;
   - Allows embankment-to-mid-river-centerline joints (`<= 1,200 m`) on major waterways detected purely by generic waterway class/suffix and geometric span (`>= 800 m`), with conservative boundary uncertainty buffering.
4. Conservative Scope & Feasibility Guards:
   - Blocks village-only / unit-dormitory-only / community-subset / exclusion-only clauses from over-claiming general urban sites, and clamps strictly to `elig_mask`.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, nearest_points

from .spatial_barrier import SUBWAY_PAT, VALID_DIVIDER_SUFFIX

ROAD_SETBACK_TOL_M: float = 25.0
MIN_BLOCK_EROSION_M: float = 55.0
MIN_ENCLOSED_AREA_M2: float = 15000.0
MAX_ROAD_SURFACE_OVERLAP: float = 0.15
ROAD_SURFACE_HALF_WIDTH_M: float = 18.0
CAMPUS_LOOP_TOL_M: float = 400.0
LOCAL_NEIGHBOR_RADIUS_M: float = 3200.0

INWARD: dict[str, np.ndarray] = {
    "东": np.array([1.0, 0.0]),
    "西": np.array([-1.0, 0.0]),
    "南": np.array([0.0, -1.0]),
    "北": np.array([0.0, 1.0]),
}
OPPOSITE_DIR: dict[str, str] = {"东": "西", "西": "东", "南": "北", "北": "南"}
CLOCKWISE_DIRS: tuple[str, str, str, str] = ("南", "西", "北", "东")
WATERWAY_SUFFIXES: tuple[str, ...] = ("江", "河", "涌", "港", "渠", "溪", "水", "湖", "湾")
WIDE_WATERWAY_MIN_SPAN_M: float = 800.0

ROAD_END_CHARS = "路街巷道弄河江涌港渠溪桥线铁速架湾水湖"
SPLIT_CONJ_RE = re.compile(
    rf"(?<=[{ROAD_END_CHARS}])(?:东段|西段|南段|北段|中段|一段|二段|三段|延伸段|延长段|延长线)?\s*(?:以及|[和与及、\-—])+\s*"
)

RESTRICTED_SUBGROUP_RE = re.compile(
    r"(?:村民子女|村村民|原有宿舍|单位宿舍|家属区|大院内|部分[（(])"
)
_ADMIN_LEAD_PREFIX_RE = re.compile(
    r"^.+?(?:街道办事处|街道|区|镇|乡|社区|行政村|村|居委会|村委会|片区(?:中|内)?|小学|学校|中学)(.+)$"
)
_BARE_ROAD_TYPE_RE = re.compile(
    r"^(?:大道|大路|公路|高速路|快速路|高架路|高速|快速|高架|环线|环路|[东西南北中一二三]?[路街巷道弄线桥])"
    r"(?:延伸段|延长段|延长线|[东西南北中一二三四]段)?$"
)
_NON_ALIAS_PAREN_RE = re.compile(r"^(?:规划路|规划道路|内部路|在建|待建|暂定名|.+?段)$")


def _parts(g: shapely.Geometry | None) -> list[shapely.Geometry]:
    if g is None or g.is_empty:
        return []
    if g.geom_type in ("Point", "LineString", "Polygon"):
        return [g]
    return [p for x in shapely.get_parts(g) for p in _parts(x)]


def load_raw_osm_aliases(raw_roads_json_path: Path | None) -> dict[str, set[str]]:
    """Extract `alt_name`, `old_name`, `short_name`, and `official_name` mappings from archived `roads_osm.json`."""
    if raw_roads_json_path is None or not raw_roads_json_path.is_file():
        return {}
    doc = json.loads(raw_roads_json_path.read_text(encoding="utf-8"))
    feats = doc["features"] if isinstance(doc, dict) and "features" in doc else doc
    alias_to_main: dict[str, set[str]] = {}
    for f in feats:
        props = f.get("properties", f)
        main_nm = str(props.get("name") or "").strip()
        if not main_nm:
            continue
        for k in ("alt_name", "old_name", "short_name", "official_name"):
            v = str(props.get(k) or "").strip()
            if not v:
                continue
            for sub in re.split(r"[;；/、,，]", v):
                sub = sub.strip()
                if len(sub) >= 2 and sub != main_nm:
                    alias_to_main.setdefault(sub, set()).add(main_nm)
    return alias_to_main


def preprocess_policy_branch(text: str) -> tuple[str, list[str]]:
    """Strip parenthetical exception/inclusion notes while keeping road-alias parentheses like `长板巷（夹城巷）`."""
    notes: list[str] = []

    def _repl(m: re.Match) -> str:
        inner = m.group(1)
        if any(k in inner for k in ("含", "不含", "除外", "不包括", "部分", "适龄", "户籍", "报名", "选择", "学区", "幢", "号", "包括")):
            notes.append(inner)
            return ""
        return m.group(0)

    s = re.sub(r"（([^（）]*)）", _repl, text)
    s = re.sub(r"\(([^()]*)\)", _repl, s)
    return s, notes


def is_general_regional_branch(raw_branch: str) -> bool:
    """Return True iff the branch grants general residential eligibility inside the road-bounded enclosure."""
    if RESTRICTED_SUBGROUP_RE.search(raw_branch):
        return False
    if re.search(r"社区[、，,].+?社区部分", raw_branch):
        return False
    cleaned, _ = preprocess_policy_branch(raw_branch)
    # Reject exclusion-only boxes (`...由X、Y、Z围合的区域除外`)
    if "除外" in cleaned and not re.search(r"(?:区域|范围|片区).*(?:除外)", cleaned):
        return False
    return True


def clean_road_candidates(raw: str) -> tuple[list[str], bool]:
    """Normalize a candidate road token into ordered lookup alternatives and an `extended` flag."""
    s = raw.strip(" ，,、；;。：:\n\t-—→")
    if not s:
        return [], False
    s = re.sub(r"[东西南北](?:侧|岸|边|面)$", "", s).strip()
    s = re.sub(r"及[东西南北]向延长线$", "延长线", s).strip()
    if (
        s.endswith(("社区", "行政村", "村", "适龄儿童", "常住户口", "户籍生", "围墙", "围墙线", "界线", "交界线", "山", "公园", "水库管理线"))
        or "部分（" in s
        or "部分(" in s
    ):
        return [], False

    # Strip leading clause enumerators, prepositions, and section headers — never strip standalone `和` (`和睦路`/`和顺路`/`和平路`)
    s = re.sub(
        r"^(?:[0-9]{1,2}[.、]|[（(][一二三四五六七八九十0-9]+[）)]|[一二三四五六七八九十]+、)\s*",
        "",
        s,
    ).strip(" ：:，,")
    s = re.sub(r"^(?:即|由|自|从|沿|以及|其中|单校划片学区|多校联动学区|范围[一二三四1234]|片区[一二三四1234])", "", s).strip(" ：:，,")
    # Iteratively strip leading admin qualifiers (`精英路社区芙蓉中路`, `沙坪街道中青社区大明片区中大明大道`),
    # never amputating <=4-char road names (`新区大道`, `西乡大道`, `新村东路`) or leaving bare suffixes (`大道`).
    while len(s) > 4:
        m_pref = _ADMIN_LEAD_PREFIX_RE.match(s)
        if not m_pref:
            break
        tail = m_pref.group(1).strip(" ：:，,、")
        if len(tail) < 2 or _BARE_ROAD_TYPE_RE.fullmatch(tail):
            break
        s = tail

    raw_opts: list[str] = []
    m_par = re.match(r"^(.+?)[（(]([^（）()]+)[）)](.*)$", s)
    if m_par:
        raw_opts.append((m_par.group(1) + m_par.group(3)).strip())
        par_inner = re.sub(r"^(?:现|原|即|俗称)", "", m_par.group(2).strip()).strip()
        if par_inner and not _NON_ALIAS_PAREN_RE.match(par_inner):
            raw_opts.append((par_inner + m_par.group(3)).strip())
    else:
        raw_opts.append(s)

    ext = False
    cands: list[str] = []
    for opt in raw_opts:
        for ext_tok in ("延伸段", "延长段", "延长线"):
            if opt.endswith(ext_tok):
                opt = opt[: -len(ext_tok)].strip()
                ext = True
        if len(opt) >= 2 and opt not in cands:
            cands.append(opt)
    return cands, ext


def parse_directional_side_specs(text: str) -> tuple[list[tuple[list[tuple[list[str], bool]], str]], float, list[str]]:
    """Parse BOTH suffix (`<Road>以[东西南北]`) and inverted-polarity prefix (`[东西南北]至：<Road>`) boundary clauses."""
    cleaned, notes = preprocess_policy_branch(text)
    cleaned = re.split(r"(?:主要楼盘|包括|包含|含以下)[:：]", cleaned)[0]

    uncertainty_buffer_m = 0.0
    if re.search(r"[-—][^，,；;。]*?(?:大厦|广场|新村|花园|山庄).*?通道以[东西南北]", cleaned):
        cleaned = re.sub(r"[-—][^，,；;。]*?(?:大厦|广场|新村|花园|山庄).*?通道以([东西南北])", "", cleaned)
        uncertainty_buffer_m = 180.0

    side_specs: list[tuple[list[tuple[list[str], bool]], str]] = []

    # 1. Suffix syntax: `<phrase>以([东西南北])`
    for m_dir in re.finditer(r"([^，,；;。\n→：:]+?)以([东西南北])", cleaned):
        phrase = m_dir.group(1).strip(" 、-—")
        dr = m_dir.group(2)
        if not phrase:
            continue
        parts = [p.strip() for p in SPLIT_CONJ_RE.split(phrase) if p.strip()]
        sub_cands: list[tuple[list[str], bool]] = []
        for p in parts:
            cands, ext = clean_road_candidates(p)
            if cands:
                sub_cands.append((cands, ext))
        if sub_cands:
            side_specs.append((sub_cands, dr))

    # 2. Inverted-polarity prefix syntax: `([东西南北])[至起抵临达止][:：\s]*<phrase>` (`东至 R` => inward = `西`)
    if len(side_specs) < 4:
        pref_specs: list[tuple[list[tuple[list[str], bool]], str]] = []
        for m_p in re.finditer(
            r"(?<![以东西南北])([东西南北])[至起抵临达止][:：\s]*([^；;。\n，,]+?)"
            r"(?=(?:[、\s]+(?=[东西南北]{1,2}(?:[和与及][东西南北]{1,2})?[至起抵临达止]))|[；;。\n，,]|$)",
            cleaned,
        ):
            inward_dir = OPPOSITE_DIR[m_p.group(1)]
            phrase = m_p.group(2).strip(" 、-—")
            parts = [p.strip() for p in SPLIT_CONJ_RE.split(phrase) if p.strip()]
            sub_cands = []
            for p in parts:
                cands, ext = clean_road_candidates(p)
                if cands:
                    sub_cands.append((cands, ext))
            if sub_cands:
                pref_specs.append((sub_cands, inward_dir))
        if len(pref_specs) >= 4:
            side_specs = pref_specs

    return side_specs, uncertainty_buffer_m, notes


def _keep_campus_local_cluster(gs: list[LineString], campus: Point, cluster_gap_m: float = 1500.0) -> list[LineString]:
    """Disambiguate distant homonymous roads by keeping the connected cluster nearest `campus`."""
    if len(gs) <= 1:
        return gs
    bufs = [g.buffer(cluster_gap_m * 0.5) for g in gs]
    tree = shapely.STRtree(bufs)
    ai, bi = tree.query(bufs, predicate="intersects")
    n = len(gs)
    mat = csr_matrix((np.ones(len(ai), dtype=np.int8), (ai, bi)), shape=(n, n))
    n_comp, labels = connected_components(mat, directed=False)
    if n_comp <= 1:
        return gs
    best_c = min(range(n_comp), key=lambda c: min(gs[i].distance(campus) for i in range(n) if labels[i] == c))
    return [gs[i] for i in range(n) if labels[i] == best_c]


def resolve_named_line(
    cands: list[str],
    extended: bool,
    ways: list[dict[str, Any]],
    campus: Point,
    alias_to_main: dict[str, set[str]] | None = None,
    max_campus_dist_m: float = 12000.0,
) -> tuple[shapely.Geometry, dict[str, Any]]:
    """Deterministically resolve candidate road/rail/river names against public OSM ways near `campus`."""
    if isinstance(cands, str):
        cands = [cands]
    alias_to_main = alias_to_main or {}

    def _collect(pred) -> dict[str, list[LineString]]:
        by_nm: dict[str, list[LineString]] = {}
        for w in ways:
            if bool(w.get("tunnel", False)):
                continue
            nm = str(w.get("name") or "").strip()
            if not nm or len(w["xy"]) < 2:
                continue
            if pred(nm, w):
                g = LineString(w["xy"])
                if g.distance(campus) < max_campus_dist_m:
                    by_nm.setdefault(nm, []).append(g)
        return by_nm

    selected_gs: list[LineString] | None = None
    resolved_label = ""
    match_rule = ""
    requested_label = "|".join(cands)

    for opt in cands:
        # 1. Exact match vs much-closer subdistrict-prefixed road (`龙华人民路` at 200m vs `人民路` at 6.3km)
        m1 = _collect(lambda nm, w, o=opt: nm == o)
        m_suf_near = _collect(lambda nm, w, o=opt: nm != o and nm.endswith(o))
        if m1 and m_suf_near:
            d_exact = min(g.distance(campus) for g in m1[opt])
            best_suf_nm = min(m_suf_near, key=lambda k: min(g.distance(campus) for g in m_suf_near[k]))
            d_suf = min(g.distance(campus) for g in m_suf_near[best_suf_nm])
            if d_exact > 2200.0 and d_suf < 1500.0 and d_suf * 2.5 < d_exact:
                selected_gs, resolved_label, match_rule = m_suf_near[best_suf_nm], best_suf_nm, "local_subdistrict_suffix"
                break
        if m1:
            gs_list = list(m1[opt])
            lbl = opt
            for suf in ("大道", "路", "街", "道"):
                if opt.endswith(suf) and len(opt) >= len(suf) + 2:
                    stem = opt[: -len(suf)]
                    if not stem.endswith(("东", "西", "南", "北", "中")):
                        sib_tg = {f"{stem}{d}{suf}" for d in ("东", "西", "南", "北", "中")}
                        m_sib = _collect(lambda nm, w, tg=sib_tg: nm in tg)
                        if m_sib and min(g.distance(campus) for gs in m_sib.values() for g in gs) < min(g.distance(campus) for g in gs_list) + 500.0:
                            gs_list.extend(g for gs in m_sib.values() for g in gs)
                            lbl = "+".join(sorted({opt, *m_sib.keys()}))
                    break
            selected_gs, resolved_label, match_rule = gs_list, lbl, "exact"
            break

        # 2. Archived `alt_name` / `old_name`
        if opt in alias_to_main:
            targets = alias_to_main[opt]
            m_alt = _collect(lambda nm, w, tg=targets: nm in tg)
            if m_alt:
                selected_gs = [g for gs in m_alt.values() for g in gs]
                resolved_label = "+".join(sorted(m_alt.keys()))
                match_rule = "raw_osm_alias"
                break

        # 3. Section modifier stripping (`芙蓉中路一段 -> 芙蓉中路`, `人民路北段 -> 人民路`)
        m_sec = re.match(r"^(.+?)(?:东段|西段|南段|北段|中段|一段|二段|三段)$", opt)
        if m_sec:
            base = m_sec.group(1)
            m2 = _collect(lambda nm, w, b=base: nm == b)
            if m2:
                selected_gs, resolved_label, match_rule = m2[base], base, "section_strip"
                break

        # 4. Ring-road (`[一二三四五]环`) & cardinal/numbered trunk road unions (`黄兴路 -> 黄兴北/中/南路`, `远大路 -> 远大一路+远大二路`)
        m_ring_pat = re.match(r"^([一二三四五]环)(?:线|路)?$", opt)
        if m_ring_pat:
            rk = m_ring_pat.group(1)
            ring_targets = (
                {f"{d}{rk}" for d in ("东", "西", "南", "北")}
                | {f"{d}{rk}路" for d in ("东", "西", "南", "北")}
                | {rk, f"{rk}路", f"{rk}线"}
            )
            m_ring = _collect(lambda nm, w, tg=ring_targets: nm in tg)
            if m_ring:
                selected_gs = [g for gs in m_ring.values() for g in gs]
                resolved_label = "+".join(sorted(m_ring.keys()))
                match_rule = "ring_road_union"
                break

        for suf in ("大道", "路", "街", "道"):
            if opt.endswith(suf) and len(opt) >= len(suf) + 2:
                stem = opt[: -len(suf)]
                if not stem.endswith(("东", "西", "南", "北", "中")):
                    targets = {f"{stem}{d}{suf}" for d in ("东", "西", "南", "北", "中", "一", "二", "三")}
                    m4 = _collect(lambda nm, w, tg=targets: nm in tg or nm == opt)
                    if len(m4) >= 2 or (len(m4) == 1 and next(iter(m4.keys())).endswith(("一路", "二路"))):
                        selected_gs = [g for gs in m4.values() for g in gs]
                        resolved_label = "+".join(sorted(m4.keys()))
                        match_rule = "cardinal_trunk_union"
                break
        if selected_gs:
            break

        # 5. Bidirectional road-type equivalence (`福龙大道 <-> 福龙路`, `五一路 <-> 五一大道`, `南坪快速路 <-> 南坪快速`, `东二环线 -> 东二环`)
        equiv_targets: list[str] = []
        if opt.endswith("大道") and len(opt) >= 4:
            stem = opt[:-2]
            equiv_targets.extend([stem + "路", *[f"{stem}{d}路" for d in ("东", "西", "南", "北", "中")]])
        elif opt.endswith("路") and len(opt) >= 3:
            stem = opt[:-1]
            stem_no_dir = re.sub(r"[东西南北中]$", "", stem)
            equiv_targets.extend([stem + "大道", stem + "街", stem_no_dir + "路", stem_no_dir + "大道"])
        elif opt.endswith("街") and len(opt) >= 3:
            equiv_targets.append(opt[:-1] + "路")
        elif opt.endswith(("高架", "快速", "高速")):
            equiv_targets.extend([opt + "路", opt[:-2] + "路", opt[:-2] + "大道"])
        elif opt.endswith(("快速路", "高速路", "高架路")):
            equiv_targets.append(opt[:-1])
        elif opt.endswith("环线"):
            equiv_targets.extend([opt[:-1], opt[:-1] + "路"])

        if equiv_targets:
            m_eq = _collect(lambda nm, w, tg=set(equiv_targets): nm in tg)
            if m_eq:
                selected_gs = [g for gs in m_eq.values() for g in gs]
                resolved_label = "+".join(sorted(m_eq.keys()))
                match_rule = "road_type_equiv"
                break

        # 6. Official railway line (`京广铁路 -> 京广线`, `广深铁路 -> 广深线`)
        m_rail = re.match(r"^(.+?)(铁路|高铁)$", opt)
        if m_rail and len(m_rail.group(1)) >= 2:
            rs = m_rail.group(1)
            m5 = _collect(lambda nm, w, r=rs: w.get("cls") == "rail" and (nm.startswith(r) or r in nm))
            if m5:
                selected_gs = [g for gs in m5.values() for g in gs]
                resolved_label = "+".join(sorted(m5.keys()))
                match_rule = "rail_line"
                break

        # 7. Generic multi-branch waterway stem union (`X河 -> 南X河+北X河`, `X溪 -> 东X溪+西X溪`)
        if len(opt) >= 2 and opt.endswith(WATERWAY_SUFFIXES):
            m6 = _collect(lambda nm, w, o=opt: w.get("cls") == "river" and nm.endswith(o))
            if len(m6) >= 2:
                selected_gs = [g for gs in m6.values() for g in gs]
                resolved_label = "+".join(sorted(m6.keys()))
                match_rule = "river_stem"
                break

        # 8. Nearest suffix match (`绕城高速 -> 长沙绕城高速`, `建设路 -> 景龙建设路`)
        m7 = _collect(lambda nm, w, o=opt: nm.endswith(o))
        if m7:
            sel = min(m7, key=lambda k: min(g.distance(campus) for g in m7[k]))
            selected_gs, resolved_label, match_rule = m7[sel], sel, "suffix"
            break

    if not selected_gs:
        raise ValueError(f"missing road: {requested_label}")

    selected_gs = _keep_campus_local_cluster(selected_gs, campus, cluster_gap_m=1500.0)
    union = shapely.unary_union(selected_gs)
    lines = [g for g in _parts(union) if g.geom_type == "LineString" and g.length > 1.0]
    if not lines:
        raise ValueError(f"no usable geometry: {requested_label}")

    if extended:
        pts_ext = np.vstack([np.asarray(g.coords, dtype=np.float64) for g in lines])
        if len(pts_ext) >= 2:
            mean_xy = pts_ext.mean(axis=0)
            centered = pts_ext - mean_xy
            eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
            u_pca = eigvecs[:, int(np.argmax(eigvals))]
            if u_pca[0] < 0.0 or (abs(float(u_pca[0])) < 1e-9 and u_pca[1] < 0.0):
                u_pca = -u_pca
            proj = centered @ u_pca
            p_lo, p_hi = float(proj.min()), float(proj.max())
            if p_hi - p_lo >= 25.0:
                pt_lo = pts_ext[int(np.argmin(proj))]
                pt_hi = pts_ext[int(np.argmax(proj))]
                mask_lo = (proj >= p_lo + 80.0) & (proj <= p_lo + 450.0)
                if np.any(mask_lo):
                    v_lo = pt_lo - pts_ext[mask_lo].mean(axis=0)
                    n_lo = float(np.linalg.norm(v_lo))
                    d_lo = (v_lo / n_lo) if (n_lo > 10.0 and float(np.dot(v_lo / n_lo, -u_pca)) >= 0.75) else -u_pca
                else:
                    d_lo = -u_pca
                mask_hi = (proj >= p_hi - 450.0) & (proj <= p_hi - 80.0)
                if np.any(mask_hi):
                    v_hi = pt_hi - pts_ext[mask_hi].mean(axis=0)
                    n_hi = float(np.linalg.norm(v_hi))
                    d_hi = (v_hi / n_hi) if (n_hi > 10.0 and float(np.dot(v_hi / n_hi, u_pca)) >= 0.75) else u_pca
                else:
                    d_hi = u_pca
                union = shapely.unary_union(
                    [
                        union,
                        LineString([pt_lo, pt_lo + 3000.0 * d_lo]),
                        LineString([pt_hi, pt_hi + 3000.0 * d_hi]),
                    ]
                )

    resolved_parts = [p for p in resolved_label.split("+") if p]
    has_river_cls = any(
        w.get("cls") == "river" and str(w.get("name") or "").strip() in set(resolved_parts)
        for w in ways
        if not bool(w.get("tunnel", False))
    )
    b_minx, b_miny, b_maxx, b_maxy = union.bounds
    span_m = float(np.hypot(b_maxx - b_minx, b_maxy - b_miny))

    return union, {
        "requested": requested_label,
        "resolved": resolved_label,
        "match_rule": match_rule,
        "extension_m": 3000 if extended else 0,
        "length_m": float(union.length),
        "span_m": span_m,
        "is_waterway": bool(has_river_cls or any(p.endswith(WATERWAY_SUFFIXES) for p in (*resolved_parts, *cands))),
        "campus_distance_m": float(union.distance(campus)),
    }


def _waterway_side_gap_limit_m(
    side: tuple[shapely.Geometry, list[dict[str, Any]], str | None],
    max_gap_m: float = 320.0,
    max_river_gap_m: float = 1200.0,
) -> float:
    """Compute physically scaled joint-gap tolerance for waterways by straight chord span and hydronym scale."""
    geom = side[0]
    b0, b1, b2, b3 = geom.bounds
    bbox_span = float(np.hypot(b2 - b0, b3 - b1))
    if bbox_span < WIDE_WATERWAY_MIN_SPAN_M:
        return float(max_gap_m)

    is_water = False
    has_macro_open_suffix = False
    has_river_trunk_suffix = False
    for m in side[1]:
        if bool(m.get("is_waterway", False)):
            is_water = True
        for tok in (*str(m.get("resolved", "")).split("+"), *str(m.get("requested", "")).split("|")):
            if not tok:
                continue
            if tok.endswith(WATERWAY_SUFFIXES):
                is_water = True
            if tok.endswith(("江", "湖", "湾")):
                has_macro_open_suffix = True
            elif tok.endswith(("河", "港")):
                has_river_trunk_suffix = True
    if not is_water:
        return float(max_gap_m)

    # Major wide rivers/lakes/bays (`江`/`湖`/`湾` >= 800m, or regional trunk `河`/`港` >= 8km straight span)
    if has_macro_open_suffix or (has_river_trunk_suffix and bbox_span >= 8000.0):
        return float(min(max_river_gap_m, max(max_gap_m, 0.55 * bbox_span)))
    # Medium urban rivers (`河`/`港` with 2.5km..8km straight span): moderate embankment setback <= 480m
    if has_river_trunk_suffix and bbox_span >= 2500.0:
        return float(min(max_river_gap_m, max(max_gap_m, 480.0)))
    # Narrow streams, creeks, ditches, and short canals (`溪`/`渠`/`涌`/`水` or < 2.5km): standard road gap
    return float(max_gap_m)


def _is_wide_river_side(side: tuple[shapely.Geometry, list[dict[str, Any]], str | None]) -> bool:
    """Detect waterways eligible for embankment-to-centerline gap bridging beyond `320 m`."""
    return _waterway_side_gap_limit_m(side, 320.0, 1200.0) > 320.0


def find_valid_boundary_cycles(
    sides: list[tuple[shapely.Geometry, list[dict[str, Any]], str | None]],
    max_gap_m: float = 320.0,
    max_river_gap_m: float = 1200.0,
    max_cycles: int = 32,
) -> list[list[tuple[shapely.Geometry, list[dict[str, Any]], str | None]]]:
    """Find Hamiltonian cycles over `sides` (`3 <= k <= 10`), allowing embankment-to-centerline gaps on wide rivers."""
    k = len(sides)
    if k < 3 or k > 10:
        return [sides]
    side_lims = [_waterway_side_gap_limit_m(s, max_gap_m, max_river_gap_m) for s in sides]
    dist_mat = np.zeros((k, k), dtype=np.float64)
    lim_mat = np.full((k, k), max_gap_m, dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            d = float(sides[i][0].distance(sides[j][0]))
            dist_mat[i, j] = dist_mat[j, i] = d
            lim_mat[i, j] = lim_mat[j, i] = max(side_lims[i], side_lims[j])

    nbrs = [
        sorted([j for j in range(k) if j != i and dist_mat[i, j] <= lim_mat[i, j]], key=lambda j: dist_mat[i, j])
        for i in range(k)
    ]
    found_paths: list[tuple[float, list[int]]] = []

    def _dfs(path: list[int], used: int, cur_max_gap: float) -> None:
        if len(found_paths) >= max_cycles:
            return
        if len(path) == k:
            close_g = dist_mat[path[-1], path[0]]
            if close_g <= lim_mat[path[-1], path[0]]:
                found_paths.append((max(cur_max_gap, close_g), list(path)))
            return
        u = path[-1]
        for v in nbrs[u]:
            if not (used & (1 << v)):
                _dfs(path + [v], used | (1 << v), max(cur_max_gap, dist_mat[u, v]))

    _dfs([0], 1, 0.0)
    found_paths.sort(key=lambda t: t[0])
    return [[sides[i] for i in p] for _, p in found_paths[:16]]


def find_open_boundary_paths(
    sides: list[tuple[shapely.Geometry, list[dict[str, Any]], str | None]],
    max_gap_m: float = 320.0,
    max_river_gap_m: float = 1200.0,
    max_paths: int = 16,
) -> list[list[tuple[shapely.Geometry, list[dict[str, Any]], str | None]]]:
    """Find Hamiltonian open boundary paths (`3 <= k <= 10`) whose interior `k - 1` joints connect cleanly."""
    k = len(sides)
    if k < 3 or k > 10:
        return [sides]
    side_lims = [_waterway_side_gap_limit_m(s, max_gap_m, max_river_gap_m) for s in sides]
    dist_mat = np.zeros((k, k), dtype=np.float64)
    lim_mat = np.full((k, k), max_gap_m, dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            d = float(sides[i][0].distance(sides[j][0]))
            dist_mat[i, j] = dist_mat[j, i] = d
            lim_mat[i, j] = lim_mat[j, i] = max(side_lims[i], side_lims[j])

    nbrs = [
        sorted([j for j in range(k) if j != i and dist_mat[i, j] <= lim_mat[i, j]], key=lambda j: dist_mat[i, j])
        for i in range(k)
    ]
    found: list[tuple[float, list[int]]] = []

    def _dfs(path: list[int], used: int, cur_max: float) -> None:
        if len(found) >= max_paths * 2:
            return
        if len(path) == k:
            found.append((cur_max, list(path)))
            return
        u = path[-1]
        for v in nbrs[u]:
            if not (used & (1 << v)):
                _dfs(path + [v], used | (1 << v), max(cur_max, dist_mat[u, v]))

    for start_i in range(k):
        _dfs([start_i], 1 << start_i, 0.0)
    found.sort(key=lambda t: t[0])

    uniq: list[list[tuple[shapely.Geometry, list[dict[str, Any]], str | None]]] = []
    seen: set[tuple[int, ...]] = set()
    for _, p in found:
        key = min(tuple(p), tuple(reversed(p)))
        if key not in seen:
            seen.add(key)
            uniq.append([sides[i] for i in p])
            if len(uniq) >= max_paths:
                break
    return uniq


def road_subpath_bridged(geometry: shapely.Geometry, start: Point, end: Point, max_bridge_m: float = 220.0) -> LineString:
    """Shortest walk on resolved road fragments, bridging local junction/carriageway splits up to `max_bridge_m`."""
    segments = []
    for line in _parts(geometry):
        if line.geom_type == "LineString":
            xy = np.asarray(line.coords)
            if len(xy) >= 2:
                segments.extend(np.stack([xy[:-1], xy[1:]], axis=1))
    segments_arr = np.asarray(segments, dtype=np.float64)
    geoms = shapely.linestrings(segments_arr)
    tree = shapely.STRtree(geoms)
    points, inv = np.unique(np.round(segments_arr.reshape(-1, 2), 4), axis=0, return_inverse=True)
    edges: dict[tuple[int, int], float] = {}

    def add_edge(i: int, j: int, c: float) -> None:
        if i != j:
            edges[i, j] = min(edges.get((i, j), float("inf")), c)
            edges[j, i] = min(edges.get((j, i), float("inf")), c)

    for (i, j), xy in zip(inv.reshape(-1, 2), segments_arr):
        add_edge(int(i), int(j), float(np.linalg.norm(xy[0] - xy[1])))

    for i, j in cKDTree(points).query_pairs(float(max_bridge_m)):
        d_gap = float(np.linalg.norm(points[i] - points[j]))
        add_edge(int(i), int(j), d_gap * 1.5)

    pcoords = points.tolist()
    endpoints = []
    for pt in (start, end):
        si = int(tree.nearest(pt))
        line = geoms[si]
        foot = line.interpolate(line.project(pt))
        pi = len(pcoords)
        pcoords.append(list(foot.coords[0]))
        endpoints.append(pi)
        for vertex in inv.reshape(-1, 2)[si]:
            add_edge(pi, int(vertex), float(foot.distance(Point(points[int(vertex)]))))

    rr, cc = zip(*edges)
    costs = list(edges.values())
    graph = csr_matrix((costs, (rr, cc)), shape=(len(pcoords), len(pcoords)))
    dist, prev = dijkstra(graph, directed=False, indices=endpoints[0], return_predecessors=True)
    if not np.isfinite(dist[endpoints[1]]):
        raise ValueError("named road has disconnected fragments along required section")
    path = [endpoints[1]]
    while path[-1] != endpoints[0]:
        path.append(int(prev[path[-1]]))
    return LineString([pcoords[i] for i in reversed(path)])


def build_polygon_from_ordered_sides(
    ordered_sides: list[tuple[shapely.Geometry, list[dict[str, Any]], str | None]],
    campus: Point,
    max_joint_gap_m: float = 320.0,
    max_river_joint_gap_m: float = 1200.0,
) -> tuple[Polygon, dict[str, Any]]:
    """Connect ordered boundary sides into a validated closed polygon."""
    lines = [s[0] for s in ordered_sides]
    dirs = [s[2] for s in ordered_sides]
    side_lims = [_waterway_side_gap_limit_m(s, max_joint_gap_m, max_river_joint_gap_m) for s in ordered_sides]
    all_meta = [m for s in ordered_sides for m in s[1]]

    joints: list[Point] = []
    gaps: list[float] = []
    river_bridged = False
    for i, a in enumerate(lines):
        j_next = (i + 1) % len(lines)
        b = lines[j_next]
        inter = a.intersection(b)
        pts = []
        if not inter.is_empty:
            for x in _parts(inter):
                pts.append(x if x.geom_type == "Point" else x.interpolate(0.5, normalized=True))
        if pts:
            joint = min(pts, key=lambda p: p.distance(campus))
            gap = 0.0
        else:
            pa, pb = nearest_points(a, b)
            gap = float(pa.distance(pb))
            allowed = max(side_lims[i], side_lims[j_next])
            if gap > allowed:
                n_a = ordered_sides[i][1][-1]["requested"]
                n_b = ordered_sides[j_next][1][0]["requested"]
                raise ValueError(f"road-chain gap {gap:.1f}m: {n_a} / {n_b}")
            if gap > max_joint_gap_m:
                river_bridged = True
            joint = Point((np.asarray(pa.coords[0]) + np.asarray(pb.coords[0])) / 2.0)
        joints.append(joint)
        gaps.append(gap)

    boundary = []
    midpoints = []
    for i, line in enumerate(lines):
        start, end = joints[i - 1], joints[i]
        section = road_subpath_bridged(line, start, end, max_bridge_m=220.0)
        if section.geom_type != "LineString" or section.length < 1.0:
            raise ValueError("degenerate boundary section")
        boundary.extend([start.coords[0], *section.coords, end.coords[0]])
        midpoints.append(section.interpolate(0.5, normalized=True))

    polygon = Polygon(boundary)
    repair = None
    if not polygon.is_valid:
        repaired = shapely.make_valid(polygon)
        polys = [p for p in _parts(repaired) if p.geom_type == "Polygon"]
        if not polys:
            raise ValueError("self-intersecting boundary without polygon interior")
        cand_in = [p for p in polys if p.buffer(80.0).covers(campus)]
        largest = max(cand_in, key=lambda p: p.area) if cand_in else max(polys, key=lambda p: p.area)
        total = sum(p.area for p in polys)
        if largest.area < 0.92 * total:
            raise ValueError("self-intersection splits boundary into multiple comparable pieces")
        repair = {
            "original_area": float(polygon.area),
            "repaired_area": float(largest.area),
            "other_piece_area": float(total - largest.area),
        }
        polygon = largest

    if not MIN_ENCLOSED_AREA_M2 < polygon.area < 40e6:
        raise ValueError(f"implausible enclosed area {polygon.area / 1e6:.3f}km2")

    dir_checks = []
    for point, dr in zip(midpoints, dirs):
        if dr in INWARD:
            dir_checks.append(bool(polygon.covers(Point(np.asarray(point.coords[0]) + ROAD_SETBACK_TOL_M * INWARD[dr]))))
    dir_cons = float(np.mean(dir_checks)) if dir_checks else 1.0
    if dir_checks and dir_cons < 0.75:
        raise ValueError(f"direction clauses disagree with polygon interior ({dir_cons:.2f})")

    return polygon, {
        "clauses": all_meta,
        "joints": [list(p.coords[0]) for p in joints],
        "gaps_m": gaps,
        "river_embankment_bridged": river_bridged,
        "area_km2": float(polygon.area / 1e6),
        "direction_consistency": dir_cons,
        "campus_inside": bool(polygon.buffer(CAMPUS_LOOP_TOL_M).covers(campus)),
        "repair": repair,
        "boundary_xy": [list(x) for x in polygon.exterior.coords],
    }


def _try_close_open_chain_via_divider(
    open_sides: list[tuple[shapely.Geometry, list[dict[str, Any]], str | None]],
    divider_ways: list[dict[str, Any]],
    campus: Point,
    *,
    allow_rail: bool = True,
    allow_major: bool = False,
    max_end_gap_m: float = 240.0,
) -> tuple[Polygon, dict[str, Any]] | None:
    """Close an open boundary road chain along an unwritten natural waterway, surface railway, or trunk divider."""
    if len(open_sides) < 3 or not divider_ways:
        return None
    used_names: set[str] = set()
    for s in open_sides:
        for m in s[1]:
            for tok in (*str(m.get("resolved", "")).split("+"), *str(m.get("requested", "")).split("|")):
                if tok:
                    used_names.add(tok)

    g_last = open_sides[-1][0]
    g_first = open_sides[0][0]
    by_cls_nm: dict[tuple[str, str], list[LineString]] = {}
    for w in divider_ways:
        if bool(w.get("tunnel", False)):
            continue
        cls = str(w.get("cls") or "")
        nm = str(w.get("name") or "").strip()
        if not nm or nm in used_names or len(w.get("xy", ())) < 2:
            continue
        if cls == "river":
            if not nm.endswith(WATERWAY_SUFFIXES):
                continue
        elif cls == "rail":
            if not allow_rail or SUBWAY_PAT.search(nm):
                continue
        elif cls == "major":
            if not allow_major:
                continue
        else:
            continue
        g = LineString(w["xy"])
        if g.distance(campus) <= 6000.0:
            by_cls_nm.setdefault((cls, nm), []).append(g)

    cls_prio = {"river": 0, "rail": 1, "major": 2}
    cands: list[tuple[int, float, str, str, shapely.Geometry]] = []
    for (cls, nm), gs in by_cls_nm.items():
        gs_loc = _keep_campus_local_cluster(gs, campus, cluster_gap_m=1500.0)
        ug = shapely.unary_union(gs_loc) if len(gs_loc) > 1 else gs_loc[0]
        d_last = float(g_last.distance(ug))
        d_first = float(g_first.distance(ug))
        if d_last <= max_end_gap_m and d_first <= max_end_gap_m:
            cands.append((cls_prio[cls], d_last + d_first, cls, nm, ug))

    cands.sort(key=lambda t: (t[0], t[1], t[3]))
    for _, _, cls, nm, ug in cands[:12]:
        b0, b1, b2, b3 = ug.bounds
        meta_div = {
            "requested": nm,
            "resolved": nm,
            "match_rule": f"open_chain_{cls}_closure",
            "extension_m": 0,
            "length_m": float(ug.length),
            "span_m": float(np.hypot(b2 - b0, b3 - b1)),
            "is_waterway": bool(cls == "river" or nm.endswith(WATERWAY_SUFFIXES)),
            "campus_distance_m": float(ug.distance(campus)),
            "direction": None,
        }
        cand_order = [*open_sides, (ug, [meta_div], None)]
        try:
            poly, info = build_polygon_from_ordered_sides(
                cand_order, campus, max_joint_gap_m=320.0, max_river_joint_gap_m=1200.0
            )
            if not info.get("campus_inside", False):
                continue
            if float(info.get("direction_consistency", 0.0)) < 0.85:
                continue
            if not (
                MIN_ENCLOSED_AREA_M2 <= float(shapely.area(poly.buffer(-MIN_BLOCK_EROSION_M)))
                and poly.area <= 8.0e6
            ):
                continue
            info["natural_divider_closed"] = f"{cls}:{nm}"
            info["uncertainty_buffer_m"] = max(float(info.get("uncertainty_buffer_m", 0.0)), 80.0)
            return poly, info
        except ValueError:
            continue
    return None


def compile_policy_branch(
    branch_text: str,
    ways: list[dict[str, Any]],
    campus_xy: np.ndarray,
    alias_to_main: dict[str, set[str]] | None = None,
    *,
    divider_ways: list[dict[str, Any]] | None = None,
) -> tuple[Polygon, dict[str, Any]]:
    """Compile a policy branch (suffix, inverted-prefix, stepped staircase, open-chain divider, or loop)."""
    campus = Point(campus_xy)
    eff_div_ways = divider_ways if divider_ways is not None else ways
    cleaned, notes = preprocess_policy_branch(branch_text)
    cleaned = re.split(r"(?:主要楼盘|包括|包含|含以下)[:：]", cleaned)[0]
    has_ordered_perimeter = ("→" in cleaned) or bool(re.search(r"以[东西南北]\s*(?:—|--)", cleaned))
    regional_ok = is_general_regional_branch(branch_text)

    side_specs, uncertainty_buffer_m, _ = parse_directional_side_specs(branch_text)

    if len(side_specs) >= 4:
        resolved_sides: list[tuple[shapely.Geometry, list[dict[str, Any]], str | None]] = []
        partial_sub_missing: list[str] = []
        for sub_cands, dr in side_specs:
            geoms_s = []
            metas_s = []
            sub_errs = []
            for cands, ext in sub_cands:
                try:
                    g, info = resolve_named_line(cands, ext, ways, campus, alias_to_main)
                    geoms_s.append(g)
                    metas_s.append({**info, "direction": dr})
                except ValueError as e:
                    sub_errs.append(str(e))
            if not geoms_s:
                raise ValueError(sub_errs[0] if sub_errs else "missing road")
            if len(sub_errs) >= 2:
                raise ValueError(f"multiple sub-roads missing: {sub_errs[0]}")
            if sub_errs:
                partial_sub_missing.extend(sub_errs)
                uncertainty_buffer_m = max(uncertainty_buffer_m, 120.0)
            u_geom = shapely.unary_union(geoms_s) if len(geoms_s) > 1 else geoms_s[0]
            resolved_sides.append((u_geom, metas_s, dr))

        if has_ordered_perimeter:
            orders_to_try = [resolved_sides]
        else:
            cyc_orders = find_valid_boundary_cycles(resolved_sides)
            orders_to_try = cyc_orders if cyc_orders else [resolved_sides]

        best_campus_in: tuple[Polygon, dict[str, Any]] | None = None
        best_any: tuple[Polygon, dict[str, Any]] | None = None
        last_err: Exception | None = None
        for cand_order in orders_to_try:
            try:
                poly, info = build_polygon_from_ordered_sides(cand_order, campus)
                if partial_sub_missing and poly.area > 3.0e6:
                    raise ValueError(f"partial sub-road leaves macro polygon {poly.area / 1e6:.2f}km2")
                has_ext = any(int(c.get("extension_m", 0)) > 0 for c in info["clauses"])
                eff_buf = float(
                    max(
                        uncertainty_buffer_m,
                        150.0 if has_ext else 0.0,
                        80.0 if info.get("river_embankment_bridged") else 0.0,
                    )
                )
                info["uncertainty_buffer_m"] = eff_buf
                info["partial_sub_missing"] = partial_sub_missing
                info["notes"] = notes
                info["general_regional_scope"] = regional_ok
                info["policy_text"] = branch_text
                if info["campus_inside"]:
                    if best_campus_in is None or max(info["gaps_m"]) < max(best_campus_in[1]["gaps_m"]):
                        best_campus_in = (poly, info)
                elif best_any is None:
                    best_any = (poly, info)
            except ValueError as e:
                last_err = e
        if best_campus_in is not None:
            return best_campus_in
        if regional_ok and best_any is None and has_ordered_perimeter:
            allow_maj = bool(len(resolved_sides) >= 5)
            closed_div = _try_close_open_chain_via_divider(
                resolved_sides, eff_div_ways, campus, allow_major=allow_maj
            )
            if closed_div is not None:
                poly_d, info_d = closed_div
                if not (partial_sub_missing and poly_d.area > 3.0e6):
                    has_ext_d = any(int(c.get("extension_m", 0)) > 0 for c in info_d["clauses"])
                    info_d["uncertainty_buffer_m"] = float(
                        max(
                            uncertainty_buffer_m,
                            float(info_d.get("uncertainty_buffer_m", 80.0)),
                            150.0 if has_ext_d else 0.0,
                        )
                    )
                    info_d["partial_sub_missing"] = partial_sub_missing
                    info_d["notes"] = notes
                    info_d["general_regional_scope"] = regional_ok
                    info_d["policy_text"] = branch_text
                    return poly_d, info_d
        if best_any is not None:
            return best_any
        assert last_err is not None
        raise last_err

    if len(side_specs) == 3 and regional_ok and re.search(r"(?:区域|范围|片区|辖区)内?", cleaned):
        resolved_sides3: list[tuple[shapely.Geometry, list[dict[str, Any]], str | None]] = []
        ok3 = True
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
                ok3 = False
                break
            resolved_sides3.append((shapely.unary_union(geoms_s) if len(geoms_s) > 1 else geoms_s[0], metas_s, dr))
        if ok3 and len(resolved_sides3) == 3:
            open_orders3 = [resolved_sides3] if has_ordered_perimeter else find_open_boundary_paths(resolved_sides3)
            for op3 in open_orders3[:4]:
                closed_div3 = _try_close_open_chain_via_divider(
                    op3, eff_div_ways, campus, allow_rail=False, allow_major=False
                )
                if closed_div3 is not None:
                    poly_3, info_3 = closed_div3
                    has_ext_3 = any(int(c.get("extension_m", 0)) > 0 for c in info_3["clauses"])
                    info_3["uncertainty_buffer_m"] = float(
                        max(uncertainty_buffer_m, float(info_3.get("uncertainty_buffer_m", 80.0)), 150.0 if has_ext_3 else 0.0)
                    )
                    info_3["partial_sub_missing"] = []
                    info_3["notes"] = notes
                    info_3["general_regional_scope"] = regional_ok
                    info_3["policy_text"] = branch_text
                    return poly_3, info_3

    # Enclosed road loop (`围成区域 / 围合区域 / 围合范围内 / 合围区域 / 以内区域 / →...范围内的`)
    m_loop = re.search(
        r"([^。；;\n：:]{6,180}?)(?:围成区域|围成的区域|围合区域|围合范围内|围合的|合围区域|合围范围|合围|以内区域|以内范围|以内|范围内的)",
        cleaned,
    )
    if m_loop and (
        ("→" in m_loop.group(1))
        or ("--" in m_loop.group(1))
        or ("围" in m_loop.group(0))
        or ("以内" in m_loop.group(0))
    ):
        loop_phrase = m_loop.group(1).strip()
        loop_phrase = re.sub(r"^.*?(?:社区|村)[^。；;\n]*?及", "", loop_phrase).strip()
        loop_phrase = re.sub(r"^(?:\d+[.、]|由)", "", loop_phrase).strip()
        is_arrow_loop = ("→" in loop_phrase) or ("--" in loop_phrase)
        parts = [p.strip() for p in re.split(r"(?:→|--|—|-|、|，|,|以及|及|和|与)+", loop_phrase) if p.strip()]
        loop_sides = []
        skipped_connectors: list[str] = []
        for p in parts:
            cands, ext = clean_road_candidates(p)
            if not cands:
                continue
            try:
                g, info = resolve_named_line(cands, ext, ways, campus, alias_to_main)
                loop_sides.append((g, [{**info, "direction": None}], None))
            except ValueError:
                if cands[0].endswith(("桥", "江口", "路口", "桥头")) or cands[0].endswith("段"):
                    skipped_connectors.append(cands[0])
                else:
                    raise

        if 3 <= len(loop_sides) <= 14:
            orders = [loop_sides] if is_arrow_loop else find_valid_boundary_cycles(loop_sides)
            best_res: tuple[Polygon, dict[str, Any]] | None = None
            for cand_order in orders:
                try:
                    poly, info = build_polygon_from_ordered_sides(cand_order, campus)
                    if info["campus_inside"]:
                        if best_res is None or max(info["gaps_m"]) < max(best_res[1]["gaps_m"]):
                            best_res = (poly, info)
                except ValueError:
                    continue
            if best_res is None and regional_ok:
                open_loop_orders = [loop_sides] if is_arrow_loop else find_open_boundary_paths(loop_sides)
                allow_maj_loop = bool(is_arrow_loop and len(loop_sides) >= 5)
                for op_l in open_loop_orders[:4]:
                    best_res = _try_close_open_chain_via_divider(
                        op_l, eff_div_ways, campus, allow_major=allow_maj_loop
                    )
                    if best_res is not None:
                        break
            if best_res is not None:
                eff_buf = float(max(
                    uncertainty_buffer_m,
                    float(best_res[1].get("uncertainty_buffer_m", 0.0)),
                    80.0 if (skipped_connectors or best_res[1].get("river_embankment_bridged")) else 0.0,
                ))
                best_res[1]["uncertainty_buffer_m"] = eff_buf
                best_res[1]["skipped_connectors"] = skipped_connectors
                best_res[1]["notes"] = notes
                best_res[1]["general_regional_scope"] = regional_ok
                best_res[1]["loop_mode"] = True
                best_res[1]["policy_text"] = branch_text
                return best_res

    raise ValueError("fewer than four directional road clauses")


def extract_policy_dividers_repaired(
    policy_texts: list[str],
    osm_names: set[str],
    alias_to_main: dict[str, set[str]] | None = None,
) -> dict[str, int]:
    """Count public policy boundary citations per OSM road/water/rail name with zero city hardcoding."""
    alias_to_main = alias_to_main or {}
    clean_osm = {
        nm for nm in osm_names
        if len(nm) >= 2 and nm.endswith(VALID_DIVIDER_SUFFIX) and nm not in {"街道", "道路", "路线"}
    }
    if not clean_osm or not policy_texts:
        return {}

    counts: dict[str, int] = {}

    def _credit(nm: str, inc: int = 1) -> None:
        if nm in clean_osm:
            counts[nm] = counts.get(nm, 0) + inc

    valid_left = (
        r"(?:(?<![\u4e00-\u9fa5])"
        r"|(?<=[至起抵临达止沿由自从])"
        rf"|(?<=[{ROAD_END_CHARS}][和与及])"
        r"|(?<=以及)"
        r"|(?<=街道)|(?<=社区)|(?<=小学)|(?<=学校)|(?<=中学))"
    )
    not_estate_after = r"(?!(?:社区|村|小学|中学|学校|幼儿园|实验|校区|花园|小区|新村|公寓|大厦|广场|苑|园|里|馆|局|院))"
    sorted_clean = sorted(clean_osm)
    for nm in sorted_clean:
        esc = re.escape(nm)
        pat_after = re.compile(
            valid_left
            + esc
            + r"(?:(?:东段|西段|南段|北段|中段|一段|二段|三段|延伸段|延长段|延长线))?"
            + r"(?:(?:[和与及、，,\-—→]|以及)[^；;。\n]{1,60}?)?"
            + r"(?:以[东西南北]|[东西南北]侧|[东西南北]面|为界|一线|及[东西南北]向延长线|围成区域|围合区域|围合范围内|合围区域|以内区域)"
        )
        pat_before = re.compile(
            r"(?:[东西南北][至起抵临达止]|以|沿)[:：\s]*(?:[^；;。\n]{0,36}?)"
            + valid_left
            + esc
            + not_estate_after
            + r"(?![\u4e00-\u9fa5])"
        )
        c = sum(1 for txt in policy_texts if pat_after.search(txt) or pat_before.search(txt))
        if c > 0:
            counts[nm] = int(c)

    for txt in policy_texts:
        for alias_nm, main_set in sorted(alias_to_main.items()):
            if alias_nm in txt:
                for m_nm in sorted(main_set):
                    _credit(m_nm, 1)
        for m_r in re.finditer(r"([\u4e00-\u9fa5]{2,6})(?:铁路|高铁)", txt):
            stem = m_r.group(1)
            for nm in sorted_clean:
                if nm.startswith(stem) and nm.endswith("线"):
                    _credit(nm, 1)
        for m_t in re.finditer(r"(?<![\u4e00-\u9fa5])([\u4e00-\u9fa5]{2,5})(大道|路|街)(?:以[东西南北]|[-—、和与及；;])", txt):
            stem, suf = m_t.group(1), m_t.group(2)
            full_t = stem + suf
            if full_t not in clean_osm:
                # Bidirectional `路 <-> 大道` & cardinal/numbered splits
                alt_suf = "路" if suf == "大道" else "大道"
                if (stem + alt_suf) in clean_osm:
                    _credit(stem + alt_suf, 1)
                if not stem.endswith(("东", "西", "南", "北", "中")):
                    split_matches = [
                        f"{stem}{d}{suf}" for d in ("东", "西", "南", "北", "中", "一", "二", "三")
                        if f"{stem}{d}{suf}" in clean_osm
                    ]
                    if len(split_matches) >= 2:
                        for sm in split_matches:
                            _credit(sm, 1)

    return counts


def build_chain_feasibility_mask(
    u_pack: dict[str, Any],
    neural_d: dict[str, Any],
    scope_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build `(N, S)` single-school policy feasibility mask without masking out `open_catalog_mask=False` schools."""
    n_sites = len(u_pack["coords"])
    s_len = len(u_pack["school_ids"])
    sm = np.asarray(scope_mask, dtype=bool) if scope_mask is not None else np.ones(s_len, dtype=bool)
    if not sm.any():
        sm = np.ones(s_len, dtype=bool)

    not_forb = np.asarray(neural_d["h_self"][:, :, -1], dtype=np.float32) > 0.05
    not_carved = np.asarray(neural_d["ood_flags"][:, :, 3], dtype=np.float32) < 0.85
    elig = not_forb & not_carved & sm[None, :]
    for q in range(n_sites):
        for s_ex in u_pack["exc_sets"][q]:
            if 0 <= int(s_ex) < s_len:
                elig[q, int(s_ex)] = False
        for s_in in u_pack.get("inc_sets", [[] for _ in range(n_sites)])[q]:
            if 0 <= int(s_in) < s_len:
                elig[q, int(s_in)] = True
        if not elig[q].any():
            elig[q] = sm
    return elig


def build_district_road_chain_evidence(
    pk: dict[str, Any],
    elig_mask: np.ndarray,
    accepted_records: list[dict[str, Any]],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Compute conservative `(N, S)` signed boundary evidence for `pk['district']` strictly respecting `elig_mask`."""
    n_sites = len(pk["coords"])
    s_len = len(pk["school_ids"])
    pts = shapely.points(pk["coords"])
    mat = np.zeros((n_sites, s_len), dtype=np.float32)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in accepted_records:
        if (
            r["district"] == pk["district"]
            and bool(r.get("campus_inside", False))
            and bool(r.get("general_regional_scope", True))
        ):
            grouped.setdefault(str(r["school_id"]), []).append(r)

    details: list[dict[str, Any]] = []
    for sid, records in grouped.items():
        if sid not in pk["school_ids"]:
            continue
        si = pk["school_ids"].index(sid)
        polys = [Polygon(r["boundary_xy"]) for r in records]
        poly = shapely.union_all(polys)
        inside = shapely.covers(poly, pts)
        dist = shapely.distance(pts, shapely.boundary(poly)).astype(np.float64)

        max_unc_buf = max(float(r.get("uncertainty_buffer_m", 0.0)) for r in records)
        eff_dist = np.maximum(dist - max_unc_buf, 0.0) if max_unc_buf > 0.0 else dist

        full_policy = str(records[0].get("full_policy", ""))
        total_branches = int(records[0].get("total_policy_branches", 1))
        complete = (
            len(records) == total_branches
            and max_unc_buf == 0.0
            and not any(
                x in full_policy
                for x in ("社区", "行政村", "村", "或者", "选择", "除外", "不含", "主要楼盘", "包括", "大学区", "联动", "共享")
            )
        )

        pos_val = np.tanh(eff_dist / 80.0)
        neg_val = -np.tanh(eff_dist / 80.0) if complete else 0.0
        raw = np.where(inside, pos_val, neg_val).astype(np.float32)
        for q in range(n_sites):
            if not elig_mask[q, si] and raw[q] > 0.0:
                raw[q] = 0.0
            if pk["rule_records"][q].get("rule_known", False):
                raw[q] = 0.0

        mat[:, si] = raw
        details.append({
            "school_id": sid,
            "school_name": records[0].get("school_name", sid),
            "branches_compiled": len(records),
            "inside_public_sites": int(inside.sum()),
            "inside_unknown_eligible_sites": int((raw > 0.0).sum()),
            "outside_evidence_enabled": bool(complete),
            "uncertainty_buffer_m": max_unc_buf,
        })

    return mat, details
