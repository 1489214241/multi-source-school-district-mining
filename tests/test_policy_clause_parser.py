"""Unit and real-catalog regression tests for `policy_clause_parser.py` and `spatial_barrier.py`."""
from __future__ import annotations

import ast
import collections
import csv
from pathlib import Path

import numpy as np
import shapely

from multisource_zoning.audit_guard import REPO_ROOT
import multisource_zoning.policy_clause_parser as pcp
from multisource_zoning.policy_clause_parser import (
    CAMPUS_LOOP_TOL_M,
    LOCAL_NEIGHBOR_RADIUS_M,
    MAX_ROAD_SURFACE_OVERLAP,
    MIN_BLOCK_EROSION_M,
    MIN_ENCLOSED_AREA_M2,
    ROAD_SETBACK_TOL_M,
    ROAD_SURFACE_HALF_WIDTH_M,
    canonicalize_zh_numerals,
    extract_policy_dividers_clean,
    extract_public_cozoning_pairs,
    extract_school_roads_dirs_and_polygons,
    extract_school_subzone_dir_groups,
    split_positive_and_exclusion_clauses,
)
import multisource_zoning.spatial_barrier as sb
from multisource_zoning.spatial_barrier import extract_policy_salient_dividers


def _collect_string_constants_without_docstrings(module_path: Path) -> set[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    doc_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                doc_nodes.add(id(first.value))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
            out.add(node.value)
    return out


def test_zero_hardcoded_city_river_names_in_source() -> None:
    forbidden_rivers = {
        "湘江", "浏阳河", "圭塘河", "捞刀河", "靳江河",
        "钱塘江", "富春江", "浦阳江", "苕溪", "南苕溪", "中苕溪", "锦溪", "大运河", "京杭运河",
        "观澜河", "龙岗河", "坪山河", "茅洲河", "大沙河", "布吉河",
    }
    for mod in (sb, pcp):
        consts = _collect_string_constants_without_docstrings(Path(mod.__file__))
        leaked = consts & forbidden_rivers
        assert not leaked, f"Hardcoded city river names found in {mod.__name__}: {leaked}"
        assert not hasattr(mod, "WATERWAY_SPECIAL_NAMES")

    # Generic suffix recognition works on unseen cities' rivers without hardcoding
    osm = {"银河", "翠溪", "东大江", "古运河", "工业路", "东风路"}
    txts = [
        "东至银河，西至翠溪，东大江以北、古运河为界",
        "仅含工业路小学、银河花园、东风路232号、翠溪新村",
    ]
    c1 = extract_policy_salient_dividers(txts, osm)
    c2 = extract_policy_dividers_clean(txts, osm)
    for r in ("银河", "翠溪", "东大江", "古运河"):
        assert c1.get(r) == 1
        assert c2.get(r) == 1
    assert "工业路" not in c1 and "工业路" not in c2
    assert "东风路" not in c1 and "东风路" not in c2


def test_split_positive_and_exclusion_clauses_real_cases() -> None:
    # 1. Longgang Kangle Garden (`康乐花园`) — mid-sentence `（不含华侨西村）` must NOT amputate tail estates
    txt_kangle = (
        "松柏社区、横岗社区（不含华侨西村）、马五、马六、华侨新村社区、"
        "翠湖山庄、联建楼、志健广场、康乐花园、职工新村、悦心园、卓越弥敦道名苑"
    )
    pos, neg = split_positive_and_exclusion_clauses(txt_kangle)
    for estate in ("松柏社区", "横岗社区", "康乐花园", "卓越弥敦道名苑"):
        assert estate in pos and estate not in neg
    assert "华侨西村" in neg and "华侨西村" not in pos

    # 2. Longgang Zhonghai Yirui & Wanlongyuan + mixed parenthetical `慢城（包括一、二、三期，不含来座山）`
    txt_wanlong = (
        "1.东方半岛社区（不含半岛苑、东方半岛花园），含以下花园：龙园意境华府、中海怡瑞山居、"
        "慢城（包括一、二、三期，不含来座山）、华浩源（景园）、万隆苑、观山大卫华庭"
    )
    pos2, neg2 = split_positive_and_exclusion_clauses(txt_wanlong)
    for estate in ("东方半岛社区", "龙园意境华府", "中海怡瑞山居", "包括一、二、三期", "万隆苑", "观山大卫华庭"):
        assert estate in pos2 and estate not in neg2
    for exc_item in ("半岛苑", "东方半岛花园", "来座山"):
        assert exc_item in neg2 and exc_item not in pos2

    # 3. Changsha `开福区:s:1` — mid-sentence `（不含国防科大）` must NOT amputate South/West/North boundaries
    txt_kaifu1 = (
        "东至德雅路以西249号、烈士公园北门（不含国防科大），南至省博物馆、德雅路，"
        "西至精英路社区芙蓉中路一段（155号—315单号），"
        "北至东风路六条巷（东风一村19栋，工人新村一、二片）、潘家坪路合围区域"
    )
    pos3, neg3 = split_positive_and_exclusion_clauses(txt_kaifu1)
    for bnd in ("东至德雅路", "南至省博物馆、德雅路", "西至精英路社区芙蓉中路一段", "北至东风路六条巷", "潘家坪路合围区域"):
        assert bnd in pos3
    assert "国防科大" in neg3 and "国防科大" not in pos3

    # 4. `不包含`, lenticular brackets, inline `不含`, and comma-level `除外` / `不属`
    txt_misc = (
        "三联社区（不包含广深铁路以东及布龙路以南区域），"
        "石井社区金田路以北不含兰景南路（规划路）以东片区，南布社区；"
        "红花坡社区，石长铁路宿舍除外，万隆新苑，旧厂宿舍不属本学区"
    )
    pos4, neg4 = split_positive_and_exclusion_clauses(txt_misc)
    for p_item in ("三联社区", "石井社区金田路以北", "南布社区", "红花坡社区", "万隆新苑"):
        assert p_item in pos4 and p_item not in neg4
    for n_item in ("广深铁路以东", "兰景南路", "石长铁路宿舍", "旧厂宿舍"):
        assert n_item in neg4 and n_item not in pos4


def test_canonicalize_zh_numerals() -> None:
    assert canonicalize_zh_numerals("天健壹平方英里") == "天健一平方英里"
    assert canonicalize_zh_numerals("东门壹号、贰期、叁栋、肆单元") == "东门一号、二期、三栋、四单元"
    assert canonicalize_zh_numerals("壹贰叁肆伍陆柒捌玖拾〇") == "一二三四五六七八九十零"

    with open(REPO_ROOT / "data" / "tabular_catalog" / "policy.csv", encoding="utf-8-sig") as f:
        kaifu_s14 = [r["text"] for r in csv.DictReader(f) if r["school_id"] == "开福区:s:14"]
    joined = canonicalize_zh_numerals("；".join(kaifu_s14))
    assert canonicalize_zh_numerals("天健壹平方英里") in joined


def test_colonless_directional_conjoined_and_polygon_compilation() -> None:
    ways = [
        {"cls": "major", "name": "永甘路", "xy": [(0.0, 0.0), (0.0, 1000.0)]},
        {"cls": "major", "name": "坂雪岗大道", "xy": [(1000.0, 0.0), (1000.0, 1000.0)]},
        {"cls": "major", "name": "永香路", "xy": [(0.0, 1000.0), (1000.0, 1000.0)]},
        {"cls": "secondary", "name": "和顺路", "xy": [(0.0, 0.0), (500.0, 0.0)]},
        {"cls": "secondary", "name": "龙柏路", "xy": [(500.0, 0.0), (1000.0, 0.0)]},
        {"cls": "secondary", "name": "赤新路", "xy": [(0.0, 200.0), (1000.0, 200.0)]},
        {"cls": "secondary", "name": "曙光路", "xy": [(800.0, 0.0), (800.0, 1000.0)]},
        {"cls": "major", "name": "德雅路", "xy": [(1200.0, 0.0), (1200.0, 1000.0)]},
        {"cls": "major", "name": "五一大道", "xy": [(0.0, 1500.0), (1000.0, 1500.0)]},
        {"cls": "major", "name": "福龙路", "xy": [(-500.0, 0.0), (-500.0, 1000.0)]},
        {"cls": "major", "name": "龙华人民路", "xy": [(200.0, 0.0), (200.0, 1000.0)]},
        {"cls": "major", "name": "人民路", "xy": [(7000.0, 0.0), (7000.0, 1000.0)]},
        {"cls": "secondary", "name": "工业路", "xy": [(300.0, 0.0), (300.0, 1000.0)]},
        {"cls": "secondary", "name": "东风路", "xy": [(400.0, 0.0), (400.0, 1000.0)]},
    ]
    named_geoms = {w["name"]: shapely.LineString(w["xy"]) for w in ways}
    campus_xy = np.array([500.0, 500.0], dtype=np.float64)

    # 1. Real colon-less prefix clause (`北至永香路，西至永甘路，东至坂雪岗大道`)
    cited1, dirs1, _ = extract_school_roads_dirs_and_polygons(
        "北至永香路，西至永甘路，东至坂雪岗大道，南至五和社区南端（含中海月朗苑）",
        dict(named_geoms),
        ways=ways,
        campus_xy=campus_xy,
        valid_campus=True,
    )
    assert ("永香路", 1, -1) in dirs1
    assert ("永甘路", 0, 1) in dirs1
    assert ("坂雪岗大道", 0, -1) in dirs1
    assert {"永香路", "永甘路", "坂雪岗大道"} <= set(cited1)

    # 2. Conjoined (`和顺路及龙柏路以南`), unpunctuated (`赤新路以北曙光路以西`), `东至德雅路`, aliases & false-positive guards
    cited2, dirs2, _ = extract_school_roads_dirs_and_polygons(
        "东至德雅路，和顺路及龙柏路以南，赤新路以北曙光路以西，五一路以南，福龙大道以东，人民路以东；"
        "含工业路小学宿舍、东风路232号（不含永香路以北）",
        dict(named_geoms),
        ways=ways,
        campus_xy=campus_xy,
        valid_campus=True,
    )
    assert ("德雅路", 0, -1) in dirs2
    assert ("和顺路", 1, -1) in dirs2 and ("龙柏路", 1, -1) in dirs2
    assert ("赤新路", 1, 1) in dirs2 and ("曙光路", 0, -1) in dirs2
    assert ("五一大道", 1, -1) in dirs2
    assert ("福龙路", 0, 1) in dirs2
    assert ("龙华人民路", 0, 1) in dirs2
    assert "工业路" not in cited2
    assert "东风路" not in cited2
    assert "永香路" not in cited2

    # 3. Closed arrow-loop polygon (`永甘路→永香路→坂雪岗大道→龙柏路→和顺路以内区域`)
    cited3, _, polys3 = extract_school_roads_dirs_and_polygons(
        "永甘路→永香路→坂雪岗大道→龙柏路→和顺路以内区域",
        dict(named_geoms),
        ways=ways,
        campus_xy=campus_xy,
        valid_campus=True,
    )
    assert len(polys3) == 1
    assert polys3[0].covers(shapely.Point(500.0, 500.0))
    assert not polys3[0].covers(shapely.Point(1500.0, 500.0))
    assert {"永甘路", "永香路", "坂雪岗大道", "龙柏路", "和顺路"} <= set(cited3)


def _load_catalog() -> tuple[dict[str, dict[str, str]], dict[str, list[dict[str, str]]]]:
    schools_csv: dict[str, dict[str, str]] = {}
    with open(REPO_ROOT / "data" / "tabular_catalog" / "schools.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            schools_csv[r["school_id"]] = r
    policy_csv: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    with open(REPO_ROOT / "data" / "tabular_catalog" / "policy.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            policy_csv[r["school_id"]].append(r)
    return schools_csv, policy_csv


def test_extract_public_cozoning_pairs_real_catalog() -> None:
    schools_csv, policy_csv = _load_catalog()
    # Final two-city public catalog: 532 schools (Shenzhen 281 + Changsha 251), 882 policy rows
    assert len(schools_csv) == 532
    assert sum(len(v) for v in policy_csv.values()) == 882
    assert {r["district"] for r in schools_csv.values()} == {
        "龙华区", "龙岗区", "光明区", "坪山区", "天心区", "芙蓉区", "雨花区", "开福区",
    }

    def pairs_of(district: str):
        sids = sorted(sid for sid, r in schools_csv.items() if r["district"] == district)
        idx = {sid: i for i, sid in enumerate(sids)}
        pairs, mat = extract_public_cozoning_pairs(sids, policy_csv, schools_csv, district)
        assert mat.shape == (len(sids), len(sids))
        assert np.allclose(mat, mat.T)
        assert np.all(np.diag(mat) == 0.0)
        assert all((b, a) in pairs for a, b in pairs)
        return idx, pairs, mat

    # 1. Longgang: explicit public `共享` pairs
    lg_idx, lg_pairs, lg_mat = pairs_of("龙岗区")
    i_hm = lg_idx["sz:longgang:school:44d24aa4278e4c4fb9a2ff16e8c2761f"]  # 龙岗区外国语学校（集团）和美小学
    i_bt = lg_idx["sz:longgang:school:cecf915b0a7d4b038eb60bdd49a068de"]  # 坂田实验学校
    assert (i_hm, i_bt) in lg_pairs and lg_mat[i_hm, i_bt] == 1.0
    assert (
        lg_idx["sz:longgang:school:570454dc28bc4fec90c5149c2a12ea37"],  # 悦澜山实验小学
        lg_idx["sz:longgang:school:496FFFE16CE95558E053BC09A8C0A5ED"],  # 深圳中学龙岗学校（集团）兰著学校
    ) in lg_pairs

    # 2. Longhua: sibling campuses of one public group share a published multi-school zone
    lh_idx, lh_pairs, _ = pairs_of("龙华区")
    assert (
        lh_idx["sz:longhua:school:0243cbf5c9f44a73b8cf266871d50ffe"],  # 外国语学校教育集团新和校区（小学部）
        lh_idx["sz:longhua:school:58917a95bb2b4a0e89216e9b870ae6dc"],  # 外国语学校教育集团福城校区（小学部）
    ) in lh_pairs

    # 3. Every Shenzhen district has public multi-school pairs; pair sets stay sparse
    for d in ("龙华区", "龙岗区", "光明区", "坪山区"):
        idx, pairs, _ = pairs_of(d)
        n_und = len(pairs) // 2
        assert 1 <= n_und <= len(idx) * 2, f"{d}: implausible cozoning pair count {n_und}"

    # 4. Changsha single-school regime: cozoning must stay sparse (only explicit public shared-zone text)
    for d in ("天心区", "芙蓉区", "雨花区", "开福区"):
        idx, pairs, _ = pairs_of(d)
        assert len(pairs) // 2 <= 6, f"{d}: Changsha single-school regime must keep cozoning sparse"


def test_zero_hardcoded_river_and_province_names_in_road_resolver_and_parser() -> None:
    """Special test (3): `policy_road_resolver.py` and `policy_clause_parser.py` contain no city-specific
    river names or province names as string constants (docstrings/comments excluded); rivers are
    recognised via generic hydronym suffixes + geometry, provinces via a generic admin-level regex."""
    import multisource_zoning.policy_road_resolver as prr

    forbidden = {
        "湘江", "浏阳河", "捞刀河", "圭塘河", "靳江河",
        "钱塘江", "富春江", "浦阳江", "运河", "大运河", "京杭运河", "苕溪", "南苕溪", "中苕溪",
        "观澜河", "龙岗河", "坪山河", "茅洲河", "大沙河", "布吉河", "深圳河",
        "浙江省", "湖南省", "广东省", "浙江", "湖南", "广东",
    }
    pat = "|".join(sorted(forbidden, key=len, reverse=True))
    import re as _re

    for mod in (prr, pcp):
        consts = _collect_string_constants_without_docstrings(Path(mod.__file__))
        hits = {c for c in consts if _re.search(pat, c)}
        assert not hits, f"Hardcoded river/province names in {mod.__name__}: {sorted(hits)[:10]}"


def test_nested_brackets_inline_chu_wai_and_scope_overlay_real_cases() -> None:
    _, policy_csv = _load_catalog()

    # 1. Longgang physical line 806: outer `[...]` containing inner `（不含和兴街）` must stay balanced
    lg_806 = policy_csv["sz:longgang:school:496FFFE16C905558E053BC09A8C0A5ED"][0]["text"]
    pos_806, neg_806 = split_positive_and_exclusion_clauses(lg_806)
    assert pos_806.count("[") == pos_806.count("]")
    assert pos_806.count("（") == pos_806.count("）")
    assert "联兴街、格塘一巷" in pos_806 and "一村路以东" in pos_806 and "乐民路两侧" in pos_806
    assert "不含和兴街" in neg_806 and "和兴街" not in pos_806

    # Nested exclusion inside enumeration must not swallow trailing positive estates
    pos_nest, neg_nest = split_positive_and_exclusion_clauses("[含翠竹花园、锦绣花园（不含一期）、阳光花园]")
    for est in ("翠竹花园", "锦绣花园", "阳光花园"):
        assert est in pos_nest and est not in neg_nest
    assert "不含一期" in neg_nest

    # 2. Kaifu `s:58`: inline `除...外` strips all 5 villager groups into `neg`
    kf_58 = [r["text"] for r in policy_csv["开福区:s:58"] if "白沙河组" in r["text"]][0]
    pos_58, neg_58 = split_positive_and_exclusion_clauses(kf_58)
    assert "原伍家岭村所有组" in pos_58
    for grp in ("白沙河组", "曾家塘组", "洞坡组", "谢家湾组", "林角塘组"):
        assert grp in neg_58 and grp not in pos_58

    # 3. `_SCOPE_OVERLAY_RE` ignores abolished `原XX小学` without broken `(?<!原)` shift
    assert pcp._SCOPE_OVERLAY_RE.search("原育才实验小学的招生范围") is None
    assert pcp._SCOPE_OVERLAY_RE.search("原向阳小学学区范围内的学生暂时调剂入学") is None
    assert pcp._SCOPE_OVERLAY_RE.search("为和美小学、坂田实验学校的招生范围") is not None


def test_multizone_dual_axis_bounded_gate_per_entry_and_shared_dict_safety() -> None:
    assert not hasattr(pcp, "_PREFIX_SIDE_CONT_RE")
    assert (
        ROAD_SETBACK_TOL_M,
        MIN_BLOCK_EROSION_M,
        MIN_ENCLOSED_AREA_M2,
        MAX_ROAD_SURFACE_OVERLAP,
        ROAD_SURFACE_HALF_WIDTH_M,
        CAMPUS_LOOP_TOL_M,
        LOCAL_NEIGHBOR_RADIUS_M,
    ) == (25.0, 55.0, 15000.0, 0.15, 18.0, 400.0, 3200.0)

    ways = [
        {"cls": "major", "name": "车站北路", "xy": [(500.0, 500.0), (500.0, 1500.0)]},
        {"cls": "major", "name": "车站中路", "xy": [(500.0, 0.0), (500.0, 500.0)]},
        {"cls": "major", "name": "车站南路", "xy": [(500.0, -500.0), (500.0, 0.0)]},
        {"cls": "major", "name": "韶山北路", "xy": [(0.0, 0.0), (0.0, 1500.0)]},
        {"cls": "major", "name": "五一大道", "xy": [(0.0, 0.0), (1500.0, 0.0)]},
        {"cls": "major", "name": "远大一路", "xy": [(500.0, 1200.0), (1000.0, 1200.0)]},
        {"cls": "major", "name": "远大二路", "xy": [(1000.0, 1200.0), (1500.0, 1200.0)]},
        {"cls": "major", "name": "福元中路", "xy": [(0.0, 1000.0), (1000.0, 1000.0)]},
        {"cls": "major", "name": "万家丽北路", "xy": [(1000.0, 0.0), (1000.0, 1200.0)]},
        {"cls": "major", "name": "洪山路", "xy": [(0.0, 200.0), (1000.0, 200.0)]},
        {"cls": "major", "name": "龙岗大道", "xy": [(0.0, 0.0), (1000.0, 0.0)]},
        {"cls": "major", "name": "向银路", "xy": [(1000.0, 0.0), (1000.0, 1000.0)]},
        {"cls": "secondary", "name": "茶馆巷", "xy": [(200.0, 0.0), (200.0, 1000.0)]},
        {"cls": "major", "name": "城南东路", "xy": [(0.0, -200.0), (500.0, -200.0)]},
        {"cls": "major", "name": "八一路", "xy": [(0.0, 300.0), (500.0, 300.0)]},
        {"cls": "major", "name": "东三环", "xy": [(2000.0, 0.0), (2000.0, 1000.0)]},
        {"cls": "rail", "name": "京广线", "xy": [(-200.0, 0.0), (-200.0, 2000.0)]},
        {"cls": "rail", "name": "京广高速线", "xy": [(-220.0, 0.0), (-220.0, 2000.0)]},
    ]
    base_geoms = {w["name"]: shapely.LineString(w["xy"]) for w in ways}
    wbn = pcp._get_ways_by_name(ways)
    for three_char in ("五一路", "八一路", "城南路", "三环线"):
        assert len(pcp._select_candidate_ways([three_char], wbn)) >= 1

    # 1. `车站北路以西` vs `车站路以东` splits into 2 bounded `OR` groups (not contradictory `AND`)
    ng1 = dict(base_geoms)
    grps_ys = extract_school_subzone_dir_groups(
        ["韶山北路以东，车站北路以西，五一路以北", "车站路以东，远大路以南"],
        ng1,
        ways=ways,
        campus_xy=np.array([300.0, 500.0]),
        valid_campus=True,
    )
    assert len(grps_ys) == 2
    assert all({ax for _, ax, _ in g} == {0, 1} for g in grps_ys)
    assert all(nm in ng1 for g in grps_ys for nm, _, _ in g)

    # 2. Fuyuan Primary (`开福区:s:34`) pattern: single-axis estate clauses (`洪山路以南`, `福元中路以北`) are dropped
    grps_fy = extract_school_subzone_dir_groups(
        [
            "福元中路以南，万家丽北路以西，洪山路以北合围区域",
            "洪山路以南的藏珑小区",
            "福元中路以北的世茂璀璨风华",
            "洪山路以北的月湖兰庭",
        ],
        dict(base_geoms),
        ways=ways,
        campus_xy=np.array([500.0, 600.0]),
        valid_campus=True,
    )
    assert len(grps_fy) == 1
    assert {ax for _, ax, _ in grps_fy[0]} == {0, 1}
    assert ("洪山路", 1, -1) not in grps_fy[0]

    # Single-axis-only school falls back to single `AND` group cleanly
    grps_single = extract_school_subzone_dir_groups(["五一路以北区域"], dict(base_geoms))
    assert grps_single == [[("五一大道", 1, 1)]]

    # 3. Earlier `包括：` must NOT amputate later boundaries, and `、` prefix must not swallow `东至向银路` / `西至茶馆巷`
    shared_ng = dict(base_geoms)
    orig_keys = set(shared_ng.keys())
    cited_m, dirs_m, _ = extract_school_roads_dirs_and_polygons(
        "片区一：北至远大路，包括：曙光大邸；片区二：南至龙岗大道、东至向银路、西至茶馆巷",
        shared_ng,
    )
    assert set(shared_ng.keys()) == orig_keys  # caller's `named_geoms` untouched
    assert ("龙岗大道", 1, 1) in dirs_m
    assert ("向银路", 0, -1) in dirs_m
    assert ("茶馆巷", 0, 1) in dirs_m
    assert any("远大" in k for k in cited_m)

    # 4. Repeated out-of-district railway resolution (`ways=None`) never triggers `O(2^m)` key explosion
    ng_rail = dict(base_geoms)
    for _ in range(25):
        extract_school_subzone_dir_groups(["东至京广铁路，北至五一路"], ng_rail, ways=None, valid_campus=False)
    assert max(len(k) for k in ng_rail) < 40
    assert "京广线/京广高速线" in ng_rail


def test_branch_5b_tightened_scope_overlap_stems_and_campus_guards() -> None:
    # 600m x 600m block (`area = 360,000 m^2`, `18m` road overlap `~11.5% <= 15%`)
    big_ways = [
        {"cls": "major", "name": "万家丽路", "xy": [(0.0, 0.0), (0.0, 600.0)]},
        {"cls": "major", "name": "体院路", "xy": [(600.0, 0.0), (600.0, 600.0)]},
        {"cls": "major", "name": "香樟路", "xy": [(0.0, 0.0), (600.0, 0.0)]},
        {"cls": "major", "name": "劳动路", "xy": [(0.0, 600.0), (600.0, 600.0)]},
    ]
    big_ng = {w["name"]: shapely.LineString(w["xy"]) for w in big_ways}
    campus = np.array([300.0, 300.0], dtype=np.float64)

    # 1. Restricted subgroup (`范围内所有单位宿舍`, `雨花区:s:56`) must NOT compile a polygon in 5A or 5B
    _, _, polys_dorm = extract_school_roads_dirs_and_polygons(
        "圭塘村住宅；万家丽路、劳动路、体院路、香樟路范围内所有单位宿舍",
        dict(big_ng),
        ways=None,
        campus_xy=campus,
        valid_campus=True,
    )
    assert polys_dorm == []

    # 2. Missing campus (`valid_campus=False` / out-of-district) must NOT blindly accept `len(cand_polys) == 1`
    _, _, polys_nocamp = extract_school_roads_dirs_and_polygons(
        "万家丽路、劳动路、体院路、香樟路围成范围",
        dict(big_ng),
        ways=None,
        campus_xy=None,
        valid_campus=False,
    )
    assert polys_nocamp == []

    # Valid general scope + valid campus within `CAMPUS_LOOP_TOL_M` compiles cleanly via 5B
    _, _, polys_ok = extract_school_roads_dirs_and_polygons(
        "万家丽路、劳动路、体院路、香樟路围成范围",
        dict(big_ng),
        ways=None,
        campus_xy=campus,
        valid_campus=True,
    )
    assert len(polys_ok) == 1

    # 3. Narrow 160m x 400m block (`area = 64,000 m^2`): `-55m` erosion is `50 * 290 = 14,500` or
    #    170m x 400m (`68,000 m^2`, `-55m` = `60 * 290 = 17,400 >= 15,000`, but `18m` road surface overlap `> 25% > 15%`)!
    sliver_ng = {
        "西界路": shapely.LineString([(0.0, 0.0), (0.0, 400.0)]),
        "东界路": shapely.LineString([(170.0, 0.0), (170.0, 400.0)]),
        "南界路": shapely.LineString([(0.0, 0.0), (170.0, 0.0)]),
        "北界路": shapely.LineString([(0.0, 400.0), (170.0, 400.0)]),
    }
    _, _, polys_sliver = extract_school_roads_dirs_and_polygons(
        "西界路、东界路、南界路、北界路围成范围",
        dict(sliver_ng),
        ways=None,
        campus_xy=np.array([85.0, 200.0]),
        valid_campus=True,
    )
    assert polys_sliver == []

    # 4. Duplicate stems (`人民路` + `人民东路` + `黄兴路` -> only 2 distinct stems) must be rejected even if closed
    dup_stem_ng = {
        "人民路": shapely.LineString([(0.0, 0.0), (600.0, 0.0)]),
        "人民东路": shapely.LineString([(0.0, 600.0), (600.0, 600.0)]),
        "黄兴路": shapely.LineString([(0.0, 0.0), (0.0, 600.0), (600.0, 600.0), (600.0, 0.0)]),
    }
    _, _, polys_dup = extract_school_roads_dirs_and_polygons(
        "人民路、人民东路、黄兴路围成范围",
        dict(dup_stem_ng),
        ways=None,
        campus_xy=campus,
        valid_campus=True,
    )
    assert polys_dup == []


def test_unrestricted_regional_suffix_and_directed_cozoning_directives() -> None:
    from multisource_zoning.policy_clause_parser import (
        extract_public_cozoning_directives,
        is_unrestricted_regional_enclosure_clause,
    )

    c_reg = "东路以西—南街以北—北街以南—西路以东的中心街道区域内的常住户口"
    assert is_unrestricted_regional_enclosure_clause(c_reg, c_reg) is True
    c_est = "东路以西、南街以北的阳光花园小区"
    assert is_unrestricted_regional_enclosure_clause(c_est, c_est) is False

    sids = ["s0", "s1", "s2", "s3", "s4"]
    schools_csv = {
        "s0": {"school_id": "s0", "name": "实验区晨光小学（本部）", "district": "实验区", "city": "测试市"},
        "s1": {"school_id": "s1", "name": "实验区柳桥学校", "district": "实验区", "city": "测试市"},
        "s2": {"school_id": "s2", "name": "实验区林学院附属小学（本部）", "district": "实验区", "city": "测试市"},
        "s3": {"school_id": "s3", "name": "实验区新街第四小学", "district": "实验区", "city": "测试市"},
        "s4": {"school_id": "s4", "name": "实验区长山小学", "district": "实验区", "city": "测试市"},
    }
    policy_csv = {
        "s0": [{"text": "东路以西→南街以北区域内的常住户口（除柳桥学校外，非本市户籍可调剂）。"}],
        "s1": [{"text": "东路以西→南街以北区域（晨光小学东校区学区）户籍生可根据意愿选择柳桥学校。大罗村、潘山社区的林学院附小学区户籍生，可根据意愿选择柳桥学校。"}],
        "s2": [{"text": "北溪以北，西路以东区域内的常住户口。"}],
        "s3": [{"text": "新和社区（新和人家、新丽名苑）（双）、盛东村"}],
        "s4": [{"text": "新和人家、新丽名苑、长山村"}],
    }
    pairs, compat, g_edges, s_rules = extract_public_cozoning_directives(sids, policy_csv, schools_csv, "实验区")
    assert (0, 1) in g_edges and (1, 0) not in g_edges
    assert compat[0, 1] == 1.0 and compat[3, 4] == 1.0 and (3, 4) in pairs
    assert any(r["src"] == 2 and r["dst"] == 1 and "潘山社区" in r["sub_clause"] for r in s_rules)
    dual_ents = {r["sub_clause"] for r in s_rules if r["kind"] == "dual_entity"}
    assert dual_ents == {"新和人家", "新丽名苑"}


def test_admin_boundary_closed_polygons_and_hangzhou_map_layers() -> None:
    import pickle
    from multisource_zoning.audit_guard import REPO_ROOT
    from multisource_zoning.mgeo_inputs import PublicMap
    from multisource_zoning.pace_zone import _load_city_public_admin_and_comm_layers

    # 1. Synthetic 2-wall + district boundary closure & whole-town monopoly polygon
    dist_box = shapely.box(0.0, 0.0, 2000.0, 2000.0)
    town_box = shapely.box(2200.0, 0.0, 4200.0, 2000.0)
    ways_syn = [
        {"wid": 1, "cls": "major", "name": "南界路", "xy": np.array([[0.0, 1200.0], [2000.0, 1200.0]]), "tunnel": False, "bridge": False},
        {"wid": 2, "cls": "major", "name": "东界路", "xy": np.array([[800.0, 0.0], [800.0, 2000.0]]), "tunnel": False, "bridge": False},
    ]
    ng_syn = {w["name"]: shapely.LineString(w["xy"]) for w in ways_syn}
    camp_nw = np.array([400.0, 1600.0])
    camp_tw = np.array([3200.0, 1000.0])
    all_camps = shapely.points(np.vstack([camp_nw, camp_tw]))

    _, _, polys_2w = extract_school_roads_dirs_and_polygons(
        "南界路以北，东界路以西实验区域内适龄儿童。",
        ng_syn,
        ways=ways_syn,
        campus_xy=camp_nw,
        valid_campus=True,
        district_name="实验区",
        admin_district_poly=dist_box,
        admin_town_polys={"东溪镇": town_box},
        all_district_campus_pts=all_camps,
    )
    assert len(polys_2w) == 1
    assert shapely.contains(polys_2w[0], shapely.Point(200.0, 1800.0))
    assert not shapely.contains(polys_2w[0], shapely.Point(1500.0, 500.0))

    _, _, polys_tw = extract_school_roads_dirs_and_polygons(
        "东溪镇所辖各行政村及企事业单位。",
        ng_syn,
        ways=ways_syn,
        campus_xy=camp_tw,
        valid_campus=True,
        district_name="实验区",
        admin_district_poly=dist_box,
        admin_town_polys={"东溪镇": town_box},
        all_district_campus_pts=all_camps,
    )
    assert len(polys_tw) == 1 and abs(float(polys_tw[0].area) - 4.0e6) < 10.0

    # 2. Verify Hangzhou map layers parity with Shenzhen when `data/hangzhou/raw/map` is present
    hz_map = REPO_ROOT / "data" / "hangzhou" / "raw" / "map"
    if hz_map.is_dir():
        for fn in ("osm_lines.pkl", "roads_osm.json", "admin_boundaries.json.gz", "community_points.json"):
            assert (hz_map / fn).is_file(), f"Missing Hangzhou map layer: {fn}"
        with open(hz_map / "osm_lines.pkl", "rb") as f:
            hz_osm = pickle.load(f)
        assert {"wid", "cls", "name", "xy", "tunnel", "bridge"} <= set(hz_osm[0].keys())
        assert sum(1 for r in hz_osm if r["tunnel"]) > 500
        assert sum(1 for r in hz_osm if r["bridge"]) > 1000
        pm_hz = PublicMap("hangzhou", 32651)
        assert len(pm_hz.areas) >= 82
        hz_ds = ["拱墅区", "萧山区", "富阳区", "临安区"]
        adm6, adm8, cpts = _load_city_public_admin_and_comm_layers(REPO_ROOT / "data" / "hangzhou" / "raw", hz_ds, 32651)
        assert set(adm6.keys()) == set(hz_ds)
        assert sum(len(v) for v in adm8.values()) == 82
        assert all(len(cpts.get(d, ())) >= 50 for d in hz_ds)



