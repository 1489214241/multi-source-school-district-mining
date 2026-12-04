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
    canonicalize_zh_numerals,
    extract_policy_dividers_clean,
    extract_public_cozoning_pairs,
    extract_school_roads_dirs_and_polygons,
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
