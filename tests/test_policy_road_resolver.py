"""Unit tests for the city-agnostic `policy_road_resolver.py` (synthetic geometry fixtures only;
road names are arbitrary tokens and are never looked up in any city-specific table)."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Point

from multisource_zoning.policy_road_resolver import (
    build_chain_feasibility_mask,
    compile_policy_branch,
    extract_policy_dividers_repaired,
    is_general_regional_branch,
    parse_directional_side_specs,
)


def test_conjoined_and_stepped_road_splitting_preserves_internal_he_names() -> None:
    specs_xh, buf_xh, _ = parse_directional_side_specs(
        "沈塘桥路和叶青兜路以南，环城北路以北，莫干山路以东，运河以西-杭州大厦C座、D座间通道以西区域内的适龄儿童"
    )
    assert len(specs_xh) == 4
    assert [c[0][0] for c in specs_xh[0][0]] == ["沈塘桥路", "叶青兜路"]
    assert specs_xh[0][1] == "南"
    assert buf_xh == 180.0

    specs_dg, _, _ = parse_directional_side_specs(
        "湖墅北路以西，教工路以东，大关路以南，余杭塘路与草营巷以北区域内适龄儿童。"
    )
    assert len(specs_dg) == 4
    assert [c[0][0] for c in specs_dg[3][0]] == ["余杭塘路", "草营巷"]
    assert specs_dg[3][1] == "北"

    specs_hm, _, _ = parse_directional_side_specs(
        "和睦路以西，莫干山路以东，萍水东街以南，登云路以北区域内适龄儿童"
    )
    assert specs_hm[0][0][0][0] == ["和睦路"]


def test_changsha_inverted_prefix_syntax_and_wide_river_embankment_compile() -> None:
    # Changsha Tianxin pattern: `东至：黄兴南路；南至：劳动西路；西至：湘江；北至：五一路`
    # Note: `五一路` resolves to `五一大道` (`路 <-> 大道`), and `湘江` centerline is 500m west of road endpoints!
    ways = [
        {"name": "黄兴南路", "cls": "major", "xy": np.array([[1000.0, 0.0], [1000.0, 1000.0]])},
        {"name": "劳动西路", "cls": "major", "xy": np.array([[0.0, 0.0], [1000.0, 0.0]])},
        {"name": "五一大道", "cls": "major", "xy": np.array([[0.0, 1000.0], [1000.0, 1000.0]])},
        {"name": "湘江", "cls": "river", "xy": np.array([[-500.0, -200.0], [-500.0, 1200.0]])},
    ]
    text = "东至：黄兴南路；南至：劳动西路；西至：湘江；北至：五一路"
    poly, info = compile_policy_branch(text, ways, np.array([500.0, 500.0]))
    assert poly.is_valid
    assert info["campus_inside"] is True
    assert info["river_embankment_bridged"] is True
    assert info["uncertainty_buffer_m"] >= 80.0
    assert poly.covers(Point(500.0, 500.0))
    assert not poly.covers(Point(1500.0, 500.0))


def test_shenzhen_local_subdistrict_road_disambiguation_and_multi_step_staircase() -> None:
    # Distant homonymous `人民路` at x=7000m must NOT hijack local `龙华人民路` at x=0m;
    # and 6-sided staircase without `→` + `福龙大道 -> 福龙路` must close cleanly!
    pts = [(0, 0), (2000, 0), (2000, 1000), (1000, 1000), (1000, 2000), (0, 2000)]
    ways = [
        {"name": "人民路", "cls": "major", "xy": np.array([[7000.0, 0.0], [7000.0, 2000.0]])},
        {"name": "龙华人民路", "cls": "major", "xy": np.array([pts[5], pts[0]], dtype=float)},
        {"name": "福龙路", "cls": "major", "xy": np.array([pts[0], pts[1]], dtype=float)},
        {"name": "东侧路", "cls": "secondary", "xy": np.array([pts[1], pts[2]], dtype=float)},
        {"name": "折横路", "cls": "secondary", "xy": np.array([pts[2], pts[3]], dtype=float)},
        {"name": "折竖路", "cls": "secondary", "xy": np.array([pts[3], pts[4]], dtype=float)},
        {"name": "北环路", "cls": "secondary", "xy": np.array([pts[4], pts[5]], dtype=float)},
    ]
    # Shuffled non-arrow order, using `福龙大道` (for `福龙路`) and `人民路` (for `龙华人民路`)
    text = "人民路以东、北环路以南、福龙大道以北、东侧路以西、折横路以南、折竖路以西范围。"
    poly, info = compile_policy_branch(text, ways, np.array([500.0, 500.0]))
    assert poly.is_valid
    assert info["campus_inside"] is True
    assert abs(poly.area - 3_000_000.0) < 10_000.0
    assert poly.covers(Point(500.0, 1500.0))
    assert not poly.covers(Point(1500.0, 1500.0))


def test_cardinal_trunk_and_railway_alias_resolution_and_subgroup_guard() -> None:
    ways = [
        {"name": "湖墅南路", "cls": "major", "xy": np.array([[1000.0, 0.0], [1000.0, 500.0]])},
        {"name": "湖墅北路", "cls": "major", "xy": np.array([[1000.0, 500.0], [1000.0, 1000.0]])},
        {"name": "宣杭线", "cls": "rail", "xy": np.array([[0.0, 1000.0], [1000.0, 1000.0]])},
        {"name": "南环路", "cls": "major", "xy": np.array([[0.0, 0.0], [1000.0, 0.0]])},
        {"name": "西环路", "cls": "major", "xy": np.array([[0.0, 0.0], [0.0, 1000.0]])},
    ]
    poly, info = compile_policy_branch(
        "宣杭铁路以南，南环路以北，西环路以东，湖墅路以西的高桥村村民子女",
        ways,
        np.array([500.0, 500.0]),
    )
    assert poly.is_valid
    assert info["general_regional_scope"] is False
    assert is_general_regional_branch("宣杭铁路以南，南环路以北，西环路以东，湖墅路以西的高桥村村民子女") is False
    assert is_general_regional_branch("宣杭铁路以南，南环路以北，西环路以东，湖墅路以西") is True


def test_repaired_divider_extractor_catches_conjoined_loop_and_aliases() -> None:
    osm_names = {"沈塘桥路", "叶青兜路", "余杭塘路", "草营巷", "龙翔大道", "怡翠路", "杭深线", "湖墅南路", "湖墅北路", "五一大道", "福龙路"}
    texts = [
        "1.沈塘桥路和叶青兜路以南，环城北路以北。",
        "余杭塘路与草营巷以北，湖墅路以东区域内适龄儿童。",
        "龙翔大道、黄阁路、龙岗大道、怡翠路围成区域。",
        "厦深铁路以南，福龙大道以东片区。",
        "五一路以南，黄兴路以东。",
    ]
    counts = extract_policy_dividers_repaired(texts, osm_names, alias_to_main={"厦深铁路": {"杭深线"}})
    for expected in ("沈塘桥路", "叶青兜路", "余杭塘路", "草营巷", "龙翔大道", "怡翠路", "杭深线", "湖墅南路", "湖墅北路", "五一大道", "福龙路"):
        assert counts.get(expected, 0) >= 1, f"Expected divider {expected} to be recognized"


def test_chain_feasibility_mask_keeps_loupan_schools_and_rejects_broken_macro_chains() -> None:
    u_pack = {
        "coords": np.zeros((2, 2), dtype=np.float32),
        "school_ids": ["s0", "s1"],
        "open_catalog_mask": np.array([False, True], dtype=bool),
        "exc_sets": [[], [0]],
        "inc_sets": [[], []],
    }
    neural_d = {
        "h_self": np.ones((2, 2, 4), dtype=np.float32),
        "ood_flags": np.zeros((2, 2, 4), dtype=np.float32),
    }
    elig = build_chain_feasibility_mask(u_pack, neural_d)
    assert bool(elig[0, 0]) is True
    assert bool(elig[1, 0]) is False

    ways = [
        {"name": "南路", "cls": "major", "xy": np.array([[0.0, 0.0], [1000.0, 0.0]])},
        {"name": "北路", "cls": "major", "xy": np.array([[0.0, 1000.0], [1000.0, 1000.0]])},
        {"name": "西路", "cls": "major", "xy": np.array([[0.0, 0.0], [0.0, 1000.0]])},
        {"name": "东路", "cls": "major", "xy": np.array([[1000.0, 0.0], [1000.0, 1000.0]])},
    ]
    import pytest
    with pytest.raises(ValueError, match="multiple sub-roads missing"):
        compile_policy_branch(
            "南路以北，西路以东，甲河-乙河-东路以西，北路以南区域",
            ways,
            np.array([500.0, 500.0]),
        )

