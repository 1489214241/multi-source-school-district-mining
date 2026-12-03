"""Unit tests for `multisource_zoning.geo_network_zoning`."""
from __future__ import annotations

import numpy as np
import shapely

from multisource_zoning.geo_network_zoning import (
    FastPurifiedCorridorIndex,
    MONO_GEOTOPO14,
    build_district_geotopo_bundle,
    compute_stage2_geotopo_arena_features,
    extract_geotopo14_features,
)


def test_corridor_index_3d_filter_bridge_and_dual_carriageway_dedup() -> None:
    ways = [
        # 1. Underground subway & road tunnel -> must have ZERO barrier penalty
        {"cls": "rail", "name": "地铁2号线", "tunnel": False, "xy": [[0.0, -200.0], [0.0, 200.0]]},
        {"cls": "major", "name": "过江隧道", "tunnel": True, "xy": [[50.0, -200.0], [50.0, 200.0]]},
        # 2. Unnamed dual-carriageway major road (two parallel ways 20m apart) -> must count ONCE (300m, not 600m!)
        {"cls": "major", "name": "110001", "tunnel": False, "xy": [[200.0, -200.0], [200.0, 200.0]]},
        {"cls": "major", "name": "110002", "tunnel": False, "xy": [[220.0, -200.0], [220.0, 200.0]]},
        # 3. Long river from y=-1000 to y=1000, with a road bridge only at y=800
        {"cls": "river", "name": "富春江支流", "tunnel": False, "xy": [[500.0, -1000.0], [500.0, 1000.0]]},
        {"cls": "secondary", "name": "跨江大桥路", "tunnel": False, "xy": [[400.0, 800.0], [600.0, 800.0]]},
        # 4. Unmentioned local alley -> must have ZERO penalty
        {"cls": "local", "name": "幸福里38弄", "tunnel": False, "xy": [[300.0, -200.0], [300.0, 200.0]]},
    ]
    idx = FastPurifiedCorridorIndex(ways, policy_divider_counts={})
    assert idx.n_bridges >= 1

    # Segment A: crosses ONLY subway + tunnel + unmentioned local alley -> 0.0
    pen_zero = idx.penalty(np.array([[-50.0, 0.0], [280.0, 0.0]]), np.array([[100.0, 0.0], [350.0, 0.0]]))
    np.testing.assert_allclose(pen_zero, [0.0, 0.0], atol=1e-5)

    # Segment B: crosses BOTH carriageways of unnamed major road (x=200 & x=220) -> 300.0 (deduplicated!)
    pen_dual = idx.penalty(np.array([[150.0, 0.0]]), np.array([[260.0, 0.0]]))
    np.testing.assert_allclose(pen_dual, [300.0], atol=1e-4)

    # Segment C: crosses river near bridge (y=790) vs far from bridge (y=-800)
    pen_riv = idx.penalty(
        np.array([[450.0, 790.0], [450.0, -800.0]]),
        np.array([[550.0, 790.0], [550.0, -800.0]]),
    )
    assert float(pen_riv[0]) < float(pen_riv[1]) * 0.55


def test_geotopo14_matched_ablation_and_missing_campus_safety() -> None:
    assert len(MONO_GEOTOPO14) == 14 and all(m == 1 for m in MONO_GEOTOPO14)

    # 6 estates: 3 west of arterial (x < 0), 3 east of arterial (x > 0)
    coords = np.array(
        [[-300.0, 0.0], [-280.0, 80.0], [-320.0, -80.0], [300.0, 0.0], [280.0, 80.0], [320.0, -80.0]],
        dtype=np.float64,
    )
    # 3 schools: school 0 west (-350, 0), school 1 east (+220, 0), school 2 invalid campus!
    camp_true = np.array([[-350.0, 0.0], [220.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    valid_camp = np.array([True, True, False])
    dist_qs = np.zeros((6, 3), dtype=np.float32)
    for s in range(2):
        dist_qs[:, s] = np.linalg.norm(coords - camp_true[s], axis=1)
    dist_qs[:, 2] = 99999.0

    pk = {
        "coords": coords,
        "dist_qs": dist_qs,
        "valid_camp": valid_camp,
        "unit_xy": np.array([[-310.0, 20.0], [290.0, 20.0]], dtype=np.float64),
        "unit_mat": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        "unit_grp": np.array(["g_ref0", "g_ref1"], dtype=object),
        "groups": np.array([f"g{i}" for i in range(6)], dtype=object),
        "exc_sets": [set() for _ in range(6)],
        "blk_neg": np.zeros((6, 3), dtype=np.float32),
        "pol_mat": np.zeros((6, 3, 4), dtype=np.float32),
        "adj_explicit": np.zeros((3, 3), dtype=np.float32),
        "adj_compat": np.zeros((3, 3), dtype=np.float32),
        "site_edges_list": [[] for _ in range(6)],
    }
    neural_d = {
        "h_self": np.ones((6, 3, 4), dtype=np.float32),
        "ood_flags": np.zeros((6, 3, 4), dtype=np.float32),
    }
    ways = [{"cls": "major", "name": "中轴大道", "tunnel": False, "xy": [[0.0, -1500.0], [0.0, 1500.0]]}]
    wtree = shapely.STRtree([shapely.LineString(w["xy"]) for w in ways])

    bundle = build_district_geotopo_bundle(pk, ways, wtree, ["中轴大道以西划入西校"])
    f_road = extract_geotopo14_features(bundle, pk, neural_d, use_roads=True)
    f_plain = extract_geotopo14_features(bundle, pk, neural_d, use_roads=False)

    assert f_road.shape == (6, 3, 14)
    assert f_plain.shape == (6, 3, 14)
    assert np.all(np.isfinite(f_road)) and np.all(np.isfinite(f_plain))

    # Missing campus (school 2) must receive 0.0 on all 8 campus features (cols 0..7)
    np.testing.assert_allclose(f_road[:, 2, :8], 0.0, atol=1e-6)

    # Pure road-differential columns [0, 1, 2, 5, 7, 10, 11, 13] must be identically 0.0 when use_roads=False
    for col in (0, 1, 2, 5, 7, 10, 11, 13):
        np.testing.assert_allclose(f_plain[:, :, col], 0.0, atol=1e-6)

    # Estate 0 (at x=-300) is on the same side of 中轴大道 as school 0 (x=-350) vs school 1 (x=+220)
    assert float(f_road[0, 0, 0]) > 0.5 and float(f_road[0, 1, 0]) < -0.5

    # Stage-2 neighbor consensus: west estates predict school 0, east estates predict school 1
    # Put estate 0 at (-50, 0) and east estates at (+50, +60) within 650m across 中轴大道!
    pk["coords"] = np.array(
        [[-60.0, 0.0], [-80.0, 40.0], [-80.0, -40.0], [40.0, 0.0], [45.0, 20.0], [45.0, -20.0]],
        dtype=np.float64,
    )
    bundle2 = build_district_geotopo_bundle(pk, ways, wtree, ["中轴大道以西划入西校"])
    s1_lg = np.array(
        [[0.0, 0.0, -5.0], [3.0, -3.0, -5.0], [3.0, -3.0, -5.0], [-3.0, 3.0, -5.0], [-3.0, 3.0, -5.0], [-3.0, 3.0, -5.0]],
        dtype=np.float32,
    )
    s2_road = compute_stage2_geotopo_arena_features(
        s1_lg, pk, neural_d["ood_flags"], neural_d["h_self"][:, :, -1], np.array([0]),
        bundle2["qu_sep_csr"], use_roads=True,
    )
    s2_plain = compute_stage2_geotopo_arena_features(
        s1_lg, pk, neural_d["ood_flags"], neural_d["h_self"][:, :, -1], np.array([0]),
        bundle2["qu_sep_csr"], use_roads=False,
    )
    # With road barrier gating, estate 0's neighbor probability for same-side school 0 is strictly higher than plain!
    assert float(s2_road[0, 0, 10]) > float(s2_plain[0, 0, 10]) + 0.10
