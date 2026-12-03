"""Unit tests for the 4-layer Policy-Salient & Topological Spatial Barrier Engine (`spatial_barrier.py`)."""
from __future__ import annotations

import numpy as np

from multisource_zoning.spatial_barrier import (
    MONO_PSB12,
    build_purified_barrier_network,
    compute_pairwise_corridor_impedance,
    extract_policy_salient_dividers,
)


def test_policy_salient_divider_extraction_avoids_community_false_positives() -> None:
    osm_names = {"延安路", "西河路", "黄兴南路", "湘江", "白沙路"}
    texts = [
        "【招生范围】太平弄社区、西河路社区、白沙路小学家属院",  # Should NOT match 西河路 or 白沙路!
        "【划片范围】东至：黄兴南路—白沙路；西至：湘江",          # Should match 黄兴南路, 白沙路, 湘江!
        "延安路以东、庆春路以北区域",                              # Should match 延安路!
    ]
    counts = extract_policy_salient_dividers(texts, osm_names)
    assert "西河路" not in counts
    assert counts["黄兴南路"] == 1
    assert counts["白沙路"] == 1
    assert counts["湘江"] == 1
    assert counts["延安路"] == 1


def test_3d_tunnel_and_subway_filtering_and_corridor_deduplication() -> None:
    ways = [
        # Underground rail tunnel & metro line at x=50 (must contribute ZERO barrier!)
        {"cls": "rail", "name": "长株城际线", "tunnel": True, "xy": [(50.0, -200.0), (50.0, 200.0)]},
        {"cls": "rail", "name": "深圳地铁4号线", "xy": [(60.0, -200.0), (60.0, 200.0)]},
        # Dual-carriageway arterial + frontage secondary road within 25m at x=200..225 (must merge into 1 corridor!)
        {"cls": "major", "name": "龙岗大道", "xy": [(200.0, -200.0), (200.0, 200.0)]},
        {"cls": "major", "name": "龙岗大道", "xy": [(212.0, -200.0), (212.0, 200.0)]},
        {"cls": "secondary", "name": "龙岗大道辅路", "xy": [(225.0, -200.0), (225.0, 200.0)]},
        # Second independent arterial at x=600 (must accumulate, not saturate!)
        {"cls": "major", "name": "布龙路", "xy": [(600.0, -200.0), (600.0, 200.0)]},
        # Unmentioned local street at x=80 (must be ignored!)
        {"cls": "local", "name": "无名支路", "xy": [(80.0, -200.0), (80.0, 200.0)]},
    ]
    net = build_purified_barrier_network(ways, policy_divider_counts={})
    pts_a = np.array([[0.0, 0.0]])
    pts_b = np.array([
        [100.0, 0.0],   # Crosses tunnel + subway + unmentioned local -> 0.0m impedance!
        [300.0, 0.0],   # Crosses dual-carriageway + frontage road -> merged 1 corridor = 240.0m!
        [800.0, 0.0],   # Crosses 2 independent arterials -> 240 + 0.65 * 240 = 396.0m!
        [4900.0, 0.0],  # Near check boundary
        [5200.0, 0.0],  # Beyond 5km check boundary -> smooth monotone continuation (no cliff!)
    ])
    raw, eff, imp, _ = compute_pairwise_corridor_impedance(pts_a, pts_b, net)
    assert imp[0, 0] == 0.0
    np.testing.assert_allclose(imp[0, 1], 240.0, atol=1e-4)
    np.testing.assert_allclose(imp[0, 2], 240.0 * 1.65, atol=1e-4)
    # Strictly monotone effective distance across 5 km boundary (no cliff!)
    assert eff[0, 4] > eff[0, 3]


def test_bridge_permeability_discounts_bridged_canal_vs_unbridged_river() -> None:
    ways = [
        # Bridged canal at x=100, crossed by a road bridge at y=0
        {"cls": "river", "name": "古新河", "xy": [(100.0, -500.0), (100.0, 500.0)]},
        {"cls": "secondary", "name": "文三路", "xy": [(50.0, 10.0), (150.0, 10.0)]},
        # Unbridged wide river at x=-100 (over 2 km from any bridge)
        {"cls": "river", "name": "湘江", "xy": [(-2500.0, -500.0), (-2500.0, 500.0)]},
    ]
    net = build_purified_barrier_network(ways, policy_divider_counts={})
    assert net["stats"]["detected_bridges"] == 1
    pts_a = np.array([[0.0, 0.0], [-2400.0, 0.0]])
    pts_b = np.array([[200.0, 0.0], [-2600.0, 0.0]])
    _, _, imp, _ = compute_pairwise_corridor_impedance(pts_a, pts_b, net)
    bridged_imp = imp[0, 0]
    unbridged_imp = imp[1, 1]
    assert 95.0 <= bridged_imp < 130.0
    assert unbridged_imp > 375.0
    assert len(MONO_PSB12) == 12
