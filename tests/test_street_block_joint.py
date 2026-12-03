"""Unit tests for `multisource_zoning.street_block_joint`."""
from __future__ import annotations

import numpy as np
import shapely

from multisource_zoning.street_block_joint import (
    blend_conditional_logits,
    build_district_street_block_bundle,
    precompute_conditional_joint_field,
)


def _make_synthetic_district():
    # Two enclosed urban street blocks separated by a N-S arterial road at x = 0:
    # West block [-300..0] x [-200..200] has 3 estates:
    #   q=0, q=1: high-confidence for School 0
    #   q=2: uncertain wavering estate right next to q=0, q=1 (and close across road to q=3!)
    # East block [0..300] x [-200..200] has 3 estates:
    #   q=3, q=4, q=5: high-confidence for School 1
    coords = np.array(
        [
            [-120.0, 40.0],   # q=0: West block confident School 0
            [-120.0, -40.0],  # q=1: West block confident School 0
            [-35.0, 0.0],     # q=2: West block uncertain estate (only 60m from East q=3, 93m from West q=0/1!)
            [25.0, 0.0],      # q=3: East block confident School 1 (closest in Euclidean distance to q=2!)
            [30.0, 25.0],     # q=4: East block confident School 1
            [30.0, -25.0],    # q=5: East block confident School 1
        ],
        dtype=np.float64,
    )
    pk = {
        "district": "test_dist",
        "coords": coords,
        "groups": np.array([f"g{i}" for i in range(6)], dtype=object),
        "school_ids": ["s_west", "s_east", "s_forb"],
        "exc_sets": [set(), set(), {2}, set(), set(), set()],
        "inc_sets": [set() for _ in range(6)],
        "rule_records": [{"rule_known": False, "rule_school_ids": []} for _ in range(6)],
        "pool_unit_u0": np.array([0, 3], dtype=int),
        "complete_ref_unit_mat": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        "open_catalog_mask": np.array([True, True, True]),
    }
    neural_d = {
        "h_self": np.ones((6, 3, 4), dtype=np.float32),
        "ood_flags": np.zeros((6, 3, 4), dtype=np.float32),
    }
    # Enclosed perimeter roads + dividing arterial at x=0 + underground subway at x=-70 (must be ignored!)
    ways = [
        {"cls": "secondary", "name": "北环街", "tunnel": False, "xy": [[-300.0, 200.0], [300.0, 200.0]]},
        {"cls": "secondary", "name": "南环街", "tunnel": False, "xy": [[-300.0, -200.0], [300.0, -200.0]]},
        {"cls": "secondary", "name": "西环街", "tunnel": False, "xy": [[-300.0, -200.0], [-300.0, 200.0]]},
        {"cls": "secondary", "name": "东环街", "tunnel": False, "xy": [[300.0, -200.0], [300.0, 200.0]]},
        {"cls": "major", "name": "中轴大道", "tunnel": False, "xy": [[0.0, -250.0], [0.0, 250.0]]},
        {"cls": "rail", "name": "地铁1号线", "tunnel": False, "xy": [[-70.0, -250.0], [-70.0, 250.0]]},
        {"cls": "major", "name": "地下快速隧道", "tunnel": True, "xy": [[-80.0, -250.0], [-80.0, 250.0]]},
    ]
    wtree = shapely.STRtree([shapely.LineString(w["xy"]) for w in ways])
    # Base logits: q=2 is slightly tilted wrong toward East (+0.15 vs 0.0), while q=0,1 strongly favor West (+4.5)
    # and q=3,4,5 (closer in Euclidean distance!) strongly favor East (+4.5)
    base_lg = np.array(
        [
            [4.5, -4.5, -8.0],
            [4.5, -4.5, -8.0],
            [0.0, 0.15, 5.0],   # Note col 2 (`s_forb`) is excluded in `exc_sets[2]` -> must NEVER bleed!
            [-4.5, 4.5, -8.0],
            [-4.5, 4.5, -8.0],
            [-4.5, 4.5, -8.0],
        ],
        dtype=np.float32,
    )
    return pk, neural_d, ways, wtree, base_lg


def test_street_block_vs_noroad_and_tunnel_filtering() -> None:
    pk, neural_d, ways, wtree, base_lg = _make_synthetic_district()
    bundle = build_district_street_block_bundle(pk, ways, wtree, ["中轴大道以西划入西校"])

    # West estates (0, 1, 2) must share the SAME meso & L3 street block (subway & tunnel ignored!),
    # while East estates (3, 4, 5) sit in a DIFFERENT street block across 中轴大道!
    assert bundle.face_ids_meso[0] == bundle.face_ids_meso[1] == bundle.face_ids_meso[2]
    assert bundle.face_ids_meso[3] == bundle.face_ids_meso[4] == bundle.face_ids_meso[5]
    assert bundle.face_ids_meso[2] != bundle.face_ids_meso[3]

    # Arm 2 (No-Road): q=2 is closer in Euclidean distance to East estates (q=3,4,5 at 60-69m) than West (q=0,1 at 93m),
    # so road-free spatial joint judgment pulls q=2 WRONG toward School 1 (East)!
    sol_nr, qg_nr = precompute_conditional_joint_field(pk, neural_d, bundle, base_lg, use_roads=False)
    lg_nr = blend_conditional_logits(base_lg, sol_nr, qg_nr, alpha=0.80)
    assert float(lg_nr[2, 1]) > float(lg_nr[2, 0]), "Without roads, closer East neighbors pull q=2 to East"

    # Arm 3 (Road Street-Block): 中轴大道 blocks East-to-West bleeding while West enclosed street block
    # couples q=2 with same-block peers q=0,1 -> flips q=2 RIGHT to School 0 (West)!
    sol_rd, qg_rd = precompute_conditional_joint_field(pk, neural_d, bundle, base_lg, use_roads=True)
    lg_rd = blend_conditional_logits(base_lg, sol_rd, qg_rd, alpha=0.80)
    assert float(lg_rd[2, 0]) > float(lg_rd[2, 1]), "With street blocks, q=2 snaps to same-block School 0 (West)"

    # Already-confident estates (q=0, q=3) barely move, and excluded school `s_forb` on q=2 is untouched!
    assert float(qg_rd[2]) > float(qg_rd[0]) * 3.0
    np.testing.assert_allclose(lg_rd[2, 2], base_lg[2, 2], atol=1e-6)


def test_internal_block_conflict_and_large_rural_area_shutoff() -> None:
    pk, neural_d, ways, wtree, base_lg = _make_synthetic_district()
    # Put conflicting public anchors INSIDE the same West block (q=0 -> School 0, q=1 -> School 1, e.g. odd/even house numbers!)
    pk["pool_unit_u0"] = np.array([0, 1], dtype=int)
    pk["complete_ref_unit_mat"] = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    bundle = build_district_street_block_bundle(pk, ways, wtree, [])
    sol_conflict, _ = precompute_conditional_joint_field(
        pk, neural_d, bundle, base_lg, use_roads=True, road_strength=1.2, face_kappa=2.0
    )
    sol_zero_face, _ = precompute_conditional_joint_field(
        pk, neural_d, bundle, base_lg, use_roads=True, road_strength=1.2, face_kappa=0.0
    )
    # Because `het_v == 1.0` inside the conflicted West block, `(1 - het_v)^2 == 0`, shutting off face-clique pooling!
    np.testing.assert_allclose(sol_conflict[2, :2], sol_zero_face[2, :2], atol=1e-5)
