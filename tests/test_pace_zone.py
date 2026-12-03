"""Unit and contract tests for the finalized streamlined `PACE-Zone` framework (`pace_zone.py`)."""
from __future__ import annotations

import numpy as np

import multisource_zoning as msz
from multisource_zoning.audit_guard import REPO_ROOT, read_json
from multisource_zoning.pace_zone import (
    VOID_REF_CUTOFF_EUC_M,
    _extract_school_cited_roads_and_dirs,
    build_void_pruned_pack_copy,
    compute_psi_from_reach,
    extract_policy_dividers_enhanced,
)


def test_pace_zone_exports_and_psi_monotonicity() -> None:
    expected_exports = (
        "load_public_catalogs",
        "compile_pace_city_bundles",
        "compute_psi_from_reach",
        "fit_pace_sync_ref_xgb_3seeds",
        "fit_pace_anchor_free_xgb_3seeds",
        "calibrate_pace_scorer_on_sources",
        "build_void_pruned_pack_copy",
        "calibrate_pace_g1_decoder",
        "decode_pace_target",
    )
    for name in expected_exports:
        assert hasattr(msz, name), f"Missing package export: {name}"

    m = np.array([0.0, 0.02, 0.10, 0.50, 2.00], dtype=np.float32)
    psi = compute_psi_from_reach(m, tau0=0.11)
    assert psi.shape == (5,)
    assert float(psi[0]) == 0.0
    assert np.all(np.diff(psi) > 0.0)
    assert np.all((psi >= 0.0) & (psi <= 1.0))


def test_void_pruned_pack_cutoff_and_cache_sharing() -> None:
    assert VOID_REF_CUTOFF_EUC_M == 1850.0
    # q0: sparse (psi=0.10), has 1 close ref (500m) + 1 far ref (2500m)
    # q1: sparse (psi=0.05), has ONLY far ref (2500m) -> should reset ok_votes/unb_pos/local_ref_k
    # q2: dense  (psi=0.80), has far ref (2500m) -> must NOT be pruned
    orig_uw = np.array(
        [
            [0.6, 0.4],
            [0.0, 1.0],
            [0.2, 0.8],
        ],
        dtype=np.float32,
    )
    u_pack = {
        "coords": np.array([[0.0, 0.0], [0.0, -300.0], [0.0, 100.0]], dtype=np.float64),
        "unit_xy": np.array([[500.0, 0.0], [2500.0, 0.0]], dtype=np.float64),
        "unit_weights_all": orig_uw.copy(),
        "unit_weights_by_k": {16: orig_uw.copy()},
        "ok_votes": np.array([[0.5, 0.5], [0.1, 0.9], [0.2, 0.8]], dtype=np.float32),
        "unb_pos": np.array([[0.5, 0.5], [0.1, 0.9], [0.2, 0.8]], dtype=np.float32),
        "local_ref_k": np.array([1.5, 2.0, 2.0], dtype=np.float32),
    }
    psi_vec = np.array([0.10, 0.05, 0.80], dtype=np.float64)

    pruned = build_void_pruned_pack_copy(u_pack, psi_vec)

    # Input pack must remain unmutated while sharing SAT feasibility caches
    assert np.array_equal(u_pack["unit_weights_all"], orig_uw)
    assert pruned["_feas_cache"] is u_pack["_feas_cache"]
    assert pruned["_obs_tuple_cache"] is u_pack["_obs_tuple_cache"]

    # q0: close ref (col 0) kept, far ref (col 1) zeroed
    assert np.isclose(pruned["unit_weights_all"][0, 0], 0.6)
    assert pruned["unit_weights_all"][0, 1] == 0.0
    assert pruned["unit_weights_by_k"][16][0, 1] == 0.0

    # q1: sparse and all refs > 1850m -> weights zeroed & fallback local_ref_k = 1.0
    assert float(pruned["unit_weights_all"][1].sum()) == 0.0
    assert float(np.abs(pruned["ok_votes"][1]).sum()) == 0.0
    assert float(pruned["local_ref_k"][1]) == 1.0

    # q2: dense (psi >= 0.25) -> untouched even at 2500m
    assert np.allclose(pruned["unit_weights_all"][2], orig_uw[2])


def test_policy_divider_extraction_enhanced() -> None:
    osm_names = {"留仙大道", "龙华大道", "民治大道", "湘江", "工业路", "建设路"}
    texts = [
        "留仙大道→龙华大道→民治大道合围区域内常住户籍适龄儿童",
        "湘江以东、工业路南侧，北至：建设路；不含工业路小学宿舍及湘江花园小区",
        "仅点名工业路小学教工大院与湘江新村、建设路幼儿园",
    ]
    counts = extract_policy_dividers_enhanced(texts, osm_names)
    assert counts.get("留仙大道", 0) >= 1
    assert counts.get("龙华大道", 0) >= 1
    assert counts.get("民治大道", 0) >= 1
    assert counts.get("湘江", 0) == 1
    assert counts.get("工业路", 0) == 1
    assert counts.get("建设路", 0) == 1

    # Regression test: enumeration-comma enclosure road chains (`、`, `合围`, `范围`) must all be cited
    import shapely
    dummy_line = shapely.LineString([(0.0, 0.0), (100.0, 0.0)])
    named_geoms = {nm: dummy_line for nm in ("文一路", "莫干山路", "余杭塘河", "工业路")}
    cited, dir_rules = _extract_school_cited_roads_and_dirs(
        "文一路、莫干山路、余杭塘河合围范围内住宅小区；北至：工业路，工业路以南片区",
        named_geoms,
    )
    assert set(cited) == {"文一路", "莫干山路", "余杭塘河", "工业路"}
    assert any(r[0] == "工业路" for r in dir_rules)


def test_sealed_pace_zone_ledger_contracts() -> None:
    verif_dir = REPO_ROOT / "outputs" / "pace_zone_final_20261203" / "verification"
    ledger_p = verif_dir / "pace_zone_final_ledger.json"
    gate_p = verif_dir / "gate_a_audit.json"
    assert ledger_p.is_file(), f"Missing PACE-Zone ledger: {ledger_p}"
    assert gate_p.is_file(), f"Missing PACE-Zone Gate-A audit: {gate_p}"

    gate_a = read_json(gate_p)
    assert gate_a["passed"] is True
    assert gate_a["zero_policy_violations"] is True
    assert gate_a["total_rows_verified"] == 9637

    ledger = read_json(ledger_p)
    m_all = ledger["metrics"]["ThreeCity_All_8472g"]["PACEZone_XGB"]
    assert m_all["groups"] == 8472
    assert m_all["jaccard_pct"] > 85.2
    assert m_all["exact_full_groups"] >= 6915

    # Every fold of PACEZone_XGB must use pure G1 [1.0, 0.0] and 0 violations/empty sets
    fold_cnt = 0
    for city_audits in ledger["fold_audits"].values():
        for f_rec in city_audits.values():
            fold_cnt += 1
            assert f_rec["nodiff_alpha_prop"] == 0.0
            assert f_rec["calibrated_decoders"]["PACEZone_XGB"]["selected_pubref_weights"] == [1.0, 0.0]
            assert f_rec["arm_audits"]["PACEZone_XGB"]["policy_violations"] == 0
            assert f_rec["arm_audits"]["PACEZone_XGB"]["empty_predictions"] == 0
    assert fold_cnt == 12
