"""Unit and contract tests for the finalized `PACE-Zone` vFinal framework (`pace_zone.py`)."""
from __future__ import annotations

import re

import numpy as np
import shapely
import torch

import multisource_zoning as msz
from multisource_zoning.audit_guard import REPO_ROOT, read_json
from multisource_zoning.pace_zone import (
    VOID_REF_CUTOFF_EUC_M,
    _extract_school_cited_roads_and_dirs,
    build_void_pruned_pack_copy,
    compute_candidate_aware_psi,
    compute_psi_from_reach,
    extract_policy_dividers_enhanced,
    extract_sync_ref_competitive_features,
)


def test_pace_zone_exports_and_candidate_aware_psi() -> None:
    expected_exports = (
        "PACEZoneScorer",
        "calibrate_pace_hard_decoder",
        "load_public_catalogs",
        "compile_pace_city_bundles",
        "save_pace_city_bundles_cache",
        "load_pace_city_bundles_cache",
        "attach_public_cozone_to_packs",
        "compute_psi_from_reach",
        "compute_candidate_aware_psi",
        "fit_pace_sync_ref_xgb_3seeds",
        "reload_pace_sync_ref_xgb_3seeds",
        "fit_pace_anchor_free_xgb_3seeds",
        "reload_pace_anchor_free_xgb_3seeds",
        "predict_pace_target_branch_3seeds",
        "calibrate_pace_scorer_on_sources",
        "build_void_pruned_pack_copy",
        "prepare_pace_target_pack_from_cal",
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

    # Candidate-aware gating: tau_s=0.0 must recover exact query-only psi_q;
    # tau_s>0 must route queries whose top spatial-policy candidate has 0 anchors to AnchorFree+Geo.
    m_dense = np.array([1.5, 1.5], dtype=np.float32)
    lg_af = np.array(
        [
            [2.5, -2.0],  # q0 prefers s0 (0-anchor road-enclosure school)
            [-2.0, 2.5],  # q1 prefers s1 (10-anchor estate-rostered school)
        ],
        dtype=np.float32,
    )
    elig = np.ones((2, 2), dtype=bool)
    n_anc = np.array([0.0, 10.0], dtype=np.float32)

    psi_t0, psi_qs_t0 = compute_candidate_aware_psi(m_dense, 0.11, lg_af, elig, n_anc, tau_s=0.0)
    assert np.allclose(psi_t0, compute_psi_from_reach(m_dense, 0.11))
    assert np.allclose(psi_qs_t0[:, 0], psi_t0)

    psi_cand, psi_qs = compute_candidate_aware_psi(m_dense, 0.11, lg_af, elig, n_anc, tau_s=1.0)
    assert float(psi_qs[0, 0]) == 0.0
    assert float(psi_qs[0, 1]) > 0.60
    assert float(psi_cand[0]) < 0.02  # q0 cleanly routed to AnchorFree+Geo
    assert float(psi_cand[1]) > 0.60  # q1 stays on dense SyncRef


def test_synchronized_censoring_multi_chunk_consistency() -> None:
    # Verify a single explicit `drop_mask_s` is applied identically across >256 rows (no per-chunk drift)
    n_rows, n_refs, n_sch, dh = 520, 4, 5, 12
    device = torch.device("cpu")
    mem = torch.zeros((n_refs + n_sch, n_sch), dtype=torch.float32)
    for r in range(n_refs):
        mem[r, r % n_sch] = 1.0
    for s in range(n_sch):
        mem[n_refs + s, s] = 1.0

    hs = torch.ones((n_rows, n_sch, dh), dtype=torch.float32) * 0.8
    task = {
        "n": n_rows,
        "px": torch.full((n_rows, n_refs, 10), 0.5, dtype=torch.float32),
        "ax": torch.zeros((n_rows, n_sch, 6), dtype=torch.float32),
        "valid": torch.ones((n_rows, n_refs), dtype=torch.bool),
        "mem": mem,
        "gb": torch.zeros(n_refs, dtype=torch.float32),
        "ref_sch": mem[:n_refs].argmax(dim=1),
        "h_self": hs,
        "z_pos": torch.ones((n_rows, n_sch, 10), dtype=torch.float32) * 0.6,
        "z_neg": torch.ones((n_rows, n_sch, 10), dtype=torch.float32) * 0.4,
        "ood_flags": torch.zeros((n_rows, n_sch, 4), dtype=torch.float32),
    }
    ref_meta = {
        "censor_std_cols": [1, 2],
        "censor_std_baselines": [-0.5, 0.0],
        "shrink_std_cols": [1],
        "shrink_std_baselines": [-0.5],
        "af_zero_cols": [1, 2],
        "af_zero_baselines": [-0.5, 0.0],
        "rel_ok_cols": [],
    }
    drop_mask = np.array([True, False, True, False, False], dtype=bool)
    xb, _ = extract_sync_ref_competitive_features(task, ref_meta, device, drop_mask_s=drop_mask)
    # Chunk 0 (row 10) and Chunk 2 (row 515) must have 100% identical censored features
    assert np.allclose(xb[10], xb[515])
    assert np.allclose(xb[:, 0, 1], -0.5)
    assert np.allclose(xb[:, 1, 1], 0.8)
    assert np.allclose(xb[:, 2, 1], -0.5)


def test_void_pruned_pack_cutoff_cozone_and_comm_cleanup() -> None:
    assert VOID_REF_CUTOFF_EUC_M == 1850.0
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
        "has_same_comm_ref": np.array([1.0, 1.0, 1.0], dtype=np.float32),
        "same_comm_vote": np.array([[0.3, 0.7], [0.2, 0.8], [0.4, 0.6]], dtype=np.float32),
        "_feas_cache": {"dummy": True},
        "_obs_tuple_cache": {"dummy_obs": (1, 0)},
        "_public_cozone_pairs": {(0, 1), (1, 0)},
    }
    psi_vec = np.array([0.10, 0.05, 0.80], dtype=np.float64)

    pruned = build_void_pruned_pack_copy(u_pack, psi_vec)

    assert np.array_equal(u_pack["unit_weights_all"], orig_uw)
    assert pruned["_feas_cache"] is u_pack["_feas_cache"]
    assert pruned["_obs_tuple_cache"] is u_pack["_obs_tuple_cache"]
    assert pruned["_public_cozone_pairs"] == {(0, 1), (1, 0)}

    assert np.isclose(pruned["unit_weights_all"][0, 0], 0.6)
    assert pruned["unit_weights_all"][0, 1] == 0.0
    assert pruned["unit_weights_by_k"][16][0, 1] == 0.0

    # q1: sparse and all refs > 1850m -> weights, ok_votes, and stale community votes zeroed
    assert float(pruned["unit_weights_all"][1].sum()) == 0.0
    assert float(np.abs(pruned["ok_votes"][1]).sum()) == 0.0
    assert float(pruned["local_ref_k"][1]) == 1.0
    assert float(pruned["has_same_comm_ref"][1]) == 0.0
    assert float(np.abs(pruned["same_comm_vote"][1]).sum()) == 0.0

    assert np.allclose(pruned["unit_weights_all"][2], orig_uw[2])


def test_zero_hardcoded_rivers_and_colonless_divider_extraction() -> None:
    assert not hasattr(msz.pace_zone, "WATERWAY_SPECIAL_NAMES")
    for rel_f in ("src/multisource_zoning/pace_zone.py", "src/multisource_zoning/spatial_barrier.py"):
        src_txt = (REPO_ROOT / rel_f).read_text(encoding="utf-8")
        assert not re.search(r"湘江|浏阳河|钱塘江|观澜河|WATERWAY_SPECIAL_NAMES", src_txt), f"Hardcoded river in {rel_f}"

    osm_names = {"留仙大道", "龙华大道", "民治大道", "东江", "工业路", "建设路"}
    texts = [
        "留仙大道→龙华大道→民治大道合围区域内常住户籍适龄儿童",
        "东江以东、工业路南侧，北至建设路；不含工业路小学宿舍及东江花园小区",
        "仅点名工业路小学教工大院与东江新村、建设路幼儿园",
    ]
    counts = extract_policy_dividers_enhanced(texts, osm_names)
    assert counts.get("留仙大道", 0) >= 1
    assert counts.get("龙华大道", 0) >= 1
    assert counts.get("民治大道", 0) >= 1
    assert counts.get("东江", 0) >= 1
    assert counts.get("工业路", 0) >= 1
    assert counts.get("建设路", 0) >= 1

    dummy_line = shapely.LineString([(0.0, 0.0), (100.0, 0.0)])
    named_geoms = {nm: dummy_line for nm in ("文一路", "莫干山路", "余杭塘河", "工业路")}
    cited, dir_rules = _extract_school_cited_roads_and_dirs(
        "文一路、莫干山路、余杭塘河合围范围内住宅小区；北至工业路，工业路以南片区",
        named_geoms,
    )
    assert set(cited) == {"文一路", "莫干山路", "余杭塘河", "工业路"}
    assert any(r[0] == "工业路" for r in dir_rules)
    cited, dirs = _extract_school_cited_roads_and_dirs("北至工业路以南片区", named_geoms)
    assert "工业路" in cited and any(rule[0] == "工业路" for rule in dirs)


def test_open_rule_not_complete_proved_gets_non_unit_confidence() -> None:
    """Special test (4): Shenzhen open fallback rules (`superset_open`, `not complete_proved`) keep their
    predicted set unchanged but receive a posterior Expected-Jaccard confidence strictly below 1.0,
    while Changsha closed proved rules (`complete_proved=True`) keep confidence exactly 1.0."""
    import gzip
    import pickle

    from multisource_zoning.decoder import LEAN_DISCRETE_MENU
    from multisource_zoning.decoder_posterior import _is_rule_complete_proved, decode_target_unified

    cal = {
        "ref_k": 16, "alpha_sp": 0.15,
        "base_cfg": {"tau_lik": 0.85, "eta_thresh": -0.30, "rho_excl": 2.0, "kappa_card": 1.0},
        "disc_cfg": LEAN_DISCRETE_MENU[0], "theta": None, "tau_rc": None, "cozoning_prop_cfg": None,
        "comm_prior_weight": 0.0, "target_pool_regime": {"pi_dist_free_multi": 0.01}, "ablation_regime": None,
    }
    rng = np.random.default_rng(20261203)
    for city, dist, expect_open in (("shenzhen", "龙华区", True), ("changsha", "雨花区", False)):
        with gzip.open(REPO_ROOT / "data" / city / "compiled_v13" / f"{dist}_pack.pkl.gz", "rb") as f:
            pk = pickle.load(f)["u_hard_g1"]
        known = [
            int(q) for q in pk["target_candidate_queries"]
            if pk["rule_records"][int(q)]["rule_known"] and pk["rule_records"][int(q)]["rule_school_ids"]
        ]
        assert known, f"{city}/{dist}: expected rule-known queries"
        open_q = [q for q in known if not _is_rule_complete_proved(pk, q, pk["rule_records"][q])]
        if expect_open:
            assert len(open_q) == len(known), "Shenzhen fallback rules are superset-open, never complete_proved"
        else:
            assert not open_q, "Changsha closed rules are complete_proved"
        qs = np.array(known[:10])
        lg = rng.normal(0.0, 2.0, (len(qs), len(pk["school_ids"]))).astype(np.float32)
        preds_plain, _ = decode_target_unified(pk, cal, qs, lg)
        preds_conf, _audit, confs = decode_target_unified(pk, cal, qs, lg, return_confidences=True)
        assert preds_plain == preds_conf  # confidence never alters the predicted set
        assert all(len(p) >= 1 for p in preds_conf)
        if expect_open:
            assert all(0.0 < c < 1.0 for c in confs), confs
        else:
            assert all(c == 1.0 for c in confs), confs


def test_sealed_pace_zone_vfinal_ledger_and_checkpoints() -> None:
    """Sealed two-city (Shenzhen 2,045g + Changsha 3,762g = 5,807g) ledger, Gate-A and 72 `.ubj` manifest."""
    import hashlib

    ckpt_root = REPO_ROOT / "checkpoints" / "pace_zone"
    ckpt_man_p = ckpt_root / "manifest.json"
    assert ckpt_man_p.is_file(), f"Missing PACE-Zone checkpoint manifest: {ckpt_man_p}"
    ckpt_man = read_json(ckpt_man_p)
    assert ckpt_man["ubj_booster_count"] == 72  # 2 views x 4 districts x 3 branches x 3 seeds
    assert ckpt_man["nthread"] == 8
    ubj_entries = {k: v for k, v in ckpt_man["files_sha256"].items() if k.endswith(".ubj")}
    assert len(ubj_entries) == 72
    for rel, sha in sorted(ubj_entries.items())[:6]:
        fp = ckpt_root / rel
        if not fp.is_file():
            fp = REPO_ROOT / rel
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == sha, f"SHA-256 drift in {rel}"

    verif_dir = REPO_ROOT / "outputs" / "pace_zone_final_20261203" / "verification"
    ledger_p = verif_dir / "pace_zone_final_ledger.json"
    gate_p = verif_dir / "gate_a_audit.json"
    assert ledger_p.is_file(), f"Missing PACE-Zone ledger: {ledger_p}"
    assert gate_p.is_file(), f"Missing PACE-Zone Gate-A audit: {gate_p}"

    gate_a = read_json(gate_p)
    assert gate_a["passed"] is True
    assert gate_a["issues"] == []
    assert gate_a["zero_policy_violations"] is True
    assert gate_a["total_rows_verified"] == 5978
    assert gate_a["ubj_boosters_verified"] == 72
    assert gate_a["opened_supervision_folds_checked"] == 8

    ledger = read_json(ledger_p)
    met = ledger["metrics"]
    for scope, arms in met.items():
        expected_groups = int(scope.rsplit("_", 1)[-1].removesuffix("g"))
        assert arms["PACEZone_XGB"]["groups"] == expected_groups, scope
    m_all = met["Pooled_SZ_CS_5807g"]["PACEZone_XGB"]
    assert m_all["groups"] == 5807
    assert m_all["jaccard_pct"] >= 86.20
    assert m_all["exact_full_groups"] >= 4780
    assert met["Shenzhen_2045g"]["PACEZone_XGB"]["groups"] == 2045
    assert met["Shenzhen_2045g"]["PACEZone_XGB"]["exact_full_groups"] >= 1448
    assert met["Changsha_3762g"]["PACEZone_XGB"]["groups"] == 3762
    assert met["Changsha_3762g"]["PACEZone_XGB"]["exact_full_groups"] >= 3332
    n_unk = met["Unknown_3252g"]["PACEZone_XGB"]["groups"]
    n_kno = met["Known_2555g"]["PACEZone_XGB"]["groups"]
    assert (n_unk, n_kno) == (3252, 2555) and n_unk + n_kno == 5807
    assert met["Sparse_432g"]["PACEZone_XGB"]["groups"] == 432

    aurc = ledger["aurc_risk_coverage"]["Pooled_SZ_CS_5807g"]
    # Expected-Jaccard confidence for open (not complete_proved) rules beats the hard-1.0 open-rule certificate
    assert aurc["PACEZone_XGB"]["aurc_jaccard_risk_pct"] < aurc["PACEZone_Conf_OpenRuleHard1"]["aurc_jaccard_risk_pct"]
    assert aurc["PACEZone_XGB"]["aurc_jaccard_risk_pct"] < 5.2

    boot = ledger["paired_bootstrap_10000"]["Pooled_SZ_CS_5807g"]
    policy_pair = boot["Abl_MarginalDecoder_vs_Abl_NoPolicyRules"]
    delta = met["Pooled_SZ_CS_5807g"]["Abl_MarginalDecoder"]["jaccard_pct"] - met["Pooled_SZ_CS_5807g"]["Abl_NoPolicyRules"]["jaccard_pct"]
    assert abs(policy_pair["delta_jaccard_pp"] - delta) <= 0.00011
    assert policy_pair["arm_cand"] == "Abl_MarginalDecoder" and policy_pair["arm_ctrl"] == "Abl_NoPolicyRules"
    for abl in ("Abl_NoNeighborVote", "Abl_NoPolicyRules"):
        b = boot[f"PACEZone_XGB_vs_{abl}"]
        assert b["statistically_significant_95"] is True and b["delta_jaccard_pp"] > 0.0

    fold_cnt = 0
    for city_audits in ledger["fold_audits"].values():
        for f_rec in city_audits.values():
            fold_cnt += 1
            assert f_rec["selected_alpha_prop"] == 0.0
            assert f_rec["selected_tau_s"] == 0.0
            assert f_rec["calibrated_decoders"]["PACEZone_XGB"]["chosen_policy_channel"] == "hard"
            assert f_rec["calibrated_decoders"]["PACEZone_XGB"]["selected_pubref_weights"] == [1.0, 0.0]
            assert f_rec["arm_audits"]["PACEZone_XGB"]["policy_violations"] == 0
            assert f_rec["arm_audits"]["PACEZone_XGB"]["empty_predictions"] == 0
    assert fold_cnt == 8


def test_resume_binds_fold_results_to_run_inputs_and_weights(tmp_path) -> None:
    import json
    from scripts.run_pace_zone_stage1 import _json_sha, _read_fold_cache

    path = tmp_path / "fold.json"
    inputs = {"mode": "retrain", "public_and_code_sha256": "v1", "sources": {"src": "old"}}
    ckpts = {"fold_calibration.json": "a", "boost.ubj": "b"}
    result = {"fold_audit": {"mode": "retrain"}, "rows": [{"site_id": "one"}]}
    doc = {"schema": "pace_zone_fold_v4", "inputs": inputs, "checkpoints": ckpts,
           "result": result, "result_sha256": _json_sha(result)}
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert _read_fold_cache(path, inputs, ckpts) == result
    for changed in ({"mode": "reload"}, {"public_and_code_sha256": "v2"}, {"sources": {"src": "new"}}):
        assert _read_fold_cache(path, inputs | changed, ckpts) is None
    assert _read_fold_cache(path, inputs, ckpts | {"boost.ubj": "different"}) is None
    doc["result"]["rows"].clear()
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert _read_fold_cache(path, inputs, ckpts) is None
    path.write_text('{"schema":', encoding="utf-8")
    assert _read_fold_cache(path, inputs, ckpts) is None
