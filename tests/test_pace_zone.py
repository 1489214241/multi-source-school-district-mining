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
    assert VOID_REF_CUTOFF_EUC_M == 1800.0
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

    # q1: all positive-weight refs > 1800m -> weights, ok_votes, and stale community votes zeroed
    assert float(pruned["unit_weights_all"][1].sum()) == 0.0
    assert float(np.abs(pruned["ok_votes"][1]).sum()) == 0.0
    assert float(pruned["local_ref_k"][1]) == 1.0
    assert float(pruned["has_same_comm_ref"][1]) == 0.0
    assert float(np.abs(pruned["same_comm_vote"][1]).sum()) == 0.0

    # q2: pure 1800m physical horizon prunes u1 (2502m) while preserving u0 (510m) with zero 0.25 step cliff
    assert np.isclose(pruned["unit_weights_all"][2, 0], 0.2)
    assert pruned["unit_weights_all"][2, 1] == 0.0
    assert pruned["unit_weights_by_k"][16][2, 1] == 0.0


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

    from multisource_zoning.decoder import (
        DEFAULT_BEAM_B,
        LEAN_DISCRETE_MENU,
        LEARNED_ENERGY_FEATURE_NAMES,
        _solve_learned_energy_lbfgs,
        prepare_pace_clean_item,
    )
    from multisource_zoning.decoder_constraints import DEFAULT_REF_K
    from multisource_zoning.decoder_posterior import _is_rule_complete_proved, decode_target_unified

    assert DEFAULT_BEAM_B == 10 and DEFAULT_REF_K == 16
    assert len(LEARNED_ENERGY_FEATURE_NAMES) == 8

    for cal in (
        {
            "decoder_version": "v9_learned_energy",
            "beam_b": 10,
            "ref_k": 16,
            "alpha_sp": 0.0,
            "learned_weights": [0.88, 0.25, 2.0, 0.2, 0.0, 0.0, 0.85, 0.2],
            "base_cfg": {"tau_lik": 0.88, "eta_thresh": -0.25 / 0.88, "rho_excl": 2.0, "kappa_card": 0.85},
            "disc_cfg": ("LearnedEnergy", 0.2, 0.0, 0.0),
            "theta": None,
            "tau_rc": None,
            "cozoning_prop_cfg": None,
            "comm_prior_weight": 0.0,
            "target_pool_regime": {"pi_dist_free_multi": 0.12},
            "ablation_regime": None,
        },
        {
            "ref_k": 16, "alpha_sp": 0.15,
            "base_cfg": {"tau_lik": 0.85, "eta_thresh": -0.30, "rho_excl": 2.0, "kappa_card": 1.0},
            "disc_cfg": LEAN_DISCRETE_MENU[0], "theta": None, "tau_rc": None, "cozoning_prop_cfg": None,
            "comm_prior_weight": 0.0, "target_pool_regime": {"pi_dist_free_multi": 0.01}, "ablation_regime": None,
        },
    ):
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

    # Verify v9_learned_energy clean rule boundary, B=10 provenance, L-BFGS-B determinism & legacy re-exports
    from multisource_zoning.decoder import (
        _calibrate_single_channel_regime,
        _finalize_comm_prior_once,
        _select_best_w,
    )
    assert callable(_calibrate_single_channel_regime)
    assert callable(_finalize_comm_prior_once)
    assert callable(_select_best_w)

    with gzip.open(REPO_ROOT / "data" / "shenzhen" / "compiled_v13" / "龙岗区_pack.pkl.gz", "rb") as f:
        pk_lg = pickle.load(f)["u_hard_g1"]
    lg_vec = np.full(len(pk_lg["school_ids"]), -4.0, dtype=np.float32)
    it_rk = prepare_pace_clean_item(pk_lg, lg_vec, 195, {"pi_dist_free_multi": 0.12})
    by_s_lg = {s: i for i, s in enumerate(pk_lg["school_ids"])}
    ks_195 = {by_s_lg[s] for s in pk_lg["rule_records"][195]["rule_school_ids"]}
    assert it_rk["open_rule"] is True  # superset-open rule keeps ks_195 as mandatory subset while nominating supersets
    assert all(ks_195 <= set(c) for c in it_rk["cand_list"])

    with gzip.open(REPO_ROOT / "data" / "changsha" / "compiled_v13" / "雨花区_pack.pkl.gz", "rb") as f:
        pk_yh = pickle.load(f)["u_hard_g1"]
    q_cp = next(
        int(q) for q in pk_yh["target_candidate_queries"]
        if pk_yh["rule_records"][int(q)]["rule_known"] and pk_yh["rule_records"][int(q)]["rule_school_ids"]
    )
    it_cp = prepare_pace_clean_item(pk_yh, np.zeros(len(pk_yh["school_ids"]), dtype=np.float32), q_cp, {"pi_dist_free_multi": 0.01})
    assert it_cp["known"] is True and it_cp["open_rule"] is False
    q_unk = next(
        int(q) for q in pk_lg["target_candidate_queries"]
        if not pk_lg["rule_records"][int(q)]["rule_known"]
    )
    it_unk = prepare_pace_clean_item(pk_lg, lg_vec, q_unk, {"pi_dist_free_multi": 0.12})
    assert it_unk["known"] is False
    assert it_unk["phi"].shape == (len(it_unk["cand_list"]), 8)
    for idx_c, c_tup in enumerate(it_unk["cand_list"]):
        if "neighbor" not in it_unk["provenance"][c_tup]:
            assert float(it_unk["hw_exact"][idx_c]) == 0.0

    # Continuous L-BFGS-B learner determinism and physical bounds check
    j_gold = np.zeros(len(it_unk["cand_list"]), dtype=np.float64)
    j_gold[0] = 1.0
    q_tgt = j_gold.copy()
    syn_recs = [(it_unk["phi"], it_unk["j_cc"], j_gold, q_tgt, 1.0)]
    w_a = _solve_learned_energy_lbfgs(syn_recs, 0.15, l2_reg=0.10, allow_neighbor_ref=True)
    w_b = _solve_learned_energy_lbfgs(syn_recs, 0.15, l2_reg=0.10, allow_neighbor_ref=True)
    np.testing.assert_array_equal(w_a, w_b)
    assert 0.05 <= float(w_a[0]) <= 5.00 and all(float(x) >= 0.0 for x in w_a[1:])
    w_no_nb = _solve_learned_energy_lbfgs(syn_recs, 0.15, l2_reg=0.10, allow_neighbor_ref=False)
    assert float(w_no_nb[7]) == 0.0


def test_sealed_pace_zone_vfinal_ledger_and_checkpoints() -> None:
    """Sealed two-city (Shenzhen 2,045g + Changsha 3,762g = 5,807g) ledger, Gate-A and 24 `.ubj` Pure Single-Tree manifest."""
    import hashlib

    ckpt_root = REPO_ROOT / "checkpoints" / "pace_zone"
    ckpt_man_p = ckpt_root / "manifest.json"
    assert ckpt_man_p.is_file(), f"Missing PACE-Zone checkpoint manifest: {ckpt_man_p}"
    ckpt_man = read_json(ckpt_man_p)
    assert ckpt_man["ubj_booster_count"] == 24  # 2 views x 4 districts x 1 branch (`sync_geo`) x 3 seeds
    assert ckpt_man["nthread"] == 8
    ubj_entries = {k: v for k, v in ckpt_man["files_sha256"].items() if k.endswith(".ubj")}
    assert len(ubj_entries) == 24
    assert not any("sync_ref" in k or "af_geo" in k for k in ubj_entries)
    for rel, sha in sorted(ubj_entries.items())[:6]:
        fp = ckpt_root / rel
        if not fp.is_file():
            fp = REPO_ROOT / rel
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == sha, f"SHA-256 drift in {rel}"

    verif_dir = REPO_ROOT / "outputs" / "pace_zone_final_20261203" / "verification"
    ledger_p = verif_dir / "pace_zone_final_ledger.json"
    gate_p = verif_dir / "gate_a_audit.json"
    gate_p2 = verif_dir / "gate_a_pace_zone_audit.json"
    assert ledger_p.is_file(), f"Missing PACE-Zone ledger: {ledger_p}"
    assert gate_p.is_file(), f"Missing PACE-Zone Gate-A audit: {gate_p}"
    assert gate_p2.is_file(), f"Missing PACE-Zone Gate-A audit: {gate_p2}"

    gate_a = read_json(gate_p)
    assert gate_a["passed"] is True and gate_a["PASSED"] is True
    assert gate_a["issues"] == []
    assert gate_a["zero_policy_violations"] is True
    assert gate_a["zero_sync_ref_boosters"] is True
    assert gate_a["zero_af_geo_boosters"] is True
    assert gate_a["zero_beta_geo_in_calibrations"] is True
    assert gate_a["zero_gate_tau0_in_calibrations"] is True
    assert gate_a["total_rows_verified"] == 5978
    assert gate_a["ubj_boosters_verified"] == 24
    expected_sup_folds = 0 if gate_a["stage1_mode"] == "reload" else 8
    assert gate_a["opened_supervision_folds_checked"] == expected_sup_folds

    ledger = read_json(ledger_p)
    met = ledger["metrics"]
    for scope, arms in met.items():
        expected_groups = int(scope.rsplit("_", 1)[-1].removesuffix("g"))
        assert arms["PACEZone_XGB"]["groups"] == expected_groups, scope
    m_all = met["Pooled_SZ_CS_5807g"]["PACEZone_XGB"]
    assert m_all["groups"] == 5807
    assert m_all["jaccard_pct"] >= 86.50
    assert m_all["exact_full_groups"] >= 4780
    assert met["Pooled_SZ_CS_5807g"]["MGeo_Plus_Mod3"]["jaccard_pct"] >= 81.80
    assert met["Shenzhen_2045g"]["PACEZone_XGB"]["groups"] == 2045
    assert met["Shenzhen_2045g"]["PACEZone_XGB"]["exact_full_groups"] >= 1430
    assert met["Changsha_3762g"]["PACEZone_XGB"]["groups"] == 3762
    assert met["Changsha_3762g"]["PACEZone_XGB"]["exact_full_groups"] >= 3315
    n_unk = met["Unknown_3252g"]["PACEZone_XGB"]["groups"]
    n_kno = met["Known_2555g"]["PACEZone_XGB"]["groups"]
    assert (n_unk, n_kno) == (3252, 2555) and n_unk + n_kno == 5807
    assert met["Sparse_432g"]["PACEZone_XGB"]["groups"] == 432

    aurc = ledger["aurc_risk_coverage"]["Pooled_SZ_CS_5807g"]
    # Expected-Jaccard confidence for open (not complete_proved) rules beats the hard-1.0 open-rule certificate
    assert aurc["PACEZone_XGB"]["aurc_jaccard_risk_pct"] < aurc["PACEZone_Conf_OpenRuleHard1"]["aurc_jaccard_risk_pct"]
    assert aurc["PACEZone_XGB"]["aurc_jaccard_risk_pct"] < 4.50

    boot = ledger["paired_bootstrap_10000"]["Pooled_SZ_CS_5807g"]
    policy_pair = boot["Abl_MarginalDecoder_vs_Abl_NoPolicyRules"]
    delta = met["Pooled_SZ_CS_5807g"]["Abl_MarginalDecoder"]["jaccard_pct"] - met["Pooled_SZ_CS_5807g"]["Abl_NoPolicyRules"]["jaccard_pct"]
    assert abs(policy_pair["delta_jaccard_pp"] - delta) <= 0.00011
    assert policy_pair["arm_cand"] == "Abl_MarginalDecoder" and policy_pair["arm_ctrl"] == "Abl_NoPolicyRules"
    for abl in ("Abl_MarginalDecoder", "Abl_NoNeighborVote", "Abl_NoPolicyRules"):
        b = boot[f"PACEZone_XGB_vs_{abl}"]
        assert b["statistically_significant_95"] is True and b["delta_jaccard_pp"] > 0.0

    fold_cnt = 0
    for city_audits in ledger["fold_audits"].values():
        for f_rec in city_audits.values():
            fold_cnt += 1
            assert f_rec["selected_alpha_prop"] == 0.0
            assert "selected_tau0" not in f_rec and "tau0" not in f_rec
            assert "selected_beta_geo" not in f_rec and "beta_geo" not in f_rec
            assert "selected_tau_s" not in f_rec
            cal_d = f_rec["calibrated_decoders"]["PACEZone_XGB"]
            assert cal_d["decoder_version"] == "v9_learned_energy"
            assert cal_d["chosen_policy_channel"] == "hard"
            assert cal_d["selected_pubref_weights"] == [1.0, 0.0]
            assert cal_d["beam_b"] == 10 and cal_d["ref_k"] == 16
            assert len(cal_d["learned_weights"]) == 8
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


def test_anchor_free_purity_and_elevated_corridor_geometry() -> None:
    from multisource_zoning.geo_network_zoning import FastPurifiedCorridorIndex
    from multisource_zoning.pace_zone import (
        apply_synchronized_censoring_torch,
        extract_anchor_free_competitive_features,
    )

    # 1. Elevated HSR (`cls=="rail"`, `bridge=True`) must not slice superblocks or add dead-wall cost;
    #    MultiPoint river-road crossings must yield atomic bridge coordinates (not inland centroids).
    ways = [
        {"cls": "rail", "name": "广深港高铁", "tunnel": False, "bridge": True, "xy": [[0.0, -300.0], [0.0, 300.0]]},
        # U-shaped meandering river intersecting a bridge road at y=-400 and y=+400 (centroid would be y=0 inland!)
        {
            "cls": "river",
            "name": "曲流河",
            "tunnel": False,
            "bridge": False,
            "xy": [[500.0, -600.0], [500.0, -300.0], [900.0, 0.0], [500.0, 300.0], [500.0, 600.0]],
        },
        {"cls": "secondary", "name": "滨河跨桥路", "tunnel": False, "bridge": True, "xy": [[500.0, -500.0], [500.0, 500.0]]},
    ]
    idx = FastPurifiedCorridorIndex(ways, policy_divider_counts={})
    assert len(idx.macro_lines) == 1 and len(idx.meso_lines) == 1  # only river, NOT elevated rail
    assert idx.n_bridges == 2  # both atomic crossings extracted, not 1 inland centroid
    pen_elev = idx.penalty(np.array([[-50.0, 0.0]]), np.array([[50.0, 0.0]]))
    np.testing.assert_allclose(pen_elev, [0.0], atol=1e-5)

    # 2. Synchronized censoring recomputes row-max-centered relative column (`col 6 = col 1 - max(col 1)`),
    #    and `extract_anchor_free_competitive_features` strictly zeroes all anchor & derived columns.
    device = torch.device("cpu")
    hs = torch.ones((4, 3, 8), dtype=torch.float32) * 0.5
    hs[:, :, 1] = torch.tensor([[0.9, 0.4, 0.1]] * 4, dtype=torch.float32)
    hs[:, :, 6] = hs[:, :, 1] - hs[:, :, 1].amax(dim=1, keepdim=True)
    hs[:, :, 4] = 0.7  # campus physical proximity
    hs[:, :, 2] = 0.8  # row-broadcast has_same_comm_ref
    hs[:, :, 3] = 1.2  # row-broadcast log1p(local_ref_k)
    zp = torch.ones((4, 3, 10), dtype=torch.float32) * 0.3
    zn = torch.ones((4, 3, 10), dtype=torch.float32) * 0.2
    meta = {
        "censor_std_cols": [1],
        "censor_std_baselines": [0.05],
        "shrink_std_cols": [1],
        "shrink_std_baselines": [0.05],
        "af_zero_cols": [1, 2, 3, 6],
        "af_zero_baselines": [0.0, 0.0, 0.0, 0.0],
        "rel_ok_cols": [],
        "rel_censor_pairs": [[6, 1]],
    }
    drop_s = torch.tensor([True, False, False])  # drop top school s=0
    hs_c, _, _ = apply_synchronized_censoring_torch(hs, zp, zn, meta, drop_s=drop_s)
    np.testing.assert_allclose(hs_c[0, :, 1].numpy(), [0.05, 0.4, 0.1], atol=1e-6)
    # Relative column 6 must now center on s=1 (0.4 -> 0.0), NOT retain 0.0 on dropped s=0!
    np.testing.assert_allclose(hs_c[0, :, 6].numpy(), [-0.35, 0.0, -0.30], atol=1e-6)

    neural_d = {
        "h_self": hs.numpy(),
        "z_pos": zp.numpy(),
        "z_neg": zn.numpy(),
        "ood_flags": np.zeros((4, 3, 4), dtype=np.float32),
    }
    x_af = extract_anchor_free_competitive_features(neural_d, np.arange(4), meta, device)
    for c_zero in (1, 2, 3, 6):
        assert float(np.max(np.abs(x_af[:, :, c_zero]))) == 0.0


def test_continuous_context_gate_analytic_grad_and_af_booster_zero_splits() -> None:
    import xgboost as xgb
    from multisource_zoning.audit_guard import load_registry
    from multisource_zoning.pace_zone import (
        Z_NEG_ZERO_REF_COL,
        Z_POS_REF_COLS,
        _set_nce_and_bce_loss_grad,
        calibrate_pace_scorer_on_sources,
        fit_continuous_context_gate_lbfgs,
    )

    # 1. Verify legacy discrete grids are removed and continuous L-BFGS-B gate is exported
    assert not hasattr(msz.pace_zone, "TAU0_REACH_GRID")
    assert not hasattr(msz.pace_zone, "BETA_GEO_GRID")

    # 2. Verify exact analytic gradient of `_set_nce_and_bce_loss_grad` against central finite differences
    rng = np.random.default_rng(20261205)
    lg = rng.normal(-1.0, 2.0, size=(12, 6)).astype(np.float64)
    y = np.zeros((12, 6), dtype=np.float64)
    for i in range(12):
        y[i, i % 3] = 1.0
        if i % 4 == 0:
            y[i, (i + 1) % 3] = 1.0
    elig = np.ones((12, 6), dtype=bool)
    elig[:, 5] = False
    rw = rng.uniform(0.5, 1.0, size=12).astype(np.float64)
    for w_nce_val in (0.0, 0.35):
        _, grad_an = _set_nce_and_bce_loss_grad(lg, y, elig, rw, w_nce=w_nce_val)
        eps = 1e-6
        grad_fd = np.zeros_like(lg)
        for r in range(12):
            for c in range(6):
                lp = lg.copy()
                lm = lg.copy()
                lp[r, c] += eps
                lm[r, c] -= eps
                fp, _ = _set_nce_and_bce_loss_grad(lp, y, elig, rw, w_nce=w_nce_val)
                fm, _ = _set_nce_and_bce_loss_grad(lm, y, elig, rw, w_nce=w_nce_val)
                grad_fd[r, c] = (fp - fm) / (2.0 * eps)
        np.testing.assert_allclose(grad_an, grad_fd, rtol=1e-5, atol=1e-6)

    # 3. Verify continuous L-BFGS-B gate determinism, `tau_s > 0` for 0-anchor routing, and M2->M3 censoring alignment
    packs_h = {
        "S0": {
            "groups": np.array([f"g{i}" for i in range(16)], dtype=object),
            "rule_records": [{"rule_known": False, "rule_school_ids": []} for _ in range(16)],
            "exc_sets": [set() for _ in range(16)],
        },
        "T0": {
            "groups": np.array(["gt0", "gt1"], dtype=object),
            "rule_records": [{"rule_known": False, "rule_school_ids": []} for _ in range(2)],
            "exc_sets": [set(), set()],
        },
    }
    gp_s = np.ones((16, 4, 24), dtype=np.float32)
    gp_t = np.ones((2, 4, 24), dtype=np.float32)
    # s=0 is a 0-anchor road-enclosure school; s=1..3 have abundant anchors
    n_anc = np.array([0.0, 8.0, 10.0, 6.0], dtype=np.float32)
    bundles = {
        "S0": {"m_reach": np.linspace(0.02, 2.0, 16, dtype=np.float32), "elig_s": np.ones((16, 4), dtype=bool), "n_anc_eff": n_anc, "geo_prior24": gp_s},
        "T0": {"m_reach": np.array([1.2, 0.03], dtype=np.float32), "elig_s": np.ones((2, 4), dtype=bool), "n_anc_eff": n_anc, "geo_prior24": gp_t},
    }
    labels_s0 = np.zeros((16, 4), dtype=np.float32)
    labels_s0[:8, 0] = 1.0   # 0-anchor school s=0 where AF+Geo excels and SyncRef misses
    labels_s0[8:, 1] = 1.0   # anchored school s=1 where SyncRef/SyncGeo excel
    src_sup = {
        "S0": {
            "tr_idx": np.arange(0, 12, dtype=int),
            "va_idx": np.arange(12, 16, dtype=int),
            "labels": labels_s0,
            "scope_mask": np.ones(4, dtype=bool),
        }
    }
    l_ref = np.full((16, 4), -3.0, dtype=np.float32)
    l_ref[8:, 1] = 3.0
    l_geo = l_ref.copy()
    l_af = np.full((16, 4), -2.5, dtype=np.float32)
    l_af[:8, 0] = 3.2
    l_af[8:, 1] = 1.8
    l_hol = np.full((16, 4), -2.0, dtype=np.float32)

    oof_pure = {"oof_geo": {"S0": l_geo}, "oof_af": {"S0": l_af}, "oof_hole_geo": {"S0": l_hol}}
    g_pure_1 = fit_continuous_context_gate_lbfgs(
        ["S0"], packs_h, bundles, src_sup,
        None, oof_pure["oof_geo"], oof_pure["oof_af"], None, oof_pure["oof_hole_geo"],
        use_all_sup=True, allow_candidate_gating=False,
    )
    g_pure_2 = fit_continuous_context_gate_lbfgs(
        ["S0"], packs_h, bundles, src_sup,
        None, oof_pure["oof_geo"], oof_pure["oof_af"], None, oof_pure["oof_hole_geo"],
        use_all_sup=True, allow_candidate_gating=False,
    )
    assert g_pure_1 == g_pure_2
    assert "beta_geo" not in g_pure_1 and g_pure_1["tau_s"] == 0.0

    g_pure_cand = fit_continuous_context_gate_lbfgs(
        ["S0"], packs_h, bundles, src_sup,
        None, oof_pure["oof_geo"], oof_pure["oof_af"], None, oof_pure["oof_hole_geo"],
        use_all_sup=True, allow_candidate_gating=True,
    )
    assert "beta_geo" not in g_pure_cand and g_pure_cand["tau_s"] > 0.0

    res_geo = {
        "full_lg": {"S0": l_geo, "T0": np.zeros((2, 4), dtype=np.float32)},
        "va_lg": {"S0": l_geo[12:]},
        "va_hole_lg": {"S0": l_hol[12:]},
        "va_at": {"S0": np.ones((4, 3), dtype=np.float32)},
        "full_at": {"T0": np.ones((2, 3), dtype=np.float32)},
    }
    res_af = {"full_lg": {"S0": l_af, "T0": np.array([[3.0, -2.0, -2.0, -2.0], [-2.0, 2.5, -2.0, -2.0]], dtype=np.float32)}, "va_lg": {"S0": l_af[12:]}}
    m2_q = calibrate_pace_scorer_on_sources(["S0"], "T0", np.array([0, 1]), packs_h, bundles, src_sup, res_geo, res_af, allow_candidate_gating=False, oof_margins=oof_pure)
    assert "beta_geo" not in m2_q and m2_q["tau_s"] == 0.0
    assert m2_q["tgt_at"] is None and all(v is None for v in m2_q["va_at"].values())

    # 4. Verify all 24 sealed Pure Single-Tree `sync_geo_seed*.ubj` boosters load cleanly with 0 `af_geo` / 0 `sync_ref`
    reg = load_registry()
    ckpt_root = REPO_ROOT / "checkpoints" / "pace_zone"
    checked_sync = 0
    for vcfg in reg["views"]:
        vid = str(vcfg["view_id"])
        for d in vcfg["districts"]:
            fold_dir = ckpt_root / vid / str(d)
            assert not list(fold_dir.glob("af_geo_*.ubj")), f"Forbidden af_geo booster in {fold_dir}"
            assert not list(fold_dir.glob("sync_ref_*.ubj")), f"Forbidden sync_ref booster in {fold_dir}"
            for s in reg["seeds"]:
                ubj_p = fold_dir / f"sync_geo_seed{int(s)}.ubj"
                assert ubj_p.is_file(), f"Missing sync_geo booster: {ubj_p}"
                bst = xgb.Booster({"nthread": 1})
                bst.load_model(bytearray(ubj_p.read_bytes()))
                assert len(bst.get_score(importance_type="weight")) > 0
                checked_sync += 1
    assert checked_sync == 24


def test_context_safe_positive_admission_and_raw_policy_enrichment() -> None:
    from multisource_zoning.pace_zone import (
        _build_enriched_school_policy_texts,
        _match_positive_admission_safe,
        load_public_catalogs,
    )

    # Boundary endpoints, directional half-plane dividers, and prefixed compounds must score 0.0
    assert _match_positive_admission_safe("东至锦绣华庭、西至中心路以东片区", ["锦绣华庭"]) == 0.0
    assert _match_positive_admission_safe("德雅路以北、东风路以东围合区域", ["德雅路"]) == 0.0
    assert _match_positive_admission_safe("主要楼盘包括：宏发饲料公司宿舍、阳光花园", ["饲料公司宿舍"]) == 0.0
    # Bare road + narrowed house-number range gets 0.0 exact hit (0.35 removed); explicit estate admission gets 1.0
    assert _match_positive_admission_safe("德雅路（单号1-99号）常住户籍居民", ["德雅路"]) == 0.0
    assert _match_positive_admission_safe("主要楼盘包括：锦绣华庭、阳光花园", ["锦绣华庭"]) == 1.0

    # Whitelisted `raw/{d}/policy.json` enriches omitted `named_list_text` / `map_scope_text` & renamed schools
    cats = load_public_catalogs(REPO_ROOT)
    for ck, dist in (("changsha", "天心区"), ("changsha", "雨花区"), ("shenzhen", "坪山区")):
        sids = sorted(sid for sid, sr in cats["schools_csv"].items() if sr["district"] == dist)
        pos_lex, neg_lex, enr_pol = _build_enriched_school_policy_texts(
            REPO_ROOT, ck, dist, sids, cats["schools_csv"], cats["policy_csv"]
        )
        assert len(pos_lex) == len(sids) == len(neg_lex)
        base_chars = sum(sum(len(r.get("text", "")) for r in cats["policy_csv"].get(sid, [])) for sid in sids)
        enr_chars = sum(len(p) + len(n) for p, n in zip(pos_lex, neg_lex))
        assert enr_chars > base_chars, f"Expected raw/policy.json enrichment in {ck}/{dist}"
        assert len(enr_pol) >= len(cats["policy_csv"])


def test_v7_scoped_name_spec_doors_aliases_and_dual_entry_reconciliation(tmp_path) -> None:
    import gzip
    import pickle
    from multisource_zoning.audit_guard import load_registry
    from multisource_zoning.decoder_constraints import (
        reconcile_packs_with_bundles,
        reconcile_public_named_exclusions,
        stratify_public_exclusions,
    )
    from multisource_zoning.pace_zone import (
        attach_public_cozone_to_packs,
        compile_pace_city_bundles,
        load_pace_city_bundles_cache,
        load_public_catalogs,
        save_pace_city_bundles_cache,
    )
    from multisource_zoning.policy_clause_parser import (
        compile_district_scoped_naming_priors,
        extract_dot_brand_prefixes,
        parse_policy_clause_specs,
    )
    from multisource_zoning.v13_data import load_compiled_city_view

    # 1. Brand prefix discovery (`·` / `•`) & non-blind-split guard
    brands = extract_dot_brand_prefixes(
        [
            "五矿·万境潇湘、长房·东云台、中交·中央公园",
            "湖南省长沙市开福区德雅路以北，信义假日名城",
        ],
        dynamic_stops={"长沙市", "长沙", "开福区", "开福"},
    )
    assert "五矿" in brands
    assert not ({"湖南省", "长沙市", "德雅路", "信义假"} & brands)

    res_wanjing = compile_district_scoped_naming_priors(
        site_own_names_list=[["五矿万境水岸一期"]],
        site_fallback_groups=[None],
        site_block_lists=[[]],
        school_raw_clause_lists=[["万境水岸、清溪川9号住宅"]],
        same_admin=np.ones((1, 1), dtype=np.float32),
        public_brand_corpus=["五矿·万境潇湘"],
    )
    assert float(res_wanjing["direct_net_hit"][0, 0]) == 1.0
    assert float(res_wanjing["core_or_block_net_hit"][0, 0]) == 1.0
    assert res_wanjing["verified_pos_lift_pairs"] == [(0, 0)]

    # 2. Building prefixes, non-cross-product phase+bldg, aliases, provisional notes, entity tail preservation, B2E2
    qin_specs = parse_policy_clause_specs("沁园小区A1－A9栋、沁园小区B1－B19栋")
    res_bldg = compile_district_scoped_naming_priors(
        site_own_names_list=[["沁园小区B12栋"], ["沁园小区A12栋"], ["阳光小区一期3栋"], ["80后街"], ["天翼花园"], ["鑫天花园"], ["北辰三角洲B2E2"]],
        site_fallback_groups=[None] * 7,
        site_block_lists=[[]] * 7,
        school_raw_clause_lists=[
            ["沁园小区A1－A9栋、B1－B19栋"],
            ["阳光小区一期2栋、二期3栋"],
            ["翡翠星光园（又名80后街）、龙威花园（龙威豪庭）"],
            ["天翼花园住宅2026年暂在该校过渡"],
            ["鑫天佳园"],
            ["包括：北辰三角洲C2、C3、B2E2、E4、E6、E7区"],
        ],
        same_admin=np.ones((7, 6), dtype=np.float32),
    )
    assert len(qin_specs) == 2
    assert (res_bldg["direct_net_hit"][0, 0], res_bldg["core_or_block_net_hit"][0, 0]) == (1.0, 1.0)  # B12 in B1-B19
    assert (res_bldg["direct_net_hit"][1, 0], res_bldg["core_or_block_net_hit"][1, 0]) == (0.0, 0.0)  # A12 not in A1-A9
    assert (res_bldg["direct_net_hit"][2, 1], res_bldg["core_or_block_net_hit"][2, 1]) == (0.0, 0.0)  # no cross-product
    assert (res_bldg["direct_net_hit"][3, 2], res_bldg["core_or_block_net_hit"][3, 2]) == (1.0, 1.0)  # 80后街 alias
    assert (res_bldg["direct_net_hit"][4, 3], res_bldg["core_or_block_net_hit"][4, 3]) == (1.0, 1.0)  # 天翼花园 transition
    assert (res_bldg["direct_net_hit"][5, 4], res_bldg["core_or_block_net_hit"][5, 4]) == (0.0, 0.0)  # 花园 vs 佳园不串台
    assert (res_bldg["direct_net_hit"][6, 5], res_bldg["core_or_block_net_hit"][6, 5]) == (1.0, 1.0)  # B2E2 preserved

    # 2b. Square brackets `[含：...]` + trailing `等` + `<Road><Num>号（<EstateAlias>）` + per-item `、` directional guard +
    #     unambiguous suffix alignment (`万科天誉` <-> `万科天誉花园`, multi-suffix `红星国际` -> Case 3B `(0, +1)`),
    #     and non-stripping of `省` (`省检察院宿舍` != `检察院宿舍`) or bare district stems (`天心饲料公司宿舍` != `饲料公司宿舍`).
    res_pub_syntax = compile_district_scoped_naming_priors(
        site_own_names_list=[
            ["大芬油画苑"],
            ["佳兆业新都汇"],
            ["新都豪庭"],
            ["御景蓝湾公馆"],
            ["万科天誉"],
            ["红星国际"],
            ["检察院宿舍"],
            ["饲料公司宿舍"],
            ["国都花园"],
        ],
        site_fallback_groups=[None] * 9,
        site_block_lists=[[]] * 9,
        school_raw_clause_lists=[
            ["龙珠社区、大芬社区[含：大芬艺术大厦、大芬油画苑、龙岗大道1号（佳兆业新都汇家园）、新都豪庭等]"],
            ["君悦龙庭、东方沁园、御景蓝湾公馆、黄阁社区清林路以北"],
            ["万科天誉花园"],
            ["红星国际公馆住宅"],
            ["红星国际大厦住宅"],
            ["省检察院宿舍"],
            ["东二环线以东（不包含东方新城、天心饲料公司宿舍）"],
            ["阳光花园，[国都花园、宝龙大厦]的非深户生"],
        ],
        same_admin=np.ones((9, 8), dtype=np.float32),
        dynamic_stops={"深圳市", "深圳", "长沙市", "长沙", "龙岗区", "龙岗", "天心区", "天心", "芙蓉区", "芙蓉"},
    )
    assert (res_pub_syntax["direct_net_hit"][0, 0], res_pub_syntax["core_or_block_net_hit"][0, 0]) == (1.0, 1.0)  # 大芬油画苑 in [含：...]
    assert (res_pub_syntax["direct_net_hit"][1, 0], res_pub_syntax["core_or_block_net_hit"][1, 0]) == (1.0, 1.0)  # 佳兆业新都汇 <-> 龙岗大道1号（佳兆业新都汇家园）
    assert (res_pub_syntax["direct_net_hit"][2, 0], res_pub_syntax["core_or_block_net_hit"][2, 0]) == (1.0, 1.0)  # 新都豪庭等 strips 等
    assert (res_pub_syntax["direct_net_hit"][3, 1], res_pub_syntax["core_or_block_net_hit"][3, 1]) == (1.0, 1.0)  # 御景蓝湾公馆 not killed by trailing 清林路以北
    assert (res_pub_syntax["direct_net_hit"][4, 2], res_pub_syntax["core_or_block_net_hit"][4, 2]) == (1.0, 1.0)  # 万科天誉 <-> 万科天誉花园
    assert (res_pub_syntax["direct_net_hit"][5, 3], res_pub_syntax["core_or_block_net_hit"][5, 3]) == (0.0, 1.0)  # 红星国际 vs 公馆/大厦 -> Case 3B
    assert (res_pub_syntax["direct_net_hit"][5, 4], res_pub_syntax["core_or_block_net_hit"][5, 4]) == (0.0, 1.0)
    assert (res_pub_syntax["direct_net_hit"][6, 5], res_pub_syntax["core_or_block_net_hit"][6, 5]) == (0.0, 0.0)  # 省检察院宿舍 != 检察院宿舍
    assert (res_pub_syntax["direct_net_hit"][7, 6], res_pub_syntax["core_or_block_net_hit"][7, 6]) == (0.0, 0.0)  # 天心饲料公司宿舍 != 饲料公司宿舍
    assert (res_pub_syntax["direct_net_hit"][8, 7], res_pub_syntax["core_or_block_net_hit"][8, 7]) == (0.0, 1.0)  # [...]的非深户生 -> Case 3B (0, +1)

    # 3. Doors: multi-segment, out-of-range, side-narrowed parity, bare road, cross-road span
    res_doors = compile_district_scoped_naming_priors(
        site_own_names_list=[
            ["建湘路107号"], ["建湘路104号"], ["建湘路103号"],
            ["幸福桥巷163号"],
            ["藩城堤巷61号"], ["藩城堤巷60号"],
            ["华夏路"],
            ["五一西路928号"],
        ],
        site_fallback_groups=[None] * 8,
        site_block_lists=[[]] * 8,
        school_raw_clause_lists=[
            ["建湘路（单号：105—227，双号：102—162）"],
            ["幸福桥巷1号至128号"],
            ["藩城堤东侧双号"],
            ["华夏路2号——306号（双号）"],
            ["五一西路928号——碧湾街6号"],
        ],
        same_admin=np.ones((8, 5), dtype=np.float32),
    )
    assert (res_doors["direct_net_hit"][0, 0], res_doors["core_or_block_net_hit"][0, 0]) == (1.0, 1.0)
    assert (res_doors["direct_net_hit"][1, 0], res_doors["core_or_block_net_hit"][1, 0]) == (1.0, 1.0)
    assert (res_doors["direct_net_hit"][2, 0], res_doors["core_or_block_net_hit"][2, 0]) == (0.0, 0.0)
    assert (res_doors["direct_net_hit"][3, 1], res_doors["core_or_block_net_hit"][3, 1]) == (0.0, 0.0)
    assert (res_doors["direct_net_hit"][4, 2], res_doors["core_or_block_net_hit"][4, 2]) == (0.0, 0.0)  # 藩城堤单号 -> (0, 0)
    assert (res_doors["direct_net_hit"][5, 2], res_doors["core_or_block_net_hit"][5, 2]) == (0.0, 1.0)  # 藩城堤双号 -> Case 3B (0, +1)
    assert (5, 2) not in res_doors["verified_pos_lift_pairs"]
    assert (res_doors["direct_net_hit"][6, 3], res_doors["core_or_block_net_hit"][6, 3]) == (0.0, 1.0)  # 裸路名 华夏路 -> (0, +1)
    assert (res_doors["direct_net_hit"][7, 4], res_doors["core_or_block_net_hit"][7, 4]) == (0.0, 1.0)  # 跨路连接 -> (0, +1)

    # 4. Dual-caliber Vanke 5th Garden + Houde anti-reverse-inference + Pingshan directional exclusion guard
    map_scope = "万科第五园小区（万科第五园一期、二期、三期、五期、六期、七期（璞悦山）、八期、九期（嘉悦山）、太阳雨家园）；\r\n万科第五园四期不属于招生范围。"
    ind_scope = "五园社区(除万科第五园四期外)"
    wuhe_scope = "含万科第五园四期"
    res_vk_full = compile_district_scoped_naming_priors(
        site_own_names_list=[["万科第五园二期"], ["万科第五园五期"], ["万科第五园六期"], ["万科第五园四期"]],
        site_fallback_groups=[None] * 4,
        site_block_lists=[["坂田"]] * 4,
        school_raw_clause_lists=[[map_scope, ind_scope], [wuhe_scope]],
        same_admin=np.ones((4, 2), dtype=np.float32),
    )
    for qi_v in (0, 1, 2):
        assert (res_vk_full["direct_net_hit"][qi_v, 0], res_vk_full["core_or_block_net_hit"][qi_v, 0]) == (1.0, 1.0)
        assert (qi_v, 0) in res_vk_full["verified_pos_lift_pairs"]
        assert (res_vk_full["direct_net_hit"][qi_v, 1], res_vk_full["core_or_block_net_hit"][qi_v, 1]) == (0.0, 0.0)
    assert (res_vk_full["direct_net_hit"][3, 0], res_vk_full["core_or_block_net_hit"][3, 0]) == (-1.0, -1.0)

    res_vk_ind = compile_district_scoped_naming_priors(
        site_own_names_list=[["万科第五园二期"], ["万科第五园五期"], ["万科第五园六期"], ["万科第五园二期"]],
        site_fallback_groups=[None] * 4,
        site_block_lists=[["坂田"], ["坂田"], ["坂田"], ["五园社区"]],
        school_raw_clause_lists=[[ind_scope]],
        same_admin=np.ones((4, 1), dtype=np.float32),
    )
    for qi_v in (0, 1, 2):
        assert (res_vk_ind["direct_net_hit"][qi_v, 0], res_vk_ind["core_or_block_net_hit"][qi_v, 0]) == (0.0, 0.0)
    assert (res_vk_ind["direct_net_hit"][3, 0], res_vk_ind["core_or_block_net_hit"][3, 0]) == (0.0, 1.0)

    res_hd_ps = compile_district_scoped_naming_priors(
        site_own_names_list=[["颐安都会中央一期"], ["颐安都会中央二期"], ["颐安都会中央四期"], ["沙湖新村"]],
        site_fallback_groups=[None] * 4,
        site_block_lists=[["龙城"], ["龙城"], ["龙城"], ["沙湖"]],
        school_raw_clause_lists=[
            ["荷坳社区（不含颐安都会中央三期）"],
            ["汤坑社区，沙湖社区（不含沙湖社区坪盐通道以东、业通路（规划路）以北片区）"],
        ],
        same_admin=np.ones((4, 2), dtype=np.float32),
    )
    for qi_h in (0, 1, 2):
        assert res_hd_ps["direct_net_hit"][qi_h, 0] <= 0.0 and res_hd_ps["core_or_block_net_hit"][qi_h, 0] <= 0.0
    assert res_hd_ps["verified_neg_exc_pairs"] == []  # Pingshan directional exclusion never triggers whole-school exc

    # 5. Dual-entry empty-list `verified_pos_lift_pairs=[]` + Case 3A (`col 21 = +1`) lifts 0 schools;
    #    3-school cross-clause bounded geometry (`verified_clause_cov_pairs`) restores candidate;
    #    only-1-remaining guard prevents over-exclusion; `.npz` save/reload roundtrip preserves exact `exc_sets`.
    pts_toy = shapely.points(np.array([[50.0, 50.0], [50.0, 50.0]], dtype=np.float64))
    geoms_toy = {
        "甲路": shapely.LineString([(0.0, -200.0), (0.0, 200.0)]),
        "乙路": shapely.LineString([(100.0, -200.0), (100.0, 200.0)]),
        "丙路": shapely.LineString([(-200.0, 0.0), (200.0, 0.0)]),
        "丁路": shapely.LineString([(-200.0, 100.0), (200.0, 100.0)]),
    }
    res_cross = compile_district_scoped_naming_priors(
        site_own_names_list=[["测试花园"], ["独享花园"]],
        site_fallback_groups=[None, None],
        site_block_lists=[[], []],
        school_raw_clause_lists=[
            ["无名片区"],
            ["无名片区"],
            [
                "甲路以东，乙路以西，丙路以北，丁路以南合围区域；某片区（不含测试花园）",
                "独享花园（一、二期）",
            ],
        ],
        same_admin=np.ones((2, 3), dtype=np.float32),
        pts_geom=pts_toy,
        named_geoms=geoms_toy,
        s_admin_in_dist=np.array([True, True, True]),
    )
    # q=0 (`测试花园`): Clause 2 has `不含测试花园`, Clause 1 is 4-wall bounded `+1` -> `(0, 0)` + `verified_clause_cov_pairs`
    assert (res_cross["direct_net_hit"][0, 2], res_cross["core_or_block_net_hit"][0, 2]) == (0.0, 0.0)
    assert (0, 2) in res_cross["verified_clause_cov_pairs"]
    assert (0, 2) not in res_cross["verified_neg_exc_pairs"]
    # q=1 (`独享花园`): Case 3A (`col 21 = +1, col 22 = +1`), NOT in `verified_pos_lift_pairs`
    assert (res_cross["direct_net_hit"][1, 2], res_cross["core_or_block_net_hit"][1, 2]) == (1.0, 1.0)
    assert res_cross["verified_pos_lift_pairs"] == []

    toy_pack = {
        "district": "测试区",
        "school_ids": ["测试区:s:0", "测试区:s:1", "测试区:s:2"],
        "exc_sets": [frozenset({2}), frozenset({2})],
        "inc_sets": [frozenset(), frozenset()],
        "rule_records": [
            {"rule_known": False, "rule_school_ids": [], "complete_proved": False},
            {"rule_known": False, "rule_school_ids": [], "complete_proved": False},
        ],
        "site_edges_list": [[], []],
        "dist_qs": np.full((2, 3), 300.0, dtype=np.float64),
        "valid_camp": np.array([True, True, True]),
        "ok_votes": np.zeros((2, 3), dtype=np.float64),
        "pol_mat": np.zeros((2, 3, 6), dtype=np.float32),
    }
    gp_toy = np.zeros((2, 3, 24), dtype=np.float32)
    gp_toy[:, :, 9] = 1.0
    gp_toy[0, 2, 13] = 1.0
    gp_toy[:, :, 21] = res_cross["direct_net_hit"]
    gp_toy[:, :, 22] = res_cross["core_or_block_net_hit"]

    # Both entrypoints lift 0 schools when `verified_pos_lift_pairs=[]` (even though `gp_toy[1, 2, 21] == +1.0`!)
    rec_only = reconcile_public_named_exclusions(
        toy_pack, gp_toy[:, :, 21], same_admin_mat=gp_toy[:, :, 9], verified_pos_lift_pairs=[]
    )
    assert rec_only["reconciled_named_exclusions_count"] == 0
    assert 2 in rec_only["exc_sets"][1]

    strat = stratify_public_exclusions(
        toy_pack,
        gp_toy,
        verified_pos_lift_pairs=[],
        verified_neg_exc_pairs=res_cross["verified_neg_exc_pairs"],
        verified_clause_cov_pairs=res_cross["verified_clause_cov_pairs"],
    )
    assert strat["reconciled_named_exclusions_count"] == 0
    assert 2 not in strat["exc_sets"][0]  # q=0 softened via `verified_clause_cov_pairs`!

    # Guard: never add whole-school exclusion when excluding would leave only 1 candidate school
    one_left_pack = {
        "district": "测试区",
        "school_ids": ["测试区:s:0", "测试区:s:1", "测试区:s:2"],
        "exc_sets": [frozenset({0})],  # only s1 and s2 remain; excluding s2 would leave only 1!
        "inc_sets": [frozenset()],
        "rule_records": [{"rule_known": False, "rule_school_ids": [], "complete_proved": False}],
        "site_edges_list": [[]],
    }
    rec_guard = reconcile_public_named_exclusions(
        one_left_pack,
        np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
        same_admin_mat=np.ones((1, 3), dtype=np.float32),
        verified_pos_lift_pairs=[],
        verified_neg_exc_pairs=[(0, 2)],
    )
    assert 2 not in rec_guard["exc_sets"][0]

    # `.npz` bundle cache save/reload roundtrip preserves exact `exc_sets` & `elig_s`
    fake_bundles = {
        "测试区": {
            "district": "测试区",
            "geo_prior24": gp_toy,
            "geotopo14_clean": np.zeros((2, 3, 14), dtype=np.float32),
            "elig_s": np.array([[True, True, False], [True, True, False]], dtype=bool),
            "m_reach": np.zeros(2, dtype=np.float32),
            "n_anc_eff": np.ones(3, dtype=np.float32),
            "cozone_pairs": [],
            "verified_pos_lift_pairs": [],
            "verified_neg_exc_pairs": [],
            "verified_clause_cov_pairs": [(0, 2)],
            "ref_col_meta": {"censor_std_cols": [], "censor_std_baselines": [], "shrink_std_cols": [], "shrink_std_baselines": [], "af_zero_cols": [], "af_zero_baselines": [], "af_part_cols": [], "rel_ok_cols": [], "rel_censor_pairs": []},
            "vocab_size": 0,
            "n_polygons": 0,
        }
    }
    shas = save_pace_city_bundles_cache(fake_bundles, tmp_path)
    reloaded_bundles = load_pace_city_bundles_cache(["测试区"], tmp_path, expected_shas=shas)
    assert reloaded_bundles["测试区"]["verified_pos_lift_pairs"] == []
    assert reloaded_bundles["测试区"]["verified_clause_cov_pairs"] == [(0, 2)]
    pk_a = {"测试区": dict(toy_pack)}
    pk_b = {"测试区": dict(toy_pack)}
    attach_public_cozone_to_packs(pk_a, fake_bundles)
    attach_public_cozone_to_packs(pk_b, reloaded_bundles)
    assert pk_a["测试区"]["exc_sets"] == pk_b["测试区"]["exc_sets"]
    assert bool(reloaded_bundles["测试区"]["elig_s"][0, 2]) is True

    # 6. Full 8-district live public-data contract verification:
    #    - All 8 districts' two naming columns strictly in `{-1.0, 0.0, 1.0}`
    #    - Kaifu: `万科城二期B区`, `育德小学` clause 3 (`德邦新村`/`邮电宿舍` vs `车站北路316号`/`制药厂宿舍`), `汽电宿舍`, `居民点宿舍`, `人造板厂宿舍`
    #    - Tianxin / Furong: `湘江雅颂居`, `中交中央公园`, `鑫科明珠`
    #    - Longgang: `万科第五园二/五/六期` (only `五期` originally in `exc_sets`, lifted; `二/六期` already eligible)
    reg = load_registry()
    cats = load_public_catalogs(REPO_ROOT)
    compiled_bundles_all: dict[str, dict] = {}
    packs_orig_all: dict[str, dict] = {}
    packs_rec_all: dict[str, dict] = {}

    from multisource_zoning.pace_zone import _build_enriched_school_policy_texts
    from multisource_zoning.policy_clause_parser import canonicalize_zh_numerals
    from multisource_zoning.policy_road_resolver import load_raw_osm_aliases
    from multisource_zoning.spatial_barrier import VALID_DIVIDER_SUFFIX, recover_exact_campus_xy_from_pack

    for vcfg in reg["views"]:
        ck = str(vcfg["city_key"])
        czh = str(vcfg["city_name_zh"])
        dists = [str(d) for d in vcfg["districts"]]
        raw_city = REPO_ROOT / "data" / ck / "raw"
        with open(raw_city / "map" / "osm_lines.pkl", "rb") as f_osm:
            ways_city = pickle.load(f_osm)
        alias_map = load_raw_osm_aliases(raw_city / "map" / "roads_osm.json")
        city_wtree = shapely.STRtree([shapely.LineString(w["xy"]) for w in ways_city])

        brand_corpus: list[str] = []
        for (dk, _), srow in cats["sites_csv"].items():
            if dk in dists and srow.get("name"):
                brand_corpus.append(str(srow["name"]))
        for sid_c, srow in cats["schools_csv"].items():
            if srow.get("district") in dists:
                for pr in cats["policy_csv"].get(sid_c, ()):
                    if pr.get("text"):
                        brand_corpus.append(str(pr["text"]))
        for d_nm in dists:
            for fn, ks in (("sites.json", ("name", "building_name")), ("buildings.json", ("building_name", "building_name_original"))):
                for rec in read_json(raw_city / d_nm / fn):
                    for k in ks:
                        if rec.get(k):
                            brand_corpus.append(str(rec[k]))
            pdoc = read_json(raw_city / d_nm / "policy.json")
            prows = pdoc.get("schools", []) if isinstance(pdoc, dict) else pdoc
            for rec in prows:
                for k in ("policy_text", "scope_transcribed", "named_list_text", "map_scope_text"):
                    if rec.get(k):
                        brand_corpus.append(str(rec[k]))
                for it in rec.get("independent_texts") or ():
                    if isinstance(it, dict) and it.get("scope_text"):
                        brand_corpus.append(str(it["scope_text"]))

        comp_v = load_compiled_city_view(vcfg, reg)
        for d_nm in dists:
            pk_d = comp_v["u_hard_g1"][d_nm]
            packs_orig_all[d_nm] = dict(pk_d, exc_sets=list(pk_d["exc_sets"]))
            packs_rec_all[d_nm] = dict(pk_d, exc_sets=list(pk_d["exc_sets"]))

            xy = np.asarray(pk_d["coords"], dtype=np.float64)
            nq, ns = len(xy), len(pk_d["school_ids"])
            school_ids = [str(s) for s in pk_d["school_ids"]]
            site_ids = [str(s) for s in pk_d["site_ids"]]
            camp_xy = recover_exact_campus_xy_from_pack(pk_d)
            valid_c = np.asarray(pk_d["valid_camp"], dtype=bool)
            q_admin = np.array([str(cats["sites_csv"][(d_nm, sid)]["administrative_district"]) if (d_nm, sid) in cats["sites_csv"] else d_nm for sid in site_ids], dtype=object)
            s_admin = np.array([str(cats["schools_csv"][sid]["district"]) if sid in cats["schools_csv"] else d_nm for sid in school_ids], dtype=object)
            same_admin = (q_admin[:, None] == s_admin[None, :]).astype(np.float32)

            b_min, b_max = xy.min(axis=0) - 3500.0, xy.max(axis=0) + 3500.0
            w_idxs = np.unique(city_wtree.query(shapely.box(b_min[0], b_min[1], b_max[0], b_max[1]), predicate="intersects"))
            ways_d = [ways_city[int(i)] for i in w_idxs]
            by_rn: dict[str, list] = {}
            for w in ways_d:
                if not bool(w.get("tunnel", False)):
                    nm_w = str(w.get("name") or "").strip()
                    if len(nm_w) >= 2 and nm_w.endswith(VALID_DIVIDER_SUFFIX) and nm_w not in {"街道", "道路", "路线"}:
                        by_rn.setdefault(nm_w, []).append(shapely.LineString(w["xy"]))
            named_geoms_d = {k: (shapely.unary_union(v) if len(v) > 1 else v[0]) for k, v in by_rn.items()}

            s_raw_clauses: list[list[str]] = []
            _build_enriched_school_policy_texts(
                REPO_ROOT, ck, d_nm, school_ids, cats["schools_csv"], cats["policy_csv"], out_raw_clauses=s_raw_clauses
            )

            raw_sites = {str(r["site_id"]): r for r in read_json(raw_city / d_nm / "sites.json")}
            raw_blds = read_json(raw_city / d_nm / "buildings.json")
            bld_by_id = {str(b["building_id"]): b for b in raw_blds if b.get("building_id")}
            bld_by_cgrp: dict[str, list] = {}
            bld_by_name: dict[str, list] = {}
            for b in raw_blds:
                if b.get("coordinate_group_id"):
                    bld_by_cgrp.setdefault(str(b["coordinate_group_id"]), []).append(b)
                if b.get("building_name"):
                    bld_by_name.setdefault(str(b["building_name"]), []).append(b)

            own_lists, fb_grps, blk_lists = [], [], []
            for sid in site_ids:
                sr = raw_sites.get(sid, {})
                own_l, blk_l = [], []
                fb_g = None
                if (d_nm, sid) in cats["sites_csv"] and cats["sites_csv"][(d_nm, sid)].get("name"):
                    own_l.append(canonicalize_zh_numerals(str(cats["sites_csv"][(d_nm, sid)]["name"])))
                for k in ("name", "building_name"):
                    if sr.get(k):
                        own_l.append(canonicalize_zh_numerals(str(sr[k])))
                for k in ("building_names", "coordinate_group_building_names"):
                    for x in sr.get(k) or ():
                        own_l.append(canonicalize_zh_numerals(str(x)))
                gid_s = str(sr.get("group_id") or "")
                if ":project:" in gid_s:
                    fb_g = canonicalize_zh_numerals(gid_s.split(":project:", 1)[1])
                b_recs = []
                if sr.get("building_id") and str(sr["building_id"]) in bld_by_id:
                    b_recs.append(bld_by_id[str(sr["building_id"])])
                for bid in (sr.get("building_ids") or sr.get("coordinate_group_building_ids") or ()):
                    if str(bid) in bld_by_id:
                        b_recs.append(bld_by_id[str(bid)])
                if sr.get("coordinate_group_id") and str(sr["coordinate_group_id"]) in bld_by_cgrp:
                    b_recs.extend(bld_by_cgrp[str(sr["coordinate_group_id"])])
                if not b_recs and sr.get("name") and str(sr["name"]) in bld_by_name:
                    b_recs.extend(bld_by_name[str(sr["name"])])
                for br in b_recs:
                    for bk in ("building_name", "building_name_original"):
                        if br.get(bk):
                            own_l.append(canonicalize_zh_numerals(str(br[bk])))
                    for al in br.get("building_name_aliases") or ():
                        own_l.append(canonicalize_zh_numerals(str(al)))
                    for al_o in br.get("aliases") or ():
                        if isinstance(al_o, dict) and al_o.get("name"):
                            own_l.append(canonicalize_zh_numerals(str(al_o["name"])))
                        elif isinstance(al_o, str):
                            own_l.append(canonicalize_zh_numerals(al_o))
                    for ak in ("source_block", "source_business_area"):
                        if br.get(ak):
                            blk_l.append(canonicalize_zh_numerals(str(br[ak])))
                own_lists.append(own_l)
                fb_grps.append(fb_g)
                blk_lists.append(blk_l)

            d_stops = {czh, f"{czh.rstrip('市')}市", czh.rstrip("市"), d_nm, d_nm.rstrip("区县市"), *dists, *(x.rstrip("区县市") for x in dists)} - {""}
            sc_d = compile_district_scoped_naming_priors(
                own_lists, fb_grps, blk_lists, s_raw_clauses, same_admin,
                public_brand_corpus=brand_corpus,
                dynamic_stops=d_stops,
                pts_geom=shapely.points(xy),
                named_geoms=named_geoms_d,
                ways=ways_d,
                camp_xy=camp_xy,
                valid_c=valid_c,
                s_admin_in_dist=(s_admin == d_nm),
                alias_to_main=alias_map,
                cutoff_m=float(VOID_REF_CUTOFF_EUC_M),
            )
            gp_d = np.zeros((nq, ns, 24), dtype=np.float32)
            gp_d[:, :, 9] = same_admin
            gp_d[:, :, 21] = sc_d["direct_net_hit"]
            gp_d[:, :, 22] = sc_d["core_or_block_net_hit"]
            compiled_bundles_all[d_nm] = {
                "geo_prior24": gp_d,
                "cozone_pairs": [],
                "verified_pos_lift_pairs": sc_d["verified_pos_lift_pairs"],
                "verified_neg_exc_pairs": sc_d["verified_neg_exc_pairs"],
                "verified_clause_cov_pairs": sc_d["verified_clause_cov_pairs"],
            }
        reconcile_packs_with_bundles(packs_rec_all, compiled_bundles_all)

    assert len(compiled_bundles_all) == 8
    for d_nm, bnd_d in compiled_bundles_all.items():
        cols_21_22 = bnd_d["geo_prior24"][:, :, 21:23]
        uniq_v = set(np.unique(cols_21_22).tolist())
        assert uniq_v <= {-1.0, 0.0, 1.0}, f"Non-ternary values in {d_nm}: {uniq_v}"

    def _idx_pair(d_nm: str, site_name: str, school_name_sub: str) -> tuple[int, int]:
        pk_d = packs_orig_all[d_nm]
        q_map = {cats["sites_csv"][(d_nm, str(qid))]["name"]: i for i, qid in enumerate(pk_d["site_ids"]) if (d_nm, str(qid)) in cats["sites_csv"]}
        s_map = [
            i for i, sid in enumerate(pk_d["school_ids"])
            if cats["schools_csv"].get(str(sid), {}).get("district") == d_nm
            and school_name_sub in cats["schools_csv"].get(str(sid), {}).get("name", "")
        ]
        assert site_name in q_map and len(s_map) == 1, f"Lookup failed: {d_nm} {site_name} {school_name_sub} -> {s_map}"
        return q_map[site_name], s_map[0]

    # Kaifu checks
    gp_kf = compiled_bundles_all["开福区"]["geo_prior24"]
    pos_kf = set(compiled_bundles_all["开福区"]["verified_pos_lift_pairs"])
    q_vk2b, s_sanxiao = _idx_pair("开福区", "万科城二期B区", "清水塘第三小学")
    _, s_shijiapo = _idx_pair("开福区", "万科城二期B区", "史家坡")
    assert (float(gp_kf[q_vk2b, s_sanxiao, 21]), float(gp_kf[q_vk2b, s_sanxiao, 22])) == (1.0, 1.0)
    assert (q_vk2b, s_sanxiao) in pos_kf
    assert (float(gp_kf[q_vk2b, s_shijiapo, 21]), float(gp_kf[q_vk2b, s_shijiapo, 22])) == (-1.0, -1.0)
    assert s_shijiapo in packs_rec_all["开福区"]["exc_sets"][q_vk2b]

    # Yude Primary Clause 3: covers `德邦新村` & `邮电宿舍`, NEVER covers `车站北路316号` or `制药厂宿舍`
    q_db, s_yude = _idx_pair("开福区", "德邦新村", "育德小学")
    q_yd, _ = _idx_pair("开福区", "邮电宿舍", "育德小学")
    q_316, _ = _idx_pair("开福区", "车站北路316号", "育德小学")
    q_zy, _ = _idx_pair("开福区", "制药厂宿舍", "育德小学")
    assert (float(gp_kf[q_db, s_yude, 21]), float(gp_kf[q_db, s_yude, 22])) == (1.0, 1.0)
    assert (float(gp_kf[q_yd, s_yude, 21]), float(gp_kf[q_yd, s_yude, 22])) == (1.0, 1.0)
    assert (float(gp_kf[q_316, s_yude, 21]), float(gp_kf[q_316, s_yude, 22])) == (0.0, 0.0)
    assert (q_316, s_yude) not in set(compiled_bundles_all["开福区"]["verified_clause_cov_pairs"])
    assert (float(gp_kf[q_zy, s_yude, 21]), float(gp_kf[q_zy, s_yude, 22])) == (-1.0, -1.0)

    # Guard cases: Case 3A (`(+1, +1)` without lift), `汽电宿舍` (`(0, +1)`), `居民点宿舍` (`(0, 0)`)
    q_rzb, s_bcsy = _idx_pair("开福区", "人造板厂宿舍", "清水塘北辰实验小学")
    assert (float(gp_kf[q_rzb, s_bcsy, 21]), float(gp_kf[q_rzb, s_bcsy, 22])) == (1.0, 1.0)
    assert (q_rzb, s_bcsy) not in pos_kf

    q_qd, s_df1 = _idx_pair("开福区", "汽电宿舍", "东风小学")
    _, s_gq2 = _idx_pair("开福区", "汽电宿舍", "国庆二小")
    assert (float(gp_kf[q_qd, s_df1, 21]), float(gp_kf[q_qd, s_df1, 22])) == (0.0, 1.0)
    assert (float(gp_kf[q_qd, s_gq2, 21]), float(gp_kf[q_qd, s_gq2, 22])) == (0.0, 1.0)

    q_jmd, _ = _idx_pair("开福区", "居民点宿舍", "东风小学")
    assert (float(gp_kf[q_jmd, s_df1, 21]), float(gp_kf[q_jmd, s_df1, 22])) == (0.0, 0.0)

    gp_tx = compiled_bundles_all["天心区"]["geo_prior24"]
    q_xj, s_txsy = _idx_pair("天心区", "湘江雅颂居", "天心区实验小学")
    assert (float(gp_tx[q_xj, s_txsy, 21]), float(gp_tx[q_xj, s_txsy, 22])) == (1.0, 1.0)
    assert (q_xj, s_txsy) not in set(compiled_bundles_all["天心区"]["verified_pos_lift_pairs"])

    gp_fr = compiled_bundles_all["芙蓉区"]["geo_prior24"]
    q_zj, s_lp = _idx_pair("芙蓉区", "中交中央公园", "隆平学校")
    q_xk, s_ycsx = _idx_pair("芙蓉区", "鑫科明珠", "育才双新小学")
    assert (float(gp_fr[q_zj, s_lp, 21]), float(gp_fr[q_zj, s_lp, 22])) == (1.0, 1.0)
    assert (q_zj, s_lp) not in set(compiled_bundles_all["芙蓉区"]["verified_pos_lift_pairs"])
    assert (float(gp_fr[q_xk, s_ycsx, 21]), float(gp_fr[q_xk, s_ycsx, 22])) == (1.0, 1.0)
    assert (q_xk, s_ycsx) not in set(compiled_bundles_all["芙蓉区"]["verified_pos_lift_pairs"])

    # Longgang Vanke 5th Garden real pack verification
    gp_lg = compiled_bundles_all["龙岗区"]["geo_prior24"]
    pos_lg = set(compiled_bundles_all["龙岗区"]["verified_pos_lift_pairs"])
    _, s_wuyuan = _idx_pair("龙岗区", "万科第五园五期", "五园小学")
    _, s_wuhe = _idx_pair("龙岗区", "万科第五园五期", "五和学校")
    for ph_nm, was_in_orig_exc in (("万科第五园二期", False), ("万科第五园五期", True), ("万科第五园六期", False)):
        q_p, _ = _idx_pair("龙岗区", ph_nm, "五园小学")
        assert (s_wuyuan in packs_orig_all["龙岗区"]["exc_sets"][q_p]) is was_in_orig_exc
        assert (float(gp_lg[q_p, s_wuyuan, 21]), float(gp_lg[q_p, s_wuyuan, 22])) == (1.0, 1.0)
        assert (float(gp_lg[q_p, s_wuhe, 21]), float(gp_lg[q_p, s_wuhe, 22])) == (0.0, 0.0)
        assert (q_p, s_wuyuan) in pos_lg
        assert s_wuyuan not in packs_rec_all["龙岗区"]["exc_sets"][q_p]


def test_module3_v10_upgrades_and_edge_cases() -> None:
    """Cover Module-03 regime prior fix, Bron-Kerbosch cliques, L-BFGS-B analytic gradients, OOF calibration & certificates."""
    import gzip
    import pickle
    from multisource_zoning.decoder import (
        ConstrainedExpectedJaccardDecoder,
        LEARNED_ENERGY_FEATURE_NAMES,
        _estimate_full_unknown_regime_and_iw,
        _get_clean_unlocked_conf_view,
        _nominate_clean_candidates,
        _solve_learned_energy_lbfgs,
        calibrate_pace_hard_decoder,
        decode_pace_clean_target,
        prepare_pace_clean_item,
    )
    from multisource_zoning.decoder_constraints import compute_district_pool_regime_prior
    from multisource_zoning.decoder_posterior import _exact_bernoulli_expected_jaccard
    from multisource_zoning.pace_zone import calibrate_pace_g1_decoder
    from multisource_zoning.schemas import DistrictEvidenceIR, FeasibleSpace, ScorerOutput

    # 1. Selection-bias-free regime prior & LEARNED_ENERGY_FEATURE_NAMES[1] == "sz_vec"
    assert LEARNED_ENERGY_FEATURE_NAMES[1] == "sz_vec"
    with gzip.open(REPO_ROOT / "data" / "shenzhen" / "compiled_v13" / "光明区_pack.pkl.gz", "rb") as f:
        pk_gm = pickle.load(f)["u_hard_g1"]
    with gzip.open(REPO_ROOT / "data" / "changsha" / "compiled_v13" / "天心区_pack.pkl.gz", "rb") as f:
        pk_tx = pickle.load(f)["u_hard_g1"]
    with gzip.open(REPO_ROOT / "data" / "changsha" / "compiled_v13" / "雨花区_pack.pkl.gz", "rb") as f:
        pk_yh = pickle.load(f)["u_hard_g1"]
    dp_gm = compute_district_pool_regime_prior(pk_gm, {"pi_src_free_multi": 0.40})
    dp_tx = compute_district_pool_regime_prior(pk_tx, {"pi_src_free_multi": 0.0})
    dp_yh = compute_district_pool_regime_prior(pk_yh, {"pi_src_free_multi": 0.0})
    assert 0.01 <= dp_gm["pi_dist_free_multi"] < 0.25  # Deducts inc_sets[q_u], avoiding named-anchor bias
    assert dp_gm["pi_dist_open_extra"] == dp_gm["pi_dist_free_multi"]
    assert dp_tx["pool_free_multi_units"] == 0 and dp_tx["pi_dist_free_multi"] <= 1e-3
    assert dp_yh["pi_dist_free_multi"] < 0.05

    # 2. Seed-anchored Bron-Kerbosch cliques immune to intruder 4, suppresses tail cliques, + |inc| >= 10 free nomination
    adj8 = np.eye(8, dtype=bool)
    for a in (0, 1, 2, 3):
        for b in (0, 1, 2, 3):
            adj8[a, b] = True
    adj8[0, 4] = adj8[4, 0] = True
    adj8[1, 4] = adj8[4, 1] = True  # Intruder 4 ranked above 2, 3 and adjacent to BOTH 0 and 1!
    adj8[6, 7] = adj8[7, 6] = True  # Tail pair outside top_p={0,1,4,2,3}
    prov_bk = _nominate_clean_candidates([0, 1, 4, 2, 3, 5, 6, 7], set(), set(), [], adj8, (), beam_b=10)
    assert (0, 1, 2, 3) in prov_bk and "cozone_clique" in prov_bk[(0, 1, 2, 3)]
    assert (0, 1, 4) in prov_bk and "cozone_clique" in prov_bk[(0, 1, 4)]
    assert (6, 7) not in prov_bk  # Unanchored tail co-zone pair does not bloat sparse candidate pool

    adj25 = np.ones((25, 25), dtype=bool)
    inc12 = set(range(12))
    prov_inc12 = _nominate_clean_candidates(list(range(25)), inc12, set(), [], adj25, (), beam_b=10)
    assert sum(1 for tags in prov_inc12.values() if "top_b_single" in tags) == 10
    assert sum(1 for tags in prov_inc12.values() if "top_b_pair" in tags) == 10  # C(5, 2) = 10

    # 3. Partial-censoring projection & max-entropy uniform censoring prior (`log_ref == 0` when `nu_q == 0`)
    q_unk_gm = next(
        int(q) for q in pk_gm["target_candidate_queries"]
        if not pk_gm["rule_records"][int(q)]["rule_known"]
    )
    lg_gm = np.linspace(2.0, -3.0, len(pk_gm["school_ids"]), dtype=np.float32)
    pk_void = dict(pk_gm)
    pk_void["unit_weights_all"] = np.zeros_like(pk_gm["unit_weights_all"])
    pk_void["unit_weights_by_k"] = {}
    pk_void["_nb_cache"] = {}
    it_void = prepare_pace_clean_item(pk_void, lg_gm, q_unk_gm, dp_gm)
    assert np.allclose(it_void["phi"][:, 7], 0.0)  # Zero phantom bonus in void (`nu_q == 0`)
    it_gm = prepare_pace_clean_item(pk_gm, lg_gm, q_unk_gm, dp_gm)
    for ci in range(len(it_gm["cand_list"])):
        if float(it_gm["any_uncov"][ci]) == 0.0 and float(it_gm["hw_exact"][ci]) == 0.0:
            assert abs(float(it_gm["phi"][ci, 7])) < 1e-12  # Covered 0-vote candidate gets exact 0.0

    # Check finite-difference vs analytic gradient inside _solve_learned_energy_lbfgs formula
    rng = np.random.default_rng(42)
    phi_s = rng.normal(0.0, 1.0, (4, 6, 8))
    jcc_s = np.eye(6)[None, :, :].repeat(4, axis=0)
    jg_s = np.zeros((4, 6))
    jg_s[:, 0] = 1.0
    qt_s = jg_s.copy()
    recs_s = [(phi_s[i], jcc_s[i], jg_s[i], qt_s[i], 1.0) for i in range(4)]
    w_fit = _solve_learned_energy_lbfgs(recs_s, 0.2, l2_reg=0.10, w_sn_emp=0.3, allow_neighbor_ref=True)
    assert w_fit.shape == (8,) and np.all(np.isfinite(w_fit))

    # 4. Unlocked conf view strips rule schools from inc_sets; non-rule single-cand conf < 1.0; exclusion 0.0 exactness
    unlocked_yh = _get_clean_unlocked_conf_view(pk_yh)
    by_s_yh = {s: i for i, s in enumerate(pk_yh["school_ids"])}
    q_rk_yh = next(
        int(q) for q in pk_yh["target_candidate_queries"]
        if pk_yh["rule_records"][int(q)]["rule_known"] and pk_yh["rule_records"][int(q)]["rule_school_ids"]
    )
    ks_yh = {by_s_yh[s] for s in pk_yh["rule_records"][q_rk_yh]["rule_school_ids"]}
    assert not (ks_yh & set(unlocked_yh["inc_sets"][q_rk_yh]))

    p_200 = np.zeros(200, dtype=np.float64)
    p_200[0] = 0.80
    p_200[1] = 0.20
    p_2 = np.array([0.80, 0.20], dtype=np.float64)
    assert abs(_exact_bernoulli_expected_jaccard([0], p_200) - _exact_bernoulli_expected_jaccard([0], p_2)) < 1e-12

    # Non-rule degenerate single-candidate query returns marginal EJ < 1.0 instead of hard 1.0
    pk_deg = dict(pk_yh)
    n_s_yh = len(pk_yh["school_ids"])
    q_deg = next(
        int(q) for q in pk_yh["target_candidate_queries"]
        if not pk_yh["rule_records"][int(q)]["rule_known"]
    )
    exc_deg = list(pk_yh["exc_sets"])
    avail_keep = next(i for i in range(n_s_yh) if i not in exc_deg[q_deg])
    exc_deg[q_deg] = frozenset(i for i in range(n_s_yh) if i != avail_keep)
    pk_deg["exc_sets"] = exc_deg
    cal_deg = {
        "decoder_version": "v9_learned_energy",
        "beam_b": 10,
        "ref_k": 16,
        "learned_weights": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "base_cfg": {"tau_lik": 1.0, "eta_thresh": 0.0, "rho_excl": 1.0, "kappa_card": 1.0, "p_rule_src": 0.95},
        "disc_cfg": ("LearnedEnergy", 0.0, 0.0, 0.0),
        "target_pool_regime": {"pi_dist_free_multi": 0.0001, "pi_dist_open_extra": 0.0001},
    }
    lg_deg = np.zeros((1, n_s_yh), dtype=np.float32)  # sigmoid(0) = 0.5
    preds_d, _, confs_d = decode_pace_clean_target(pk_deg, cal_deg, np.array([q_deg]), lg_deg, return_confidences=True)
    assert preds_d == [[pk_yh["school_ids"][avail_keep]]]
    assert 0.0 < confs_d[0] < 1.0

    # 5. ConstrainedExpectedJaccardDecoder empty-cands fallback picks highest probability (not lowest) + calibrate_pace_g1_decoder OOF
    ir_fb = DistrictEvidenceIR(
        district_id="D_fb",
        site_ids=["q0"],
        school_ids=["S0", "S1", "S2"],
        groups=np.array(["g0"]),
        coords=np.array([[0.0, 0.0]], dtype=np.float32),
        school_coords=np.zeros((3, 2), dtype=np.float32),
        pair_features=np.zeros((1, 3, 4), dtype=np.float32),
        feasible_spaces=[FeasibleSpace(exclude=(0,))],
        adj_cozoning=np.eye(3, dtype=bool),
        ref_coords=np.zeros((0, 2), dtype=np.float32),
        ref_labels=np.zeros((0, 3), dtype=np.float32),
        ref_groups=np.array([], dtype=object),
        ref_weights=np.zeros(0, dtype=np.float32),
        ok_votes=np.zeros((1, 3), dtype=np.float32),
        local_ref_k=np.ones(1, dtype=np.float32),
        unit_weights=np.zeros((1, 0), dtype=np.float32),
    )
    dec_fb = ConstrainedExpectedJaccardDecoder()
    dec_fb._score_open_menu_ir = lambda d, q, prob_q, pi_dist, **kw: ([], np.zeros(0), np.zeros((0, 0)), np.asarray(prob_q, dtype=np.float64))  # type: ignore[method-assign]
    res_fb = dec_fb.decode(ir_fb, ScorerOutput(logits=np.zeros((1, 3), dtype=np.float32), probs=np.array([[0.9, 0.1, 0.85]], dtype=np.float32), scorer_name="t"))
    assert res_fb.predicted_school_ids == [["S2"]]

    # End-to-end synthetic calibration check for calibrate_pace_g1_decoder (with oof_lg and oof_lg=None)
    srcs_syn = ["S_A", "S_B", "S_C"]
    ph_syn: dict[str, dict] = {}
    sup_syn: dict[str, dict] = {}
    psi_syn: dict[str, np.ndarray] = {}
    va_lg_syn: dict[str, np.ndarray] = {}
    oof_lg_syn: dict[str, np.ndarray] = {}
    for idx_d, d_id in enumerate([*srcs_syn, "T_D"]):
        pk_s = dict(pk_yh)
        pk_s["district"] = d_id
        nq_s = 12
        ns_s = len(pk_yh["school_ids"])
        pk_s["coords"] = pk_yh["coords"][:nq_s]
        pk_s["groups"] = np.array([f"g{i // 2}" for i in range(nq_s)], dtype=object)
        pk_s["rule_records"] = [{"rule_known": False, "rule_school_ids": []} for _ in range(nq_s)]
        pk_s["inc_sets"] = [frozenset() for _ in range(nq_s)]
        pk_s["exc_sets"] = [frozenset(range(4, ns_s)) for _ in range(nq_s)]
        pk_s["site_edges_list"] = [[] for _ in range(nq_s)]
        pk_s["pol_mat"] = np.zeros((nq_s, ns_s, 4), dtype=np.float32)
        pk_s["ok_votes"] = np.zeros((nq_s, ns_s), dtype=np.float32)
        pk_s["unb_pos"] = np.zeros((nq_s, ns_s), dtype=np.float32)
        pk_s["local_ref_k"] = np.ones(nq_s, dtype=np.float32)
        pk_s["unit_xy"] = np.zeros((0, 2), dtype=np.float32)
        pk_s["unit_grp"] = np.array([], dtype=object)
        pk_s["unit_mat"] = np.zeros((0, ns_s), dtype=np.float32)
        pk_s.pop("pool_unit_mat", None)
        pk_s.pop("pool_unit_u0", None)
        pk_s["unit_weights_all"] = np.zeros((nq_s, 0), dtype=np.float32)
        pk_s["unit_weights_by_k"] = {}
        pk_s["policy_cnf"] = None
        pk_s["site_obs_facts"] = None
        ph_syn[d_id] = pk_s
        psi_syn[d_id] = np.full(nq_s, 0.5, dtype=np.float32)
        if d_id in srcs_syn:
            lbl_s = np.zeros((nq_s, ns_s), dtype=np.float32)
            for qi in range(nq_s):
                lbl_s[qi, qi % 3] = 1.0
            tr_i = np.arange(0, 8, dtype=int)
            va_i = np.arange(8, 12, dtype=int)
            lg_full = np.full((nq_s, ns_s), -3.0, dtype=np.float32)
            for qi in range(nq_s):
                lg_full[qi, qi % 3] = 3.5 + 0.1 * idx_d
            sup_syn[d_id] = {"labels": lbl_s, "tr_idx": tr_i, "va_idx": va_i}
            va_lg_syn[d_id] = lg_full[va_i]
            oof_lg_syn[d_id] = lg_full

    _, iw_zero_shift = _estimate_full_unknown_regime_and_iw(
        {sd: ph_syn[sd] for sd in srcs_syn}, sup_syn, srcs_syn
    )
    assert iw_zero_shift == (1.0, 1.0)
    _, cal_va = calibrate_pace_g1_decoder(
        ph_syn, psi_syn, sup_syn, srcs_syn, "T_D", va_lg_syn, {sd: None for sd in srcs_syn}
    )
    _, cal_oof = calibrate_pace_g1_decoder(
        ph_syn, psi_syn, sup_syn, srcs_syn, "T_D", va_lg_syn, {sd: None for sd in srcs_syn}, oof_lg=oof_lg_syn
    )
    assert cal_va["source_val_metrics"]["groups"] == 6
    assert cal_oof["source_val_metrics"]["groups"] == 18  # full 100% OOF source groups (3 districts x 6 groups)
    assert cal_oof["source_val_metrics"]["jaccard"] > 0.99


def test_pure_single_tree_scorer_handoff_and_stage_contracts(tmp_path) -> None:
    """Verify Pure Single-Tree (`sync_geo` only, zero `af_geo`, zero `tau0` gate) across scorer, handoff, and Stage-1/2."""
    from multisource_zoning.audit_guard import load_registry
    from multisource_zoning.pace_zone import calibrate_pace_scorer_on_sources
    from multisource_zoning.pipeline import PACEZoneScorer
    from multisource_zoning.schemas import DistrictEvidenceIR, FeasibleSpace
    import scripts.run_pace_zone_stage1 as s1
    import scripts.run_pace_zone_stage2 as s2

    # 1. Stage-1 / Stage-2 contracts enforce 1 branch (`sync_geo`), 24 boosters on SZ+CS, zero `Abl_NoSyncRef`
    reg = load_registry()
    assert s1.BRANCH_NAMES == ("sync_geo",)
    assert s1.expected_ubj_booster_count(reg) == 24
    assert s2._expected_ubj_count(reg) == 24
    assert "Abl_NoSyncRef" not in s2.ABLATION_ARMS

    # 2. `calibrate_pace_scorer_on_sources` in Pure Single-Tree mode (zero `af_geo`, zero `tau0`/`tau_s`/`beta_geo`)
    packs_h = {
        "S0": {"coords": np.zeros((10, 2), dtype=np.float32)},
        "T0": {"coords": np.zeros((4, 2), dtype=np.float32)},
    }
    bundles = {"S0": {}, "T0": {}}
    src_sup = {"S0": {"tr_idx": np.arange(0, 7), "va_idx": np.arange(7, 10)}}
    lg_s0 = np.linspace(-2.0, 2.0, 30, dtype=np.float32).reshape(10, 3)
    lg_t0 = np.linspace(-1.0, 1.5, 12, dtype=np.float32).reshape(4, 3)
    oof_s0 = lg_s0 * 0.9
    res_geo = {"full_lg": {"S0": lg_s0, "T0": lg_t0}, "va_lg": {"S0": lg_s0[7:10]}}
    m2 = calibrate_pace_scorer_on_sources(
        ["S0"], "T0", np.array([1, 3]), packs_h, bundles, src_sup, res_geo, oof_margins={"oof_geo": {"S0": oof_s0}}
    )
    assert m2["architecture"] == "pure_single_tree_sync_geo"
    assert "tau0" not in m2 and "tau_s" not in m2 and "beta_geo" not in m2
    assert m2["alpha_prop"] == 0.0 and m2["tgt_at"] is None
    np.testing.assert_allclose(m2["va_lg"]["S0"], lg_s0[7:10])
    np.testing.assert_allclose(m2["oof_lg"]["S0"], oof_s0)
    np.testing.assert_allclose(m2["tgt_lg"], lg_t0[[1, 3]])

    # 3. `PACEZoneScorer` trains, saves, and reloads ONLY `pace_sync_seed*.ubj` (zero `af` boosters, zero `tau0`)
    rng = np.random.default_rng(20261207)
    n_q, n_s, d_f = 20, 4, 12
    pf = rng.normal(0.0, 1.0, size=(n_q, n_s, d_f)).astype(np.float32)
    pf[:, :, 10] = 0.0
    pf[:, :, 11] = 0.0
    lbl = np.zeros((n_q, n_s), dtype=np.float32)
    for qi in range(n_q):
        w = qi % n_s
        lbl[qi, w] = 1.0
        pf[qi, w, 0] += 2.5
        pf[qi, w, 7] += 1.5

    def _mk_ir(did: str, with_labels: bool) -> DistrictEvidenceIR:
        return DistrictEvidenceIR(
            district_id=did,
            site_ids=[f"{did}_q{i}" for i in range(n_q)],
            school_ids=[f"S{s}" for s in range(n_s)],
            groups=np.array([f"{did}_g{i // 2}" for i in range(n_q)], dtype=object),
            coords=rng.uniform(0.0, 1000.0, size=(n_q, 2)).astype(np.float32),
            school_coords=rng.uniform(0.0, 1000.0, size=(n_s, 2)).astype(np.float32),
            pair_features=pf.copy(),
            feasible_spaces=[FeasibleSpace(include=frozenset(), exclude=frozenset()) for _ in range(n_q)],
            adj_cozoning=np.zeros((n_s, n_s), dtype=np.float32),
            ref_coords=np.zeros((0, 2), dtype=np.float32),
            ref_labels=np.zeros((0, n_s), dtype=np.float32),
            ref_groups=np.array([], dtype=object),
            ref_weights=np.zeros((0,), dtype=np.float32),
            ok_votes=np.zeros((n_q, n_s), dtype=np.float32),
            local_ref_k=np.ones((n_q,), dtype=np.float32),
            unit_weights=np.zeros((n_q, 0), dtype=np.float32),
            labels=lbl.copy() if with_labels else None,
        )

    scorer = PACEZoneScorer(seeds=(2026112201, 2026112202), num_boost_round=20, nthread=2)
    src_ir = _mk_ir("SRC", with_labels=True)
    tgt_ir = _mk_ir("TGT", with_labels=False)
    scorer.fit([src_ir])
    out_before = scorer.predict(tgt_ir)
    meta = scorer.save(tmp_path / "single_tree_ckpt")
    assert meta["architecture"] == "pure_single_tree_sync_geo"
    assert "tau0" not in meta and "tau_s" not in meta
    saved_ubjs = sorted(p.name for p in (tmp_path / "single_tree_ckpt").glob("*.ubj"))
    assert saved_ubjs == ["pace_sync_seed2026112201.ubj", "pace_sync_seed2026112202.ubj"]

    reloaded = PACEZoneScorer(nthread=2).load(tmp_path / "single_tree_ckpt", probe_district=tgt_ir)
    out_after = reloaded.predict(tgt_ir)
    np.testing.assert_array_equal(out_before.logits, out_after.logits)


def test_module3_city_pool_selection_bias_and_conditional_soft_neg() -> None:
    """Verify Module-3 city-aware anchor-pool selection-bias correction, conditional `soft_neg`, and unfrozen L-BFGS-B."""
    from multisource_zoning.decoder import (
        _estimate_conditional_soft_neg_emp,
        _solve_learned_energy_lbfgs,
        prepare_pace_clean_item,
    )
    from multisource_zoning.decoder_constraints import (
        PI_MULTI_NEUTRAL,
        compute_district_pool_regime_prior,
        compute_source_empirical_regime_stats,
    )

    # 1. Single-school named-anchor pool (`0 / 40` multi-school anchors) vs `20%` true implicit multi-school supervision
    nq, ns = 20, 4
    lbl = np.zeros((nq, ns), dtype=np.float32)
    for q in range(nq):
        lbl[q, 0] = 1.0
        if q < 4:  # 20% multi-school sites
            lbl[q, 1] = 1.0
    pool_single_only = np.zeros((40, ns), dtype=np.float32)
    pool_single_only[:, 0] = 1.0  # Named clauses only name single schools!
    pk_bias = {
        "district": "HZ_Syn",
        "school_ids": [f"S{i}" for i in range(ns)],
        "site_ids": [f"q{i}" for i in range(nq)],
        "groups": np.array([f"g{i}" for i in range(nq)], dtype=object),
        "coords": np.zeros((nq, 2), dtype=np.float32),
        "inc_sets": [frozenset() for _ in range(nq)],
        "exc_sets": [frozenset() for _ in range(nq)],
        "site_edges_list": [[] for _ in range(nq)],
        "rule_records": [{"rule_known": False, "rule_school_ids": []} for _ in range(nq)],
        "adj_explicit": np.eye(ns, dtype=bool),
        "adj_compat": np.eye(ns, dtype=bool),
        "unit_mat": pool_single_only,
        "pool_unit_mat": pool_single_only,
        "pool_unit_u0": np.zeros(40, dtype=int),
        "unit_xy": np.zeros((40, 2), dtype=np.float32),
        "unit_grp": np.array([f"ug{u}" for u in range(40)], dtype=object),
        "unit_weights_all": np.full((nq, 40), 1.0 / 40.0, dtype=np.float32),
        "unit_weights_by_k": {},
        "ok_votes": np.array([[1.0, 0.0, 0.0, 0.0]] * nq, dtype=np.float32),
        "local_ref_k": np.ones(nq, dtype=np.float32),
        "pol_mat": np.zeros((nq, ns, 4), dtype=np.float32),
        "policy_mode": "full_pub",
        "policy_cnf": None,
        "site_obs_facts": None,
    }
    sup_bias = {"D1": {"va_idx": np.arange(nq, dtype=int), "labels": lbl}}
    st_bias = compute_source_empirical_regime_stats({"D1": pk_bias}, sup_bias, ["D1"])
    assert st_bias["pool_underrep"] == 1.0
    assert st_bias["psi_src_implicit_cozoning"] == 1.0
    dp_bias = compute_district_pool_regime_prior(pk_bias, st_bias)
    assert dp_bias["pool_underrep"] == 1.0
    assert abs(dp_bias["pi_dist_free_multi"] - PI_MULTI_NEUTRAL) < 1e-6

    # Without `pool_underrep`, `0 / 40` single-school units pull `pi_dist_free_multi` down as expected
    dp_unbiased = compute_district_pool_regime_prior(pk_bias, {**st_bias, "pool_underrep": 0.0})
    assert dp_unbiased["pi_dist_free_multi"] < 0.06

    # 2. Negative `sh_lk` tempering when `pool_underrep == 1.0` preserves multi-school high logits `[+2.0, +1.5, -3.0, -3.0]`
    lg_pair = np.array([2.0, 1.5, -3.0, -3.0], dtype=np.float32)
    it_bias = prepare_pace_clean_item(pk_bias, lg_pair, 0, dp_bias)
    it_orig = prepare_pace_clean_item(pk_bias, lg_pair, 0, dp_unbiased)
    pair_idx_b = it_bias["cand_list"].index((0, 1))
    pair_idx_o = it_orig["cand_list"].index((0, 1))
    assert float(it_bias["phi"][pair_idx_b, 0]) > float(it_orig["phi"][pair_idx_o, 0]) + 1.0

    # 3. Conditional `soft_neg` estimation is immune to set-size confounding
    rng = np.random.default_rng(20261208)
    lo_null, sn_null, y_null = [], [], []
    lo_real, sn_real, y_real = [], [], []
    for _ in range(80):
        lo_q = rng.normal(0.0, 1.8, size=5)
        sn_q = (rng.uniform(0.0, 1.0, size=5) < 0.4).astype(np.float64)
        if not np.any(sn_q > 0.0):
            sn_q[0] = 1.0
        p_null = 1.0 / (1.0 + np.exp(-lo_q))
        y_q_null = (rng.uniform(0.0, 1.0, size=5) < p_null).astype(np.float64)
        lo_null.append(lo_q)
        sn_null.append(sn_q)
        y_null.append(y_q_null)

        p_real = 1.0 / (1.0 + np.exp(-(lo_q - 1.4 * sn_q)))
        y_q_real = (rng.uniform(0.0, 1.0, size=5) < p_real).astype(np.float64)
        lo_real.append(lo_q)
        sn_real.append(sn_q)
        y_real.append(y_q_real)

    c_null = _estimate_conditional_soft_neg_emp(lo_null, sn_null, y_null)
    c_real = _estimate_conditional_soft_neg_emp(lo_real, sn_real, y_real)
    assert 0.0 <= c_null < 0.25
    assert c_real > 0.60

    # 4. Unfrozen `L-BFGS-B` under `pool_underrep == 1.0`:
    #    (a) learns negative `offset` (`w[1] < 0`, i.e. threshold `eta_thresh > 0`) when 2nd logit `+1.0` is false but `+3.0` is true
    #    (b) unfreezes `w[2]` (`w_excl`) despite huge 10-school prefix variance (`-45.0`)
    phi_s1 = np.array([[2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    phi_s2 = np.array([[2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [5.2, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    jcc2 = np.array([[1.0, 0.5], [0.5, 1.0]], dtype=np.float64)
    recs_off = [
        *[(phi_s1, jcc2, np.array([1.0, 0.5]), np.array([1.0, 0.0]), 1.0) for _ in range(12)],
        *[(phi_s2, jcc2, np.array([0.5, 1.0]), np.array([0.0, 1.0]), 1.0) for _ in range(12)],
    ]
    w_neg_off = _solve_learned_energy_lbfgs(
        recs_off, 0.0, l2_reg=0.03, w_sn_emp=0.0, w_lo_emp=1.0, pool_underrep=1.0, psi_implicit_cozoning=1.0
    )
    assert float(w_neg_off[0]) > 0.5 and float(w_neg_off[1]) < -0.8  # Learned negative size offset (`eta_thresh > 0`) cleanly

    jcc3 = np.array([[1.0, 0.5, 0.33], [0.5, 1.0, 0.67], [0.33, 0.67, 1.0]], dtype=np.float64)
    jg3 = np.array([1.0, 0.5, 0.33], dtype=np.float64)
    qt3 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    phi_e1 = np.array(
        [[2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         [3.5, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         [0.5, 10.0, -45.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    recs_excl = [
        *[(phi_e1, jcc3, jg3, qt3, 1.0) for _ in range(16)],
        *[(phi_s2, jcc2, np.array([0.5, 1.0]), np.array([0.0, 1.0]), 1.0) for _ in range(8)],
    ]
    w_unfrozen_excl = _solve_learned_energy_lbfgs(
        recs_excl, 0.0, l2_reg=0.03, w_sn_emp=0.0, w_lo_emp=1.0, pool_underrep=1.0, psi_implicit_cozoning=1.0
    )
    assert float(w_unfrozen_excl[2]) > 0.5  # Unfrozen from `w_excl_0 = 0.0` despite `-45.0` prefix variance
    assert float(w_unfrozen_excl[7]) == 0.0  # `w_ref` bounded to 0.0 when `pool_underrep == 1.0`


def test_cross_district_overlap_purge_public_only() -> None:
    from multisource_zoning.pace_zone import (
        find_cross_district_overlap_rows,
        purge_cross_district_source_supervision,
    )

    packs_h = {
        "D_SRC": {
            "site_ids": ["s0", "s1", "s2", "s3"],
            "groups": np.array(["estate:dup", "estate:far_same", "estate:close_diff", "estate:ok"], dtype=object),
            "coords": np.array([[0.0, 0.0], [900.0, 0.0], [100.0, 0.0], [2000.0, 0.0]], dtype=np.float64),
        },
        "D_TGT": {
            "site_ids": ["t0", "t1"],
            "groups": np.array(["estate:dup", "estate:far_same"], dtype=object),
            "coords": np.array([[464.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        },
    }
    drop = find_cross_district_overlap_rows(packs_h, "D_SRC", ["D_TGT"], radius_m=650.0)
    assert drop.tolist() == [0]

    orig_lbl = np.ones((4, 3), dtype=np.float32)
    # `tr_idx` maps positions 0->site 1, 1->site 0 (dropped!), 2->site 2; `bnd_pairs` stores positions in `tr_idx`!
    src_sup = {
        "D_SRC": {
            "tr_idx": np.array([1, 0, 2], dtype=np.int64),
            "va_idx": np.array([3], dtype=np.int64),
            "labels": orig_lbl,
            "bnd_pairs": np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int32),
            "scope_mask": np.ones(3, dtype=bool),
        }
    }
    purged, pmap = purge_cross_district_source_supervision(src_sup, packs_h, ["D_TGT"], radius_m=650.0)
    assert pmap == {"D_SRC": ["s0"]}
    assert purged["D_SRC"]["tr_idx"].tolist() == [1, 2]
    assert purged["D_SRC"]["va_idx"].tolist() == [3]
    assert float(purged["D_SRC"]["labels"][0].sum()) == 0.0
    assert float(orig_lbl[0].sum()) == 3.0  # Original array not mutated
    # Old positions (0, 2) -> sites (1, 2) must remap to new positions (0, 1), strictly < len(new_tr_idx) == 2
    assert purged["D_SRC"]["bnd_pairs"].tolist() == [[0, 1]]
    assert int(purged["D_SRC"]["bnd_pairs"].max()) < len(purged["D_SRC"]["tr_idx"])


def test_pyproject_requires_pyproj_and_resume_sha_tracks_raw_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tomllib
    import scripts.run_pace_zone_stage1 as st1

    pyproj_doc = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproj_doc["project"]["dependencies"]
    assert any(str(d).lower().startswith("pyproj") for d in deps), f"Missing pyproj in core dependencies: {deps}"

    # Verify `_view_input_sha` changes when a raw policy file or tabular policy CSV changes
    fake_root = tmp_path / "repo"
    (fake_root / "data" / "tabular_catalog").mkdir(parents=True)
    (fake_root / "data" / "demo" / "compiled_v13").mkdir(parents=True)
    (fake_root / "data" / "demo" / "raw" / "D1").mkdir(parents=True)
    (fake_root / "data" / "demo" / "raw" / "map").mkdir(parents=True)
    ckpt_dir = tmp_path / "ckpt"
    (ckpt_dir / "public_bundles").mkdir(parents=True)
    (ckpt_dir / "public_bundles" / "ref_col_meta.json").write_text("{}", encoding="utf-8")
    (ckpt_dir / "public_bundles" / "D1.npz").write_bytes(b"npz")
    (fake_root / "data" / "tabular_catalog" / "policy.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (fake_root / "data" / "demo" / "compiled_v13" / "D1_pack.pkl.gz").write_bytes(b"pk")
    (fake_root / "data" / "demo" / "compiled_v13" / "D1_neural.npz").write_bytes(b"nu")
    raw_pol = fake_root / "data" / "demo" / "raw" / "D1" / "policy.json"
    raw_pol.write_text('{"clause": "v1"}', encoding="utf-8")
    (fake_root / "data" / "demo" / "raw" / "map" / "osm_lines.pkl").write_bytes(b"osm")

    monkeypatch.setattr(st1, "REPO_ROOT", fake_root)
    vcfg = {"city_key": "demo", "compiled_dir": "data/demo/compiled_v13", "districts": ["D1"]}
    sha1 = st1._view_input_sha(vcfg, ckpt_dir)
    raw_pol.write_text('{"clause": "v2"}', encoding="utf-8")
    sha2 = st1._view_input_sha(vcfg, ckpt_dir)
    assert sha1 != sha2, "_view_input_sha must invalidate resume cache when raw policy changes"


def test_pool_underrep_neighbor_vote_and_pi_free_q_consistency() -> None:
    from multisource_zoning.decoder import prepare_pace_clean_item

    pk = {
        "policy_mode": "full_pub",
        "school_ids": ["S0", "S1", "S2"],
        "groups": np.array(["g0", "g1", "g2"], dtype=object),
        "coords": np.array([[0.0, 0.0], [50.0, 0.0], [60.0, 0.0]], dtype=np.float64),
        "inc_sets": [set(), set(), set()],
        "exc_sets": [set(), set(), set()],
        "site_edges_list": [[], [], []],
        "rule_records": [{"rule_known": False, "rule_school_ids": []} for _ in range(3)],
        "pol_mat": np.zeros((3, 3, 4), dtype=np.float32),
        "adj_explicit": np.ones((3, 3), dtype=bool),
        "adj_compat": np.ones((3, 3), dtype=bool),
        "unit_xy": np.array([[50.0, 0.0], [60.0, 0.0]], dtype=np.float64),
        "unit_mat": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        "unit_grp": np.array(["g1", "g2"], dtype=object),
        "unit_weights_all": np.array([[0.6, 0.4], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        "unit_weights_by_k": {},
        "ok_votes": np.array([[0.6, 0.4, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        "local_ref_k": np.array([1.0, 1.0, 1.0], dtype=np.float64),
        "policy_cnf": None,
        "site_obs_facts": None,
    }
    logits = np.array([1.5, 1.2, -2.0], dtype=np.float64)
    it_u0 = prepare_pace_clean_item(pk, logits, 0, {"pi_dist_free_multi": 0.25, "pool_underrep": 0.0})
    it_u1 = prepare_pace_clean_item(pk, logits, 0, {"pi_dist_free_multi": 0.25, "pool_underrep": 1.0})

    idx_pair_0 = it_u0["cand_list"].index((0, 1))
    idx_pair_1 = it_u1["cand_list"].index((0, 1))
    # Under `pool_underrep == 0.0`, exact-set neighbor match gives 0.0 log_ref to unseen pair (0, 1)
    assert float(it_u0["phi"][idx_pair_0, 7]) == 0.0
    # Under `pool_underrep == 1.0`, Jaccard neighbor overlap gives positive log_ref to (0, 1)
    assert float(it_u1["phi"][idx_pair_1, 7]) > 2.0
    # Under `pool_underrep == 1.0`, biased single-school anchors no longer drag `pi_free_q` below `pi_dist`
    assert float(it_u1["phi"][idx_pair_1, 6]) > float(it_u0["phi"][idx_pair_0, 6])









