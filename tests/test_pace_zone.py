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
    assert it_rk["known"] is True  # policy-known queries follow rule layer directly with zero peephole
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
    assert 0.25 <= float(w_a[0]) <= 1.00 and all(float(x) >= 0.0 for x in w_a[2:])
    w_no_nb = _solve_learned_energy_lbfgs(syn_recs, 0.15, l2_reg=0.10, allow_neighbor_ref=False)
    assert float(w_no_nb[7]) == 0.0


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
    expected_sup_folds = 0 if gate_a["stage1_mode"] == "reload" else 8
    assert gate_a["opened_supervision_folds_checked"] == expected_sup_folds

    ledger = read_json(ledger_p)
    met = ledger["metrics"]
    for scope, arms in met.items():
        expected_groups = int(scope.rsplit("_", 1)[-1].removesuffix("g"))
        assert arms["PACEZone_XGB"]["groups"] == expected_groups, scope
    m_all = met["Pooled_SZ_CS_5807g"]["PACEZone_XGB"]
    assert m_all["groups"] == 5807
    assert m_all["jaccard_pct"] >= 86.00
    assert m_all["exact_full_groups"] >= 4750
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
            assert 0.02 <= float(f_rec["selected_tau0"]) <= 0.50
            assert 0.0 <= float(f_rec["selected_beta_geo"]) <= 1.0
            assert 0.0 <= float(f_rec["selected_tau_s"]) <= 3.50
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
    _, grad_an = _set_nce_and_bce_loss_grad(lg, y, elig, rw)
    eps = 1e-6
    grad_fd = np.zeros_like(lg)
    for r in range(12):
        for c in range(6):
            lp = lg.copy()
            lm = lg.copy()
            lp[r, c] += eps
            lm[r, c] -= eps
            fp, _ = _set_nce_and_bce_loss_grad(lp, y, elig, rw)
            fm, _ = _set_nce_and_bce_loss_grad(lm, y, elig, rw)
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

    oof = {"oof_ref": {"S0": l_ref}, "oof_geo": {"S0": l_geo}, "oof_af": {"S0": l_af}, "oof_hole_ref": {"S0": l_hol}, "oof_hole_geo": {"S0": l_hol}}
    g1 = fit_continuous_context_gate_lbfgs(
        ["S0"], packs_h, bundles, src_sup,
        oof["oof_ref"], oof["oof_geo"], oof["oof_af"], oof["oof_hole_ref"], oof["oof_hole_geo"],
        use_all_sup=True, allow_candidate_gating=True,
    )
    g2 = fit_continuous_context_gate_lbfgs(
        ["S0"], packs_h, bundles, src_sup,
        oof["oof_ref"], oof["oof_geo"], oof["oof_af"], oof["oof_hole_ref"], oof["oof_hole_geo"],
        use_all_sup=True, allow_candidate_gating=True,
    )
    assert g1 == g2
    assert g1["tau_s"] > 0.0

    res_ref = {"full_lg": {"S0": l_ref, "T0": np.zeros((2, 4), dtype=np.float32)}, "va_lg": {"S0": l_ref[12:]}, "va_hole_lg": {"S0": l_hol[12:]}, "va_at": {"S0": np.ones((4, 3), dtype=np.float32)}, "full_at": {"T0": np.ones((2, 3), dtype=np.float32)}}
    res_geo = {"full_lg": {"S0": l_geo, "T0": np.zeros((2, 4), dtype=np.float32)}, "va_lg": {"S0": l_geo[12:]}, "va_hole_lg": {"S0": l_hol[12:]}}
    res_af = {"full_lg": {"S0": l_af, "T0": np.array([[3.0, -2.0, -2.0, -2.0], [-2.0, 2.5, -2.0, -2.0]], dtype=np.float32)}, "va_lg": {"S0": l_af[12:]}}
    m2_q = calibrate_pace_scorer_on_sources(["S0"], "T0", np.array([0, 1]), packs_h, bundles, src_sup, res_ref, res_geo, res_af, allow_candidate_gating=False, oof_margins=oof)
    assert m2_q["tau_s"] == 0.0

    # 4. Verify all 24 sealed `af_geo_seed*.ubj` boosters have strictly 0 splits on anchor & derived columns
    reg = load_registry()
    ckpt_root = REPO_ROOT / "checkpoints" / "pace_zone"
    checked_af = 0
    for vcfg in reg["views"]:
        vid = str(vcfg["view_id"])
        comp_dir = REPO_ROOT / str(vcfg["compiled_dir"])
        first_d = str(vcfg["districts"][0])
        with np.load(comp_dir / f"{first_d}_neural.npz", allow_pickle=False) as zn:
            dh = int(zn["h_self"].shape[-1])
        ref_meta = read_json(ckpt_root / vid / "public_bundles" / "ref_col_meta.json")
        forb_cols = (
            set(int(c) for c in ref_meta["af_zero_cols"])
            | set(int(c) for c in ref_meta["rel_ok_cols"])
            | {int(rc) for rc, _ in ref_meta.get("rel_censor_pairs", ())}
            | {dh + int(c) for c in Z_POS_REF_COLS}
            | {dh + 10 + int(Z_NEG_ZERO_REF_COL)}
        )
        forb_feat_names = {f"f{c}" for c in forb_cols}
        for d in vcfg["districts"]:
            for s in reg["seeds"]:
                ubj_p = ckpt_root / vid / str(d) / f"af_geo_seed{int(s)}.ubj"
                bst = xgb.Booster({"nthread": 1})
                bst.load_model(bytearray(ubj_p.read_bytes()))
                used_feats = set(bst.get_score(importance_type="weight").keys())
                leaked = used_feats & forb_feat_names
                assert not leaked, f"Anchor split leak in {ubj_p}: {sorted(leaked)}"
                checked_af += 1
    assert checked_af == 24


