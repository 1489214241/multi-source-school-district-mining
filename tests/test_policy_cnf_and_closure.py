"""Unit tests for symbolic set closure, `PolicyCNF`, public exclusion reconciliation, and calibrated rule confidence."""
from __future__ import annotations

import gzip
import json
import pickle

import numpy as np

from multisource_zoning import ConstrainedExpectedJaccardDecoder, DistrictEvidenceIR, FeasibleSpace, PolicyCNF, ScorerOutput
from multisource_zoning.audit_guard import REPO_ROOT
from multisource_zoning.decoder import (
    decode_pace_clean_target,
    reconcile_public_named_exclusions,
)
from multisource_zoning.decoder_constraints import (
    REF_KERNEL_SCALE_M,
    complete_rule_known_superset_canonical,
    compute_open_rule_superset_support,
    extract_topk_reference_neighborhood,
    reconcile_packs_with_bundles,
    stratify_public_exclusions,
    verify_manifest_zero_violations,
)
from multisource_zoning.evaluator import SZ_DS, load_verified_sz_gold_map
from multisource_zoning.schemas import close_set_indices, discretionary_extra_schools, sigmoid_np


def test_transitive_closure_and_discretionary_extra() -> None:
    edges = ((0, 1), (1, 2))
    assert close_set_indices({0}, inc=set(), exc=set(), edges=edges) == (0, 1, 2)
    assert close_set_indices({0}, inc={3}, exc={2}, edges=edges) == (0, 1, 3)

    fs = FeasibleSpace(include=(), exclude=(), shared_edges=((0, 1), (1, 0)))
    assert fs.close({0}) == (0, 1)
    assert fs.discretionary_extra({0, 1}) == 0
    assert fs.discretionary_extra({0, 1, 2}) == 2
    fs_inc = FeasibleSpace(include=(0,), exclude=(), shared_edges=((0, 1), (1, 0)))
    assert fs_inc.discretionary_extra({0, 1, 2}) == 1
    assert discretionary_extra_schools({2, 3}, set(), set(), edges=()) == 1


def test_sigmoid_np_stability() -> None:
    arr = np.array([-1000.0, 0.0, 1000.0], dtype=np.float32)
    probs = sigmoid_np(arr)
    assert probs.dtype == np.float32
    assert np.isclose(probs[0], 0.0, atol=1e-6)
    assert np.isclose(probs[1], 0.5, atol=1e-6)
    assert np.isclose(probs[2], 1.0, atol=1e-6)


def test_policy_cnf_exact_satisfiability_and_const_neg_one() -> None:
    schools_spec = {
        "SCH_A": {"base_geography": {"op": "atom", "key": "in_comm_alpha"}},
        "SCH_B": {
            "base_geography": {
                "op": "and",
                "children": [
                    {"op": "atom", "key": "in_comm_alpha"},
                    {"op": "not", "child": {"op": "atom", "key": "east_of_river"}},
                ],
            }
        },
        "SCH_C": {
            "base_geography": {
                "op": "or",
                "children": [
                    {"op": "school_scope", "school_id": "SCH_B"},
                    {"op": "unknown"},
                ],
            }
        },
        "SCH_NEVER": {"base_geography": {"op": "const", "value": -1}},
    }
    cnf = PolicyCNF(schools_spec)

    obs_west = cnf.obs_tuple({"in_comm_alpha": 1, "east_of_river": -1})
    assert not cnf.feasible(obs_west, frozenset())
    assert cnf.feasible(obs_west, frozenset({"SCH_A", "SCH_B", "SCH_C"}))
    assert not cnf.feasible(obs_west, frozenset({"SCH_A"}))
    # const(-1) must force [-v] rather than leaving v unconstrained
    assert not cnf.feasible(obs_west, frozenset({"SCH_A", "SCH_B", "SCH_C", "SCH_NEVER"}))

    obs_east = cnf.obs_tuple({"in_comm_alpha": 1, "east_of_river": 1})
    assert cnf.feasible(obs_east, frozenset({"SCH_A"}))
    assert cnf.feasible(obs_east, frozenset({"SCH_A", "SCH_C"}))
    assert not cnf.feasible(obs_east, frozenset({"SCH_A", "SCH_B"}))
    assert not cnf.feasible(obs_east, frozenset({"SCH_A", "SCH_NEVER"}))


def test_policy_cnf_coarse_proxy_and_shenzhen_gold_satisfiability() -> None:
    # Two single-zone schools sharing a coarse community proxy or narrowed qualified_scope
    # must NOT force spurious full-bundle co-selection under empty observations.
    coarse_spec = {
        "S1": {
            "base_geography": {"op": "atom", "kind": "community_membership", "key": "community_membership|宝龙社区"},
            "qualified_scope": {"op": "atom", "kind": "community_membership", "key": "community_membership|宝龙社区"},
        },
        "S2": {
            "base_geography": {"op": "atom", "kind": "community_membership", "key": "community_membership|宝龙社区"},
            "qualified_scope": {"op": "and", "children": [{"op": "atom", "key": "community_membership|宝龙社区"}]},
        },
    }
    cnf_coarse = PolicyCNF(coarse_spec)
    assert cnf_coarse.feasible((), frozenset({"S1"}))
    assert cnf_coarse.feasible((), frozenset({"S2"}))
    assert not cnf_coarse.feasible(cnf_coarse.obs_tuple({"community_membership|宝龙社区": -1}), frozenset({"S1"}))

    # Real Shenzhen 4-district PolicyCNF: 100% of authoritative 2,045 Gold sets must be satisfiable (0 UNSAT)
    cnf_json = json.loads((REPO_ROOT / "data" / "shenzhen" / "compiled_v13" / "policy_cnf_schools.json").read_text(encoding="utf-8"))
    sz_gold = load_verified_sz_gold_map()
    unsat_gold = 0
    for d in SZ_DS:
        with gzip.open(REPO_ROOT / "data" / "shenzhen" / "compiled_v13" / f"{d}_pack.pkl.gz", "rb") as f:
            pk = pickle.load(f)["u_hard_g1"]
        dom = PolicyCNF(cnf_json[d])
        for q, sid in enumerate(pk["site_ids"]):
            if (d, str(sid)) in sz_gold:
                ot = dom.obs_tuple(pk["site_obs_facts"][q])
                if not dom.feasible(ot, frozenset(sz_gold[(d, str(sid))])):
                    unsat_gold += 1
        if d == "光明区":
            for q in range(len(pk["site_ids"])):
                if not pk["rule_records"][q]["rule_known"]:
                    avail = [s for s in range(len(pk["school_ids"])) if s not in set(pk["exc_sets"][q])]
                    assert any(dom.feasible((), frozenset([pk["school_ids"][s]])) for s in avail)
    assert unsat_gold == 0, f"Expected 0 UNSAT Shenzhen Gold sets, got {unsat_gold}"


def test_reconcile_public_named_exclusions_self_consistent() -> None:
    orig_manifest = {
        "site_ids": ["site_0", "site_1", "site_2"],
        "forbidden": np.array(
            [
                [False, False, False],
                [False, True, False],   # q=1, s=1 explicitly forbidden -> must NOT be lifted
                [False, False, False],
            ],
            dtype=bool,
        ),
        "checked_policy": {
            "shared": [],
            "sites": {
                "site_0": {},
                "site_1": {"exclude": ["D:s1"]},
                "site_2": {},
            },
        },
    }
    u_pack = {
        "district": "D",
        "policy_mode": "full_pub",
        "school_ids": ["D:s0", "D:s1", "OTHER:s2"],
        "site_ids": ["site_0", "site_1", "site_2"],
        "inc_sets": [set(), set(), set()],
        "exc_sets": [{1, 2}, {1}, {1}],
        "site_edges_list": [[], [], []],
        "rule_records": [{"rule_known": False, "rule_school_ids": []} for _ in range(3)],
        "pol_mat": np.ones((3, 3, 6), dtype=np.float32),
        "decision_manifest": orig_manifest,
    }
    direct_net_hit = np.array(
        [
            [0.0, 1.0, 1.0],   # q=0: s=1 in-district exact hit (lift!), s=2 cross-district (keep excluded!)
            [0.0, 1.0, 0.0],   # q=1: s=1 forbidden in manifest (keep excluded!)
            [0.0, 0.75, 0.0],  # q=2: s=1 weak core-only hit 0.75 < 0.99 (keep excluded!)
        ],
        dtype=np.float32,
    )
    same_admin = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)

    rec = reconcile_public_named_exclusions(u_pack, direct_net_hit, same_admin_mat=same_admin)
    assert u_pack["exc_sets"] == [{1, 2}, {1}, {1}]  # input pack not mutated in place
    assert rec["exc_sets"] == [{2}, {1}, {1}]
    assert rec["reconciled_named_exclusions_count"] == 1
    assert rec["reconciled_named_exclusions"] == [(0, "D:s1")]
    assert float(rec["pol_mat"][0, 1, 1]) == 0.0
    assert float(rec["pol_mat"][0, 1, 3]) == 0.0

    # Idempotence check
    rec2 = reconcile_public_named_exclusions(rec, direct_net_hit, same_admin_mat=same_admin)
    assert rec2["reconciled_named_exclusions_count"] == 1

    # Self-consistency with verify_manifest_zero_violations against orig_manifest
    aud = verify_manifest_zero_violations(
        rec, np.array([0, 1, 2]), [["D:s1"], ["D:s0"], ["D:s0"]], "test_arm", orig_manifest=orig_manifest
    )
    assert aud["policy_violations"] == 0
    assert aud["reconciled_named_exclusions"] == 1


def test_calibrated_complete_proved_rule_confidence_and_ir_open_rule_sync() -> None:
    with gzip.open(REPO_ROOT / "data" / "changsha" / "compiled_v13" / "雨花区_pack.pkl.gz", "rb") as f:
        pk = pickle.load(f)["u_hard_g1"]
    known_qs = [
        int(q) for q in pk["target_candidate_queries"]
        if pk["rule_records"][int(q)]["rule_known"] and pk["rule_records"][int(q)]["rule_school_ids"]
    ][:2]
    assert len(known_qs) == 2
    by_s = {s: i for i, s in enumerate(pk["school_ids"])}
    s0 = by_s[pk["rule_records"][known_qs[0]]["rule_school_ids"][0]]

    # q0: scorer strongly agrees with rule school s0; q1: scorer strongly disagrees with rule school
    lg = np.full((2, len(pk["school_ids"])), -5.0, dtype=np.float32)
    lg[0, s0] = 6.0
    rival_s = next(i for i in range(len(pk["school_ids"])) if i not in pk["exc_sets"][known_qs[1]] and pk["school_ids"][i] not in pk["rule_records"][known_qs[1]]["rule_school_ids"])
    lg[1, rival_s] = 6.0

    cal_fused = {
        "decoder_version": "v9_learned_energy",
        "beam_b": 10,
        "ref_k": 16,
        "learned_weights": [0.90, 0.225, 2.2, 0.0, 0.0, 0.0, 1.0, 0.0],
        "base_cfg": {"tau_lik": 0.90, "eta_thresh": -0.25, "rho_excl": 2.2, "kappa_card": 1.0, "p_rule_src": 0.96},
        "disc_cfg": ("LearnedEnergy", 0.0, 0.0, 0.0),
        "target_pool_regime": {"pi_dist_free_multi": 0.005},
    }
    preds, aud, confs = decode_pace_clean_target(pk, cal_fused, np.array(known_qs), lg, return_confidences=True)
    assert aud["policy_violations"] == 0
    assert preds[0] == list(pk["rule_records"][known_qs[0]]["rule_school_ids"])
    assert preds[1] == list(pk["rule_records"][known_qs[1]]["rule_school_ids"])
    assert confs[0] > confs[1], f"Expected conflicting rule confidence to rank lower: {confs}"
    assert 0.96 <= confs[1] < confs[0] <= 1.0

    # ConstrainedExpectedJaccardDecoder: open (`not closed_proved`) rule confidence blends 0.5*ej_menu + 0.5*ej_marg
    ir = DistrictEvidenceIR(
        district_id="D_test",
        site_ids=["q0", "q1"],
        school_ids=["S0", "S1", "S2"],
        groups=np.array(["g0", "g1"]),
        coords=np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float32),
        school_coords=np.array([[0.0, 0.0], [200.0, 0.0], [400.0, 0.0]], dtype=np.float32),
        pair_features=np.zeros((2, 3, 12), dtype=np.float32),
        feasible_spaces=[
            FeasibleSpace(rule_known=True, rule_schools=(0,), closed_proved=False, superset_open=True),
            FeasibleSpace(rule_known=True, rule_schools=(0,), closed_proved=False, superset_open=True),
        ],
        adj_cozoning=np.eye(3, dtype=bool),
        ref_coords=np.zeros((0, 2), dtype=np.float32),
        ref_labels=np.zeros((0, 3), dtype=np.float32),
        ref_groups=np.array([], dtype=object),
        ref_weights=np.zeros(0, dtype=np.float32),
        ok_votes=np.zeros((2, 3), dtype=np.float32),
        local_ref_k=np.ones(2, dtype=np.float32),
        unit_weights=np.zeros((2, 0), dtype=np.float32),
    )
    probs = np.array([[0.92, 0.05, 0.05], [0.15, 0.90, 0.05]], dtype=np.float32)
    dec = ConstrainedExpectedJaccardDecoder(lam_ref=0.0)
    res = dec.decode(ir, ScorerOutput(logits=np.zeros_like(probs), probs=probs, scorer_name="dummy"))
    assert res.predicted_school_ids == [["S0"], ["S0"]]
    assert float(res.expected_jaccard_conf[0]) > float(res.expected_jaccard_conf[1]) + 0.30
    # Verify menu component changed confidence from pure Bernoulli marginal when menu concentrates on {S1}
    from multisource_zoning.decoder_posterior import _exact_bernoulli_expected_jaccard
    pure_marg_q1 = _exact_bernoulli_expected_jaccard([0], probs[1])
    assert not np.isclose(float(res.expected_jaccard_conf[1]), pure_marg_q1, atol=1e-3)


def test_stratify_public_exclusions_soft_vs_hard_and_idempotent() -> None:
    dom = PolicyCNF(
        {
            "D:s0": {"base_geography": {"op": "unknown"}},
            "D:s1": {"base_geography": {"op": "unknown"}},
            "D:s2_soft": {"base_geography": {"op": "atom", "key": "comm_a"}},
            "D:s3_lit_neg": {"base_geography": {"op": "unknown"}},
            "D:s4_pol_neg": {"base_geography": {"op": "unknown"}},
            "D:s5_unsat": {"base_geography": {"op": "const", "value": -1}},
            "D:s6_far": {"base_geography": {"op": "unknown"}},
            "D:s7_out_loop": {"base_geography": {"op": "unknown"}},
            "D:s8_no_evid": {"base_geography": {"op": "unknown"}},
            "OTHER:s9": {"base_geography": {"op": "unknown"}},
        }
    )
    n_s = 10
    sch_ids = [
        "D:s0",
        "D:s1",
        "D:s2_soft",
        "D:s3_lit_neg",
        "D:s4_pol_neg",
        "D:s5_unsat",
        "D:s6_far",
        "D:s7_out_loop",
        "D:s8_no_evid",
        "OTHER:s9",
    ]
    orig_manifest = {
        "site_ids": ["q0_unk", "q1_known"],
        "forbidden": np.zeros((2, n_s), dtype=bool),
        "checked_policy": {"shared": [], "sites": {"q0_unk": {}, "q1_known": {}}},
    }
    pol_mat = np.zeros((2, n_s, 6), dtype=np.float32)
    pol_mat[:, 2:, 1] = 1.0
    pol_mat[0, 4, 3] = 1.0  # s4_pol_neg has explicit community/policy negative mismatch -> stays hard

    u_pack = {
        "district": "D",
        "policy_mode": "full_pub",
        "school_ids": sch_ids,
        "site_ids": ["q0_unk", "q1_known"],
        "inc_sets": [set(), set()],
        "exc_sets": [{2, 3, 4, 5, 6, 7, 8, 9}, {2}],
        "site_edges_list": [[], []],
        "rule_records": [
            {"rule_known": False, "rule_school_ids": []},
            {"rule_known": True, "rule_school_ids": ["D:s0"]},
        ],
        "dom": dom,
        "site_obs_facts": [{"comm_a": 1}, {"comm_a": 1}],
        "pol_mat": pol_mat,
        "dist_qs": np.array(
            [[500.0, 600.0, 800.0, 700.0, 700.0, 700.0, 4500.0, 700.0, 700.0, 500.0]] * 2,
            dtype=np.float32,
        ),
        "valid_camp": np.ones(n_s, dtype=bool),
        "ok_votes": np.zeros((2, n_s), dtype=np.float32),
        "adj_explicit": np.eye(n_s, dtype=bool),
        "adj_compat": np.eye(n_s, dtype=bool),
        "decision_manifest": orig_manifest,
    }

    gp = np.zeros((2, n_s, 24), dtype=np.float32)
    gp[:, :9, 9] = 1.0      # s0..s8 in-district; s9 cross-district
    gp[:, 2, 20] = 0.6      # s2_soft shares local OSM road corridor (positive compatibility)
    gp[0, 3, 21] = -1.0     # s3_lit_neg has literal negative estate hit -> stays hard
    gp[0, 4, 20] = 0.6
    gp[0, 5, 20] = 0.6
    gp[0, 6, 20] = 0.6
    gp[0, 7, 20] = 0.6
    gp[0, 7, 11] = -1.0     # s7_out_loop lies outside pure closed multi-road loop -> stays hard
    gp[0, 7, 13] = 0.0

    strat = stratify_public_exclusions(u_pack, gp)
    assert strat["exc_sets"][0] == {3, 4, 5, 6, 7, 8, 9}
    assert strat["exc_sets"][1] == {2}  # policy-known query untouched
    assert strat["softened_exclusions_count"] == 1
    assert strat["softened_exclusions"] == [(0, "D:s2_soft")]
    assert float(strat["pol_mat"][0, 2, 1]) == 0.0
    assert float(strat["pol_mat"][0, 2, 3]) == 1.0

    # Strict idempotence & cascade-prevention: co-zoning with already-softened s2 must NOT cascade to s8
    packs_map = {"D": strat}
    reconcile_packs_with_bundles(packs_map, {"D": {"geo_prior24": gp, "cozone_pairs": [(2, 8)]}})
    assert packs_map["D"]["exc_sets"][0] == {3, 4, 5, 6, 7, 8, 9}
    assert packs_map["D"]["softened_exclusions_count"] == 1

    aud = verify_manifest_zero_violations(
        strat,
        np.array([0, 1]),
        [["D:s0", "D:s2_soft"], ["D:s0"]],
        "test_strat",
        orig_manifest=orig_manifest,
    )
    assert aud["policy_violations"] == 0
    assert aud["softened_exclusions"] == 1

    # Superset-open (`complete_proved=False`) rule stratifies non-mandatory exclusions while closed proved stays locked
    open_pack = dict(u_pack)
    open_pack["rule_records"] = [
        {"rule_known": False, "rule_school_ids": []},
        {"rule_known": True, "rule_school_ids": ["D:s0"], "complete_proved": False, "superset_open": True},
    ]
    strat_open = stratify_public_exclusions(open_pack, gp)
    assert 2 not in strat_open["exc_sets"][1]
    assert strat_open["softened_exclusions_count"] == 2


def test_reference_neighborhood_kernel_interface_and_zero_magic_superset() -> None:
    umat = np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    u_pack = {
        "district": "D",
        "policy_mode": "full_pub",
        "school_ids": ["D:s0", "D:s1"],
        "groups": np.array(["g0"]),
        "coords": np.array([[0.0, 0.0]], dtype=np.float32),
        "unit_mat": umat,
        "unit_xy": np.array([[300.0, 0.0], [900.0, 0.0]], dtype=np.float32),
        "unit_grp": np.array(["u0", "u1"]),
        "unit_weights_all": np.array([[0.75, 0.25]], dtype=np.float32),
        "ok_votes": np.array([[1.0, 0.75]], dtype=np.float32),
        "local_ref_k": np.array([1.75], dtype=np.float32),
        "rule_records": [
            {"rule_known": True, "rule_school_ids": ["D:s0"], "complete_proved": False, "superset_open": True}
        ],
        "inc_sets": [set()],
        "exc_sets": [set()],
        "site_edges_list": [[]],
        "comp_sites": np.zeros(0, dtype=np.int64),
        "ref_to_comp": np.zeros(0, dtype=np.int64),
        "comp_groups": np.array([], dtype=object),
        "comp_mat": np.zeros((0, 2), dtype=np.float32),
        "adj_explicit": np.ones((2, 2), dtype=bool),
        "adj_compat": np.ones((2, 2), dtype=bool),
        "pol_mat": np.zeros((1, 2, 6), dtype=np.float32),
        "open_catalog_mask": np.array([True, True], dtype=bool),
    }

    nb_def = extract_topk_reference_neighborhood(u_pack, 0, umat, ref_k=4)
    nb_custom = extract_topk_reference_neighborhood(u_pack, 0, umat, ref_k=4, kernel_scale_m=300.0)
    assert np.isclose(nb_def["mean_ref_dist_m"], 450.0)
    assert np.isclose(nb_def["kernel_scale_m"], REF_KERNEL_SCALE_M)
    assert np.isclose(nb_def["near_prox"], np.exp(-450.0 / REF_KERNEL_SCALE_M))
    assert np.isclose(nb_custom["near_prox"], np.exp(-450.0 / 300.0))

    ref_sup, comb_sc = compute_open_rule_superset_support(
        np.array([0.99, 0.94]), np.array([0.0, 0.90]), np.array([1.0, 0.85]), has_attn=False
    )
    assert np.isclose(ref_sup[1], 0.90)
    assert np.isclose(comb_sc[1], 0.92)

    # With attn_q=None and high tau_rc=0.90, normalized zero-magic superset succeeds (previously capped <= 0.85)
    u_pack_hi = dict(u_pack)
    u_pack_hi["unit_weights_all"] = np.array([[0.90, 0.10]], dtype=np.float32)
    u_pack_hi.pop("_nb_cache", None)
    completed = complete_rule_known_superset_canonical(
        u_pack_hi,
        logits_q=np.zeros(2, dtype=np.float32),
        attn_q=None,
        q=0,
        dist_prior={"pi_dist_free_multi": 0.25},
        tau_rc=0.90,
        ref_k=4,
        precomputed_p_net=np.array([0.99, 0.98]),
    )
    assert completed == [0, 1]

    # Soft negative boundary blocks open-rule superset expansion
    u_pack_sn = dict(u_pack)
    pm_sn = u_pack["pol_mat"].copy()
    pm_sn[0, 1, 3] = 1.0
    u_pack_sn["pol_mat"] = pm_sn
    completed_sn = complete_rule_known_superset_canonical(
        u_pack_sn,
        logits_q=np.zeros(2, dtype=np.float32),
        attn_q=None,
        q=0,
        dist_prior={"pi_dist_free_multi": 0.25},
        tau_rc=0.80,
        ref_k=4,
        precomputed_p_net=np.array([0.99, 0.95]),
    )
    assert completed_sn == [0]
