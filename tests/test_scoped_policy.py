"""Mechanism and regression tests for scoped evidence and fixed candidate menus."""
import copy
import gzip
from pathlib import Path
import pickle

import numpy as np
import pytest

from multisource_zoning.audit_guard import REPO_ROOT
from multisource_zoning.scoped_policy import (
    attach_scoped_evidence, compile_scoped_clauses, evaluate_scoped_clauses,
    freeze_query_menu, truth_value,
)
from multisource_zoning.decoder_candidates import _prepare_item_core
from multisource_zoning.decoder import LEAN_DISCRETE_MENU
from multisource_zoning.decoder_posterior import decode_target_unified


def atom(k): return {"op": "atom", "key": k, "modality": "community"}


def fixture_clauses(expr, *, complete=False):
    rows=[{"district":"d","school_id":"A","entry":"1","text":"社区甲部分","year":"2026","source":"public"}]
    return compile_scoped_clauses(rows,{"reviewed_clauses":[{
        "district":"d","school_id":"A","entry":"1","fragment":"社区甲部分","expr":expr}],
        "complete_school_ids":["A"] if complete else []})


def evaluate(expr, atoms, **kw):
    return evaluate_scoped_clauses([{"district":"d","site_id":"q","atoms":atoms}],fixture_clauses(expr,**kw))[0]


def test_unknown_condition_is_not_a_school_exclusion():
    expr={"op":"and","children":[atom("community"),atom("side")]}
    ev=evaluate(expr,{"side":{"truth":1,"nominal":1}})
    assert not ev["include"] and not ev["exclude"] and not ev["hints"]["scoped"]["support"]
    ev=evaluate(atom("community"),{"community":{"truth":-1,"nominal":-1}})
    assert ev["exclude"]==[]  # Other school clauses remain unknown.
    assert evaluate(atom("community"),{"community":{"truth":-1,"nominal":-1}},complete=True)["exclude"]==["A"]


def test_alternative_path_and_unknown_exception():
    expr={"op":"or","children":[atom("first"),atom("second")]}
    assert evaluate(expr,{"first":{"truth":-1},"second":{"truth":1}})["include"]==["A"]
    expr={"op":"and","children":[atom("comm"),{"op":"not","child":atom("frontage")}]}
    assert truth_value(expr,{"comm":{"truth":1}})==0
    assert truth_value({"op":"not","child":atom("missing")},{})==0


def test_stale_observation_only_gives_soft_evidence_and_duplicates_do_not_add():
    ev=evaluate(atom("comm"),{"comm":{"truth":0,"nominal":1,"reason":"old_year"}})
    assert ev["include"]==[] and ev["hints"]["scoped"]["support"]==["A"]
    cp=fixture_clauses(atom("comm")); dup=copy.deepcopy(cp["clauses"][0]);dup["clause_id"]="second_source"
    cp["clauses"].append(dup)
    out=evaluate_scoped_clauses([{"district":"d","site_id":"q","atoms":{"comm":{"truth":0,"nominal":1}}}],cp)[0]
    assert out["hints"]["scoped"]["support"]==["A"]


def test_raw_policy_span_must_match():
    with pytest.raises(ValueError,match="fragment"):
        compile_scoped_clauses([{"district":"d","school_id":"A","entry":"1","text":"社区甲","year":"2026","source":"public"}],
            {"reviewed_clauses":[{"district":"d","school_id":"A","fragment":"社区乙","expr":atom("x")}]})


@pytest.fixture(scope="module")
def real_pack():
    # Final two-city scope: a public Shenzhen compiled pack (multi-school regime, 403 rule-unknown queries)
    with gzip.open(REPO_ROOT/"data/shenzhen/compiled_v13/龙华区_pack.pkl.gz","rb") as f:
        return pickle.load(f)["u_hard_g1"]


def calibration():
    return {"ref_k":16,"alpha_sp":0.15,"base_cfg":{"tau_lik":0.85,"eta_thresh":-0.30,"rho_excl":2.0,"kappa_card":1.0},
        "disc_cfg":LEAN_DISCRETE_MENU[0],"theta":None,"tau_rc":None,"cozoning_prop_cfg":None,"comm_prior_weight":0.0,
        "target_pool_regime":{"pi_dist_free_multi":0.01},"ablation_regime":None}


def test_partial_include_reaches_normal_decoder_and_is_idempotent(real_pack):
    p=real_pack;q=next(int(q) for q in p["target_candidate_queries"] if not p["rule_records"][int(q)]["rule_known"])
    lg=np.zeros((1,len(p["school_ids"])),np.float32); cal=calibration()
    before,_=decode_target_unified(p,cal,np.array([q]),lg)
    chosen=next(s for i,s in enumerate(p["school_ids"]) if i not in p["exc_sets"][q] and s not in before[0])
    ev=[{"district":p["district"],"site_id":p["site_ids"][q],"include":[chosen],"exclude":[]}]
    updated,audit=attach_scoped_evidence(p,ev)
    assert audit[0]["status"]=="changed"
    assert not updated["rule_records"][q]["rule_known"]
    after,_=decode_target_unified(updated,cal,np.array([q]),lg)
    assert chosen in after[0] and after!=before
    again,audit2=attach_scoped_evidence(updated,ev)
    assert audit2[0]["status"]=="unchanged"
    assert p["inc_sets"][q] != updated["inc_sets"][q]
    assert updated["unit_mat"] is p["unit_mat"] and again["unit_mat"] is p["unit_mat"]


def test_fixed_menu_preserves_effective_sets_and_none_replays(real_pack):
    p=real_pack;q=next(int(q) for q in p["target_candidate_queries"] if not p["rule_records"][int(q)]["rule_known"])
    lg=np.zeros(len(p["school_ids"]),np.float32);cal=calibration()
    menu=freeze_query_menu(p,q,lg,None,cal)
    base=_prepare_item_core(p,lg,None,q,cal["target_pool_regime"])
    frozen=_prepare_item_core(p,lg,None,q,cal["target_pool_regime"],frozen_menu=menu)
    for key in ("in_base","in_new","sum_lo_base","sum_lo_v2","j_cc"):
        np.testing.assert_array_equal(base[key],frozen[key])
    changed=lg.copy();changed[-1]=10
    altered=_prepare_item_core(p,changed,None,q,cal["target_pool_regime"],frozen_menu=menu)
    assert altered["cand_list"]==base["cand_list"]
    for key in ("in_base","in_new"):
        np.testing.assert_array_equal(altered[key],base[key])
    a,_=decode_target_unified(p,cal,np.array([q]),lg[None])
    b,_=decode_target_unified(p,cal,np.array([q]),lg[None],frozen_menu_by_query={q:menu})
    assert a==b
    boosted=next(c for c in menu["cand_list"] if len(c)==1 and p["school_ids"][c[0]] not in a[0])
    synthetic_lg=lg.copy();synthetic_lg[boosted]=10
    c_pred,_=decode_target_unified(p,cal,np.array([q]),synthetic_lg[None],frozen_menu_by_query={q:menu})
    assert c_pred!=a and p["school_ids"][boosted[0]] in c_pred[0]
    bad=copy.deepcopy(menu);bad["constraint_signature"]="wrong-axis"
    with pytest.raises(ValueError,match="constraints"):
        _prepare_item_core(p,lg,None,q,cal["target_pool_regime"],frozen_menu=bad)


def test_unknown_evidence_attachment_changes_no_predictions(real_pack):
    p,_=attach_scoped_evidence(real_pack,[])
    qs=np.array([int(q) for q in p["target_candidate_queries"][:5]])
    lg=np.zeros((len(qs),len(p["school_ids"])),np.float32)
    a,_=decode_target_unified(real_pack,calibration(),qs,lg)
    b,_=decode_target_unified(p,calibration(),qs,lg)
    assert a==b


def test_missing_road_and_position_uncertainty_do_not_become_hard_facts():
    from scripts.prepare_scoped_policy_evidence import geometry_observation
    roads={"凤起路":[{"xy":[(-10,0),(10,0)]}],"体育场路":[{"xy":[(-10,10),(10,10)]}]}
    a=geometry_observation("between:凤起路:体育场路:y",roads,(0,5))
    assert a["truth"]==0 and a["nominal"]==1 and a["uncertainty_m"] is None
    assert geometry_observation("side:未找到的路:北",roads,(0,5))["nominal"]==0


def test_shared_school_shuffle_preserves_bundle_and_does_not_touch_hard_facts():
    from multisource_zoning.scoped_policy import shuffled_school_evidence
    clauses={"clauses":[{"district":"d","kind":"include","school_ids":b,"expr":atom("comm")}
        for b in (["A","B"],["C","D"])]}
    ev=[{"district":"d","site_id":"q","include":["A"],"exclude":[],
         "hints":{"scoped":{"support":["A","B"],"exclude":[]}}}]
    shuffled,audit=shuffled_school_evidence(ev,clauses,17)
    assert shuffled[0]["hints"]["scoped"]["support"]==["C","D"]
    assert shuffled[0]["include"]==["A"] and ev[0]["hints"]["scoped"]["support"]==["A","B"]
    assert audit["districts"]["d"]["moved_schools"]==4


def test_menu_expansion_admits_supported_bundle_in_both_effective_pools(real_pack):
    from multisource_zoning.scoped_policy import expand_frozen_menu, frozen_pools
    p=real_pack;q=next(int(q) for q in p["target_candidate_queries"] if not p["rule_records"][int(q)]["rule_known"])
    menu=freeze_query_menu(p,q,np.zeros(len(p["school_ids"])),None,calibration())
    available=[i for i in range(len(p["school_ids"])) if i not in p["exc_sets"][q]]
    bundle=[p["school_ids"][s] for s in available[-2:]]
    expanded=expand_frozen_menu(menu,p,q,[bundle])
    base,new=frozen_pools(expanded,p,q,menu["route"],p["inc_sets"][q],p["exc_sets"][q],p["site_edges_list"][q])
    assert any(set(available[-2:]) <= set(c) for c in base & new)
    assert expand_frozen_menu(expanded,p,q,[bundle])==expanded


def test_clean_decoder_frozen_menu_strictly_restricts_candidates(real_pack):
    from multisource_zoning.decoder import prepare_pace_clean_item
    p = real_pack
    q = next(int(q) for q in p["target_candidate_queries"] if not p["rule_records"][int(q)]["rule_known"])
    cal_clean = {
        "decoder_version": "v9_learned_energy",
        "beam_b": 10,
        "ref_k": 16,
        "learned_weights": [0.88, 0.25, 2.0, 0.0, 0.0, 0.0, 0.85, 0.0],
        "base_cfg": {"tau_lik": 0.88, "eta_thresh": -0.25 / 0.88, "rho_excl": 2.0, "kappa_card": 0.85},
        "disc_cfg": ("LearnedEnergy", 0.0, 0.0, 0.0),
        "target_pool_regime": {"pi_dist_free_multi": 0.12},
    }
    lg = np.zeros(len(p["school_ids"]), dtype=np.float32)
    menu = freeze_query_menu(p, q, lg, None, cal_clean)
    assert menu is not None and menu["route"] == "clean"
    frozen_sets = {tuple(p["school_ids"][i] for i in c) for c in menu["cand_list"]}

    pred_base, _ = decode_target_unified(p, cal_clean, np.array([q]), lg[None])
    pred_froz, _ = decode_target_unified(p, cal_clean, np.array([q]), lg[None], frozen_menu_by_query={q: menu})
    assert pred_base == pred_froz

    in_menu_schools = {i for c in menu["cand_list"] for i in c}
    outside_idx = next(
        i for i in range(len(p["school_ids"]))
        if i not in p["exc_sets"][q] and i not in in_menu_schools
    )
    lg_outside = lg.copy()
    lg_outside[outside_idx] = 50.0
    pred_unrestricted, _ = decode_target_unified(p, cal_clean, np.array([q]), lg_outside[None])
    pred_restricted, _ = decode_target_unified(p, cal_clean, np.array([q]), lg_outside[None], frozen_menu_by_query={q: menu})
    assert p["school_ids"][outside_idx] in pred_unrestricted[0]
    assert tuple(pred_restricted[0]) in frozen_sets
    assert p["school_ids"][outside_idx] not in pred_restricted[0]

    bad = copy.deepcopy(menu)
    bad["constraint_signature"] = "tampered-sig"
    with pytest.raises(ValueError, match="constraints"):
        prepare_pace_clean_item(p, lg, q, cal_clean["target_pool_regime"], frozen_menu=bad)


def test_clean_nomination_noncontiguous_pairs_greedy_cliques_and_unwarped_energy(real_pack):
    from multisource_zoning.decoder import (
        _nominate_clean_candidates,
        _solve_learned_energy_lbfgs,
        decode_pace_clean_item,
        prepare_pace_clean_item,
    )

    # 1. Non-contiguous pair/triple nomination & greedy co-zoning clique immune to non-clique intruder
    adj = np.eye(8, dtype=bool)
    # Clique {0, 1, 3, 5}, plus intruder school 2 co-zoned ONLY with 0 (used to block prefix cliques in old logic)
    clique_members = (0, 1, 3, 5)
    for a in clique_members:
        for b in clique_members:
            adj[a, b] = True
    adj[0, 2] = adj[2, 0] = True
    ranked = [0, 1, 2, 3, 4, 5, 6, 7]
    prov = _nominate_clean_candidates(ranked, set(), set(), [], adj, (), beam_b=10)

    assert (0, 2) in prov and "top_b_pair" in prov[(0, 2)]
    assert (1, 4) in prov and "top_b_pair" in prov[(1, 4)]
    assert sum(1 for tags in prov.values() if "top_b_pair" in tags) <= 10
    assert (0, 1, 3, 5) in prov and "cozone_clique" in prov[(0, 1, 3, 5)]

    # 2. Non-contiguous dual-school `{ranked[0], ranked[2]}` nominated & cleanly separated by learned energy
    p = real_pack
    q = next(
        int(q) for q in p["target_candidate_queries"]
        if not p["rule_records"][int(q)]["rule_known"] and not p["inc_sets"][int(q)]
    )
    inc_q, exc_q, edges_q = set(p["inc_sets"][q]), set(p["exc_sets"][q]), p["site_edges_list"][q]
    from multisource_zoning.schemas import close_set_indices
    standalone = [
        i for i in range(len(p["school_ids"]))
        if i not in exc_q and close_set_indices({i}, inc_q, exc_q, edges_q) == (i,)
    ]
    s0, s1, s2 = standalone[0], standalone[1], standalone[2]
    p_copy = dict(p)
    pm_copy = np.asarray(p["pol_mat"]).copy()
    pm_copy[q, s1, 3] = 1.0  # intruder s1 has soft negative policy evidence while {s0, s2} is clean
    p_copy["pol_mat"] = pm_copy
    lg = np.full(len(p["school_ids"]), -5.0, dtype=np.float32)
    lg[s0], lg[s1], lg[s2] = 4.2, 3.8, 3.6  # ranked[:3] == [s0, s1, s2]; truth is non-contiguous {s0, s2}!
    it = prepare_pace_clean_item(p_copy, lg, q, {"pi_dist_free_multi": 0.45})
    pair_target = tuple(sorted((s0, s2)))
    assert pair_target in it["cand_list"] and "top_b_pair" in it["provenance"][pair_target]
    idx_pair = it["cand_list"].index(pair_target)
    idx_s0 = it["cand_list"].index((s0,))
    assert float(it["sum_lo"][idx_pair]) > float(it["sum_lo"][idx_s0]) + 1.0

    # 3. Learned L-BFGS-B energy recovers non-contiguous dual-school pair & suppresses false pairs in single regime
    j_gold = np.array(
        [len(set(c) & {s0, s2}) / max(1, len(set(c) | {s0, s2})) for c in it["cand_list"]],
        dtype=np.float64,
    )
    q_tgt = (j_gold >= 0.999).astype(np.float64)
    q_tgt /= float(np.sum(q_tgt))
    w_multi = _solve_learned_energy_lbfgs([(it["phi"], it["j_cc"], j_gold, q_tgt, 1.0)], 0.0, l2_reg=0.03)
    assert decode_pace_clean_item(it, w_multi) == list(pair_target)

    # Single-school regime (`pi_dist_free_multi = 0.01`) & truth {s0}: learned energy cleanly suppresses pairs
    it_s1 = prepare_pace_clean_item(p_copy, lg, q, {"pi_dist_free_multi": 0.01})
    j_gold_s1 = np.array(
        [len(set(c) & {s0}) / max(1, len(set(c) | {s0})) for c in it_s1["cand_list"]],
        dtype=np.float64,
    )
    q_tgt_s1 = (j_gold_s1 >= 0.999).astype(np.float64)
    q_tgt_s1 /= float(np.sum(q_tgt_s1))
    w_single = _solve_learned_energy_lbfgs([(it_s1["phi"], it_s1["j_cc"], j_gold_s1, q_tgt_s1, 1.0)], 0.0, l2_reg=0.03)
    assert decode_pace_clean_item(it_s1, w_single) == [s0]
