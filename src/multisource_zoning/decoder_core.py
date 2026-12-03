"""Module 03 Core Re-Export Facade (`decoder_core.py`).

Decomposed into three cohesive submodules with zero geographical switches:
  - `decoder_constraints.py` : Symbolic feasibility auditing, Empirical-Bayes regime priors, and k-NN reference neighborhoods
  - `decoder_candidates.py`  : Feasible set candidate menu construction (`H_0`, partner-community routing, drop-delta urgency)
  - `decoder_posterior.py`   : Constrained Expected-Jaccard posterior scoring, source evaluation, and target set decoding
"""
from __future__ import annotations

from .decoder_candidates import (
    _build_partner_clusters,
    _prepare_item_core,
    check_zerosingle_comm_route,
    prepare_partner_comm_item,
)
from .decoder_constraints import (
    ALPHA_SP_GRID,
    BASE_LIK_GRID,
    COMM_PRIOR_WEIGHT_GRID,
    DEFAULT_REF_K,
    DELTA_TAU_LOGIT_SLOPE,
    EMP_BAYES_POOL_PSEUDOCOUNT,
    EPS0,
    KAPPA_CARD_GRID,
    LOGIT_PI_NEUTRAL,
    MARGINAL_THRESH_GRID,
    PARETO_DISC_MIN_GAIN,
    PI_MULTI_NEUTRAL,
    UNIFIED_DISCRETE_SCORER_GRID,
    _check_dom_feasible_cached,
    _get_obs_tuple_cached,
    complete_rule_known_superset_canonical,
    compute_district_pool_regime_prior,
    compute_single_ref_counts,
    compute_source_empirical_regime_stats,
    extract_topk_reference_neighborhood,
    get_complete_single_ref_counts,
    solve_shift_for_target_sum,
    solve_shift_free,
    verify_manifest_zero_violations,
)
from .decoder_posterior import (
    _decode_marginal_single_site,
    _decode_site_indices_internal,
    _masked_pred_and_truth,
    _score_pred_map_on_sources,
    _select_comm_prior_weight_on_3_sources,
    decode_canonical_item,
    decode_target_unified,
    evaluate_on_source_districts,
    score_canonical_item,
)
from .schemas import close_set_indices, discretionary_extra_schools

__all__ = [
    "ALPHA_SP_GRID",
    "BASE_LIK_GRID",
    "COMM_PRIOR_WEIGHT_GRID",
    "DEFAULT_REF_K",
    "DELTA_TAU_LOGIT_SLOPE",
    "EMP_BAYES_POOL_PSEUDOCOUNT",
    "EPS0",
    "KAPPA_CARD_GRID",
    "LOGIT_PI_NEUTRAL",
    "MARGINAL_THRESH_GRID",
    "PARETO_DISC_MIN_GAIN",
    "PI_MULTI_NEUTRAL",
    "UNIFIED_DISCRETE_SCORER_GRID",
    "_build_partner_clusters",
    "_check_dom_feasible_cached",
    "_decode_marginal_single_site",
    "_decode_site_indices_internal",
    "_get_obs_tuple_cached",
    "_masked_pred_and_truth",
    "_prepare_item_core",
    "_score_pred_map_on_sources",
    "_select_comm_prior_weight_on_3_sources",
    "check_zerosingle_comm_route",
    "close_set_indices",
    "complete_rule_known_superset_canonical",
    "compute_district_pool_regime_prior",
    "compute_single_ref_counts",
    "compute_source_empirical_regime_stats",
    "decode_canonical_item",
    "decode_target_unified",
    "discretionary_extra_schools",
    "evaluate_on_source_districts",
    "extract_topk_reference_neighborhood",
    "get_complete_single_ref_counts",
    "prepare_partner_comm_item",
    "score_canonical_item",
    "solve_shift_for_target_sum",
    "solve_shift_free",
    "verify_manifest_zero_violations",
]
