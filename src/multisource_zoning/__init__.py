"""Multi-Source School Attendance Zone Inference — Finalized Three-Module Package (`multisource_zoning`)."""
from .compiler import PolicySpatialCompiler
from .decoder import (
    ConstrainedExpectedJaccardDecoder,
    calibrate_both_known_and_auto_standalone,
    calibrate_pace_hard_decoder,
    decode_target_unified,
)
from .pace_zone import (
    attach_public_cozone_to_packs,
    build_void_pruned_pack_copy,
    calibrate_pace_g1_decoder,
    calibrate_pace_scorer_on_sources,
    compile_pace_city_bundles,
    compute_candidate_aware_psi,
    compute_psi_from_reach,
    decode_pace_target,
    fit_pace_anchor_free_xgb_3seeds,
    fit_pace_sync_ref_xgb_3seeds,
    load_pace_city_bundles_cache,
    load_public_catalogs,
    predict_pace_target_branch_3seeds,
    prepare_pace_target_pack_from_cal,
    reload_pace_anchor_free_xgb_3seeds,
    reload_pace_sync_ref_xgb_3seeds,
    save_pace_city_bundles_cache,
)
from .pipeline import PACEZoneScorer, PolicySpatialPipeline
from .policy_cnf import PolicyCNF
from .schemas import DistrictEvidenceIR, FeasibleSpace, ScorerOutput, SetDecisionResult
from .set_tabm import SetTabMNet, SetTabMScorer

__all__ = [
    "DistrictEvidenceIR",
    "FeasibleSpace",
    "ScorerOutput",
    "SetDecisionResult",
    "PolicyCNF",
    "PolicySpatialCompiler",
    "PACEZoneScorer",
    "SetTabMNet",
    "SetTabMScorer",
    "ConstrainedExpectedJaccardDecoder",
    "PolicySpatialPipeline",
    "calibrate_both_known_and_auto_standalone",
    "calibrate_pace_hard_decoder",
    "decode_target_unified",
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
]
