"""Multi-Source School Attendance Zone Inference — Finalized Three-Module Package (`multisource_zoning`)."""
from .compiler import PolicySpatialCompiler
from .decoder import ConstrainedExpectedJaccardDecoder, calibrate_both_known_and_auto_standalone, decode_target_unified
from .pace_zone import (
    build_void_pruned_pack_copy,
    calibrate_pace_g1_decoder,
    calibrate_pace_scorer_on_sources,
    compile_pace_city_bundles,
    compute_psi_from_reach,
    decode_pace_target,
    fit_pace_anchor_free_xgb_3seeds,
    fit_pace_sync_ref_xgb_3seeds,
    load_public_catalogs,
)
from .pipeline import PolicySpatialPipeline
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
    "SetTabMNet",
    "SetTabMScorer",
    "ConstrainedExpectedJaccardDecoder",
    "PolicySpatialPipeline",
    "calibrate_both_known_and_auto_standalone",
    "decode_target_unified",
    "load_public_catalogs",
    "compile_pace_city_bundles",
    "compute_psi_from_reach",
    "fit_pace_sync_ref_xgb_3seeds",
    "fit_pace_anchor_free_xgb_3seeds",
    "calibrate_pace_scorer_on_sources",
    "build_void_pruned_pack_copy",
    "calibrate_pace_g1_decoder",
    "decode_pace_target",
]
