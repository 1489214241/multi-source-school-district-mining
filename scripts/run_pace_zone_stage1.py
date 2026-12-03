"""Stage-1 Gold-Blind 12-Fold Runner for Finalized Streamlined `PACE-Zone` (`run_pace_zone_stage1.py`).

Executes the finalized post-ablation `PACE-Zone` (Policy-Anchored Competition and Expected-Jaccard Decoding)
three-module framework across all 3 cities (12 districts x 3 seeds) strictly under `audit_guard.py`
anti-leakage protection:
  1. `PACEZone_XGB` (Primary Streamlined Peak Framework):
     - Module 01: Symbolic policy rules (`include`/`exclude`/co-zoning/`PolicyCNF`) + `G1` hard anchors + purified corridor reachability.
     - Module 02: `comp8` rival competition + synchronized 30% school-censoring 3-seed `XGBoost` experts (`SyncRef`, `SyncRef+Geo`, sparse `AnchorFree+Geo` gated by `psi_q`) + source-calibrated 2-hop same-block diffusion (`enable_block_diffusion=True`), NO `Set-TabM` post-fusion.
     - Module 03: `1850 m` sparse far-reference cutoff + set-level neighbor co-occurrence voting + zero-declaration `AutoRegime` cardinality prior + Expected-Jaccard decoding calibrated strictly on `G1` `(1.0, 0.0)` (NO 6-point `G2` soft-pool grid search).
  2. `PACEZone_XGB_NoDiff` (No-Diffusion Ablation Variant):
     - Same streamlined `PACE-Zone` (`G1` `(1.0, 0.0)` only, NO `Set-TabM` post-fusion) with 2-hop same-block diffusion disabled (`enable_block_diffusion=False`).
"""
from __future__ import annotations

import datetime
import gc
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
sys.dont_write_bytecode = True

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT_GUESS = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT_GUESS / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.audit_guard import (  # noqa: E402
    REPO_ROOT,
    _GUARD_STATE,
    install_blind_audit_hook,
    load_registry,
    read_json,
    set_guard_stage,
    sha256_file,
)

STUDY_DIR = Path(os.environ.get("PACE_ZONE_STUDY_DIR", REPO_ROOT / "outputs" / "pace_zone_final_20261203")).resolve()
STAGE1_OUT = STUDY_DIR / "stage1_blind"
install_blind_audit_hook(write_root=STAGE1_OUT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from multisource_zoning.pace_zone import (  # noqa: E402
    calibrate_pace_g1_decoder,
    calibrate_pace_scorer_on_sources,
    compile_pace_city_bundles,
    decode_pace_target,
    extract_anchor_free_competitive_features,
    extract_sync_ref_competitive_features,
    fit_pace_anchor_free_xgb_3seeds,
    fit_pace_sync_ref_xgb_3seeds,
    load_public_catalogs,
)
from multisource_zoning.set_tabm import build_gpu_task  # noqa: E402
from multisource_zoning.v13_data import (  # noqa: E402
    compute_marginal_confidences,
    load_compiled_city_view,
    load_three_source_supervision,
    serialize_cal_slim,
    write_stage1_json,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PACE_ARMS: tuple[str, ...] = (
    "PACEZone_XGB",
    "PACEZone_XGB_NoDiff",
)


def run_view(view_cfg: dict[str, Any], registry: dict[str, Any], catalogs: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    view_id = str(view_cfg["view_id"])
    city_key = str(view_cfg["city_key"])
    seeds = [int(s) for s in registry["seeds"]]

    pred_path = STAGE1_OUT / "predictions" / f"predictions_{view_id}.json"
    if pred_path.is_file():
        existing = read_json(pred_path)
        if (
            existing.get("arms") == list(PACE_ARMS)
            and set(existing.get("fold_audits", {}).keys()) == set(str(d) for d in view_cfg["districts"])
        ):
            print(f"\n=== [Resume] Using completed `{view_id}` ({existing['n_rows']} rows) ===", flush=True)
            return {
                "view_id": view_id,
                "pred_file": pred_path.relative_to(STAGE1_OUT).as_posix(),
                "pred_sha256": sha256_file(pred_path),
                "n_rows": int(existing["n_rows"]),
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }

    set_guard_stage("public_inputs", None, None, allow_supervision=False, active_view=view_id)
    print(f"\n=== [PACE-Zone Stage-1] Compiling `{view_id}` (device={DEVICE}) ===", flush=True)
    compiled = load_compiled_city_view(view_cfg, registry)
    districts = [str(d) for d in compiled["districts"]]
    packs_h = compiled["u_hard_g1"]
    packs_s_025 = compiled["g2_grid_packs"][(1.0, 0.25)][0]
    g1_pair = compiled["g2_grid_packs"][(1.0, 0.0)]
    neural_u = compiled["neural_u"]

    bundles_by_d = compile_pace_city_bundles(
        REPO_ROOT, view_cfg, packs_h, neural_u, catalogs, DEVICE, g2_anchor_packs=packs_s_025
    )
    print(
        f"  Compiled PACE bundles for {city_key}: "
        f"{[(d, bundles_by_d[d]['vocab_size'], bundles_by_d[d]['step_edges']) for d in districts]}",
        flush=True,
    )

    # Precompute clean base features once per district to avoid repeating GPU tensor extraction across 4 folds
    precomputed_base: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    precomputed_af: dict[str, np.ndarray] = {}
    for d in districts:
        nq_d = len(packs_h[d]["coords"])
        ft = build_gpu_task(neural_u[d], np.arange(nq_d), DEVICE)
        precomputed_base[d] = extract_sync_ref_competitive_features(ft, bundles_by_d[d]["ref_col_meta"], DEVICE)
        del ft
        x_af = extract_anchor_free_competitive_features(
            neural_u[d], np.arange(nq_d), bundles_by_d[d]["ref_col_meta"], DEVICE,
            geo_prior_sub=bundles_by_d[d]["geo_prior24"],
        )
        camp_geod8 = bundles_by_d[d]["geotopo14_clean"][:, :, :8]
        precomputed_af[d] = np.concatenate([x_af, camp_geod8], axis=-1).astype(np.float32)

    all_rows_out: list[dict[str, Any]] = []
    fold_audits: dict[str, Any] = {}
    fold_cache_dir = STAGE1_OUT / "fold_cache"

    for target in districts:
        f_ckpt = fold_cache_dir / f"{view_id}_{target}.json"
        if f_ckpt.is_file():
            fc_doc = read_json(f_ckpt)
            if fc_doc.get("arms") == list(PACE_ARMS):
                fold_audits[target] = fc_doc["fold_audit"]
                all_rows_out.extend(fc_doc["rows"])
                print(f"  [Resume {view_id} -> {target}] n={len(fc_doc['rows'])} loaded from fold_cache", flush=True)
                continue

        ft0 = time.monotonic()
        sources = [d for d in districts if d != target]
        src_sup = load_three_source_supervision(compiled, view_cfg, sources, target, fingerprint=True)
        pk_tgt_h = packs_h[target]
        tgt_queries = pk_tgt_h["target_candidate_queries"]
        orig_man = pk_tgt_h.get("decision_manifest")

        res_sync_ref = fit_pace_sync_ref_xgb_3seeds(
            seeds, sources, target, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            use_geoprior_and_geotopo=False,
            precomputed_base=precomputed_base,
        )
        res_sync_geo = fit_pace_sync_ref_xgb_3seeds(
            seeds, sources, target, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            use_geoprior_and_geotopo=True,
            precomputed_base=precomputed_base,
        )
        res_af_geo = fit_pace_anchor_free_xgb_3seeds(
            seeds, sources, target, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            precomputed_af=precomputed_af,
        )

        # Primary peak streamlined PACE-Zone (`enable_block_diffusion=True`, pure `G1 (1.0, 0.0)` decoder)
        m2_primary = calibrate_pace_scorer_on_sources(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref, res_sync_geo, res_af_geo,
            enable_block_diffusion=True,
        )
        tpk_primary, cal_primary = calibrate_pace_g1_decoder(
            g1_pair, m2_primary["psi_full"], src_sup, sources, target, m2_primary["va_lg"], m2_primary["va_at"]
        )

        # No-diffusion ablation toggle (`enable_block_diffusion=False`, pure `G1 (1.0, 0.0)` decoder)
        if float(m2_primary["alpha_prop"]) == 0.0:
            m2_nodiff = m2_primary
            tpk_nodiff, cal_nodiff = tpk_primary, cal_primary
        else:
            m2_nodiff = calibrate_pace_scorer_on_sources(
                sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
                res_sync_ref, res_sync_geo, res_af_geo,
                enable_block_diffusion=False,
            )
            tpk_nodiff, cal_nodiff = calibrate_pace_g1_decoder(
                g1_pair, m2_nodiff["psi_full"], src_sup, sources, target, m2_nodiff["va_lg"], m2_nodiff["va_at"]
            )

        # Exit `fit_source` BEFORE decoding held-out target
        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=view_id)

        pr_pri, aud_pri = decode_pace_target(
            tpk_primary, cal_primary, tgt_queries, m2_primary["tgt_lg"], m2_primary["tgt_at"],
            arm_label="PACEZone_XGB", orig_manifest=orig_man,
        )
        pr_nd, aud_nd = decode_pace_target(
            tpk_nodiff, cal_nodiff, tgt_queries, m2_nodiff["tgt_lg"], m2_nodiff["tgt_at"],
            arm_label="PACEZone_XGB_NoDiff", orig_manifest=orig_man,
        )
        assert aud_pri["policy_violations"] == 0 and aud_pri["empty_predictions"] == 0
        assert aud_nd["policy_violations"] == 0 and aud_nd["empty_predictions"] == 0

        conf_pri = compute_marginal_confidences(tpk_primary, tgt_queries, m2_primary["tgt_lg"], pr_pri)
        conf_nd = compute_marginal_confidences(tpk_nodiff, tgt_queries, m2_nodiff["tgt_lg"], pr_nd)

        fold_audits[target] = {
            "sources": sources,
            "source_supervision_sha256": {sd: src_sup[sd]["source_sha256"] for sd in sources},
            "n_target_queries": int(len(tgt_queries)),
            "selected_tau0": m2_primary["tau0"],
            "selected_beta_geo": m2_primary["beta_geo"],
            "selected_alpha_prop": m2_primary["alpha_prop"],
            "nodiff_alpha_prop": m2_nodiff["alpha_prop"],
            "mean_psi_tgt": round(float(np.mean(m2_primary["psi_tgt"])), 4),
            "arm_audits": {
                "PACEZone_XGB": aud_pri,
                "PACEZone_XGB_NoDiff": aud_nd,
            },
            "calibrated_decoders": {
                "PACEZone_XGB": serialize_cal_slim(cal_primary),
                "PACEZone_XGB_NoDiff": serialize_cal_slim(cal_nodiff),
            },
            "elapsed_sec": round(time.monotonic() - ft0, 2),
        }

        fold_rows: list[dict[str, Any]] = []
        for ri, q in enumerate(tgt_queries):
            q = int(q)
            rr = pk_tgt_h["rule_records"][q]
            fold_rows.append({
                "district": target,
                "q": q,
                "query_index": q,
                "site_id": str(pk_tgt_h["site_ids"][q]),
                "group": str(pk_tgt_h["groups"][q]),
                "rule_known": bool(rr["rule_known"] and rr["rule_school_ids"]),
                "psi_pace": round(float(m2_primary["psi_tgt"][ri]), 6),
                "predictions": {
                    "PACEZone_XGB": pr_pri[ri],
                    "PACEZone_XGB_NoDiff": pr_nd[ri],
                },
                "confidences": {
                    "PACEZone_XGB": conf_pri[ri],
                    "PACEZone_XGB_NoDiff": conf_nd[ri],
                },
            })

        write_stage1_json(
            f_ckpt,
            {"arms": list(PACE_ARMS), "fold_audit": fold_audits[target], "rows": fold_rows},
            STAGE1_OUT,
        )
        all_rows_out.extend(fold_rows)

        print(
            f"  [{view_id} -> {target}] n={len(tgt_queries)} | "
            f"tau0={m2_primary['tau0']}, beta_geo={m2_primary['beta_geo']}, "
            f"alpha_prop={m2_primary['alpha_prop']} | ({fold_audits[target]['elapsed_sec']}s)",
            flush=True,
        )
        del res_sync_ref, res_sync_geo, res_af_geo
        gc.collect()

    out_doc = {
        "schema": "pace_zone_final_stage1_v2",
        "view_id": view_id,
        "city_key": city_key,
        "seeds": seeds,
        "arms": list(PACE_ARMS),
        "n_rows": len(all_rows_out),
        "fold_audits": fold_audits,
        "rows": all_rows_out,
    }
    write_stage1_json(pred_path, out_doc, STAGE1_OUT)
    del compiled, bundles_by_d, precomputed_base, precomputed_af
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "view_id": view_id,
        "pred_file": pred_path.relative_to(STAGE1_OUT).as_posix(),
        "pred_sha256": sha256_file(pred_path),
        "n_rows": len(all_rows_out),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    t0 = time.monotonic()
    reg = load_registry()
    set_guard_stage("public_inputs", None, None, allow_supervision=False, active_view="catalog")
    catalogs = load_public_catalogs(REPO_ROOT)

    view_summaries = [run_view(v, reg, catalogs) for v in reg["views"]]

    set_guard_stage("seal", None, None, allow_supervision=False, active_view="seal")
    opened_doc = {
        "schema": "pace_zone_opened_files_audit_v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "opened_files_count": len(_GUARD_STATE["opened_files"]),
        "opened_files": sorted(_GUARD_STATE["opened_files"]),
    }
    audit_path = STAGE1_OUT / "opened_files_audit.json"
    write_stage1_json(audit_path, opened_doc, STAGE1_OUT)

    seal_doc = {
        "schema": "pace_zone_stage1_seal_v2",
        "created_utc": opened_doc["created_utc"],
        "script_sha256": sha256_file(Path(__file__)),
        "opened_files_audit_sha256": sha256_file(audit_path),
        "arms": list(PACE_ARMS),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "views": view_summaries,
    }
    write_stage1_json(STAGE1_OUT / "seal_stage1.json", seal_doc, STAGE1_OUT)
    print(f"\n[DONE] Sealed PACE-Zone Stage-1 in {seal_doc['elapsed_sec']}s -> {STAGE1_OUT}", flush=True)


if __name__ == "__main__":
    main()
