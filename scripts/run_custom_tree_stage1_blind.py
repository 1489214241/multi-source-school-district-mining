"""Stage-1 Gold-Blind 12-Fold Runner for Custom Set-Tree (`SA-SetTree`) vs `Set-TabM` & Fair Strong Trees.

Strictly enforces Stage-1 Gold-blindness via `audit_guard.py` (blocking `data/gold/` and external Gold paths),
producing predictions and cryptographic SHA-256 seals across all 12 districts (`9,772` target rows) for:
  1. `SA_SetTree_AutoRegime`               : Custom 2-Stage Spatial-Arena Coupled Set-Tree (Zero-Declaration AutoRegime)
  2. `SA_SetTree_KnownRegime`              : Custom 2-Stage Spatial-Arena Coupled Set-Tree (KnownRegime)
  3. `SetTree_S1_DualMonoODT`              : Ablation 1: Stage-1 Dual-Margin Monotonic Ordered Oblivious Tree + AutoRegime
  4. `SetTree_S1_CoupledNCSet`             : Ablation 2: Stage-1 Coupled Non-Cannibalizing Set-Boundary Tree + AutoRegime
  5. `SA_SetTree_Marginal`                 : Ablation 3: Full `SA-SetTree` w/o Module-03 Expected-Jaccard Set Decoder
  6. `Fair_CatBoost_AutoRegime`            : Off-the-shelf `CatBoost` + Full Rival Features + Module-03 AutoRegime
  7. `Fair_LGBM_AutoRegime`                : Off-the-shelf `LightGBM` + Full Rival Features + Module-03 AutoRegime
  8. `Fair_XGBoost_AutoRegime`             : Off-the-shelf `XGBoost`  + Full Rival Features + Module-03 AutoRegime
  9. `Fair_LambdaMART_AutoRegime`          : Off-the-shelf `LambdaMART` Ranker + Full Rival Features + Module-03 AutoRegime
  10. `Hybrid_SetTabM_SASetTree_AutoRegime`: Equal-Logit Blend (`0.5 Set-TabM + 0.5 SA-SetTree`) + Module-03 AutoRegime
  11. `SetTabM_AutoRegime`                 : Reloaded 36-ckpt Neural Champion (`Set-TabM` AutoRegime)
  12. `SetTabM_KnownRegime`                : Reloaded 36-ckpt Neural Champion (`Set-TabM` KnownRegime)
  13. `B3_HistGBDT`                        : Original `HistGBDT` Marginal Baseline
  14. `B0_PolicyOnly`                      : Pure Symbolic Policy Feasible Baseline
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
sys.dont_write_bytecode = True

_SCRIPT_REPO = Path(__file__).resolve().parents[1]
_SRC_DIR = _SCRIPT_REPO / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.audit_guard import (  # noqa: E402
    REPO_ROOT,
    _GUARD_STATE,
    install_blind_audit_hook,
    load_registry,
    set_guard_stage,
    sha256_file,
)

STUDY_DIR = REPO_ROOT / "outputs" / "custom_tree_study_20261130"
STAGE1_OUT = STUDY_DIR / "stage1_blind"
install_blind_audit_hook(write_root=STAGE1_OUT)

import gc  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from multisource_zoning.baselines import (  # noqa: E402
    calibrate_marginal_on_sources,
    decode_marginal_target,
    fit_hist_gbdt_3seeds_on_sources,
    infer_hist_gbdt_3seeds_target,
    predict_b0_policy_only,
)
from multisource_zoning.custom_set_tree import (  # noqa: E402
    _prepare_fold_tree_data,
    fit_off_the_shelf_trees,
    fit_sa_set_tree_suite_3seeds,
)
from multisource_zoning.decoder import (  # noqa: E402
    calibrate_auto_only_standalone,
    calibrate_both_known_and_auto_standalone,
    decode_target_unified,
)
from multisource_zoning.schemas import sigmoid_np  # noqa: E402
from multisource_zoning.set_tabm import build_fold_gpu_cache, reload_set_tabm_3seeds  # noqa: E402
from multisource_zoning.v13_data import (  # noqa: E402
    attach_source_val_preds,
    compute_marginal_confidences,
    load_compiled_city_view,
    load_three_source_supervision,
    write_stage1_json,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_view(view_cfg: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    view_id = str(view_cfg["view_id"])
    city_regime = str(view_cfg["city_regime"])
    seeds = [int(s) for s in registry["seeds"]]

    print(f"\n=== [Custom-Tree Stage-1 Blind] Loading `{view_id}` (device={DEVICE}) ===", flush=True)
    compiled = load_compiled_city_view(view_cfg, registry)
    districts = compiled["districts"]
    neural_u = compiled["neural_u"]

    pred_path = STAGE1_OUT / "predictions" / f"predictions_{view_id}.json"
    all_rows_out: list[dict[str, Any]] = []
    fold_audits: dict[str, Any] = {}
    view_max_reload_err = 0.0

    for target in districts:
        ft0 = time.monotonic()
        sources = [d for d in districts if d != target]
        src_sup = load_three_source_supervision(compiled, view_cfg, sources, target)
        pk_tgt_h = compiled["u_hard_g1"][target]
        tgt_queries = pk_tgt_h["target_candidate_queries"]
        orig_man = pk_tgt_h.get("decision_manifest")

        # 1. Reload Set-TabM 36-ckpt yardstick
        fold_gpu = build_fold_gpu_cache(
            sources, neural_u, compiled["u_hard_g1"], src_sup, neural_u[target], tgt_queries, DEVICE
        )
        res_tm = reload_set_tabm_3seeds(
            seeds=seeds, sources=sources, packs_by_sd=compiled["u_hard_g1"], src_sup=src_sup,
            fold_gpu=fold_gpu, ckpt_fold_dir=REPO_ROOT / str(view_cfg["checkpoints_dir"]) / target, device=DEVICE,
        )
        del fold_gpu
        view_max_reload_err = max(view_max_reload_err, float(res_tm["max_reload_err"]))

        # 2. Extract tree features & fit Fair Off-the-Shelf Strong Trees + Custom `SA-SetTree` Suite
        fd = _prepare_fold_tree_data(
            seeds, sources, neural_u, compiled["u_hard_g1"], src_sup,
            neural_u[target], pk_tgt_h, tgt_queries, DEVICE,
        )
        res_cb = fit_off_the_shelf_trees("catboost", seeds, sources, compiled["u_hard_g1"], src_sup, fd)
        res_lgb = fit_off_the_shelf_trees("lgbm_bin", seeds, sources, compiled["u_hard_g1"], src_sup, fd)
        res_xgb = fit_off_the_shelf_trees("xgboost", seeds, sources, compiled["u_hard_g1"], src_sup, fd)
        res_lm = fit_off_the_shelf_trees("lambdamart", seeds, sources, compiled["u_hard_g1"], src_sup, fd)

        sa_suite = fit_sa_set_tree_suite_3seeds(
            seeds, sources, compiled["u_hard_g1"], src_sup, neural_u,
            pk_tgt_h, neural_u[target], tgt_queries, fd, DEVICE,
        )
        res_s1_odt = sa_suite["s1_dual_mono_odt"]
        res_s1_nc = sa_suite["s1_coupled_ncset"]
        res_sa = sa_suite["sa_set_tree_full"]
        del fd

        # 3. Fit original B3_HistGBDT baseline
        gbdt_fit = fit_hist_gbdt_3seeds_on_sources(seeds, sources, neural_u, compiled["u_hard_g1"], src_sup, DEVICE)

        # 4. Calibrate Module-03 decoders strictly on 3 sources (`fit_source`)
        tm_k_tpk, tm_k_cal, tm_a_tpk, tm_a_cal = calibrate_both_known_and_auto_standalone(
            compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_tm["va_lg"], res_tm["va_at"]),
            sources, target, city_regime=city_regime,
        )
        sa_k_tpk, sa_k_cal, sa_a_tpk, sa_a_cal = calibrate_both_known_and_auto_standalone(
            compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_sa["va_lg"], res_sa["va_at"]),
            sources, target, city_regime=city_regime,
        )
        s1_odt_tpk, s1_odt_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_s1_odt["va_lg"], res_s1_odt["va_at"]),
            sources, target,
        )
        s1_nc_tpk, s1_nc_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_s1_nc["va_lg"], res_s1_nc["va_at"]),
            sources, target,
        )
        cb_tpk, cb_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_cb["va_lg"], res_cb["va_at"]),
            sources, target,
        )
        lgb_tpk, lgb_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_lgb["va_lg"], res_lgb["va_at"]),
            sources, target,
        )
        xgb_tpk, xgb_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_xgb["va_lg"], res_xgb["va_at"]),
            sources, target,
        )
        lm_tpk, lm_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_lm["va_lg"], res_lm["va_at"]),
            sources, target,
        )

        # Equal-logit Neural+Tree hybrid (`0.5 Set-TabM + 0.5 SA-SetTree`) calibrated strictly on 3 sources
        hyb_va_lg = {sd: (0.5 * res_tm["va_lg"][sd] + 0.5 * res_sa["va_lg"][sd]).astype(np.float32) for sd in sources}
        hyb_tgt_lg = (0.5 * res_tm["tgt_lg"] + 0.5 * res_sa["tgt_lg"]).astype(np.float32)
        hyb_tpk, hyb_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, hyb_va_lg, res_sa["va_at"]),
            sources, target,
        )

        # Calibrate MarginalDecoder ablation for `SA-SetTree`
        sa_va_probs = {sd: sigmoid_np(res_sa["va_lg"][sd]) for sd in sources}
        sa_m_allow, sa_m_tau, _ = calibrate_marginal_on_sources(
            compiled["u_hard_g1"], src_sup, sources, sa_va_probs
        )

        # 5. Exit `fit_source` BEFORE decoding held-out target!
        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=view_id)

        pr_sa_auto, aud_sa_auto, ej_sa_auto = decode_target_unified(
            sa_a_tpk, sa_a_cal, tgt_queries, res_sa["tgt_lg"], res_sa["tgt_at"],
            ablation_regime=sa_a_cal.get("ablation_regime"),
            arm_label="SA_SetTree_AutoRegime", orig_manifest=orig_man, return_confidences=True,
        )
        pr_sa_known, aud_sa_known, ej_sa_known = decode_target_unified(
            sa_k_tpk, sa_k_cal, tgt_queries, res_sa["tgt_lg"], res_sa["tgt_at"],
            ablation_regime=sa_k_cal.get("ablation_regime"),
            arm_label="SA_SetTree_KnownRegime", orig_manifest=orig_man, return_confidences=True,
        )
        pr_s1_odt, aud_s1_odt = decode_target_unified(
            s1_odt_tpk, s1_odt_cal, tgt_queries, res_s1_odt["tgt_lg"], res_s1_odt["tgt_at"],
            ablation_regime=s1_odt_cal.get("ablation_regime"),
            arm_label="SetTree_S1_DualMonoODT", orig_manifest=orig_man, return_confidences=False,
        )
        pr_s1_nc, aud_s1_nc = decode_target_unified(
            s1_nc_tpk, s1_nc_cal, tgt_queries, res_s1_nc["tgt_lg"], res_s1_nc["tgt_at"],
            ablation_regime=s1_nc_cal.get("ablation_regime"),
            arm_label="SetTree_S1_CoupledNCSet", orig_manifest=orig_man, return_confidences=False,
        )
        pr_sa_marg, aud_sa_marg = decode_marginal_target(
            pk_tgt_h, tgt_queries, sigmoid_np(res_sa["tgt_lg"]), sa_m_allow, sa_m_tau,
            arm_label="SA_SetTree_Marginal", orig_manifest=orig_man,
        )
        pr_cb, aud_cb = decode_target_unified(
            cb_tpk, cb_cal, tgt_queries, res_cb["tgt_lg"], res_cb["tgt_at"],
            ablation_regime=cb_cal.get("ablation_regime"),
            arm_label="Fair_CatBoost_AutoRegime", orig_manifest=orig_man, return_confidences=False,
        )
        pr_lgb, aud_lgb = decode_target_unified(
            lgb_tpk, lgb_cal, tgt_queries, res_lgb["tgt_lg"], res_lgb["tgt_at"],
            ablation_regime=lgb_cal.get("ablation_regime"),
            arm_label="Fair_LGBM_AutoRegime", orig_manifest=orig_man, return_confidences=False,
        )
        pr_xgb, aud_xgb = decode_target_unified(
            xgb_tpk, xgb_cal, tgt_queries, res_xgb["tgt_lg"], res_xgb["tgt_at"],
            ablation_regime=xgb_cal.get("ablation_regime"),
            arm_label="Fair_XGBoost_AutoRegime", orig_manifest=orig_man, return_confidences=False,
        )
        pr_lm, aud_lm = decode_target_unified(
            lm_tpk, lm_cal, tgt_queries, res_lm["tgt_lg"], res_lm["tgt_at"],
            ablation_regime=lm_cal.get("ablation_regime"),
            arm_label="Fair_LambdaMART_AutoRegime", orig_manifest=orig_man, return_confidences=False,
        )
        pr_hyb, aud_hyb, ej_hyb = decode_target_unified(
            hyb_tpk, hyb_cal, tgt_queries, hyb_tgt_lg, res_sa["tgt_at"],
            ablation_regime=hyb_cal.get("ablation_regime"),
            arm_label="Hybrid_SetTabM_SASetTree_AutoRegime", orig_manifest=orig_man, return_confidences=True,
        )
        pr_tm_auto, aud_tm_auto, ej_tm_auto = decode_target_unified(
            tm_a_tpk, tm_a_cal, tgt_queries, res_tm["tgt_lg"], res_tm["tgt_at"],
            ablation_regime=tm_a_cal.get("ablation_regime"),
            arm_label="SetTabM_AutoRegime", orig_manifest=orig_man, return_confidences=True,
        )
        pr_tm_known, aud_tm_known, _ = decode_target_unified(
            tm_k_tpk, tm_k_cal, tgt_queries, res_tm["tgt_lg"], res_tm["tgt_at"],
            ablation_regime=tm_k_cal.get("ablation_regime"),
            arm_label="SetTabM_KnownRegime", orig_manifest=orig_man, return_confidences=True,
        )
        pr_b3, aud_b3 = infer_hist_gbdt_3seeds_target(
            pk_tgt_h, neural_u[target], tgt_queries, gbdt_fit, DEVICE, orig_manifest=orig_man
        )
        pr_b0, aud_b0 = predict_b0_policy_only(pk_tgt_h, tgt_queries, orig_manifest=orig_man)

        aud_list = (
            aud_sa_auto, aud_sa_known, aud_s1_odt, aud_s1_nc, aud_sa_marg,
            aud_cb, aud_lgb, aud_xgb, aud_lm, aud_hyb,
            aud_tm_auto, aud_tm_known, aud_b3, aud_b0,
        )
        for ax in aud_list:
            assert ax["policy_violations"] == 0 and ax["empty_predictions"] == 0

        mg_sa_auto = compute_marginal_confidences(sa_a_tpk, tgt_queries, res_sa["tgt_lg"], pr_sa_auto)
        mg_tm_auto = compute_marginal_confidences(tm_a_tpk, tgt_queries, res_tm["tgt_lg"], pr_tm_auto)
        mg_hyb = compute_marginal_confidences(hyb_tpk, tgt_queries, hyb_tgt_lg, pr_hyb)

        sids = pk_tgt_h["site_ids"]
        grps = pk_tgt_h["groups"]
        for ri, q in enumerate(tgt_queries):
            q = int(q)
            all_rows_out.append({
                "district": target,
                "q": q,
                "query_index": q,
                "site_id": str(sids[q]),
                "group": str(grps[q]),
                "ej_conf_auto": round(float(ej_sa_auto[ri]), 6),
                "marg_conf_auto": float(mg_sa_auto[ri]),
                "ej_conf_known": round(float(ej_sa_known[ri]), 6),
                "marg_conf_known": float(mg_sa_auto[ri]),
                "ej_conf_sa_tree": round(float(ej_sa_auto[ri]), 6),
                "marg_conf_sa_tree": float(mg_sa_auto[ri]),
                "ej_conf_settabm": round(float(ej_tm_auto[ri]), 6),
                "marg_conf_settabm": float(mg_tm_auto[ri]),
                "ej_conf_hybrid": round(float(ej_hyb[ri]), 6),
                "marg_conf_hybrid": float(mg_hyb[ri]),
                "predictions": {
                    "SA_SetTree_AutoRegime": pr_sa_auto[ri],
                    "SA_SetTree_KnownRegime": pr_sa_known[ri],
                    "SetTree_S1_DualMonoODT": pr_s1_odt[ri],
                    "SetTree_S1_CoupledNCSet": pr_s1_nc[ri],
                    "SA_SetTree_Marginal": pr_sa_marg[ri],
                    "Fair_CatBoost_AutoRegime": pr_cb[ri],
                    "Fair_LGBM_AutoRegime": pr_lgb[ri],
                    "Fair_XGBoost_AutoRegime": pr_xgb[ri],
                    "Fair_LambdaMART_AutoRegime": pr_lm[ri],
                    "Hybrid_SetTabM_SASetTree_AutoRegime": pr_hyb[ri],
                    "SetTabM_AutoRegime": pr_tm_auto[ri],
                    "SetTabM_KnownRegime": pr_tm_known[ri],
                    "B3_HistGBDT": pr_b3[ri],
                    "B0_PolicyOnly": pr_b0[ri],
                },
            })

        fold_audits[target] = {
            "sources": sources,
            "query_count": int(len(tgt_queries)),
            "set_tabm_ckpt_sha256": res_tm["ckpt_sha256"],
            "max_reload_err": float(res_tm["max_reload_err"]),
            "sa_tree_selected_alpha_nc": float(res_sa["selected_alpha_nc"]),
            "sa_tree_selected_s2_iters": list(res_sa["selected_s2_iters"]),
            "sa_tree_src_val_jaccard": round(float(sa_a_cal["source_val_metrics"]["jaccard"]), 6),
            "settabm_src_val_jaccard": round(float(tm_a_cal["source_val_metrics"]["jaccard"]), 6),
            "catboost_src_val_jaccard": round(float(cb_cal["source_val_metrics"]["jaccard"]), 6),
            "lgbm_src_val_jaccard": round(float(lgb_cal["source_val_metrics"]["jaccard"]), 6),
            "hybrid_src_val_jaccard": round(float(hyb_cal["source_val_metrics"]["jaccard"]), 6),
            "zero_violations_all_14_arms": True,
            "fold_elapsed_sec": round(time.monotonic() - ft0, 2),
        }
        print(
            f"  [{view_id} | {target}] src_val J: SA_SetTree={sa_a_cal['source_val_metrics']['jaccard']*100:.2f}% | "
            f"SetTabM={tm_a_cal['source_val_metrics']['jaccard']*100:.2f}% | "
            f"CatBoost={cb_cal['source_val_metrics']['jaccard']*100:.2f}% | "
            f"alpha_nc={res_sa['selected_alpha_nc']:.2f}, s2_it={res_sa['selected_s2_iters']} [{time.monotonic()-ft0:.1f}s]",
            flush=True,
        )

    pred_doc = {
        "schema": "custom_set_tree_vs_settabm_stage1_v1",
        "view_id": view_id,
        "device": str(DEVICE),
        "arms": [
            "SA_SetTree_AutoRegime",
            "SA_SetTree_KnownRegime",
            "SetTree_S1_DualMonoODT",
            "SetTree_S1_CoupledNCSet",
            "SA_SetTree_Marginal",
            "Fair_CatBoost_AutoRegime",
            "Fair_LGBM_AutoRegime",
            "Fair_XGBoost_AutoRegime",
            "Fair_LambdaMART_AutoRegime",
            "Hybrid_SetTabM_SASetTree_AutoRegime",
            "SetTabM_AutoRegime",
            "SetTabM_KnownRegime",
            "B3_HistGBDT",
            "B0_PolicyOnly",
        ],
        "rows_count": len(all_rows_out),
        "max_reload_err": view_max_reload_err,
        "fold_audits": fold_audits,
        "rows": all_rows_out,
    }
    write_stage1_json(pred_path, pred_doc, STAGE1_OUT)

    del compiled
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "view_id": view_id,
        "pred_file": pred_path.relative_to(STAGE1_OUT).as_posix(),
        "pred_sha256": sha256_file(pred_path),
        "rows_count": len(all_rows_out),
        "max_reload_err": view_max_reload_err,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    t_all = time.monotonic()
    registry = load_registry()
    views_summary = [run_view(vcfg, registry) for vcfg in registry["views"]]

    set_guard_stage("seal", None, None, allow_supervision=False, active_view="seal")
    audit_path = STAGE1_OUT / "opened_files_audit.json"
    write_stage1_json(
        audit_path,
        {
            "opened_files_count": len(_GUARD_STATE["opened_files"]),
            "opened_files": sorted(_GUARD_STATE["opened_files"]),
            "opened_by_view": {k: sorted(v) for k, v in sorted(_GUARD_STATE["opened_by_view"].items())},
        },
        STAGE1_OUT,
    )
    seal_path = STAGE1_OUT / "seal_stage1.json"
    seal_doc = {
        "schema": "custom_set_tree_stage1_seal_v1",
        "sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(DEVICE),
        "elapsed_sec": round(time.monotonic() - t_all, 2),
        "max_reload_err": max(v["max_reload_err"] for v in views_summary),
        "opened_files_audit_sha256": sha256_file(audit_path),
        "views": views_summary,
    }
    write_stage1_json(seal_path, seal_doc, STAGE1_OUT)
    print(f"\n=== [Custom-Tree Stage-1 SEALED] elapsed={seal_doc['elapsed_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
