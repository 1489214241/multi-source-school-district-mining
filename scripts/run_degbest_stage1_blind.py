"""Stage-1 12-fold runner for the project's fixed-aggregation proxy and DE tree ensemble.

Strictly enforces Stage-1 Gold-blindness via `audit_guard.py` (blocking `data/gold/` and external Gold paths),
producing predictions and cryptographic SHA-256 seals across all 12 districts (`9,772` target rows) for:
  1. `DE_GBeST_AutoRegime`               : Full Two-Stage `DE-GBeST` (Zero-Declaration AutoRegime)
  2. `DE_GBeST_KnownRegime`              : Full Two-Stage `DE-GBeST` (KnownRegime)
  3. `DEGBeST_S1_DualSetAttn`            : Ablation: Stage-1 `DE-GBeST` (`UHC10` + Dual-Geometry) w/o Stage-2 Arena
  4. `DEGBeST_S1_ObliviousOnly`          : Ablation: Single-Geometry Oblivious Set-Tree (`UHC10` + `CatBoost`)
  5. `DEGBeST_S1_SketchOnly`             : Ablation: Single-Geometry Weighted-Sketch Set-Tree (`UHC10` + `XGBoost`)
  6. `DEGBeST_S1_BaseDualGeom`           : Ablation: Dual-Geometry Set-Tree w/o `UHC10` Dual-Set Attention Operators
  7. `DE_GBeST_Marginal`                 : Ablation: Full `DE-GBeST` Scorer w/o Module-03 Expected-Jaccard Set Decoder
  8. `GBeST_ICML21_AutoRegime`           : Local fixed-aggregation LightGBM proxy + Module-03 AutoRegime
  9. `GBeST_ICML21_Marginal`             : Same LightGBM proxy + marginal thresholding
  10. `Hybrid_SetTabM_DEGBeST_AutoRegime`: Equal-Logit Blend (`0.5 Set-TabM + 0.5 DE-GBeST`) + Module-03 AutoRegime
  11. `SetTabM_AutoRegime`               : Reloaded 36-ckpt Neural Yardstick (`max_reload_err == 0.0`)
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
    read_json,
    set_guard_stage,
    sha256_file,
)

STUDY_DIR = REPO_ROOT / "outputs" / "degbest_study_20261130"
STAGE1_OUT = STUDY_DIR / "stage1_blind"
install_blind_audit_hook(
    write_root=STAGE1_OUT,
    blocked_external_roots=(REPO_ROOT.parent / "学区划片描述",),
)

import gc  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from multisource_zoning.baselines import calibrate_marginal_on_sources, decode_marginal_target  # noqa: E402
from multisource_zoning.de_gbest import (  # noqa: E402
    fit_degbest_suite_3seeds,
    fit_vanilla_gbest_icml21_3seeds,
    prepare_degbest_fold_data,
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

STAGE1_ARMS = [
    "DE_GBeST_AutoRegime",
    "DE_GBeST_KnownRegime",
    "DEGBeST_S1_DualSetAttn",
    "DEGBeST_S1_ObliviousOnly",
    "DEGBeST_S1_SketchOnly",
    "DEGBeST_S1_BaseDualGeom",
    "DE_GBeST_Marginal",
    "GBeST_ICML21_AutoRegime",
    "GBeST_ICML21_Marginal",
    "Hybrid_SetTabM_DEGBeST_AutoRegime",
    "SetTabM_AutoRegime",
]


def run_view(view_cfg: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    view_id = str(view_cfg["view_id"])
    city_regime = str(view_cfg["city_regime"])
    seeds = [int(s) for s in registry["seeds"]]

    pred_path = STAGE1_OUT / "predictions" / f"predictions_{view_id}.json"
    if pred_path.is_file():
        cached_doc = read_json(pred_path)
        if len(cached_doc.get("fold_audits", {})) == 4 and cached_doc.get("rows_count", 0) == len(cached_doc.get("rows", [])):
            print(
                f"=== [DE-GBeST Stage-1 Blind] Resuming completed `{view_id}` ({cached_doc['rows_count']} rows) ===",
                flush=True,
            )
            return {
                "view_id": view_id,
                "pred_file": pred_path.relative_to(STAGE1_OUT).as_posix(),
                "pred_sha256": sha256_file(pred_path),
                "rows_count": int(cached_doc["rows_count"]),
                "max_reload_err": float(cached_doc["max_reload_err"]),
                "elapsed_sec": round(sum(float(fa.get("fold_elapsed_sec", 0.0)) for fa in cached_doc["fold_audits"].values()), 2),
            }

    print(f"\n=== [DE-GBeST Stage-1 Blind] Loading `{view_id}` (device={DEVICE}) ===", flush=True)
    compiled = load_compiled_city_view(view_cfg, registry)
    districts = compiled["districts"]
    neural_u = compiled["neural_u"]

    all_rows_out: list[dict[str, Any]] = []
    fold_audits: dict[str, Any] = {}
    view_max_reload_err = 0.0

    for target in districts:
        fold_cache_path = STAGE1_OUT / "fold_cache" / f"{view_id}_{target}.json"
        if fold_cache_path.is_file():
            fc = read_json(fold_cache_path)
            all_rows_out.extend(fc["rows"])
            fold_audits[target] = fc["fold_audit"]
            view_max_reload_err = max(view_max_reload_err, float(fc["fold_audit"]["max_reload_err"]))
            print(f"  [{view_id} | {target}] Resumed from fold_cache ({len(fc['rows'])} rows)", flush=True)
            continue

        ft0 = time.monotonic()
        sources = [d for d in districts if d != target]
        src_sup = load_three_source_supervision(compiled, view_cfg, sources, target)
        pk_tgt_h = compiled["u_hard_g1"][target]
        tgt_queries = pk_tgt_h["target_candidate_queries"]
        orig_man = pk_tgt_h.get("decision_manifest")

        # 1. Reload Set-TabM 36-ckpt yardstick (`max_reload_err == 0.0`)
        fold_gpu = build_fold_gpu_cache(
            sources, neural_u, compiled["u_hard_g1"], src_sup, neural_u[target], tgt_queries, DEVICE
        )
        res_tm = reload_set_tabm_3seeds(
            seeds=seeds,
            sources=sources,
            packs_by_sd=compiled["u_hard_g1"],
            src_sup=src_sup,
            fold_gpu=fold_gpu,
            ckpt_fold_dir=REPO_ROOT / str(view_cfg["checkpoints_dir"]) / target,
            device=DEVICE,
        )
        del fold_gpu
        view_max_reload_err = max(view_max_reload_err, float(res_tm["max_reload_err"]))

        # 2. Extract synchronized `GBeST` & `DE-GBeST` features & fit 3-seed suites under `fit_source`
        fd = prepare_degbest_fold_data(
            seeds,
            sources,
            neural_u,
            compiled["u_hard_g1"],
            src_sup,
            neural_u[target],
            pk_tgt_h,
            tgt_queries,
            DEVICE,
        )
        res_van = fit_vanilla_gbest_icml21_3seeds(seeds, sources, compiled["u_hard_g1"], src_sup, fd)
        deg_suite = fit_degbest_suite_3seeds(
            seeds,
            sources,
            compiled["u_hard_g1"],
            src_sup,
            neural_u,
            pk_tgt_h,
            neural_u[target],
            tgt_queries,
            fd,
            DEVICE,
        )
        res_base_dg = deg_suite["s1_base_dual_geom"]
        res_obl = deg_suite["s1_oblivious_uhc10"]
        res_sk = deg_suite["s1_sketch_uhc10"]
        res_s1_dsa = deg_suite["s1_dual_set_attn"]
        res_deg = deg_suite["de_gbest_full"]
        del fd

        # 3. Calibrate Module-03 Expected-Jaccard & Marginal decoders strictly on 3 sources (`fit_source`)
        deg_k_tpk, deg_k_cal, deg_a_tpk, deg_a_cal = calibrate_both_known_and_auto_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_deg["va_lg"], res_deg["va_at"]),
            sources,
            target,
            city_regime=city_regime,
        )
        dsa_tpk, dsa_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_s1_dsa["va_lg"], res_s1_dsa["va_at"]),
            sources,
            target,
        )
        obl_tpk, obl_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_obl["va_lg"], res_obl["va_at"]),
            sources,
            target,
        )
        sk_tpk, sk_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_sk["va_lg"], res_sk["va_at"]),
            sources,
            target,
        )
        bdg_tpk, bdg_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_base_dg["va_lg"], res_base_dg["va_at"]),
            sources,
            target,
        )
        van_tpk, van_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_van["va_lg"], res_van["va_at"]),
            sources,
            target,
        )
        tm_tpk, tm_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, res_tm["va_lg"], res_tm["va_at"]),
            sources,
            target,
        )

        hyb_va_lg = {sd: (0.5 * res_tm["va_lg"][sd] + 0.5 * res_deg["va_lg"][sd]) for sd in sources}
        hyb_tgt_lg = 0.5 * res_tm["tgt_lg"] + 0.5 * res_deg["tgt_lg"]
        hyb_tpk, hyb_cal = calibrate_auto_only_standalone(
            compiled["g2_grid_packs"],
            attach_source_val_preds(src_sup, sources, hyb_va_lg, res_deg["va_at"]),
            sources,
            target,
        )

        deg_m_allow, deg_m_tau, _ = calibrate_marginal_on_sources(
            compiled["u_hard_g1"],
            src_sup,
            sources,
            {sd: sigmoid_np(res_deg["va_lg"][sd]) for sd in sources},
        )
        van_m_allow, van_m_tau, _ = calibrate_marginal_on_sources(
            compiled["u_hard_g1"],
            src_sup,
            sources,
            {sd: sigmoid_np(res_van["va_lg"][sd]) for sd in sources},
        )

        # 4. Exit `fit_source` BEFORE decoding held-out target!
        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=view_id)

        pr_deg_auto, aud_deg_auto, ej_deg_auto = decode_target_unified(
            deg_a_tpk,
            deg_a_cal,
            tgt_queries,
            res_deg["tgt_lg"],
            res_deg["tgt_at"],
            ablation_regime=deg_a_cal.get("ablation_regime"),
            arm_label="DE_GBeST_AutoRegime",
            orig_manifest=orig_man,
            return_confidences=True,
        )
        pr_deg_known, aud_deg_known, ej_deg_known = decode_target_unified(
            deg_k_tpk,
            deg_k_cal,
            tgt_queries,
            res_deg["tgt_lg"],
            res_deg["tgt_at"],
            ablation_regime=deg_k_cal.get("ablation_regime"),
            arm_label="DE_GBeST_KnownRegime",
            orig_manifest=orig_man,
            return_confidences=True,
        )
        pr_dsa, aud_dsa = decode_target_unified(
            dsa_tpk,
            dsa_cal,
            tgt_queries,
            res_s1_dsa["tgt_lg"],
            res_s1_dsa["tgt_at"],
            ablation_regime=dsa_cal.get("ablation_regime"),
            arm_label="DEGBeST_S1_DualSetAttn",
            orig_manifest=orig_man,
            return_confidences=False,
        )
        pr_obl, aud_obl = decode_target_unified(
            obl_tpk,
            obl_cal,
            tgt_queries,
            res_obl["tgt_lg"],
            res_obl["tgt_at"],
            ablation_regime=obl_cal.get("ablation_regime"),
            arm_label="DEGBeST_S1_ObliviousOnly",
            orig_manifest=orig_man,
            return_confidences=False,
        )
        pr_sk, aud_sk = decode_target_unified(
            sk_tpk,
            sk_cal,
            tgt_queries,
            res_sk["tgt_lg"],
            res_sk["tgt_at"],
            ablation_regime=sk_cal.get("ablation_regime"),
            arm_label="DEGBeST_S1_SketchOnly",
            orig_manifest=orig_man,
            return_confidences=False,
        )
        pr_bdg, aud_bdg = decode_target_unified(
            bdg_tpk,
            bdg_cal,
            tgt_queries,
            res_base_dg["tgt_lg"],
            res_base_dg["tgt_at"],
            ablation_regime=bdg_cal.get("ablation_regime"),
            arm_label="DEGBeST_S1_BaseDualGeom",
            orig_manifest=orig_man,
            return_confidences=False,
        )
        pr_deg_marg, aud_deg_marg = decode_marginal_target(
            pk_tgt_h,
            tgt_queries,
            sigmoid_np(res_deg["tgt_lg"]),
            deg_m_allow,
            deg_m_tau,
            arm_label="DE_GBeST_Marginal",
            orig_manifest=orig_man,
        )
        pr_van_auto, aud_van_auto, ej_van_auto = decode_target_unified(
            van_tpk,
            van_cal,
            tgt_queries,
            res_van["tgt_lg"],
            res_van["tgt_at"],
            ablation_regime=van_cal.get("ablation_regime"),
            arm_label="GBeST_ICML21_AutoRegime",
            orig_manifest=orig_man,
            return_confidences=True,
        )
        pr_van_marg, aud_van_marg = decode_marginal_target(
            pk_tgt_h,
            tgt_queries,
            sigmoid_np(res_van["tgt_lg"]),
            van_m_allow,
            van_m_tau,
            arm_label="GBeST_ICML21_Marginal",
            orig_manifest=orig_man,
        )
        pr_hyb, aud_hyb, ej_hyb = decode_target_unified(
            hyb_tpk,
            hyb_cal,
            tgt_queries,
            hyb_tgt_lg,
            res_deg["tgt_at"],
            ablation_regime=hyb_cal.get("ablation_regime"),
            arm_label="Hybrid_SetTabM_DEGBeST_AutoRegime",
            orig_manifest=orig_man,
            return_confidences=True,
        )
        pr_tm, aud_tm, ej_tm = decode_target_unified(
            tm_tpk,
            tm_cal,
            tgt_queries,
            res_tm["tgt_lg"],
            res_tm["tgt_at"],
            ablation_regime=tm_cal.get("ablation_regime"),
            arm_label="SetTabM_AutoRegime",
            orig_manifest=orig_man,
            return_confidences=True,
        )

        for ax in (
            aud_deg_auto,
            aud_deg_known,
            aud_dsa,
            aud_obl,
            aud_sk,
            aud_bdg,
            aud_deg_marg,
            aud_van_auto,
            aud_van_marg,
            aud_hyb,
            aud_tm,
        ):
            assert ax["policy_violations"] == 0 and ax["empty_predictions"] == 0

        mg_deg = compute_marginal_confidences(deg_a_tpk, tgt_queries, res_deg["tgt_lg"], pr_deg_auto)
        mg_tm = compute_marginal_confidences(tm_tpk, tgt_queries, res_tm["tgt_lg"], pr_tm)
        mg_hyb = compute_marginal_confidences(hyb_tpk, tgt_queries, hyb_tgt_lg, pr_hyb)

        sids = pk_tgt_h["site_ids"]
        grps = pk_tgt_h["groups"]
        fold_rows: list[dict[str, Any]] = []
        for ri, q in enumerate(tgt_queries):
            q = int(q)
            fold_rows.append(
                {
                    "district": target,
                    "q": q,
                    "query_index": q,
                    "site_id": str(sids[q]),
                    "group": str(grps[q]),
                    "ej_conf_auto": round(float(ej_deg_auto[ri]), 6),
                    "marg_conf_auto": float(mg_deg[ri]),
                    "ej_conf_known": round(float(ej_deg_known[ri]), 6),
                    "marg_conf_known": float(mg_deg[ri]),
                    "ej_conf_degbest": round(float(ej_deg_auto[ri]), 6),
                    "marg_conf_degbest": float(mg_deg[ri]),
                    "ej_conf_degbest_known": round(float(ej_deg_known[ri]), 6),
                    "ej_conf_gbest_icml21": round(float(ej_van_auto[ri]), 6),
                    "ej_conf_settabm": round(float(ej_tm[ri]), 6),
                    "marg_conf_settabm": float(mg_tm[ri]),
                    "ej_conf_hybrid": round(float(ej_hyb[ri]), 6),
                    "marg_conf_hybrid": float(mg_hyb[ri]),
                    "predictions": {
                        "DE_GBeST_AutoRegime": pr_deg_auto[ri],
                        "DE_GBeST_KnownRegime": pr_deg_known[ri],
                        "DEGBeST_S1_DualSetAttn": pr_dsa[ri],
                        "DEGBeST_S1_ObliviousOnly": pr_obl[ri],
                        "DEGBeST_S1_SketchOnly": pr_sk[ri],
                        "DEGBeST_S1_BaseDualGeom": pr_bdg[ri],
                        "DE_GBeST_Marginal": pr_deg_marg[ri],
                        "GBeST_ICML21_AutoRegime": pr_van_auto[ri],
                        "GBeST_ICML21_Marginal": pr_van_marg[ri],
                        "Hybrid_SetTabM_DEGBeST_AutoRegime": pr_hyb[ri],
                        "SetTabM_AutoRegime": pr_tm[ri],
                    },
                }
            )
        all_rows_out.extend(fold_rows)

        fold_audits[target] = {
            "sources": sources,
            "query_count": int(len(tgt_queries)),
            "set_tabm_ckpt_sha256": res_tm["ckpt_sha256"],
            "max_reload_err": float(res_tm["max_reload_err"]),
            "degbest_selected_alpha_nc": float(res_deg["selected_alpha_nc"]),
            "degbest_selected_s2_iters": list(res_deg["selected_s2_iters"]),
            "degbest_src_val_jaccard": round(float(deg_a_cal["source_val_metrics"]["jaccard"]), 6),
            "gbest_icml21_src_val_jaccard": round(float(van_cal["source_val_metrics"]["jaccard"]), 6),
            "settabm_src_val_jaccard": round(float(tm_cal["source_val_metrics"]["jaccard"]), 6),
            "zero_violations_all_arms": True,
            "fold_elapsed_sec": round(time.monotonic() - ft0, 2),
        }
        write_stage1_json(
            fold_cache_path,
            {"rows": fold_rows, "fold_audit": fold_audits[target]},
            STAGE1_OUT,
        )
        print(
            f"  [{view_id} | {target}] src_val J: DE-GBeST={deg_a_cal['source_val_metrics']['jaccard']*100:.2f}% | "
            f"GBeST(ICML21)={van_cal['source_val_metrics']['jaccard']*100:.2f}% | "
            f"SetTabM={tm_cal['source_val_metrics']['jaccard']*100:.2f}% | "
            f"alpha_nc={res_deg['selected_alpha_nc']:.2f}, s2_it={res_deg['selected_s2_iters']} [{time.monotonic()-ft0:.1f}s]",
            flush=True,
        )

    pred_doc = {
        "schema": "degbest_vs_gbest_icml21_stage1_v1",
        "view_id": view_id,
        "device": str(DEVICE),
        "arms": STAGE1_ARMS,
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
        "schema": "degbest_stage1_seal_v1",
        "sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(DEVICE),
        "elapsed_sec": round(time.monotonic() - t_all, 2),
        "max_reload_err": max(v["max_reload_err"] for v in views_summary),
        "opened_files_audit_sha256": sha256_file(audit_path),
        "views": views_summary,
    }
    write_stage1_json(seal_path, seal_doc, STAGE1_OUT)
    print(f"\n=== [DE-GBeST Stage-1 SEALED] elapsed={seal_doc['elapsed_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
