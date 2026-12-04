"""Stage-1 Gold-Blind 8-Fold Runner for Pure-Policy `Set-TabM` & Classical Baselines (`run_stage1_blind.py`).

Protocol:
  - 100% Pure-Policy References across Shenzhen & Changsha (8 districts, `5,978` public rows / `5,807` scored groups).
  - 100% Source-District Supervision across non-target folds (strictly isolated on `target` by `audit_guard.py`,
    with per-fold supervision tracking in `opened_supervision_by_fold`).
  - Produces predictions for `SetTabM_AutoRegime`, `SetTabM_KnownRegime`, module ablations
    (`Abl_G1_BaseRefOnly`, `Abl_MarginalDecoder`), and same-protocol baselines
    (`B0_PolicyOnly`, `B1_SpatialKNN`, `B2_BarrierLabelProp` with real OSM barrier penalties, `B3_HistGBDT`).

Usage:
  1. Fast deterministic checkpoint reload & source-only calibration (`24` `.pt` checkpoints):
     python -B -X utf8 scripts/run_stage1_blind.py --mode reload
  2. Full 8-fold x 3-seed GPU retraining from scratch:
     python -B -X utf8 scripts/run_stage1_blind.py --mode retrain
"""
from __future__ import annotations

import argparse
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
    get_opened_supervision_by_fold,
    install_blind_audit_hook,
    load_registry,
    set_audit_stage,
    sha256_file,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Gold-blind Stage-1 Set-TabM & classical baselines.")
    parser.add_argument("--mode", choices=("reload", "retrain"), default="reload")
    parser.add_argument(
        "--stage1-out",
        type=Path,
        default=None,
        help="Stage-1 output directory (defaults to `outputs/stage1_blind`).",
    )
    parser.add_argument(
        "--only-views",
        nargs="*",
        default=None,
        help="Optional subset of view_ids to run; untouched views reuse existing sealed entries in STAGE1_OUT.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    _INIT_ARGS = _parse_args()
    STAGE1_OUT = (
        _INIT_ARGS.stage1_out.expanduser().resolve()
        if _INIT_ARGS.stage1_out is not None
        else (REPO_ROOT / "outputs" / "stage1_blind").resolve()
    )
    install_blind_audit_hook(write_root=STAGE1_OUT)
else:
    _INIT_ARGS = None
    STAGE1_OUT = (REPO_ROOT / "outputs" / "stage1_blind").resolve()

import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from multisource_zoning.baselines import (  # noqa: E402
    calibrate_marginal_on_sources,
    decode_marginal_target,
    fit_barrier_label_prop_on_sources,
    fit_hist_gbdt_3seeds_on_sources,
    fit_spatial_knn_on_sources,
    infer_barrier_label_prop_target,
    infer_hist_gbdt_3seeds_target,
    infer_spatial_knn_target,
    predict_b0_policy_only,
)
from multisource_zoning.decoder import calibrate_both_known_and_auto_standalone, decode_target_unified  # noqa: E402
from multisource_zoning.schemas import sigmoid_np  # noqa: E402
from multisource_zoning.set_tabm import (  # noqa: E402
    build_fold_gpu_cache,
    reload_set_tabm_3seeds,
    train_set_tabm_3seeds,
)
from multisource_zoning.v13_data import (  # noqa: E402
    attach_source_val_preds,
    compute_marginal_confidences,
    load_compiled_city_view,
    load_three_source_supervision,
    serialize_cal_slim,
    write_stage1_json,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_view(view_cfg: dict[str, Any], registry: dict[str, Any], mode: str, stage1_out: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    view_id = str(view_cfg["view_id"])
    city_regime = str(view_cfg["city_regime"])
    seeds = [int(s) for s in registry["seeds"]]
    train_steps = int(view_cfg["train_steps"])
    eval_steps = [int(x) for x in view_cfg["eval_steps"]]

    set_audit_stage("public_inputs", None, active_view=view_id)
    print(f"\n=== [Stage-1 `{mode}`] Loading `{view_id}` (device={DEVICE}) ===", flush=True)
    compiled = load_compiled_city_view(view_cfg, registry)
    districts = [str(d) for d in compiled["districts"]]
    neural_u = compiled["neural_u"]
    g2_default_hard = compiled["g2_grid_packs"][(0.75, 0.25)][1]

    if mode == "reload":
        ckpt_dir_abs = (REPO_ROOT / str(view_cfg["checkpoints_dir"])).resolve()
        ckpt_dir_rel = str(view_cfg["checkpoints_dir"])
    else:
        ckpt_dir_abs = (stage1_out / "retrained_ckpts" / str(view_cfg["city_key"])).resolve()
        ckpt_dir_rel = ckpt_dir_abs.relative_to(REPO_ROOT).as_posix()
    pred_path = stage1_out / "predictions" / f"predictions_{view_id}.json"

    all_rows_out: list[dict[str, Any]] = []
    fold_audits: dict[str, Any] = {}
    view_max_reload_err = 0.0

    for target in districts:
        ft0 = time.monotonic()
        sources = [d for d in districts if d != target]
        set_audit_stage(
            "train_source",
            target=target,
            allowed_sup_dir=compiled["sup_dir"],
            allowed_sources=sources,
            active_view=view_id,
        )
        src_sup = load_three_source_supervision(compiled, view_cfg, sources, target)
        pk_tgt_h = compiled["u_hard_g1"][target]
        tgt_queries = pk_tgt_h["target_candidate_queries"]
        orig_man = pk_tgt_h.get("decision_manifest")

        fold_gpu = build_fold_gpu_cache(
            sources, neural_u, compiled["u_hard_g1"], src_sup, neural_u[target], tgt_queries, DEVICE
        )
        if mode == "reload":
            res = reload_set_tabm_3seeds(
                seeds=seeds,
                sources=sources,
                packs_by_sd=compiled["u_hard_g1"],
                src_sup=src_sup,
                fold_gpu=fold_gpu,
                ckpt_fold_dir=ckpt_dir_abs / target,
                device=DEVICE,
            )
        else:
            res = train_set_tabm_3seeds(
                seeds=seeds,
                train_steps=train_steps,
                eval_steps=eval_steps,
                sources=sources,
                packs_by_sd=compiled["u_hard_g1"],
                src_sup=src_sup,
                fold_gpu=fold_gpu,
                out_fold_dir=ckpt_dir_abs / target,
                device=DEVICE,
            )
        del fold_gpu
        view_max_reload_err = max(view_max_reload_err, float(res["max_reload_err"]))

        # Calibrate primary arms (`SetTabM_AutoRegime` & `SetTabM_KnownRegime`) + G1-only ablation on 3 sources
        sup_b = attach_source_val_preds(src_sup, sources, res["va_lg"], res["va_at"])
        k_tpk, k_cal, a_tpk, a_cal = calibrate_both_known_and_auto_standalone(
            compiled["g2_grid_packs"], sup_b, sources, target, city_regime=city_regime
        )
        _, _, g1_tpk, g1_cal = calibrate_both_known_and_auto_standalone(
            {(0.0, 0.0): compiled["g2_grid_packs"][(0.0, 0.0)]},
            sup_b, sources, target, city_regime=city_regime, anchor_weights=(0.0, 0.0),
        )

        # Calibrate MarginalDecoder ablation + external baselines strictly on 3 sources (`train_source`)
        va_probs_tabm = {sd: sigmoid_np(res["va_lg"][sd]) for sd in sources}
        marg_allow_m, marg_tau, marg_src_j = calibrate_marginal_on_sources(
            compiled["u_hard_g1"], src_sup, sources, va_probs_tabm
        )
        knn_fit = fit_spatial_knn_on_sources(g2_default_hard, src_sup, sources)
        lp_fit = fit_barrier_label_prop_on_sources(g2_default_hard, src_sup, sources)
        gbdt_fit = fit_hist_gbdt_3seeds_on_sources(seeds, sources, neural_u, compiled["u_hard_g1"], src_sup, DEVICE)

        # Switch to `infer_target` BEFORE decoding held-out target
        set_audit_stage("infer_target", target=target, active_view=view_id)

        pr_auto, aud_auto, ej_auto = decode_target_unified(
            a_tpk, a_cal, tgt_queries, res["tgt_lg"], res["tgt_at"],
            ablation_regime=a_cal.get("ablation_regime"),
            arm_label="SetTabM_AutoRegime", orig_manifest=orig_man, return_confidences=True,
        )
        pr_known, aud_known, ej_known = decode_target_unified(
            k_tpk, k_cal, tgt_queries, res["tgt_lg"], res["tgt_at"],
            ablation_regime=k_cal.get("ablation_regime"),
            arm_label="SetTabM_KnownRegime", orig_manifest=orig_man, return_confidences=True,
        )
        pr_g1, aud_g1 = decode_target_unified(
            g1_tpk, g1_cal, tgt_queries, res["tgt_lg"], res["tgt_at"],
            ablation_regime=g1_cal.get("ablation_regime"),
            arm_label="Abl_G1_BaseRefOnly", orig_manifest=orig_man, return_confidences=False,
        )
        pr_marg, aud_marg = decode_marginal_target(
            pk_tgt_h, tgt_queries, sigmoid_np(res["tgt_lg"]), marg_allow_m, marg_tau,
            arm_label="Abl_MarginalDecoder", orig_manifest=orig_man,
        )
        aud_marg["source_val_jaccard"] = round(marg_src_j, 6)

        pr_b0, aud_b0 = predict_b0_policy_only(pk_tgt_h, tgt_queries, orig_manifest=orig_man)
        pr_b1, aud_b1 = infer_spatial_knn_target(g2_default_hard[target], tgt_queries, knn_fit, orig_manifest=orig_man)
        pr_b2, aud_b2 = infer_barrier_label_prop_target(g2_default_hard[target], tgt_queries, lp_fit, orig_manifest=orig_man)
        pr_b3, aud_b3 = infer_hist_gbdt_3seeds_target(
            pk_tgt_h, neural_u[target], tgt_queries, gbdt_fit, DEVICE, orig_manifest=orig_man
        )
        del gbdt_fit

        mg_auto = compute_marginal_confidences(a_tpk, tgt_queries, res["tgt_lg"], pr_auto)
        mg_known = compute_marginal_confidences(k_tpk, tgt_queries, res["tgt_lg"], pr_known)

        for ri, q in enumerate(tgt_queries):
            q = int(q)
            all_rows_out.append({
                "view": view_id,
                "split": str(view_cfg["split_id"]),
                "district": target,
                "q": q,
                "site_id": str(a_tpk["site_ids"][q]),
                "group": str(a_tpk["groups"][q]),
                "ej_conf_auto": round(float(ej_auto[ri]), 6),
                "marg_conf_auto": float(mg_auto[ri]),
                "ej_conf_known": round(float(ej_known[ri]), 6),
                "marg_conf_known": float(mg_known[ri]),
                "predictions": {
                    "SetTabM_AutoRegime": pr_auto[ri],
                    "SetTabM_KnownRegime": pr_known[ri],
                    "Abl_G1_BaseRefOnly": pr_g1[ri],
                    "Abl_MarginalDecoder": pr_marg[ri],
                    "B3_HistGBDT": pr_b3[ri],
                    "B2_BarrierLabelProp": pr_b2[ri],
                    "B1_SpatialKNN": pr_b1[ri],
                    "B0_PolicyOnly": pr_b0[ri],
                },
            })

        fold_audits[target] = {
            "sources": sources,
            "target_queries": int(len(tgt_queries)),
            "elapsed_sec": round(time.monotonic() - ft0, 2),
            "max_reload_err": float(res["max_reload_err"]),
            "ckpt_sha256": res["ckpt_sha256"],
            "model_meta": res["meta"],
            "cals": {
                "SetTabM_AutoRegime": serialize_cal_slim(a_cal),
                "SetTabM_KnownRegime": serialize_cal_slim(k_cal),
                "Abl_G1_BaseRefOnly": serialize_cal_slim(g1_cal),
            },
            "arm_audits": {
                "SetTabM_AutoRegime": aud_auto,
                "SetTabM_KnownRegime": aud_known,
                "Abl_G1_BaseRefOnly": aud_g1,
                "Abl_MarginalDecoder": aud_marg,
                "B3_HistGBDT": aud_b3,
                "B2_BarrierLabelProp": aud_b2,
                "B1_SpatialKNN": aud_b1,
                "B0_PolicyOnly": aud_b0,
            },
        }
        print(
            f"  [{view_id} | {target}] src_val J: Auto={a_cal['source_val_metrics']['jaccard']*100:.2f}% | "
            f"Known={k_cal['source_val_metrics']['jaccard']*100:.2f}% "
            f"[reload_err={res['max_reload_err']:.1e}, {time.monotonic()-ft0:.1f}s]",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_doc = {
        "schema": "multisource_zoning_stage1_predictions_v3_sz_cs_pure_policy",
        "view_id": view_id,
        "mode": mode,
        "rows_count": len(all_rows_out),
        "max_reload_err": view_max_reload_err,
        "fold_audits": fold_audits,
        "rows": all_rows_out,
    }
    write_stage1_json(pred_path, out_doc, stage1_out)
    return {
        "view_id": view_id,
        "pred_file": pred_path.relative_to(stage1_out).as_posix(),
        "pred_sha256": sha256_file(pred_path),
        "ckpt_dir_used": ckpt_dir_rel,
        "rows_count": len(all_rows_out),
        "max_reload_err": view_max_reload_err,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def main(argv: list[str] | None = None) -> None:
    args = _INIT_ARGS if (argv is None and _INIT_ARGS is not None) else _parse_args(argv)
    stage1_out = (
        STAGE1_OUT
        if (argv is None and _INIT_ARGS is not None)
        else (
            args.stage1_out.expanduser().resolve()
            if args.stage1_out is not None
            else (REPO_ROOT / "outputs" / "stage1_blind").resolve()
        )
    )
    install_blind_audit_hook(write_root=stage1_out)

    t_start = time.monotonic()
    registry = load_registry()
    only_set = set(args.only_views) if args.only_views else None

    prev_views_by_id: dict[str, dict[str, Any]] = {}
    prev_opened_by_view: dict[str, list[str]] = {}
    prev_sup_by_fold: dict[str, list[str]] = {}
    seal_path = stage1_out / "seal_stage1.json"
    opened_p = stage1_out / "opened_files_audit.json"
    if only_set is not None and seal_path.is_file() and opened_p.is_file():
        prev_seal = json.loads(seal_path.read_text(encoding="utf-8"))
        prev_views_by_id = {str(v["view_id"]): v for v in prev_seal.get("views", [])}
        prev_open_doc = json.loads(opened_p.read_text(encoding="utf-8"))
        prev_opened_by_view = {str(k): list(v) for k, v in prev_open_doc.get("opened_by_view", {}).items()}
        prev_sup_by_fold = {str(k): list(v) for k, v in prev_open_doc.get("opened_supervision_by_fold", {}).items()}

    views: list[dict[str, Any]] = []
    for vcfg in registry["views"]:
        vid = str(vcfg["view_id"])
        if only_set is None or vid in only_set:
            views.append(run_view(vcfg, registry, args.mode, stage1_out))
        else:
            assert vid in prev_views_by_id, f"--only-views skipped {vid}, but no prior sealed entry found!"
            views.append(prev_views_by_id[vid])
            for f_rel in prev_opened_by_view.get(vid, []):
                _GUARD_STATE["opened_files"].add(f_rel)
                _GUARD_STATE["opened_by_view"].setdefault(vid, set()).add(f_rel)
            for fk, flist in prev_sup_by_fold.items():
                if fk.startswith(f"{vid}/"):
                    _GUARD_STATE["opened_supervision_by_fold"].setdefault(fk, set()).update(flist)

    set_audit_stage("seal", None, active_view="seal")
    opened_all = sorted(_GUARD_STATE["opened_files"])
    write_stage1_json(
        opened_p,
        {
            "schema": "multisource_zoning_opened_audit_v3_sz_cs_pure_policy",
            "opened_files_count": len(opened_all),
            "opened_files": opened_all,
            "opened_by_view": {k: sorted(v) for k, v in sorted(_GUARD_STATE["opened_by_view"].items())},
            "opened_supervision_by_fold": get_opened_supervision_by_fold(),
        },
        stage1_out,
    )

    seal_doc = {
        "schema": "multisource_zoning_stage1_seal_v3_sz_cs_pure_policy",
        "sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode if only_set is None else f"{args.mode}({','.join(sorted(only_set))})",
        "device": str(DEVICE),
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "max_reload_err": max(float(v["max_reload_err"]) for v in views),
        "opened_files_audit_sha256": sha256_file(opened_p),
        "views": views,
    }
    write_stage1_json(stage1_out / "seal_stage1.json", seal_doc, stage1_out)
    print(
        f"\n=== [Stage-1 SEALED ({args.mode})] max_reload_err={seal_doc['max_reload_err']}, "
        f"elapsed={seal_doc['elapsed_sec']:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
