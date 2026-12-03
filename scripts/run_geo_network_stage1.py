"""Stage-1 Gold-Blind 12-Fold Runner for Purified GeoTopo Network & Superblock Set-Trees (`7,559g`).

Strictly enforces Stage-1 Gold-blindness via `audit_guard.py` (blocking `data/gold/`, `verification/`,
and external Gold paths), producing cryptographically sealed predictions across all 3 cities / 12 districts
(`9,772` target candidate rows; `7,559` scored residential groups; `4,542` policy-unknown groups).

Matched experimental & control arms:
  - `SASetTree_GeoTopo_AutoRegime`       : 3-seed Two-Stage `SA-SetTree` + `GeoTopo14` + `qu_sep` Neighbor Consensus
  - `SASetTree_Plain_AutoRegime`         : Matched 3-seed equal-width No-Road (`Plain14`) control
  - `SASetTree_GeoTopo_FixedDec`         : `SASetTree_GeoTopo` decoded with `SASetTree_Plain`'s exact decoder
  - `SASetTree_S1_GeoTopo_FixedDec`      : Stage-1 `GeoTopo14` only (isolating Stage-1 vs Stage-2 `qu_sep`)
  - `SASetTree_S1_Plain_FixedDec`        : Stage-1 `Plain14` matched control
  - `Hybrid_SetTabM_GeoTopo_AutoRegime`  : `0.5 * Set-TabM + 0.5 * SASetTree_GeoTopo` + source-calibrated AutoRegime
  - `Hybrid_SetTabM_Plain_AutoRegime`    : Matched `0.5 * Set-TabM + 0.5 * SASetTree_Plain` control
  - `Hybrid_SetTabM_GeoTopo_FixedDec`    : `Hybrid_SetTabM_GeoTopo` decoded with `Hybrid_SetTabM_Plain`'s decoder
  - `XGB_GeoTopo_AutoRegime`             : 3-seed `XGBoost` + `Dual6` + `GeoTopo14` + source-calibrated AutoRegime
  - `XGB_Plain_AutoRegime`               : Matched 3-seed `XGBoost` + `Dual6` + `Plain14` No-Road control
  - `XGB_GeoTopo_FixedDec`               : `XGB_GeoTopo` decoded with `XGB_Plain`'s exact decoder
  - `Committee3_GeoTopo`                 : Equal-weight Jaccard medoid `(SetTabM, SASetTree_GeoTopo, XGB_GeoTopo)`
  - `Committee3_Plain`                   : Matched No-Road medoid `(SetTabM, SASetTree_Plain, XGB_Plain)`
  - Sealed historical baselines verified & carried for paired bootstrap:
    `SA_SetTree_AutoRegime`, `Fair_XGBoost_AutoRegime`, `Hybrid_SetTabM_SASetTree_AutoRegime`,
    `SetTabM_AutoRegime`, `B0_PolicyOnly`, `Committee3_Base`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "14")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multisource_zoning.audit_guard import (  # noqa: E402
    _GUARD_STATE,
    install_blind_audit_hook,
    load_registry,
    read_json,
    set_guard_stage,
    sha256_file,
)

DEFAULT_STUDY_DIR = ROOT / "outputs" / "geo_network_study_20261201"
PRIOR_TREE_STAGE1 = ROOT / "outputs" / "custom_tree_study_20261130" / "stage1_blind"

NEW_ARMS = (
    "SASetTree_GeoTopo_AutoRegime",
    "SASetTree_Plain_AutoRegime",
    "SASetTree_GeoTopo_FixedDec",
    "SASetTree_S1_GeoTopo_FixedDec",
    "SASetTree_S1_Plain_FixedDec",
    "Hybrid_SetTabM_GeoTopo_AutoRegime",
    "Hybrid_SetTabM_Plain_AutoRegime",
    "Hybrid_SetTabM_GeoTopo_FixedDec",
    "XGB_GeoTopo_AutoRegime",
    "XGB_Plain_AutoRegime",
    "XGB_GeoTopo_FixedDec",
    "Committee3_GeoTopo",
    "Committee3_Plain",
    "Committee3_Base",
)

CARRIED_BASELINES = (
    "SA_SetTree_AutoRegime",
    "Fair_XGBoost_AutoRegime",
    "Hybrid_SetTabM_SASetTree_AutoRegime",
    "SetTabM_AutoRegime",
    "B0_PolicyOnly",
)

ALL_ARMS = (*NEW_ARMS, *CARRIED_BASELINES)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def jaccard_medoid(lists: list[list[str]]) -> list[str]:
    sets = [frozenset(p) for p in lists]
    if not all(sets):
        raise ValueError("Empty prediction in medoid committee")
    totals = [sum(Fraction(len(a & b), len(a | b)) for b in sets) for a in sets]
    return lists[totals.index(max(totals))]


def verify_and_load_prior_baselines() -> tuple[dict[str, dict[tuple[str, str, int, str], dict[str, Any]]], dict[str, str]]:
    """Verify SHA-256 seals of `custom_tree_study_20261130/stage1_blind` (pure Stage-1 files, zero Gold)."""
    seal_p = PRIOR_TREE_STAGE1 / "seal_stage1.json"
    aud_p = PRIOR_TREE_STAGE1 / "opened_files_audit.json"
    seal = read_json(seal_p)
    if sha256_file(aud_p) != seal["opened_files_audit_sha256"]:
        raise ValueError("Historical custom_tree opened_files_audit SHA-256 mismatch")

    by_view: dict[str, dict[tuple[str, str, int, str], dict[str, Any]]] = {}
    hashes = {
        seal_p.relative_to(ROOT).as_posix(): sha256_file(seal_p),
        aud_p.relative_to(ROOT).as_posix(): sha256_file(aud_p),
    }
    for v in seal["views"]:
        pf = PRIOR_TREE_STAGE1 / v["pred_file"]
        if sha256_file(pf) != v["pred_sha256"]:
            raise ValueError(f"Historical prediction SHA-256 mismatch: {pf}")
        hashes[pf.relative_to(ROOT).as_posix()] = v["pred_sha256"]
        doc = read_json(pf)
        table: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        for r in doc["rows"]:
            key = (str(r["district"]), str(r["site_id"]), int(r["q"]), str(r["group"]))
            table[key] = r
        by_view[str(v["view_id"])] = table
    return by_view, hashes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    ap.add_argument("--nthread", type=int, default=min(14, max(4, (os.cpu_count() or 8) - 2)))
    args = ap.parse_args()

    study_dir = args.study_dir.resolve()
    stage1_out = study_dir / "stage1_blind"
    if (stage1_out / "seal_stage1.json").exists():
        raise FileExistsError(f"Stage-1 already sealed at {stage1_out / 'seal_stage1.json'}")

    stage1_out.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=stage1_out)

    import numpy as np
    import shapely
    import torch

    from multisource_zoning.custom_set_tree import _prepare_fold_tree_data
    from multisource_zoning.decoder import calibrate_auto_only_standalone, decode_target_unified
    from multisource_zoning.geo_network_zoning import (
        build_district_geotopo_bundle,
        fit_geotopo_sa_set_tree_3seeds,
        fit_geotopo_xgboost_3seeds,
    )
    from multisource_zoning.set_tabm import build_fold_gpu_cache, reload_set_tabm_3seeds
    from multisource_zoning.v13_data import (
        attach_source_val_preds,
         compute_marginal_confidences,
        load_compiled_city_view,
        load_three_source_supervision,
        serialize_cal_slim,
    )

    t_global = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    registry = load_registry()
    seeds = [int(s) for s in registry["seeds"]]
    nthread = int(args.nthread)

    set_guard_stage("public_inputs", None, None, active_view="contract_init")
    prior_tables, prior_hashes = verify_and_load_prior_baselines()

    code_files = [
        Path(__file__).resolve(),
        ROOT / "src/multisource_zoning/geo_network_zoning.py",
        ROOT / "src/multisource_zoning/custom_set_tree.py",
        ROOT / "src/multisource_zoning/spatial_barrier.py",
        ROOT / "src/multisource_zoning/decoder.py",
        ROOT / "src/multisource_zoning/set_tabm.py",
        ROOT / "src/multisource_zoning/v13_data.py",
        ROOT / "src/multisource_zoning/registry.json",
    ]
    contract = {
        "schema": "geo_network_zoning_stage1_contract_v1",
        "protocol": "pure_policy_full_cohort_12fold_lodo_gold_blind",
        "arms": list(ALL_ARMS),
        "seeds": seeds,
        "device": str(device),
        "nthread": nthread,
        "mechanism": (
            "3D-purified (tunnel/subway filtered), bridge-permeable, parallel-corridor-deduplicated "
            "direct & Delaunay+kNN geodesic distances + nested planar superblocks (Cell_Pol/Macro/Meso) "
            "encoded as 14D dimensionless monotone (+1) features with local exemplar coverage gating, "
            "plus Stage-2 estate-pair (q<->u) barrier-consistent neighbor consensus and unknown-query "
            "source validation model selection (va_idx & ~rk_or_ref)."
        ),
        "target_label_access": False,
        "code_hashes": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in code_files},
        "prior_baseline_seals": prior_hashes,
    }
    contract_path = stage1_out / "contract.json"
    if not contract_path.exists():
        atomic_write_json(contract_path, contract)
    contract_tag = sha256_file(contract_path)

    views_manifest: list[dict[str, Any]] = []
    global_max_reload_err = 0.0

    for view_cfg in registry["views"]:
        t_view = time.monotonic()
        view_id = str(view_cfg["view_id"])
        city = str(view_cfg["city_key"])
        districts = list(view_cfg["districts"])

        print(f"\n=== [GeoTopo Stage-1 Blind] View `{view_id}` (device={device}, nthread={nthread}) ===", flush=True)
        set_guard_stage("public_inputs", None, None, active_view=view_id)
        compiled = load_compiled_city_view(view_cfg, registry)
        packs_h = compiled["u_hard_g1"]
        neural_u = compiled["neural_u"]

        osm_path = ROOT / f"data/{city}/raw/map/osm_lines.pkl"
        ways_all = pickle.loads(osm_path.read_bytes())
        way_geoms_all = [shapely.LineString(w["xy"]) if len(w["xy"]) >= 2 else shapely.LineString() for w in ways_all]
        city_wtree = shapely.STRtree(way_geoms_all)

        bundles: dict[str, dict[str, Any]] = {}
        geo_audits: dict[str, Any] = {}
        for d in districts:
            pol_p = ROOT / f"data/{city}/raw/{d}/policy_text.txt"
            pol_lines = pol_p.read_text(encoding="utf-8").splitlines() if pol_p.exists() else []
            bundles[d] = build_district_geotopo_bundle(packs_h[d], ways_all, city_wtree, pol_lines)
            geo_audits[d] = bundles[d]["audit"]
            print(
                f"  [GeoBundle {city}/{d}] sites={geo_audits[d]['sites']} corridors={geo_audits[d]['dedup_corridors']} "
                f"bridges={geo_audits[d]['detected_bridges']} pol_div={geo_audits[d]['policy_dividers']} "
                f"({geo_audits[d]['elapsed_sec']}s)",
                flush=True,
            )

        del ways_all, way_geoms_all, city_wtree
        gc.collect()

        view_rows: list[dict[str, Any]] = []
        fold_audits: dict[str, Any] = {}
        view_max_err = 0.0

        for target in districts:
            ft0 = time.monotonic()
            fold_key = f"{view_id}/{target}"
            sources = [d for d in districts if d != target]
            src_sup = load_three_source_supervision(
                compiled, {**view_cfg, "view_id": fold_key}, sources, target
            )
            sup_hashes = {s: sha256_file(compiled["sup_dir"] / f"{s}.npz") for s in sources}
            ckdir = ROOT / str(view_cfg["checkpoints_dir"]) / target
            input_files = [
                osm_path,
                *[ROOT / str(view_cfg["compiled_dir"]) / f"{d}{suf}" for d in districts for suf in ("_pack.pkl.gz", "_neural.npz")],
                *[ROOT / f"data/{city}/raw/{d}/policy_text.txt" for d in districts if (ROOT / f"data/{city}/raw/{d}/policy_text.txt").exists()],
                ckdir / "fold_meta.json",
                *sorted(ckdir.glob("*.pt")),
            ]
            if view_cfg.get("policy_cnf_path"):
                input_files.append(ROOT / str(view_cfg["policy_cnf_path"]))
            fold_input_hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in input_files}

            fold_file = stage1_out / "folds" / city / f"{target}.json"
            fold_sha = fold_file.with_suffix(".sha256")
            if fold_file.exists() and fold_sha.exists() and sha256_file(fold_file) == fold_sha.read_text(encoding="ascii").strip():
                saved = read_json(fold_file)
                if saved["contract_tag"] == contract_tag and saved["audit"]["source_supervision_hashes"] == sup_hashes:
                    print(f"  [Resume {fold_key}] Verified cached fold ({len(saved['rows'])} rows)", flush=True)
                    view_rows.extend(saved["rows"])
                    fold_audits[target] = saved["audit"]
                    view_max_err = max(view_max_err, float(saved["audit"]["set_tabm_max_reload_err"]))
                    del src_sup
                    gc.collect()
                    continue

            pk_tgt = packs_h[target]
            tgt_queries = pk_tgt["target_candidate_queries"]
            orig_man = pk_tgt.get("decision_manifest")

            # 1. Reload 3-seed Set-TabM neural checkpoints & verify 0.0 reload error
            fold_gpu = build_fold_gpu_cache(
                sources, neural_u, packs_h, src_sup, neural_u[target], tgt_queries, device
            )
            res_tm = reload_set_tabm_3seeds(
                seeds=seeds, sources=sources, packs_by_sd=packs_h, src_sup=src_sup,
                fold_gpu=fold_gpu, ckpt_fold_dir=ckdir, device=device,
            )
            del fold_gpu
            fold_reload_err = float(res_tm["max_reload_err"])
            view_max_err = max(view_max_err, fold_reload_err)

            # 2. Prepare clean + 30%-censored fold features
            fd = _prepare_fold_tree_data(
                seeds, sources, neural_u, packs_h, src_sup,
                neural_u[target], pk_tgt, tgt_queries, device, include_full_district=True,
            )

            # 3. Fit matched 3-seed Two-Stage `SA-SetTree` (GeoTopo vs Plain) & `XGBoost` (GeoTopo vs Plain)
            print(f"  [{fold_key}] Fitting SASetTree_GeoTopo & SASetTree_Plain (3 seeds)...", flush=True)
            res_sa_geo = fit_geotopo_sa_set_tree_3seeds(
                seeds, sources, packs_h, src_sup, neural_u,
                pk_tgt, neural_u[target], tgt_queries, fd, bundles, bundles[target], device,
                use_roads=True, nthread=nthread,
            )
            res_sa_plain = fit_geotopo_sa_set_tree_3seeds(
                seeds, sources, packs_h, src_sup, neural_u,
                pk_tgt, neural_u[target], tgt_queries, fd, bundles, bundles[target], device,
                use_roads=False, nthread=nthread,
            )

            print(f"  [{fold_key}] Fitting XGB_GeoTopo & XGB_Plain (3 seeds)...", flush=True)
            res_xgb_geo = fit_geotopo_xgboost_3seeds(
                seeds, sources, packs_h, src_sup, neural_u,
                pk_tgt, neural_u[target], tgt_queries, fd, bundles, bundles[target],
                use_roads=True, nthread=nthread,
            )
            res_xgb_plain = fit_geotopo_xgboost_3seeds(
                seeds, sources, packs_h, src_sup, neural_u,
                pk_tgt, neural_u[target], tgt_queries, fd, bundles, bundles[target],
                use_roads=False, nthread=nthread,
            )
            del fd
            gc.collect()

            # 4. Calibrate Module-03 AutoRegime decoders strictly on 3 held-in sources (`fit_source`)
            tm_tpk, tm_cal = calibrate_auto_only_standalone(
                compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_tm["va_lg"], res_tm["va_at"]),
                sources, target,
            )
            sa_geo_tpk, sa_geo_cal = calibrate_auto_only_standalone(
                compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_sa_geo["va_lg"], res_sa_geo["va_at"]),
                sources, target,
            )
            sa_plain_tpk, sa_plain_cal = calibrate_auto_only_standalone(
                compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_sa_plain["va_lg"], res_sa_plain["va_at"]),
                sources, target,
            )

            hyb_geo_va = {sd: (0.5 * res_tm["va_lg"][sd] + 0.5 * res_sa_geo["va_lg"][sd]).astype(np.float32) for sd in sources}
            hyb_geo_tgt = (0.5 * res_tm["tgt_lg"] + 0.5 * res_sa_geo["tgt_lg"]).astype(np.float32)
            hyb_geo_tpk, hyb_geo_cal = calibrate_auto_only_standalone(
                compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, hyb_geo_va, res_sa_geo["va_at"]),
                sources, target,
            )

            hyb_plain_va = {sd: (0.5 * res_tm["va_lg"][sd] + 0.5 * res_sa_plain["va_lg"][sd]).astype(np.float32) for sd in sources}
            hyb_plain_tgt = (0.5 * res_tm["tgt_lg"] + 0.5 * res_sa_plain["tgt_lg"]).astype(np.float32)
            hyb_plain_tpk, hyb_plain_cal = calibrate_auto_only_standalone(
                compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, hyb_plain_va, res_sa_plain["va_at"]),
                sources, target,
            )

            xgb_geo_tpk, xgb_geo_cal = calibrate_auto_only_standalone(
                compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_xgb_geo["va_lg"], res_xgb_geo["va_at"]),
                sources, target,
            )
            xgb_plain_tpk, xgb_plain_cal = calibrate_auto_only_standalone(
                compiled["g2_grid_packs"], attach_source_val_preds(src_sup, sources, res_xgb_plain["va_lg"], res_xgb_plain["va_at"]),
                sources, target,
            )

            # 5. Switch guard to `infer_target` (`allow_supervision=False`) BEFORE target decoding!
            set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=fold_key)

            pr_tm_replay, aud_tm_replay = decode_target_unified(
                tm_tpk, tm_cal, tgt_queries, res_tm["tgt_lg"], res_tm["tgt_at"],
                ablation_regime=tm_cal.get("ablation_regime"), arm_label="SetTabM_ReplayCheck", orig_manifest=orig_man,
            )

            pr_sa_geo, aud_sa_geo, ej_sa_geo = decode_target_unified(
                sa_geo_tpk, sa_geo_cal, tgt_queries, res_sa_geo["tgt_lg"], res_sa_geo["tgt_at"],
                ablation_regime=sa_geo_cal.get("ablation_regime"),
                arm_label="SASetTree_GeoTopo_AutoRegime", orig_manifest=orig_man, return_confidences=True,
            )
            pr_sa_plain, aud_sa_plain, ej_sa_plain = decode_target_unified(
                sa_plain_tpk, sa_plain_cal, tgt_queries, res_sa_plain["tgt_lg"], res_sa_plain["tgt_at"],
                ablation_regime=sa_plain_cal.get("ablation_regime"),
                arm_label="SASetTree_Plain_AutoRegime", orig_manifest=orig_man, return_confidences=True,
            )
            pr_sa_geo_fdec, aud_sa_geo_fdec = decode_target_unified(
                sa_plain_tpk, sa_plain_cal, tgt_queries, res_sa_geo["tgt_lg"], res_sa_geo["tgt_at"],
                ablation_regime=sa_plain_cal.get("ablation_regime"),
                arm_label="SASetTree_GeoTopo_FixedDec", orig_manifest=orig_man,
            )
            pr_s1_geo_fdec, aud_s1_geo_fdec = decode_target_unified(
                sa_plain_tpk, sa_plain_cal, tgt_queries, res_sa_geo["s1_tgt_lg"], res_sa_geo["tgt_at"],
                ablation_regime=sa_plain_cal.get("ablation_regime"),
                arm_label="SASetTree_S1_GeoTopo_FixedDec", orig_manifest=orig_man,
            )
            pr_s1_plain_fdec, aud_s1_plain_fdec = decode_target_unified(
                sa_plain_tpk, sa_plain_cal, tgt_queries, res_sa_plain["s1_tgt_lg"], res_sa_plain["tgt_at"],
                ablation_regime=sa_plain_cal.get("ablation_regime"),
                arm_label="SASetTree_S1_Plain_FixedDec", orig_manifest=orig_man,
            )

            pr_hyb_geo, aud_hyb_geo, ej_hyb_geo = decode_target_unified(
                hyb_geo_tpk, hyb_geo_cal, tgt_queries, hyb_geo_tgt, res_sa_geo["tgt_at"],
                ablation_regime=hyb_geo_cal.get("ablation_regime"),
                arm_label="Hybrid_SetTabM_GeoTopo_AutoRegime", orig_manifest=orig_man, return_confidences=True,
            )
            pr_hyb_plain, aud_hyb_plain, ej_hyb_plain = decode_target_unified(
                hyb_plain_tpk, hyb_plain_cal, tgt_queries, hyb_plain_tgt, res_sa_plain["tgt_at"],
                ablation_regime=hyb_plain_cal.get("ablation_regime"),
                arm_label="Hybrid_SetTabM_Plain_AutoRegime", orig_manifest=orig_man, return_confidences=True,
            )
            pr_hyb_geo_fdec, aud_hyb_geo_fdec = decode_target_unified(
                hyb_plain_tpk, hyb_plain_cal, tgt_queries, hyb_geo_tgt, res_sa_geo["tgt_at"],
                ablation_regime=hyb_plain_cal.get("ablation_regime"),
                arm_label="Hybrid_SetTabM_GeoTopo_FixedDec", orig_manifest=orig_man,
            )

            pr_xgb_geo, aud_xgb_geo = decode_target_unified(
                xgb_geo_tpk, xgb_geo_cal, tgt_queries, res_xgb_geo["tgt_lg"], res_xgb_geo["tgt_at"],
                ablation_regime=xgb_geo_cal.get("ablation_regime"),
                arm_label="XGB_GeoTopo_AutoRegime", orig_manifest=orig_man,
            )
            pr_xgb_plain, aud_xgb_plain = decode_target_unified(
                xgb_plain_tpk, xgb_plain_cal, tgt_queries, res_xgb_plain["tgt_lg"], res_xgb_plain["tgt_at"],
                ablation_regime=xgb_plain_cal.get("ablation_regime"),
                arm_label="XGB_Plain_AutoRegime", orig_manifest=orig_man,
            )
            pr_xgb_geo_fdec, aud_xgb_geo_fdec = decode_target_unified(
                xgb_plain_tpk, xgb_plain_cal, tgt_queries, res_xgb_geo["tgt_lg"], res_xgb_geo["tgt_at"],
                ablation_regime=xgb_plain_cal.get("ablation_regime"),
                arm_label="XGB_GeoTopo_FixedDec", orig_manifest=orig_man,
            )

            for ax in (
                aud_tm_replay, aud_sa_geo, aud_sa_plain, aud_sa_geo_fdec,
                aud_s1_geo_fdec, aud_s1_plain_fdec, aud_hyb_geo, aud_hyb_plain,
                aud_hyb_geo_fdec, aud_xgb_geo, aud_xgb_plain, aud_xgb_geo_fdec,
            ):
                if ax["policy_violations"] != 0 or ax["empty_predictions"] != 0:
                    raise ValueError(f"Policy or empty violation in {fold_key}: {ax}")

            mg_sa_geo = compute_marginal_confidences(sa_geo_tpk, tgt_queries, res_sa_geo["tgt_lg"], pr_sa_geo)
            mg_hyb_geo = compute_marginal_confidences(hyb_geo_tpk, tgt_queries, hyb_geo_tgt, pr_hyb_geo)

            sids = pk_tgt["site_ids"]
            grps = pk_tgt["groups"]
            prior_view_tbl = prior_tables[view_id]
            fold_rows: list[dict[str, Any]] = []

            for ri, q in enumerate(tgt_queries):
                qi = int(q)
                k_row = (target, str(sids[qi]), qi, str(grps[qi]))
                old_row = prior_view_tbl[k_row]
                old_preds = old_row["predictions"]
                if pr_tm_replay[ri] != old_preds["SetTabM_AutoRegime"]:
                    raise AssertionError(f"SetTabM_AutoRegime replay mismatch at {k_row}")

                c3_geo = jaccard_medoid([old_preds["SetTabM_AutoRegime"], pr_sa_geo[ri], pr_xgb_geo[ri]])
                c3_plain = jaccard_medoid([old_preds["SetTabM_AutoRegime"], pr_sa_plain[ri], pr_xgb_plain[ri]])
                c3_base = jaccard_medoid([
                    old_preds["SetTabM_AutoRegime"],
                    old_preds["SA_SetTree_AutoRegime"],
                    old_preds["Fair_XGBoost_AutoRegime"],
                ])

                preds_row = {
                    "SASetTree_GeoTopo_AutoRegime": pr_sa_geo[ri],
                    "SASetTree_Plain_AutoRegime": pr_sa_plain[ri],
                    "SASetTree_GeoTopo_FixedDec": pr_sa_geo_fdec[ri],
                    "SASetTree_S1_GeoTopo_FixedDec": pr_s1_geo_fdec[ri],
                    "SASetTree_S1_Plain_FixedDec": pr_s1_plain_fdec[ri],
                    "Hybrid_SetTabM_GeoTopo_AutoRegime": pr_hyb_geo[ri],
                    "Hybrid_SetTabM_Plain_AutoRegime": pr_hyb_plain[ri],
                    "Hybrid_SetTabM_GeoTopo_FixedDec": pr_hyb_geo_fdec[ri],
                    "XGB_GeoTopo_AutoRegime": pr_xgb_geo[ri],
                    "XGB_Plain_AutoRegime": pr_xgb_plain[ri],
                    "XGB_GeoTopo_FixedDec": pr_xgb_geo_fdec[ri],
                    "Committee3_GeoTopo": c3_geo,
                    "Committee3_Plain": c3_plain,
                    "Committee3_Base": c3_base,
                    **{b_arm: old_preds[b_arm] for b_arm in CARRIED_BASELINES},
                }
                fold_rows.append({
                    "district": target,
                    "q": qi,
                    "query_index": qi,
                    "site_id": str(sids[qi]),
                    "group": str(grps[qi]),
                    "ej_conf_sa_geo": round(float(ej_sa_geo[ri]), 6),
                    "ej_conf_sa_plain": round(float(ej_sa_plain[ri]), 6),
                    "ej_conf_hyb_geo": round(float(ej_hyb_geo[ri]), 6),
                    "ej_conf_hyb_plain": round(float(ej_hyb_plain[ri]), 6),
                    "ej_conf_sa_base": float(old_row["ej_conf_sa_tree"]),
                    "ej_conf_settabm": float(old_row["ej_conf_settabm"]),
                    "ej_conf_hyb_base": float(old_row["ej_conf_hybrid"]),
                    "marg_conf_sa_geo": float(mg_sa_geo[ri]),
                    "marg_conf_hyb_geo": float(mg_hyb_geo[ri]),
                    "predictions": preds_row,
                })

            sup_reads = sorted(
                p for p in _GUARD_STATE["opened_by_view"].get(fold_key, set()) if "/source_supervision/" in p.replace("\\", "/")
            )
            fold_audit = {
                "sources": sources,
                "source_supervision_hashes": sup_hashes,
                "supervision_reads": sup_reads,
                "input_hashes": fold_input_hashes,
                "geo_bundle_audit": geo_audits[target],
                "set_tabm_ckpt_sha256": res_tm["ckpt_sha256"],
                "set_tabm_max_reload_err": fold_reload_err,
                "set_tabm_exact_replay": True,
                "zero_violations_all_arms": True,
                "models": {
                    "sa_geo": {
                        k: res_sa_geo[k]
                        for k in ("selected_cb_iters", "selected_nc_iters", "selected_alpha_nc", "selected_s2_iters", "quick_unk_val_s1", "quick_unk_val_s2")
                    },
                    "sa_plain": {
                        k: res_sa_plain[k]
                        for k in ("selected_cb_iters", "selected_nc_iters", "selected_alpha_nc", "selected_s2_iters", "quick_unk_val_s1", "quick_unk_val_s2")
                    },
                    "xgb_geo": {k: res_xgb_geo[k] for k in ("selected_iters", "quick_unk_val_jaccard")},
                    "xgb_plain": {k: res_xgb_plain[k] for k in ("selected_iters", "quick_unk_val_jaccard")},
                },
                "decoders": {
                    "sa_geo": serialize_cal_slim(sa_geo_cal),
                    "sa_plain": serialize_cal_slim(sa_plain_cal),
                    "hyb_geo": serialize_cal_slim(hyb_geo_cal),
                    "hyb_plain": serialize_cal_slim(hyb_plain_cal),
                    "xgb_geo": serialize_cal_slim(xgb_geo_cal),
                    "xgb_plain": serialize_cal_slim(xgb_plain_cal),
                },
                "elapsed_sec": round(time.monotonic() - ft0, 2),
            }

            atomic_write_json(fold_file, {"contract_tag": contract_tag, "audit": fold_audit, "rows": fold_rows})
            fold_sha.write_text(sha256_file(fold_file), encoding="ascii")
            view_rows.extend(fold_rows)
            fold_audits[target] = fold_audit
            print(
                f"  [DONE {fold_key}] {fold_audit['elapsed_sec']}s | "
                f"SA_UnkVal: Plain={res_sa_plain['quick_unk_val_s2']*100:.2f}% -> Geo={res_sa_geo['quick_unk_val_s2']*100:.2f}% | "
                f"XGB_UnkVal: Plain={res_xgb_plain['quick_unk_val_jaccard']*100:.2f}% -> Geo={res_xgb_geo['quick_unk_val_jaccard']*100:.2f}%",
                flush=True,
            )
            del src_sup, res_tm, res_sa_geo, res_sa_plain, res_xgb_geo, res_xgb_plain
            gc.collect()

        if len(view_rows) != int(view_cfg["expected_stage1_rows"]):
            raise ValueError(f"Expected {view_cfg['expected_stage1_rows']} rows for {view_id}, got {len(view_rows)}")

        pred_rel = f"predictions/predictions_{view_id}.json"
        pred_path = stage1_out / pred_rel
        atomic_write_json(
            pred_path,
            {
                "view_id": view_id,
                "arms": list(ALL_ARMS),
                "rows_count": len(view_rows),
                "max_reload_err": view_max_err,
                "geo_bundle_audits": geo_audits,
                "fold_audits": fold_audits,
                "rows": view_rows,
            },
        )
        global_max_reload_err = max(global_max_reload_err, view_max_err)
        views_manifest.append({
            "view_id": view_id,
            "pred_file": pred_rel,
            "pred_sha256": sha256_file(pred_path),
            "rows_count": len(view_rows),
            "max_reload_err": view_max_err,
            "elapsed_sec": round(time.monotonic() - t_view, 2),
        })
        del compiled, packs_h, neural_u, bundles
        gc.collect()

    set_guard_stage("seal", None, None, active_view="seal")
    for rel, h_val in contract["code_hashes"].items():
        if sha256_file(ROOT / rel) != h_val:
            raise ValueError(f"Code modified during Stage-1 run: {rel}")

    opened_path = stage1_out / "opened_files_audit.json"
    atomic_write_json(
        opened_path,
        {
            "opened_files": sorted(_GUARD_STATE["opened_files"]),
            "opened_by_view": {k: sorted(v) for k, v in _GUARD_STATE["opened_by_view"].items()},
        },
    )
    seal_doc = {
        "schema": "geo_network_zoning_stage1_seal_v1",
        "sealed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "contract_sha256": sha256_file(contract_path),
        "device": str(device),
        "elapsed_sec": round(time.monotonic() - t_global, 2),
        "max_reload_err": global_max_reload_err,
        "opened_files_audit_sha256": sha256_file(opened_path),
        "views": views_manifest,
    }
    atomic_write_json(stage1_out / "seal_stage1.json", seal_doc)
    print(f"\n=== [SEALED GeoTopo Stage-1 Blind] elapsed={seal_doc['elapsed_sec']}s -> {stage1_out} ===", flush=True)


if __name__ == "__main__":
    main()
