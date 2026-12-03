"""Stage-1 Gold-Blind 12-Fold Runner: Conditional Street-Block Joint Judgment (`7,559g`).

Executes Round-1's three strictly controlled arms across all 3 cities / 12 districts (`9,772` public rows;
`7,559` scored residential groups; `4,542` `Rule-Unknown` groups) under `audit_guard.py` Gold-blindness:

  1. Arm 1 (`*_Frozen_Orig`):
     Exact unmodified frozen base models (`Hybrid_SetTabM_SASetTree`, `SA_SetTree`, `SetTabM`),
     verified with `0 / 9,772` replay mismatches against sealed Stage-1 baselines.
  2. Arm 2 (`*_NoRoad_Joint`):
     Frozen base model + conditional spatial joint judgment WITHOUT road barriers or street blocks
     (`use_roads=False`), with `alpha` calibrated strictly on the 3 held-in source districts.
  3. Arm 3 (`*_StreetBlock_Joint`):
     Frozen base model + conditional street-block joint judgment WITH 3D-purified bridge-permeable
     road barriers and `L2/L3` `shapely.ops.polygonize` enclosed street blocks (`use_roads=True`),
     with `alpha` calibrated strictly on the 3 held-in source districts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
    os.environ.setdefault(_k, "8")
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

DEFAULT_STUDY_DIR = ROOT / "outputs" / "street_block_joint_20261202"
PRIOR_TREE_STAGE1 = ROOT / "outputs" / "custom_tree_study_20261130" / "stage1_blind"

STUDY_ARMS = (
    "Hybrid_Frozen_Orig",
    "Hybrid_NoRoad_Joint",
    "Hybrid_StreetBlock_Joint",
    "SASetTree_Frozen_Orig",
    "SASetTree_NoRoad_Joint",
    "SASetTree_StreetBlock_Joint",
    "SetTabM_Frozen_Orig",
    "SetTabM_NoRoad_Joint",
    "SetTabM_StreetBlock_Joint",
    "B0_PolicyOnly",
)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify_prior_seals_and_base_cache(base_cache_dir: Path) -> tuple[dict[str, dict[tuple[str, str, int, str], dict[str, Any]]], dict[str, str], dict[str, Any]]:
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
        tbl: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        for r in doc["rows"]:
            tbl[(str(r["district"]), str(r["site_id"]), int(r["q"]), str(r["group"]))] = r
        by_view[str(v["view_id"])] = tbl

    cache_manifest_p = base_cache_dir / "cache_manifest.json"
    cman = read_json(cache_manifest_p)
    hashes[cache_manifest_p.relative_to(ROOT).as_posix()] = sha256_file(cache_manifest_p)
    for fk, frec in cman["folds"].items():
        fp = ROOT / str(frec["rel_path"])
        if sha256_file(fp) != frec["sha256"]:
            raise ValueError(f"Base cache SHA-256 mismatch for {fk}: {fp}")
        hashes[str(frec["rel_path"])] = str(frec["sha256"])

    return by_view, hashes, cman


def _tpk_map_for_cal(compiled: dict[str, Any], cal: dict[str, Any]) -> dict[str, dict[str, Any]]:
    w_key = tuple(cal["selected_pubref_weights"])
    ch_idx = {"soft": 0, "hard": 1}[cal["chosen_policy_channel"]]
    return compiled["g2_grid_packs"][w_key][ch_idx]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    args = ap.parse_args()

    study_dir = args.study_dir.resolve()
    base_cache_dir = study_dir / "base_cache"
    stage1_out = study_dir / "stage1_blind"
    if (stage1_out / "seal_stage1.json").exists():
        raise FileExistsError(f"Stage-1 already sealed at {stage1_out / 'seal_stage1.json'}")

    stage1_out.mkdir(parents=True, exist_ok=True)
    # Block all writes outside stage1_out AND block any external non-repo scratch folders!
    install_blind_audit_hook(write_root=stage1_out)

    import numpy as np
    import shapely
    import torch

    from multisource_zoning.decoder import calibrate_auto_only_standalone, decode_target_unified
    from multisource_zoning.set_tabm import (
        SetTabMNet,
        attach_precomputed_uncensored_feats,
        build_fold_gpu_cache,
        build_gpu_task,
        infer_set_tabm,
        reload_set_tabm_3seeds,
    )
    from multisource_zoning.street_block_joint import (
        blend_conditional_logits,
        build_district_street_block_bundle,
        precompute_conditional_joint_field,
        select_joint_alpha_on_sources,
    )
    from multisource_zoning.v13_data import (
        attach_source_val_preds,
        load_compiled_city_view,
        load_three_source_supervision,
    )

    t_global = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    registry = load_registry()
    seeds = [int(s) for s in registry["seeds"]]

    set_guard_stage("public_inputs", None, None, active_view="contract_init")
    prior_tables, prior_hashes, _ = verify_prior_seals_and_base_cache(base_cache_dir)

    code_files = [
        Path(__file__).resolve(),
        ROOT / "src/multisource_zoning/street_block_joint.py",
        ROOT / "src/multisource_zoning/spatial_barrier.py",
        ROOT / "src/multisource_zoning/decoder.py",
        ROOT / "src/multisource_zoning/set_tabm.py",
        ROOT / "src/multisource_zoning/v13_data.py",
        ROOT / "src/multisource_zoning/audit_guard.py",
        ROOT / "src/multisource_zoning/registry.json",
    ]
    contract = {
        "schema": "street_block_conditional_joint_stage1_contract_v1",
        "protocol": "pure_policy_full_cohort_12fold_lodo_gold_blind_3arm_controlled",
        "arms": list(STUDY_ARMS),
        "controlled_triplets": {
            "Hybrid": ["Hybrid_Frozen_Orig", "Hybrid_NoRoad_Joint", "Hybrid_StreetBlock_Joint"],
            "SA_SetTree": ["SASetTree_Frozen_Orig", "SASetTree_NoRoad_Joint", "SASetTree_StreetBlock_Joint"],
            "SetTabM": ["SetTabM_Frozen_Orig", "SetTabM_NoRoad_Joint", "SetTabM_StreetBlock_Joint"],
        },
        "hyperparameter_grids": {
            "NoRoad_Joint_alpha_grid": [0.45, 0.65, 0.85],
            "StreetBlock_Joint_alpha_grid": [0.55, 0.75, 0.95],
            "fixed_road_strength": 1.20,
            "fixed_face_kappa": 0.90,
        },
        "seeds": seeds,
        "device": str(device),
        "target_label_access": False,
        "learned_boundary_classifier_used": False,
        "code_hashes": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in code_files},
        "prior_and_cache_seals": prior_hashes,
    }
    contract_path = stage1_out / "contract.json"
    atomic_write_json(contract_path, contract)
    contract_tag = sha256_file(contract_path)

    views_manifest: list[dict[str, Any]] = []
    global_max_reload_err = 0.0

    for view_cfg in registry["views"]:
        t_view = time.monotonic()
        view_id = str(view_cfg["view_id"])
        city = str(view_cfg["city_key"])
        districts = list(view_cfg["districts"])

        print(f"\n=== [StreetBlock 3-Arm Stage-1 Blind] View `{view_id}` (device={device}) ===", flush=True)
        set_guard_stage("public_inputs", None, None, active_view=view_id)
        compiled = load_compiled_city_view(view_cfg, registry)
        packs_h = compiled["u_hard_g1"]
        neural_u = compiled["neural_u"]

        osm_path = ROOT / f"data/{city}/raw/map/osm_lines.pkl"
        ways_all = pickle.loads(osm_path.read_bytes())
        way_geoms_all = [shapely.LineString(w["xy"]) if len(w["xy"]) >= 2 else shapely.LineString() for w in ways_all]
        city_wtree = shapely.STRtree(way_geoms_all)

        sb_bundles = {}
        geo_audits = {}
        for d in districts:
            pol_p = ROOT / f"data/{city}/raw/{d}/policy_text.txt"
            pol_lines = pol_p.read_text(encoding="utf-8").splitlines() if pol_p.exists() else []
            sb_bundles[d] = build_district_street_block_bundle(packs_h[d], ways_all, city_wtree, pol_lines)
            geo_audits[d] = sb_bundles[d].audit
            print(
                f"  [StreetBlockBundle {city}/{d}] sites={geo_audits[d]['sites']} corridors={geo_audits[d]['dedup_corridors']} "
                f"faces_meso={geo_audits[d]['faces_meso']} faces_L3={geo_audits[d]['faces_l3']} ({geo_audits[d]['elapsed_sec']}s)",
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
            src_sup = load_three_source_supervision(compiled, {**view_cfg, "view_id": fold_key}, sources, target)
            sup_hashes = {s: sha256_file(compiled["sup_dir"] / f"{s}.npz") for s in sources}
            ckdir = ROOT / str(view_cfg["checkpoints_dir"]) / target
            pk_tgt = packs_h[target]
            tgt_queries = pk_tgt["target_candidate_queries"]
            orig_man = pk_tgt.get("decision_manifest")

            # 1. Reload 3-seed Set-TabM live from checkpoints & verify max_reload_err == 0.0
            fold_gpu = build_fold_gpu_cache(sources, neural_u, packs_h, src_sup, neural_u[target], tgt_queries, device)
            res_tm = reload_set_tabm_3seeds(
                seeds=seeds, sources=sources, packs_by_sd=packs_h, src_sup=src_sup,
                fold_gpu=fold_gpu, ckpt_fold_dir=ckdir, device=device,
            )
            del fold_gpu
            fold_reload_err = float(res_tm["max_reload_err"])
            view_max_err = max(view_max_err, fold_reload_err)
            global_max_reload_err = max(global_max_reload_err, fold_reload_err)

            # Also compute Set-TabM background full-district predictions on each source district `sd` (0 target leakage!)
            tm_src_full: dict[str, np.ndarray] = {}
            full_tasks_sd = {
                sd: attach_precomputed_uncensored_feats(
                    build_gpu_task(neural_u[sd], np.arange(len(packs_h[sd]["coords"])), device, scope_mask=src_sup[sd]["scope_mask"]),
                    device,
                )
                for sd in sources
            }
            src_lgs_seeds = {sd: [] for sd in sources}
            for seed in seeds:
                loaded = torch.load(ckdir / f"set_tabm_seed{seed}.pt", map_location="cpu", weights_only=False)
                net = SetTabMNet(int(loaded["d_self"]), loaded["stats"], seed=int(seed), dim=64, k=8).to(device)
                net.load_state_dict(loaded["state_dict"])
                for sd in sources:
                    lg_sd, _ = infer_set_tabm(net, full_tasks_sd[sd], device)
                    src_lgs_seeds[sd].append(lg_sd)
                del net
            del full_tasks_sd
            for sd in sources:
                tm_src_full[sd] = np.mean(src_lgs_seeds[sd], axis=0).astype(np.float32)
                tm_src_full[sd][src_sup[sd]["va_idx"]] = res_tm["va_lg"][sd]

            # 2. Load SHA-256-verified frozen SA-SetTree & Hybrid scores for this fold
            base_fc = pickle.loads((base_cache_dir / city / f"fold_{target}.pkl").read_bytes())
            tm_tpk_tgt, tm_cal = calibrate_auto_only_standalone(
                compiled["g2_grid_packs"],
                attach_source_val_preds(src_sup, sources, res_tm["va_lg"], res_tm["va_at"]),
                sources, target,
            )
            sa_cal = base_fc["sa_cal"]
            hyb_cal = base_fc["hyb_cal"]

            tm_tpk_map = _tpk_map_for_cal(compiled, tm_cal)
            sa_tpk_map = _tpk_map_for_cal(compiled, sa_cal)
            hyb_tpk_map = _tpk_map_for_cal(compiled, hyb_cal)

            # Construct source full-district logit maps (`va_idx` holds exact out-of-sample `va_lg` of each backbone!)
            sa_src_full, hyb_src_full = {}, {}
            for sd in sources:
                va_i = src_sup[sd]["va_idx"]
                sa_f = tm_src_full[sd].copy()
                sa_f[va_i] = base_fc["sa_va_lg"][sd]
                sa_src_full[sd] = sa_f

                hyb_f = tm_src_full[sd].copy()
                hyb_f[va_i] = base_fc["hyb_va_lg"][sd]
                hyb_src_full[sd] = hyb_f

            # Lock guard (`allow_supervision=False`) BEFORE any decoder / target calls!
            set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=fold_key)

            # 3. Source-only calibration of `alpha` for Arm 2 (`NoRoad_Joint`) & Arm 3 (`StreetBlock_Joint`)
            selected_alphas: dict[str, dict[str, Any]] = {}
            for bb_label, src_full_map, va_lg_map, va_at_map, tpk_map, cal_obj in (
                ("Hybrid", hyb_src_full, base_fc["hyb_va_lg"], base_fc["sa_va_at"], hyb_tpk_map, hyb_cal),
                ("SASetTree", sa_src_full, base_fc["sa_va_lg"], base_fc["sa_va_at"], sa_tpk_map, sa_cal),
                ("SetTabM", tm_src_full, res_tm["va_lg"], res_tm["va_at"], tm_tpk_map, tm_cal),
            ):
                sol_nr_src, qg_nr_src, sol_rd_src, qg_rd_src = {}, {}, {}, {}
                for sd in sources:
                    sol_nr_src[sd], qg_nr_src[sd] = precompute_conditional_joint_field(
                        packs_h[sd], neural_u[sd], sb_bundles[sd], src_full_map[sd],
                        use_roads=False, scope_mask=src_sup[sd]["scope_mask"],
                    )
                    sol_rd_src[sd], qg_rd_src[sd] = precompute_conditional_joint_field(
                        packs_h[sd], neural_u[sd], sb_bundles[sd], src_full_map[sd],
                        use_roads=True, scope_mask=src_sup[sd]["scope_mask"],
                    )
                al_nr, sc_nr = select_joint_alpha_on_sources(
                    sources, packs_h, tpk_map, cal_obj, src_sup, va_lg_map, va_at_map,
                    sol_nr_src, qg_nr_src, alpha_grid=(0.45, 0.65, 0.85),
                )
                al_rd, sc_rd = select_joint_alpha_on_sources(
                    sources, packs_h, tpk_map, cal_obj, src_sup, va_lg_map, va_at_map,
                    sol_rd_src, qg_rd_src, alpha_grid=(0.55, 0.75, 0.95),
                )
                selected_alphas[bb_label] = {
                    "alpha_noroad": al_nr, "src_scores_noroad": sc_nr,
                    "alpha_road": al_rd, "src_scores_road": sc_rd,
                }

            # 4. Target-district blind inference (`allow_supervision=False` already locked!)

            decoded_arms: dict[str, list[list[str]]] = {}
            ej_confs: dict[str, np.ndarray] = {}
            arm_audits: list[dict[str, Any]] = []

            for bb_label, tgt_base_lg, tgt_at, tpk_tgt, cal_obj in (
                ("Hybrid", base_fc["hyb_tgt_lg"], base_fc["sa_tgt_at"], hyb_tpk_map[target], hyb_cal),
                ("SASetTree", base_fc["sa_tgt_lg"], base_fc["sa_tgt_at"], sa_tpk_map[target], sa_cal),
                ("SetTabM", res_tm["tgt_lg"], res_tm["tgt_at"], tm_tpk_tgt, tm_cal),
            ):
                # Arm 1: Frozen Original
                pr_orig, aud_orig, ej_orig = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, tgt_base_lg, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"),
                    arm_label=f"{bb_label}_Frozen_Orig", orig_manifest=orig_man, return_confidences=True,
                )
                # Arm 2: Frozen + No-Road Conditional Joint
                sol_nr_t, qg_nr_t = precompute_conditional_joint_field(
                    pk_tgt, neural_u[target], sb_bundles[target], tgt_base_lg, use_roads=False
                )
                lg_nr_t = blend_conditional_logits(
                    tgt_base_lg, sol_nr_t, qg_nr_t, alpha=selected_alphas[bb_label]["alpha_noroad"]
                )
                pr_nr, aud_nr, ej_nr = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_nr_t, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"),
                    arm_label=f"{bb_label}_NoRoad_Joint", orig_manifest=orig_man, return_confidences=True,
                )
                # Arm 3: Frozen + Street-Block Conditional Joint
                sol_rd_t, qg_rd_t = precompute_conditional_joint_field(
                    pk_tgt, neural_u[target], sb_bundles[target], tgt_base_lg, use_roads=True
                )
                lg_rd_t = blend_conditional_logits(
                    tgt_base_lg, sol_rd_t, qg_rd_t, alpha=selected_alphas[bb_label]["alpha_road"]
                )
                pr_rd, aud_rd, ej_rd = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_rd_t, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"),
                    arm_label=f"{bb_label}_StreetBlock_Joint", orig_manifest=orig_man, return_confidences=True,
                )

                decoded_arms[f"{bb_label}_Frozen_Orig"] = pr_orig
                decoded_arms[f"{bb_label}_NoRoad_Joint"] = pr_nr
                decoded_arms[f"{bb_label}_StreetBlock_Joint"] = pr_rd
                ej_confs[f"ej_{bb_label.lower()}_orig"] = ej_orig
                ej_confs[f"ej_{bb_label.lower()}_noroad"] = ej_nr
                ej_confs[f"ej_{bb_label.lower()}_road"] = ej_rd
                arm_audits.extend([aud_orig, aud_nr, aud_rd])

            for ax in arm_audits:
                if ax["policy_violations"] != 0 or ax["empty_predictions"] != 0:
                    raise ValueError(f"Policy or empty violation in {fold_key}: {ax}")

            sids = pk_tgt["site_ids"]
            grps = pk_tgt["groups"]
            prior_view_tbl = prior_tables[view_id]
            fold_rows: list[dict[str, Any]] = []

            for ri, q in enumerate(tgt_queries):
                qi = int(q)
                k_row = (target, str(sids[qi]), qi, str(grps[qi]))
                old_preds = prior_view_tbl[k_row]["predictions"]
                # Verify 100% exact replay identity on ALL THREE frozen original backbones!
                if decoded_arms["Hybrid_Frozen_Orig"][ri] != old_preds["Hybrid_SetTabM_SASetTree_AutoRegime"]:
                    raise AssertionError(f"Hybrid_Frozen_Orig mismatch at {k_row}")
                if decoded_arms["SASetTree_Frozen_Orig"][ri] != old_preds["SA_SetTree_AutoRegime"]:
                    raise AssertionError(f"SASetTree_Frozen_Orig mismatch at {k_row}")
                if decoded_arms["SetTabM_Frozen_Orig"][ri] != old_preds["SetTabM_AutoRegime"]:
                    raise AssertionError(f"SetTabM_Frozen_Orig mismatch at {k_row}")

                preds_row = {a_k: decoded_arms[a_k][ri] for a_k in STUDY_ARMS if a_k != "B0_PolicyOnly"}
                preds_row["B0_PolicyOnly"] = old_preds["B0_PolicyOnly"]
                row_obj: dict[str, Any] = {
                    "district": target,
                    "site_id": str(sids[qi]),
                    "q": qi,
                    "group": str(grps[qi]),
                    "predictions": preds_row,
                }
                for ck_name, ck_arr in ej_confs.items():
                    row_obj[ck_name] = round(float(ck_arr[ri]), 6)
                fold_rows.append(row_obj)

            opened_in_fold = sorted(_GUARD_STATE["opened_by_view"].get(fold_key, set()))
            sup_reads = [p for p in opened_in_fold if "source_supervision" in p]
            if any(Path(p).stem == target for p in sup_reads):
                raise PermissionError(f"CRITICAL LEAKAGE: target supervision read in {fold_key}: {sup_reads}")

            f_elapsed = round(time.monotonic() - ft0, 2)
            fold_audits[target] = {
                "sources": sources,
                "target_rows": len(fold_rows),
                "elapsed_sec": f_elapsed,
                "set_tabm_max_reload_err": fold_reload_err,
                "set_tabm_ckpt_sha256": res_tm["ckpt_sha256"],
                "source_supervision_hashes": sup_hashes,
                "supervision_reads": sup_reads,
                "zero_violations_all_arms": True,
                "exact_frozen_replay_all_3_backbones": True,
                "selected_alphas": selected_alphas,
                "geo_audit": geo_audits[target],
            }
            view_rows.extend(fold_rows)
            print(
                f"  [Done {fold_key}] {len(fold_rows)} rows in {f_elapsed:.1f}s | "
                f"Hyb alpha(NoRd/Rd)=({selected_alphas['Hybrid']['alpha_noroad']}/{selected_alphas['Hybrid']['alpha_road']}) "
                f"SA alpha(NoRd/Rd)=({selected_alphas['SASetTree']['alpha_noroad']}/{selected_alphas['SASetTree']['alpha_road']})",
                flush=True,
            )
            del src_sup
            gc.collect()

        pred_rel = f"predictions/predictions_{view_id}.json"
        pred_path = stage1_out / pred_rel
        atomic_write_json(
            pred_path,
            {
                "schema": "street_block_joint_stage1_predictions_v1",
                "view_id": view_id,
                "city": city,
                "contract_sha256": contract_tag,
                "max_reload_err": view_max_err,
                "elapsed_sec": round(time.monotonic() - t_view, 2),
                "arms": list(STUDY_ARMS),
                "fold_audits": fold_audits,
                "rows": view_rows,
            },
        )
        views_manifest.append(
            {
                "view_id": view_id,
                "pred_file": pred_rel,
                "pred_sha256": sha256_file(pred_path),
                "rows": len(view_rows),
                "max_reload_err": view_max_err,
            }
        )

    audit_path = stage1_out / "opened_files_audit.json"
    atomic_write_json(
        audit_path,
        {
            "schema": "street_block_joint_opened_files_audit_v1",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "opened_files": sorted(_GUARD_STATE["opened_files"]),
            "opened_by_view": {k: sorted(v) for k, v in sorted(_GUARD_STATE["opened_by_view"].items())},
        },
    )
    seal_path = stage1_out / "seal_stage1.json"
    atomic_write_json(
        seal_path,
        {
            "schema": "street_block_joint_stage1_seal_v1",
            "sealed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "contract_sha256": sha256_file(contract_path),
            "opened_files_audit_sha256": sha256_file(audit_path),
            "max_reload_err": global_max_reload_err,
            "elapsed_sec": round(time.monotonic() - t_global, 2),
            "views": views_manifest,
        },
    )
    print(f"\n[SEALED Stage-1] {seal_path} in {time.monotonic() - t_global:.1f}s (max_reload_err={global_max_reload_err})", flush=True)


if __name__ == "__main__":
    main()
