"""Predict and seal two paired XGBoost arms without opening target supervision or scoring data."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(env_name, "8")

from multisource_zoning.audit_guard import (
    _GUARD_STATE, install_blind_audit_hook, load_registry, read_json, set_guard_stage, sha256_file,
)


def write_atomic(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def run(out):
    install_blind_audit_hook(write_root=out)
    if (out / "seal_stage1.json").exists():
        raise FileExistsError("This run is sealed. Use stage 2 to score or --output for a fresh run.")

    import numpy as np
    import shapely
    import torch
    import xgboost
    from multisource_zoning.custom_set_tree import _prepare_fold_tree_data, fit_off_the_shelf_trees
    from multisource_zoning.decoder import calibrate_auto_only_standalone, decode_target_unified
    from multisource_zoning.reference_distance import (
        BARRIER, CLASS_GROUPS, LOCAL_SCALE_M, PENALTIES_M, RADIUS_M, REF_K, STRAIGHT, VOTE_SCALE_M,
        build_line_indexes, query_diagnostics, reference_distances, retrieval_pack,
    )
    from multisource_zoning.v13_data import load_compiled_city_view, load_three_source_supervision, serialize_cal_slim

    registry = load_registry()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src_dir = ROOT / "src" / "multisource_zoning"
    code = [Path(__file__), src_dir / "registry.json", *(src_dir / (name + ".py") for name in (
        "audit_guard", "compiler", "reference_distance", "custom_set_tree", "v13_data", "set_tabm",
        "baselines", "decoder", "decoder_core", "decoder_candidates", "decoder_constraints", "decoder_posterior",
        "schemas", "policy_cnf",
    ))]
    contract = {
        "schema": "xgb_reference_distance_v1", "arms": [STRAIGHT, BARRIER], "seeds": registry["seeds"],
        "factor": "target query to hard G1 reference distance in the decoder",
        "calibration": "once on three source districts using straight-distance G1 retrieval",
        "network_reference_attention": "disabled in both decoders; scorer features unmodified",
        "school_catalog_and_policy": "same hard G1 pack, school columns, observations and decision manifest",
        "eligibility": "exclude same estate group and empty reference labels; stable ties in original G1 order",
        "class_groups": CLASS_GROUPS, "penalties_m": PENALTIES_M, "crossing_radius_m": RADIUS_M,
        "main_top_k": REF_K, "main_scale_m": VOTE_SCALE_M, "local_scale_m": LOCAL_SCALE_M,
        "versions": {"numpy": np.__version__, "shapely": shapely.__version__, "torch": torch.__version__,
                     "xgboost": xgboost.__version__, "device": str(device)},
        "code_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in code},
    }
    contract_file = out / "study_contract.json"
    if contract_file.exists() and object_hash(read_json(contract_file)) != object_hash(contract):
        raise RuntimeError("Resume contract changed. Use a fresh --output directory.")
    write_atomic(contract_file, contract)
    contract_sha = sha256_file(contract_file)
    views = []
    seeds = registry["seeds"]
    for cfg in registry["views"]:
        city, view = cfg["city_key"], cfg["view_id"]
        set_guard_stage("public_inputs", None, None, active_view=view)
        print(f"[{city}] public inputs and G1 reference geometry", flush=True)
        compiled = load_compiled_city_view(cfg, dict(registry, pubref_weight_grid=[]))
        base = compiled["u_hard_g1"]
        neural = compiled["neural_u"]
        road_file = ROOT / "data" / city / "raw" / "map" / "osm_lines.pkl"
        with road_file.open("rb") as f:
            indexes = build_line_indexes(pickle.load(f))
        public_paths = [road_file, *((ROOT / cfg["compiled_dir"]).glob("*_pack.pkl.gz")),
                        *((ROOT / cfg["compiled_dir"]).glob("*_neural.npz"))]
        if cfg.get("policy_cnf_path"):
            public_paths.append(ROOT / cfg["policy_cnf_path"])
        public_hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(public_paths)}
        straight_by_d, barrier_by_d, ref_diag, geo_counts = {}, {}, {}, {}
        for d in cfg["districts"]:
            dl, db, geo_counts[d] = reference_distances(base[d], indexes)
            left, right = retrieval_pack(base[d], dl), retrieval_pack(base[d], db)
            straight_by_d[d], barrier_by_d[d] = left, right
            ref_diag[d] = {int(q): query_diagnostics(base[d], q, dl, db, left, right)
                           for q in base[d]["target_candidate_queries"]}
        del dl, db, indexes, left, right
        view_rows, fold_audits = [], {}
        for target in cfg["districts"]:
            started = time.monotonic()
            fold_key = f"{view}/{target}"
            sources = [sd for sd in cfg["districts"] if sd != target]
            src_sup = load_three_source_supervision(compiled, dict(cfg, view_id=fold_key), sources, target)
            src_hash = {sd: sha256_file(compiled["sup_dir"] / f"{sd}.npz") for sd in sources}
            inputs_id = object_hash([contract_sha, city, target, sources, public_hashes, src_hash])
            checkpoint = out / "folds" / city / f"{target}.json"
            checksum = checkpoint.with_suffix(".sha256")
            if checkpoint.exists() and checksum.exists() and sha256_file(checkpoint) == checksum.read_text().strip():
                saved = read_json(checkpoint)
                if saved["inputs_id"] != inputs_id:
                    raise RuntimeError(f"Inputs changed in {fold_key}; use a fresh output directory")
                view_rows.extend(saved["rows"])
                fold_audits[target] = saved["audit"]
                print(f"[{city}/{target}] verified existing fold", flush=True)
                continue
            pk = base[target]
            queries = pk["target_candidate_queries"]
            print(f"[{city}/{target}] fit 3 XGBoost seeds; {len(queries)} target sites", flush=True)
            fd = _prepare_fold_tree_data(seeds, sources, neural, base, src_sup, neural[target], pk, queries,
                                         device, include_full_district=False)
            scores = fit_off_the_shelf_trees("xgboost", seeds, sources, base, src_sup, fd)
            del fd
            gc.collect()
            sup_with_scores = {sd: dict(src_sup[sd], mean_lg=scores["va_lg"][sd], mean_at=None) for sd in sources}
            _, cal = calibrate_auto_only_standalone({(0., 0.): (straight_by_d, straight_by_d)},
                                                   sup_with_scores, sources, target, anchor_weights=(0., 0.), ref_k=REF_K)
            set_guard_stage("infer_target", target, None, active_view=fold_key)
            logits = scores["tgt_lg"]
            logits.setflags(write=False)
            digest = hashlib.sha256(logits.tobytes()).hexdigest()
            preds, arm_audits = {}, {}
            for arm, pack in ((STRAIGHT, straight_by_d[target]), (BARRIER, barrier_by_d[target])):
                preds[arm], arm_audits[arm] = decode_target_unified(
                    pack, cal, queries, logits, None, arm_label=arm, orig_manifest=pk.get("decision_manifest"),
                )
                if arm_audits[arm]["policy_violations"] or arm_audits[arm]["empty_predictions"]:
                    raise ValueError(f"Invalid predictions: {fold_key}/{arm}")
            rows = [{"district": target, "q": int(q), "site_id": str(pk["site_ids"][q]), "group": str(pk["groups"][q]),
                     "predictions": {arm: preds[arm][i] for arm in (STRAIGHT, BARRIER)}, "retrieval": ref_diag[target][int(q)]}
                    for i, q in enumerate(queries)]
            audit = {
                "target": target, "sources": sources, "source_supervision_sha256": src_hash,
                "opened_supervision": sorted(p for p in _GUARD_STATE["opened_by_view"][fold_key] if "/source_supervision/" in p),
                "g1_units": len(pk["unit_grp"]), "school_columns": len(pk["school_ids"]),
                "reference_groups_sha256": object_hash(pk["unit_grp"].tolist()),
                "reference_school_matrix_sha256": hashlib.sha256(pk["unit_mat"].tobytes()).hexdigest(),
                "school_catalog_sha256": object_hash(list(pk["school_ids"])), "queries": len(rows),
                "shared_target_logits_sha256": digest,
                "shared_decoder": dict(serialize_cal_slim(cal), target_pool_regime=cal["target_pool_regime"],
                                       theta=np.asarray(cal["theta"]).tolist(), cozoning_prop_cfg=cal["cozoning_prop_cfg"]),
                "geometry": geo_counts[target], "arm_audits": arm_audits,
            }
            write_atomic(checkpoint, {"inputs_id": inputs_id, "audit": audit, "rows": rows})
            checksum.write_text(sha256_file(checkpoint) + "\n", encoding="ascii")
            view_rows.extend(rows)
            fold_audits[target] = audit
            del sup_with_scores, src_sup, scores, logits
            gc.collect()
            print(f"[{city}/{target}] saved {len(rows)} paired predictions in {time.monotonic()-started:.1f}s", flush=True)
        pp = out / "predictions" / f"predictions_{view}.json"
        if len(view_rows) != cfg["expected_stage1_rows"]:
            raise ValueError(f"Unexpected prediction count in {view}")
        write_atomic(pp, {"view_id": view, "arms": [STRAIGHT, BARRIER], "fold_audits": fold_audits, "rows": view_rows})
        views.append({"view_id": view, "pred_file": pp.relative_to(out).as_posix(), "pred_sha256": sha256_file(pp),
                      "rows_count": len(view_rows), "public_inputs_sha256": public_hashes})
        del compiled, base, neural, straight_by_d, barrier_by_d, ref_diag
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    set_guard_stage("seal", None, None, active_view="seal")
    ap = out / "opened_files_audit.json"
    write_atomic(ap, {"opened_files": sorted(_GUARD_STATE["opened_files"]),
                      "by_stage_view": {key: sorted(v) for key, v in _GUARD_STATE["opened_by_view"].items()}})
    write_atomic(out / "seal_stage1.json", {"contract_sha256": contract_sha, "views": views,
                 "sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "audit_sha256": sha256_file(ap)})
    print("SEALED", sum(v["rows_count"] for v in views), "paired target sites", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "reference_distance_xgb" / "stage1_blind")
    run(parser.parse_args().output.resolve())
