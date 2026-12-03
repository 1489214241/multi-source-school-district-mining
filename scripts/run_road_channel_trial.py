"""Controlled, source-only SA-SetTree trial of the missing Hangzhou road channel.

Only training/scoring packs receive a road crossing matrix in blk_neg. All other
neural inputs, original reference pools, and the cached baseline decoder remain
fixed. This tests the existing geo12 and neighbor-consistency consumers, not a
complete replacement of every geographic feature or of policy rules.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from multisource_zoning.audit_guard import (
    _GUARD_STATE, install_blind_audit_hook, load_registry, read_json, set_guard_stage, sha256_file,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def road_channels(pack, ways):
    import numpy as np
    import shapely
    from scipy.spatial.distance import cdist
    from multisource_zoning.spatial_barrier import recover_exact_campus_xy_from_pack
    xy = recover_exact_campus_xy_from_pack(pack)
    valid = np.asarray(pack["valid_camp"], bool)
    error = float(np.max(np.abs(cdist(pack["coords"], xy[:, :2])[:, valid] - pack["dist_qs"][:, valid])))
    if error > 1:
        raise AssertionError("Campus coordinate reconstruction error exceeds 1 metre")
    groups = ("major", "secondary", "tertiary")
    crossings = np.zeros((*pack["dist_qs"].shape, len(groups)), dtype=np.uint8)
    qi, si = np.nonzero(np.broadcast_to(valid[None, :], pack["dist_qs"].shape))
    for k, cls in enumerate(groups):
        geoms = [shapely.LineString(w["xy"]) for w in ways if w.get("cls") == cls and len(w["xy"]) >= 2]
        tree = shapely.STRtree(geoms)
        for start in range(0, len(qi), 4096):
            q, s = qi[start:start+4096], si[start:start+4096]
            segments = shapely.linestrings(np.stack([pack["coords"][q], xy[s]], axis=1))
            hit = np.unique(tree.query(segments, predicate="crosses")[0])
            crossings[q[hit], s[hit], k] = 1
    # Existing compiler penalties and normalization, restricted to roads only.
    values = np.tanh(crossings @ np.array([260, 120, 40], np.float32) / 600).astype(np.float32)
    rows = np.asarray(pack["target_candidate_queries"], dtype=int)
    return values, {"shape": list(values.shape), "valid_campuses": int(valid.sum()),
        "reconstructed_campus_max_distance_error_m": error,
        "road_classes": list(groups), "positive_pairs": int(np.count_nonzero(values)),
        "queried_positive_sites": int((values[rows] > 0).any(axis=1).sum()),
        "crossings_by_class": {c: int(crossings[:, :, k].sum()) for k, c in enumerate(groups)},
        "existing_blk_neg_nonzero": int(np.count_nonzero(pack["blk_neg"]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/verified_information_20261201/road_stage1")
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs/scoped_policy_study/base_cache")
    args = ap.parse_args()
    out, cache = args.out.resolve(), args.cache.resolve()
    if (out / "seal.json").exists():
        raise ValueError("Sealed output already exists")
    out.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=out)
    import numpy as np
    import torch
    from multisource_zoning.custom_set_tree import _prepare_fold_tree_data, fit_sa_set_tree_suite_3seeds
    from multisource_zoning.decoder import decode_target_unified
    from multisource_zoning.v13_data import load_compiled_city_view, load_three_source_supervision
    registry = load_registry()
    view = next(v for v in registry["views"] if v["city_key"] == "hangzhou")
    compiled = load_compiled_city_view(view, registry)
    base = compiled["u_hard_g1"]
    road_file = ROOT / "data/hangzhou/raw/map/osm_lines.pkl"
    ways = pickle.loads(road_file.read_bytes())
    code_paths = [Path(__file__), *sorted((ROOT / "src/multisource_zoning").glob("*.py"))]
    input_paths = [road_file, ROOT / "src/multisource_zoning/registry.json", *sorted((ROOT / view["compiled_dir"]).glob("*")),
        *sorted(cache.glob("*/*.pkl")), *sorted(cache.glob("*/baseline.json")), cache / "cache_manifest.json"]
    contract = {"schema": "road_channel_trial_v1", "status": "development_only", "view": view,
        "arms": ["Baseline", "RoadChannel", "ShuffledRoadChannel"], "seeds": registry["seeds"],
        "road_definition": "Binary strict segment crossing per major/secondary/tertiary road class; no distance cutoff; tanh((260*major+120*secondary+40*tertiary)/600)",
        "changed_inputs": "blk_neg in source/target scorer packs only; geo12 barrier_free_prox and stage2 spatial-neighbor weights consume it; all decoder packs/calibration and neural tensors remain fixed",
        "negative_control": "Within each district independently permute site rows and school columns of the road matrix using seed 2026120101; retain exact value distribution and dimensions",
        "interpretation": "Road geometry crossing, not proven surface accessibility; archived ways lack complete grade separation metadata; no hard school constraint is added",
        "map_records": len(ways), "map_class_counts": dict(Counter(w.get("cls") for w in ways)),
        "map_attribute_present": {k: sum(k in w for w in ways) for k in ("tunnel", "bridge", "layer", "wid", "name")},
        "source_only_model_selection": True, "original_decoder_frozen": True,
        "code_hashes": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in code_paths},
        "input_hashes": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in input_paths if p.is_file()}}
    write(out / "contract.json", contract)
    road_packs, shuffled_packs, matrices, info = {}, {}, {}, {}
    for d in view["districts"]:
        values, audit = road_channels(base[d], ways)
        rng = np.random.default_rng(2026120101 + view["districts"].index(d))
        qp = rng.permutation(values.shape[0]); sp = rng.permutation(values.shape[1])
        shuffled = values[qp][:, sp].copy()
        road_packs[d] = {**base[d], "blk_neg": values}
        shuffled_packs[d] = {**base[d], "blk_neg": shuffled}
        matrices[d] = {"real": values, "shuffled": shuffled, "row_permutation": qp, "school_permutation": sp,
                       "site_ids": base[d]["site_ids"], "school_ids": base[d]["school_ids"]}
        info[d] = audit
        print(f"{d}: reconstructed road pairs={audit['positive_pairs']} old={audit['existing_blk_neg_nonzero']}", flush=True)
    with (out / "road_inputs.pkl").open("wb") as f:
        pickle.dump(matrices, f, protocol=5)
    write(out / "input_audit.json", info)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows, fold_audits = [], {}
    started = time.monotonic()
    for target in view["districts"]:
        fold_file = out / f"fold_{target}.json"
        if fold_file.exists():
            saved = read_json(fold_file)
            if saved["contract_hash"] != sha256_file(out / "contract.json"):
                raise ValueError("Cannot resume under a different contract")
            all_rows.extend(saved["rows"]); fold_audits[target] = saved["audit"]
            continue
        sources = [d for d in view["districts"] if d != target]
        sup = load_three_source_supervision(compiled, view, sources, target)
        stage_key = f"{view['view_id']}/{target}"
        set_guard_stage("fit_source", target, compiled["sup_dir"], allowed_sources=sources, allow_supervision=True, active_view=stage_key)
        sup_hashes = {d: sha256_file(compiled["sup_dir"] / f"{d}.npz") for d in sources}
        old = read_json(cache / target / "baseline.json")
        if sup_hashes != old["source_supervision_hashes"]:
            raise ValueError("Source labels changed since baseline cache")
        for filename, key in (("scores.pkl", "scores_sha256"), ("decoder.pkl", "decoder_sha256")):
            if sha256_file(cache / target / filename) != old[key]:
                raise ValueError("Baseline cache was modified")
        scores = pickle.loads((cache / target / "scores.pkl").read_bytes())
        cal = pickle.loads((cache / target / "decoder.pkl").read_bytes())
        q = np.asarray(scores["target_queries"], dtype=int)
        np.testing.assert_array_equal(q, base[target]["target_candidate_queries"])
        for d in view["districts"]:
            if list(scores["school_axes"][d]) != list(base[d]["school_ids"]):
                raise ValueError("School axis drift")
        for d in sources:
            np.testing.assert_array_equal(sup[d]["va_idx"], scores["source_validation_indices"][d])
        decoder_pack = compiled["g2_grid_packs"][tuple(cal["selected_pubref_weights"])][{"soft": 0, "hard": 1}[cal["chosen_policy_channel"]]][target]
        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=stage_key)
        baseline_pred, baseline_audit = decode_target_unified(decoder_pack, cal, q, scores["tgt_lg"], scores["tgt_at"], arm_label="Baseline")
        if baseline_pred != [r["prediction"] for r in old["rows"]]:
            raise AssertionError("Baseline replay mismatch")
        predictions, audits, model_meta = {"Baseline": baseline_pred}, {"Baseline": baseline_audit}, {}
        for arm, pk in (("RoadChannel", road_packs), ("ShuffledRoadChannel", shuffled_packs)):
            t0 = time.monotonic()
            set_guard_stage("fit_source", target, compiled["sup_dir"], allowed_sources=sources, allow_supervision=True, active_view=stage_key)
            print(f"{target}: fitting {arm} (3 seeds)", flush=True)
            neural = compiled["neural_u"]
            fd = _prepare_fold_tree_data(registry["seeds"], sources, neural, pk, sup, neural[target], pk[target], q, device)
            # The public, fixed-dimension blk_neg slot is the only changed scorer input.
            result = fit_sa_set_tree_suite_3seeds(registry["seeds"], sources, pk, sup, neural, pk[target], neural[target], q, fd, device)["sa_set_tree_full"]
            with (out / f"scores_{target}_{arm}.pkl").open("wb") as f:
                pickle.dump(result, f, protocol=5)
            model_meta[arm] = {"seconds": time.monotonic() - t0,
                "selected_alpha_nc": result["selected_alpha_nc"], "selected_s2_iters": result["selected_s2_iters"],
                "target_score_max_abs_change": float(np.max(np.abs(result["tgt_lg"] - scores["tgt_lg"])))}
            set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=stage_key)
            # Keep baseline reference attention as well as all decoder parameters fixed.
            np.testing.assert_allclose(result["tgt_at"], scores["tgt_at"], atol=0, rtol=0)
            predictions[arm], audits[arm] = decode_target_unified(decoder_pack, cal, q, result["tgt_lg"], scores["tgt_at"], arm_label=arm)
            print(f"{target}: {arm} changed={sum(a!=b for a,b in zip(predictions[arm],baseline_pred))} elapsed={time.monotonic()-t0:.1f}s", flush=True)
            del result, fd
            gc.collect()
        rows = [{"district": target, "site_id": base[target]["site_ids"][int(qi)], "group": str(base[target]["groups"][int(qi)]),
                 "q": int(qi), "predictions": {a: predictions[a][ri] for a in contract["arms"]}} for ri, qi in enumerate(q)]
        fold_audits[target] = {"sources": sources, "source_hashes": sup_hashes, "baseline_replayed": True,
                               "arms": audits, "models": model_meta}
        all_rows.extend(rows)
        write(fold_file, {"contract_hash": sha256_file(out / "contract.json"), "rows": rows, "audit": fold_audits[target]})
        del sup, scores
        gc.collect()
    write(out / "predictions/predictions_hangzhou_pure_policy.json", {"arms": contract["arms"], "rows": all_rows, "fold_audits": fold_audits})
    for key in ("input_hashes", "code_hashes"):
        for rel, value in contract[key].items():
            if sha256_file(ROOT / rel) != value:
                raise ValueError(f"Changed during run: {rel}")
    write(out / "access.json", {"opened_files": sorted(_GUARD_STATE["opened_files"]),
        "by_fold": {k: sorted(v) for k, v in _GUARD_STATE["opened_by_view"].items()}})
    artifacts = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".json", ".pkl")]
    write(out / "seal.json", {"sealed_utc": datetime.now(timezone.utc).isoformat(), "seconds": time.monotonic() - started,
        "files": {p.relative_to(out).as_posix(): sha256_file(p) for p in artifacts}})
    print(f"SEALED {len(all_rows)} sites; {out}", flush=True)


if __name__ == "__main__":
    main()
