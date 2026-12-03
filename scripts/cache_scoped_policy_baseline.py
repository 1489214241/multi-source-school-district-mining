"""Cache the unmodified SA-SetTree AutoRegime fold scores for scoped-policy studies.

No added evidence or target labels are used here. The original model is fitted once
per outer fold; all later arms reuse its scores and source-calibrated decoder.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multisource_zoning.audit_guard import (  # noqa: E402
    _GUARD_STATE, install_blind_audit_hook, load_registry, set_guard_stage, sha256_file,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", default="hangzhou")
    ap.add_argument("--out", type=Path, default=Path("outputs/scoped_policy_study/base_cache"))
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=out)

    import numpy as np
    import torch
    from multisource_zoning.custom_set_tree import _prepare_fold_tree_data, fit_sa_set_tree_suite_3seeds
    from multisource_zoning.decoder import calibrate_auto_only_standalone, decode_target_unified
    from multisource_zoning.v13_data import (
        attach_source_val_preds, load_compiled_city_view, load_three_source_supervision,
    )

    registry = load_registry()
    view = next(v for v in registry["views"] if v["city_key"] == args.city)
    fingerprint = {}
    for p in [*sorted((ROOT / view["compiled_dir"]).glob("*")),
              *sorted((ROOT / "src/multisource_zoning").glob("*.py")),
              ROOT / "src/multisource_zoning/registry.json", Path(__file__).resolve()]:
        if p.is_file():
            fingerprint[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    manifest_path = out / "cache_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Scoring/decoder code must be identical before a cache run is resumed.
        if old["input_hashes"] != fingerprint:
            raise ValueError("Cache inputs changed; use a new output directory")
    else:
        manifest_path.write_text(json.dumps({
            "schema": "scoped_policy_base_cache_v1", "view": view,
            "seeds": registry["seeds"], "input_hashes": fingerprint,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    compiled = load_compiled_city_view(view, registry)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"base_cache view={view['view_id']} device={dev}", flush=True)
    for target in compiled["districts"]:
        started = time.monotonic()
        fold = out / target
        fold.mkdir(exist_ok=True)
        result_path = fold / "baseline.json"
        if result_path.exists():
            print(f"{target}: completed cache already exists", flush=True)
            continue
        sources = [d for d in compiled["districts"] if d != target]
        sup = load_three_source_supervision(compiled, view, sources, target)
        sup_hashes = {d: sha256_file(compiled["sup_dir"] / f"{d}.npz") for d in sources}
        pk = compiled["u_hard_g1"][target]
        queries = pk["target_candidate_queries"]
        score_path = fold / "scores.pkl"
        if score_path.exists():
            with score_path.open("rb") as f:
                res = pickle.load(f)
            print(f"{target}: reusing saved scores", flush=True)
        else:
            print(f"{target}: fitting 3-seed SA-SetTree", flush=True)
            neural = compiled["neural_u"]
            fd = _prepare_fold_tree_data(registry["seeds"], sources, neural,
                compiled["u_hard_g1"], sup, neural[target], pk, queries, dev)
            suite = fit_sa_set_tree_suite_3seeds(registry["seeds"], sources,
                compiled["u_hard_g1"], sup, neural, pk, neural[target], queries, fd, dev)
            res = suite["sa_set_tree_full"]
            res["source_validation_indices"] = {d: sup[d]["va_idx"] for d in sources}
            res["target_queries"] = queries
            res["school_axes"] = {d: compiled["u_hard_g1"][d]["school_ids"] for d in compiled["districts"]}
            with score_path.open("wb") as f:
                pickle.dump(res, f, protocol=5)
            del fd, suite
            gc.collect()
        print(f"{target}: calibrating original AutoRegime decoder", flush=True)
        sc = attach_source_val_preds(sup, sources, res["va_lg"], res["va_at"])
        tpk, cal = calibrate_auto_only_standalone(compiled["g2_grid_packs"], sc, sources, target)
        with (fold / "decoder.pkl").open("wb") as f:
            pickle.dump(cal, f, protocol=5)
        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=view["view_id"])
        preds, audit = decode_target_unified(tpk, cal, queries, res["tgt_lg"], res["tgt_at"],
            arm_label="Scoped_Baseline", orig_manifest=pk.get("decision_manifest"))
        rows = [{"site_id": pk["site_ids"][int(q)], "group": str(pk["groups"][int(q)]),
                 "q": int(q), "prediction": pr} for q, pr in zip(queries, preds)]
        result_path.write_text(json.dumps({
            "district": target, "sources": sources, "rows": rows, "audit": audit,
            "seconds": time.monotonic() - started,
            "scores_sha256": sha256_file(score_path),
            "decoder_sha256": sha256_file(fold / "decoder.pkl"),
            "source_supervision_hashes": sup_hashes,
            "opened_files": sorted(_GUARD_STATE["opened_files"]),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{target}: saved {len(rows)} predictions in {time.monotonic()-started:.1f}s", flush=True)
        del res, sup, sc, tpk, cal
        gc.collect()


if __name__ == "__main__":
    main()
