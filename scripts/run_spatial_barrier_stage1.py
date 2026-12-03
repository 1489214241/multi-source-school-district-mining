"""Stage-1 Gold-Blind 12-Fold Controlled Ablation Runner for Spatial Barrier Design (`spatial_barrier.py`).

Strictly enforces Stage-1 Gold-blindness via `audit_guard.py` (blocking `data/gold/`, `verification/`,
and target-district supervision), sealing predictions across all 9,772 target sites (12 districts) for 7 arms:
  1. `XGB_StraightRef`              : Base features + Straight-distance G1 decoder retrieval (exact control)
  2. `XGB_LegacyBarrierRef`         : Base features + Legacy 1-hit / 2km-cliff barrier retrieval (exact control)
  3. `XGB_PurifiedRefOnly`          : Base features + Purified corridor-dedup / bridge-aware / policy-divider retrieval
  4. `XGB_PSB_Full12D_Ungated`      : Un-gated `Campus6D + Ref6D` (diagnostic control testing reference-vote duplication)
  5. `XGB_PSB_Campus6D_Ungated`     : Un-gated `Campus6D` (`q <-> s` enclosure & barrier margin) + Straight decoder
  6. `XGB_PSB_GatedCampus_Straight` : Source-validated residual-gated `Campus6D` + Straight decoder
  7. `XGB_PSB_GatedDual`            : Source-validated residual-gated `Campus6D` + Purified Barrier Decoder (full proposed)
"""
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
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env, "8")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from multisource_zoning.audit_guard import (  # noqa: E402
    _GUARD_STATE,
    install_blind_audit_hook,
    load_registry,
    read_json,
    set_guard_stage,
    sha256_file,
)

ARMS = [
    "XGB_StraightRef",
    "XGB_LegacyBarrierRef",
    "XGB_PurifiedRefOnly",
    "XGB_PSB_Full12D_Ungated",
    "XGB_PSB_Campus6D_Ungated",
    "XGB_PSB_GatedCampus_Straight",
    "XGB_PSB_GatedDual",
]
GATE_BETA_GRID: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
GATE_MIN_GAIN: float = 0.0004


def write_atomic(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def object_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _fit_xgb_3seeds_with_extra(
    seeds: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    fold_data: dict[str, Any],
    *,
    extra_tr_clean: dict[str, Any] | None = None,
    extra_tr_cens: dict[int, dict[str, Any]] | None = None,
    extra_va: dict[str, Any] | None = None,
    extra_tgt: Any | None = None,
    extra_mono: list[int] | None = None,
) -> dict[str, Any]:
    import numpy as np
    import xgboost as xgb
    from multisource_zoning.custom_set_tree import _assemble_seed_dataset
    from multisource_zoning.set_tabm import quick_val_jaccard

    va_x = {}
    for sd in sources:
        xb_v = fold_data["va_clean"][sd][0]
        va_x[sd] = np.concatenate([xb_v, extra_va[sd]], axis=-1) if extra_va is not None else xb_v

    tgt_b, _, _ = fold_data["tgt_clean_q"]
    tgt_x = np.concatenate([tgt_b, extra_tgt], axis=-1) if extra_tgt is not None else tgt_b

    params: dict[str, Any] = {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "max_depth": 5,
        "learning_rate": 0.05,
        "min_child_weight": 8.0,
        "colsample_bytree": 0.80,
        "subsample": 0.85,
        "reg_lambda": 3.0,
        "nthread": 8,
    }
    if extra_mono is not None:
        d_base = int(fold_data["tgt_clean_q"][0].shape[-1])
        params["monotone_constraints"] = tuple([0] * d_base + list(extra_mono))

    va_lgs_seeds = {sd: [] for sd in sources}
    tgt_lgs_seeds = []
    va_dmats = {sd: xgb.DMatrix(va_x[sd].reshape(-1, va_x[sd].shape[-1])) for sd in sources}
    tgt_dmat = xgb.DMatrix(tgt_x.reshape(-1, tgt_x.shape[-1]))

    for seed in seeds:
        ds = _assemble_seed_dataset(
            seed,
            sources,
            packs_by_sd,
            src_sup,
            fold_data,
            include_geo12=False,
            extra_tr_clean=extra_tr_clean,
            extra_tr_cens=(extra_tr_cens[int(seed)] if extra_tr_cens is not None else None),
        )
        dtr = xgb.DMatrix(ds["X"], label=ds["y"], weight=ds["sample_weight"])
        bst = xgb.train({**params, "seed": int(seed)}, dtr, num_boost_round=320)

        best_it, best_key = 320, None
        for it in (100, 160, 220, 270, 320):
            cur_va = {}
            for sd in sources:
                b, s, _ = va_x[sd].shape
                lg_v = bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(b, s) - np.log(4.5)
                cur_va[sd] = lg_v.astype(np.float32)
            jv, prv = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_va)
            rk = (round(jv, 6), round(prv, 6), -it)
            if best_key is None or rk > best_key:
                best_key = rk
                best_it = it

        for sd in sources:
            b, s, _ = va_x[sd].shape
            lg_v = bst.predict(va_dmats[sd], iteration_range=(0, best_it), output_margin=True).reshape(b, s) - np.log(4.5)
            va_lgs_seeds[sd].append(lg_v.astype(np.float32))
        bt, st, _ = tgt_x.shape
        lg_t = bst.predict(tgt_dmat, iteration_range=(0, best_it), output_margin=True).reshape(bt, st) - np.log(4.5)
        tgt_lgs_seeds.append(lg_t.astype(np.float32))

    return {
        "va_lg": {sd: np.mean(va_lgs_seeds[sd], axis=0).astype(np.float32) for sd in sources},
        "tgt_lg": np.mean(tgt_lgs_seeds, axis=0).astype(np.float32),
    }


def _select_source_validated_gate(
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    sc_base: dict[str, Any],
    sc_cand: dict[str, Any],
) -> tuple[float, dict[str, Any], Any, dict[str, float]]:
    """Select optimal residual blending weight `beta in GATE_BETA_GRID` strictly on the 3 source districts."""
    import numpy as np
    from multisource_zoning.set_tabm import quick_val_jaccard

    j0, pr0 = quick_val_jaccard(sources, packs_by_sd, src_sup, sc_base["va_lg"])
    best_beta = 0.0
    best_key = (round(j0, 6), round(pr0, 6), 0.0)
    curve = {f"{b:.2f}": round(float(j0), 6) for b in GATE_BETA_GRID}

    for beta in GATE_BETA_GRID[1:]:
        va_blend = {
            sd: ((1.0 - beta) * sc_base["va_lg"][sd] + beta * sc_cand["va_lg"][sd]).astype(np.float32)
            for sd in sources
        }
        jb, prb = quick_val_jaccard(sources, packs_by_sd, src_sup, va_blend)
        curve[f"{beta:.2f}"] = round(float(jb), 6)
        if jb >= j0 + GATE_MIN_GAIN - 1e-9:
            rk = (round(jb, 6), round(prb, 6), -beta)
            if rk > best_key:
                best_key = rk
                best_beta = float(beta)

    va_out = {
        sd: ((1.0 - best_beta) * sc_base["va_lg"][sd] + best_beta * sc_cand["va_lg"][sd]).astype(np.float32)
        for sd in sources
    }
    tgt_out = ((1.0 - best_beta) * sc_base["tgt_lg"] + best_beta * sc_cand["tgt_lg"]).astype(np.float32)
    return best_beta, va_out, tgt_out, curve


def run(out: Path) -> None:
    t0_all = time.monotonic()
    install_blind_audit_hook(write_root=out)
    if (out / "seal_stage1.json").exists():
        raise FileExistsError(f"Run already sealed at {out}. Specify a fresh --output or run stage 2.")

    import numpy as np
    import shapely
    import torch
    import xgboost
    from multisource_zoning.custom_set_tree import _prepare_fold_tree_data
    from multisource_zoning.decoder import calibrate_auto_only_standalone, decode_target_unified
    from multisource_zoning.reference_distance import (
        REF_K,
        build_line_indexes,
        reference_distances,
        retrieval_pack,
    )
    from multisource_zoning.spatial_barrier import (
        MONO_PSB12,
        MONO_PSB_CAMPUS6,
        compile_district_spatial_barrier_bundle,
        extract_psb12_features,
    )
    from multisource_zoning.v13_data import (
        load_compiled_city_view,
        load_three_source_supervision,
        serialize_cal_slim,
    )

    registry = load_registry()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src_dir = ROOT / "src" / "multisource_zoning"
    code_files = [
        Path(__file__),
        src_dir / "registry.json",
        *(src_dir / f"{nm}.py" for nm in (
            "audit_guard", "compiler", "reference_distance", "spatial_barrier",
            "custom_set_tree", "v13_data", "set_tabm", "baselines",
            "decoder", "decoder_core", "decoder_candidates", "decoder_constraints",
            "decoder_posterior", "schemas", "policy_cnf",
        )),
    ]
    contract = {
        "schema": "spatial_barrier_ablation_v2",
        "arms": ARMS,
        "seeds": registry["seeds"],
        "gate_beta_grid": list(GATE_BETA_GRID),
        "gate_min_gain": GATE_MIN_GAIN,
        "versions": {
            "numpy": np.__version__,
            "shapely": shapely.__version__,
            "torch": torch.__version__,
            "xgboost": xgboost.__version__,
            "device": str(device),
        },
        "code_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in code_files},
    }
    contract_file = out / "study_contract.json"
    if contract_file.exists() and object_hash(read_json(contract_file)) != object_hash(contract):
        raise RuntimeError("Contract changed; specify a fresh --output directory.")
    write_atomic(contract_file, contract)
    contract_sha = sha256_file(contract_file)

    seeds = [int(s) for s in registry["seeds"]]
    views_manifest = []

    for cfg in registry["views"]:
        city_key, city_zh, view_id = str(cfg["city_key"]), str(cfg["city_name_zh"]), str(cfg["view_id"])
        set_guard_stage("public_inputs", None, None, active_view=view_id)
        print(f"\n=== [{city_key}] Compiling public inputs & 4-layer PSB spatial barrier bundles ===", flush=True)

        compiled = load_compiled_city_view(cfg, dict(registry, pubref_weight_grid=[]))
        base = compiled["u_hard_g1"]
        neural = compiled["neural_u"]

        road_file = ROOT / "data" / city_key / "raw" / "map" / "osm_lines.pkl"
        with road_file.open("rb") as f:
            ways = pickle.load(f)
        legacy_indexes = build_line_indexes(ways)

        straight_by_d, legacy_bar_by_d, purified_by_d, psb_bundles, dist_barrier_meta = {}, {}, {}, {}, {}
        for d in cfg["districts"]:
            dl, db, legacy_counts = reference_distances(base[d], legacy_indexes)
            straight_by_d[d] = retrieval_pack(base[d], dl)
            legacy_bar_by_d[d] = retrieval_pack(base[d], db)

            bnd = compile_district_spatial_barrier_bundle(ROOT, city_key, city_zh, d, base[d], ways)
            psb_bundles[d] = bnd
            purified_by_d[d] = bnd["purified_pack"]
            dist_barrier_meta[d] = {
                "legacy_counts": legacy_counts,
                "psb_network_stats": bnd["network_stats"],
                "policy_divider_count": len(bnd["divider_counts"]),
                "top_policy_dividers": sorted(bnd["divider_counts"].items(), key=lambda kv: (-kv[1], kv[0]))[:10],
            }
            print(
                f"  [{city_zh}/{d}] bridges={bnd['network_stats'].get('detected_bridges', 0)}, "
                f"policy_dividers={len(bnd['divider_counts'])}, "
                f"filtered_tunnels={bnd['network_stats'].get('filtered_subway_or_rail_tunnel', 0) + bnd['network_stats'].get('filtered_road_tunnel', 0)}",
                flush=True,
            )
        del ways, legacy_indexes

        public_paths = [
            road_file,
            ROOT / "data/tabular_catalog/policy.csv",
            *((ROOT / cfg["compiled_dir"]).glob("*_pack.pkl.gz")),
            *((ROOT / cfg["compiled_dir"]).glob("*_neural.npz")),
        ]
        for d in cfg["districts"]:
            ptxt = ROOT / "data" / city_key / "raw" / d / "policy_text.txt"
            if ptxt.is_file():
                public_paths.append(ptxt)
        if cfg.get("policy_cnf_path"):
            public_paths.append(ROOT / cfg["policy_cnf_path"])
        public_hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(set(public_paths))}

        view_rows, fold_audits = [], {}
        for target in cfg["districts"]:
            ft0 = time.monotonic()
            fold_key = f"{view_id}/{target}"
            sources = [sd for sd in cfg["districts"] if sd != target]
            src_sup = load_three_source_supervision(compiled, dict(cfg, view_id=fold_key), sources, target)
            src_hash = {sd: sha256_file(compiled["sup_dir"] / f"{sd}.npz") for sd in sources}
            inputs_id = object_hash([contract_sha, city_key, target, sources, public_hashes, src_hash])

            ckpt_file = out / "folds" / city_key / f"{target}.json"
            ckpt_sha_file = ckpt_file.with_suffix(".sha256")
            if ckpt_file.exists() and ckpt_sha_file.exists() and sha256_file(ckpt_file) == ckpt_sha_file.read_text().strip():
                saved = read_json(ckpt_file)
                if saved["inputs_id"] == inputs_id:
                    view_rows.extend(saved["rows"])
                    fold_audits[target] = saved["audit"]
                    print(f"  [{city_key}/{target}] verified cached fold ({len(saved['rows'])} sites)", flush=True)
                    continue

            pk_tgt = base[target]
            queries = pk_tgt["target_candidate_queries"]
            orig_man = pk_tgt.get("decision_manifest")

            # 1. Base fold tree data + PSB12 features (clean + per-seed 30% censored)
            fd = _prepare_fold_tree_data(
                seeds, sources, neural, base, src_sup, neural[target], pk_tgt, queries, device, include_full_district=False
            )
            psb_tr_clean = {
                sd: extract_psb12_features(base[sd], neural[sd], psb_bundles[sd], src_sup[sd]["tr_idx"])
                for sd in sources
            }
            psb_va_clean = {
                sd: extract_psb12_features(base[sd], neural[sd], psb_bundles[sd], src_sup[sd]["va_idx"])
                for sd in sources
            }
            psb_tr_cens: dict[int, dict[str, Any]] = {}
            for seed in seeds:
                rng_psb = np.random.default_rng(int(seed) + 303)
                psb_tr_cens[int(seed)] = {
                    sd: extract_psb12_features(
                        base[sd], neural[sd], psb_bundles[sd], src_sup[sd]["tr_idx"], censor_rng=rng_psb, censor_prob=0.30
                    )
                    for sd in sources
                }
            psb_tgt_q = extract_psb12_features(pk_tgt, neural[target], psb_bundles[target], queries)

            c6_tr_clean = {sd: psb_tr_clean[sd][:, :, :6] for sd in sources}
            c6_va_clean = {sd: psb_va_clean[sd][:, :, :6] for sd in sources}
            c6_tr_cens = {int(seed): {sd: psb_tr_cens[int(seed)][sd][:, :, :6] for sd in sources} for seed in seeds}
            c6_tgt_q = psb_tgt_q[:, :, :6]

            # 2. Fit 3 XGBoost 3-seed scorers strictly on 3 source districts (`fit_source`)
            sc_xgb_base = _fit_xgb_3seeds_with_extra(seeds, sources, base, src_sup, fd)
            sc_xgb_c6 = _fit_xgb_3seeds_with_extra(
                seeds, sources, base, src_sup, fd,
                extra_tr_clean=c6_tr_clean, extra_tr_cens=c6_tr_cens,
                extra_va=c6_va_clean, extra_tgt=c6_tgt_q, extra_mono=MONO_PSB_CAMPUS6,
            )
            sc_xgb_psb12 = _fit_xgb_3seeds_with_extra(
                seeds, sources, base, src_sup, fd,
                extra_tr_clean=psb_tr_clean, extra_tr_cens=psb_tr_cens,
                extra_va=psb_va_clean, extra_tgt=psb_tgt_q, extra_mono=MONO_PSB12,
            )
            del fd, psb_tr_clean, psb_tr_cens, c6_tr_clean, c6_tr_cens
            gc.collect()

            # Source-validated residual gate selection (`beta*` chosen 100% on 3 source districts!)
            beta_star, va_gated, tgt_gated, gate_curve = _select_source_validated_gate(
                sources, base, src_sup, sc_xgb_base, sc_xgb_c6
            )

            # 3. Calibrate Module-03 AutoRegime decoders strictly on 3 sources (`fit_source`)
            g1_straight_grid = {(0.0, 0.0): (straight_by_d, straight_by_d)}
            g1_purified_grid = {(0.0, 0.0): (purified_by_d, purified_by_d)}

            _, cal_base_str = calibrate_auto_only_standalone(
                g1_straight_grid,
                {sd: dict(src_sup[sd], mean_lg=sc_xgb_base["va_lg"][sd], mean_at=None) for sd in sources},
                sources, target, anchor_weights=(0.0, 0.0), ref_k=REF_K,
            )
            _, cal_psb12_str = calibrate_auto_only_standalone(
                g1_straight_grid,
                {sd: dict(src_sup[sd], mean_lg=sc_xgb_psb12["va_lg"][sd], mean_at=None) for sd in sources},
                sources, target, anchor_weights=(0.0, 0.0), ref_k=REF_K,
            )
            _, cal_c6_str = calibrate_auto_only_standalone(
                g1_straight_grid,
                {sd: dict(src_sup[sd], mean_lg=sc_xgb_c6["va_lg"][sd], mean_at=None) for sd in sources},
                sources, target, anchor_weights=(0.0, 0.0), ref_k=REF_K,
            )
            _, cal_gated_str = calibrate_auto_only_standalone(
                g1_straight_grid,
                {sd: dict(src_sup[sd], mean_lg=va_gated[sd], mean_at=None) for sd in sources},
                sources, target, anchor_weights=(0.0, 0.0), ref_k=REF_K,
            )
            _, cal_gated_pur = calibrate_auto_only_standalone(
                g1_purified_grid,
                {sd: dict(src_sup[sd], mean_lg=va_gated[sd], mean_at=None) for sd in sources},
                sources, target, anchor_weights=(0.0, 0.0), ref_k=REF_K,
            )

            # 4. Target inference (`infer_target` — supervision blocked!)
            set_guard_stage("infer_target", target, None, active_view=fold_key)
            preds: dict[str, list[list[str]]] = {}
            arm_audits: dict[str, Any] = {}

            decode_specs = [
                ("XGB_StraightRef", straight_by_d[target], cal_base_str, sc_xgb_base["tgt_lg"]),
                ("XGB_LegacyBarrierRef", legacy_bar_by_d[target], cal_base_str, sc_xgb_base["tgt_lg"]),
                ("XGB_PurifiedRefOnly", purified_by_d[target], cal_base_str, sc_xgb_base["tgt_lg"]),
                ("XGB_PSB_Full12D_Ungated", straight_by_d[target], cal_psb12_str, sc_xgb_psb12["tgt_lg"]),
                ("XGB_PSB_Campus6D_Ungated", straight_by_d[target], cal_c6_str, sc_xgb_c6["tgt_lg"]),
                ("XGB_PSB_GatedCampus_Straight", straight_by_d[target], cal_gated_str, tgt_gated),
                ("XGB_PSB_GatedDual", purified_by_d[target], cal_gated_pur, tgt_gated),
            ]
            for arm_name, t_pack, cal_obj, t_lg in decode_specs:
                pr, aud = decode_target_unified(t_pack, cal_obj, queries, t_lg, None, arm_label=arm_name, orig_manifest=orig_man)
                if aud["policy_violations"] or aud["empty_predictions"]:
                    raise ValueError(f"Policy/empty violation in {fold_key} :: {arm_name}: {aud}")
                preds[arm_name] = pr
                arm_audits[arm_name] = aud

            rows = [
                {
                    "district": target,
                    "q": int(q),
                    "site_id": str(pk_tgt["site_ids"][int(q)]),
                    "group": str(pk_tgt["groups"][int(q)]),
                    "predictions": {arm: preds[arm][i] for arm in ARMS},
                }
                for i, q in enumerate(queries)
            ]
            fold_audit = {
                "target": target,
                "sources": sources,
                "source_supervision_sha256": src_hash,
                "opened_supervision": sorted(p for p in _GUARD_STATE["opened_by_view"][fold_key] if "/source_supervision/" in p),
                "queries": len(rows),
                "selected_gate_beta": beta_star,
                "source_val_gate_curve": gate_curve,
                "barrier_metadata": dist_barrier_meta[target],
                "calibrations": {
                    "XGB_StraightRef": serialize_cal_slim(cal_base_str),
                    "XGB_PSB_Campus6D_Ungated": serialize_cal_slim(cal_c6_str),
                    "XGB_PSB_GatedDual": serialize_cal_slim(cal_gated_pur),
                },
                "arm_audits": arm_audits,
            }
            write_atomic(ckpt_file, {"inputs_id": inputs_id, "audit": fold_audit, "rows": rows})
            ckpt_sha_file.write_text(sha256_file(ckpt_file) + "\n", encoding="ascii")
            view_rows.extend(rows)
            fold_audits[target] = fold_audit
            print(
                f"  [{city_key}/{target}] beta*={beta_star:.2f} | sealed {len(rows)} rows across {len(ARMS)} arms in {time.monotonic() - ft0:.1f}s",
                flush=True,
            )

        pred_path = out / "predictions" / f"predictions_{view_id}.json"
        if len(view_rows) != cfg["expected_stage1_rows"]:
            raise ValueError(f"Row count mismatch in {view_id}: {len(view_rows)} vs {cfg['expected_stage1_rows']}")
        write_atomic(pred_path, {"view_id": view_id, "arms": ARMS, "fold_audits": fold_audits, "rows": view_rows})
        views_manifest.append({
            "view_id": view_id,
            "pred_file": pred_path.relative_to(out).as_posix(),
            "pred_sha256": sha256_file(pred_path),
            "rows_count": len(view_rows),
            "public_inputs_sha256": public_hashes,
        })
        del compiled, base, neural, straight_by_d, legacy_bar_by_d, purified_by_d, psb_bundles
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    set_guard_stage("seal", None, None, active_view="seal")
    audit_path = out / "opened_files_audit.json"
    write_atomic(audit_path, {
        "opened_files": sorted(_GUARD_STATE["opened_files"]),
        "by_stage_view": {k: sorted(v) for k, v in _GUARD_STATE["opened_by_view"].items()},
    })
    write_atomic(out / "seal_stage1.json", {
        "contract_sha256": contract_sha,
        "views": views_manifest,
        "sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0_all, 2),
        "audit_sha256": sha256_file(audit_path),
    })
    print(f"\n=== SEALED {sum(v['rows_count'] for v in views_manifest)} sites across {len(ARMS)} arms in {time.monotonic() - t0_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "spatial_barrier_study_20261130" / "stage1_blind")
    run(parser.parse_args().output.resolve())
