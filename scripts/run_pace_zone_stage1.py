"""Stage-1 Gold-Blind Runner for `PACE-Zone` Pure Single-Tree (`run_pace_zone_stage1.py`).

Executes the finalized `PACE-Zone` (Policy-Anchored Competition and Expected-Jaccard Decoding)
three-module Pure Single-Tree framework across registered cities (`n_folds` x `1` branch (`sync_geo`)
x `3` seeds = `24` `.ubj` boosters on Shenzhen+Changsha or `12` on Hangzhou; zero `af_geo`, zero
`sync_ref`, zero `tau0`/`psi_q` gate, zero `beta_geo`) strictly under `audit_guard.py` input-whitelist
& fold-supervision isolation protection:
  - Module 01 (Discrete Ternary Policy Compilation & Hard Feasible Space):
      Symbolic policy rules (`include`/`exclude`/public co-zoning/soft Kleene-CNF) + fixed
      two-tier policy anchor pool `(1.0, 0.0)` + clean clause/road-loop parser.
  - Module 02 (Continuous Policy-Boundary & 3D Corridor-Barrier Fields + Single-Tree Scoring):
      `geo_prior24` + `geotopo14` + `comp8` rival competition + 100% synchronized 30% school-censoring
      3-seed `XGBoost` (`sync_geo`, `nthread=8` deterministic `.ubj`) + cross-source LOSO OOF handoff
      directly into Module 03 (`NoDiff`, `alpha_prop=0.0`).
  - Module 03 (Constrained Expected-Jaccard Set Decoding & Open-Rule Risk Certificate):
      `1800 m` far-reference horizon + neighbor set co-occurrence posterior + locked `hard` policy
      channel + zero-declaration `AutoRegime` prior + Expected-Jaccard decoding & confidence `c_hat_q`.

Usage:
  1. Fast deterministic `.ubj` checkpoint reload (zero `source_supervision` reads, `0.0` float drift):
     python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode reload
  2. Full 8-fold x 1-branch x 3-seed retraining from scratch (`24` `.ubj` files saved):
     python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode retrain --ckpt-dir <dir> --stage1-out <dir>
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "8"
sys.dont_write_bytecode = True

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT_GUESS = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT_GUESS / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.audit_guard import (  # noqa: E402
    REPO_ROOT,
    _GUARD_STATE,
    get_opened_supervision_by_fold,
    install_blind_audit_hook,
    load_registry,
    read_json,
    set_audit_stage,
    sha256_file,
)

DEFAULT_CKPT_ROOT = (REPO_ROOT / "checkpoints" / "pace_zone").resolve()
BRANCH_NAMES: tuple[str, ...] = ("sync_geo",)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Gold-blind Stage-1 PACE-Zone Pure Single-Tree inference.")
    parser.add_argument(
        "--mode",
        choices=("reload", "retrain"),
        default="reload",
        help="`reload` (default): deterministic bit-exact replay from checkpoints; `retrain`: full single-tree booster training.",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Checkpoint directory for `.ubj` boosters (defaults to `checkpoints/pace_zone`).",
    )
    parser.add_argument(
        "--stage1-out",
        type=Path,
        default=None,
        help="Stage-1 blind output directory (defaults to `<PACE_ZONE_STUDY_DIR>/stage1_blind`).",
    )
    parser.add_argument(
        "--overwrite-checkpoints",
        action="store_true",
        help="Explicitly authorize overwriting committed checkpoints when `--ckpt-dir` points to default `checkpoints/pace_zone`.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume completed folds from `stage1_blind/fold_cache` if interrupted.",
    )
    parser.add_argument(
        "--refresh-calibration",
        action="store_true",
        help="Recompute `fold_calibration.json` and `manifest.json` from the saved `.ubj` boosters.",
    )
    parser.add_argument(
        "--include-hangzhou",
        action="store_true",
        help="Append the 4-district `hangzhou_pure_policy` view (`data/hangzhou/compiled_v13`) to the active registry.",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        default=None,
        help="Optional subset of `view_id` / `city_key` values to run (e.g. `--include-hangzhou --views hangzhou_pure_policy`).",
    )
    return parser.parse_args(argv)


HANGZHOU_VIEW_CFG: dict[str, Any] = {
    "view_id": "hangzhou_pure_policy",
    "city_key": "hangzhou",
    "city_name_zh": "杭州",
    "split_id": "hangzhou_pure_policy_full",
    "pack_family": "pack_type_h",
    "city_regime": "auto_zero_decl",
    "districts": ["拱墅区", "萧山区", "富阳区", "临安区"],
    "compiled_dir": "data/hangzhou/compiled_v13",
    "source_supervision_dir": "data/hangzhou/source_supervision",
    "policy_cnf_path": None,
    "checkpoints_dir": "checkpoints/hangzhou",
    "expected_stage1_rows": 3659,
    "expected_scored_rows": 3562,
    "expected_scored_groups": 3561,
}


def resolve_active_registry(args: argparse.Namespace) -> dict[str, Any]:
    reg = dict(load_registry())
    views = [dict(v) for v in reg["views"]]
    if getattr(args, "include_hangzhou", False) and not any(v["city_key"] == "hangzhou" for v in views):
        views.append(dict(HANGZHOU_VIEW_CFG))
    if getattr(args, "views", None):
        wanted = {str(x).strip() for x in args.views if str(x).strip()}
        views = [v for v in views if v["view_id"] in wanted or v["city_key"] in wanted]
        if not views:
            raise ValueError(f"No views matched `--views {args.views}`")
    reg["views"] = views
    return reg


def _resolve_and_guard_cli(args: argparse.Namespace) -> tuple[Path, Path]:
    study_dir = Path(os.environ.get("PACE_ZONE_STUDY_DIR", REPO_ROOT / "outputs" / "pace_zone_final_20261203")).resolve()
    stage1_out = args.stage1_out.expanduser().resolve() if args.stage1_out is not None else (study_dir / "stage1_blind")
    ckpt_root = args.ckpt_dir.expanduser().resolve() if args.ckpt_dir is not None else DEFAULT_CKPT_ROOT

    writes_ckpts = (args.mode == "retrain") or bool(args.refresh_calibration)
    uses_custom_views = bool(getattr(args, "include_hangzhou", False) or getattr(args, "views", None))
    if uses_custom_views and ckpt_root == DEFAULT_CKPT_ROOT:
        raise SystemExit(
            f"Refusing to use default two-city checkpoint root {ckpt_root} with `--include-hangzhou` / `--views`. "
            "Pass an explicit `--ckpt-dir <dir>`."
        )
    if writes_ckpts and ckpt_root == DEFAULT_CKPT_ROOT and not args.overwrite_checkpoints:
        if ckpt_root.exists() and any(ckpt_root.iterdir()):
            raise SystemExit(
                f"Refusing to overwrite committed checkpoints at {ckpt_root} without `--overwrite-checkpoints`. "
                "Pass `--overwrite-checkpoints` to update sealed checkpoints or `--ckpt-dir <dir>` to write elsewhere."
            )

    install_blind_audit_hook(
        write_root=stage1_out,
        extra_write_roots=(ckpt_root,) if writes_ckpts else (),
        ckpt_root=ckpt_root,
    )
    return stage1_out, ckpt_root


if __name__ == "__main__":
    _INIT_ARGS = _parse_args()
    STAGE1_OUT, CKPT_ROOT = _resolve_and_guard_cli(_INIT_ARGS)
else:
    _INIT_ARGS = None
    STAGE1_OUT = (REPO_ROOT / "outputs" / "pace_zone_final_20261203" / "stage1_blind").resolve()
    CKPT_ROOT = DEFAULT_CKPT_ROOT

import numpy as np  # noqa: E402
import torch  # noqa: E402

from multisource_zoning.pace_zone import (  # noqa: E402
    attach_public_cozone_to_packs,
    calibrate_pace_g1_decoder,
    calibrate_pace_scorer_on_sources,
    compile_pace_city_bundles,
    compute_source_loso_oof_margins,
    decode_pace_target,
    extract_sync_ref_competitive_features,
    fit_pace_sync_ref_xgb_3seeds,
    load_pace_city_bundles_cache,
    load_public_catalogs,
    predict_pace_target_branch_3seeds,
    prepare_pace_target_pack_from_cal,
    purge_cross_district_source_supervision,
    reload_pace_sync_ref_xgb_3seeds,
    save_pace_city_bundles_cache,
)
from multisource_zoning.set_tabm import build_gpu_task  # noqa: E402
from multisource_zoning.v13_data import (  # noqa: E402
    load_compiled_city_view,
    load_three_source_supervision,
    serialize_cal_slim,
    write_stage1_json,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PACE_ARMS: tuple[str, ...] = (
    "PACEZone_XGB",
)


def expected_ubj_booster_count(registry: dict[str, Any]) -> int:
    n_folds = sum(len(v["districts"]) for v in registry["views"])
    return n_folds * len(BRANCH_NAMES) * len(registry["seeds"])


def _serialize_cal_reloadable(cal: dict[str, Any]) -> dict[str, Any]:
    slim = serialize_cal_slim(cal)
    slim["theta"] = None
    slim["cozoning_prop_cfg"] = None
    slim["target_pool_regime"] = {
        k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
        for k, v in cal["target_pool_regime"].items()
    }
    return slim


def _json_sha(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _view_input_sha(view_cfg: dict[str, Any], view_ckpt_dir: Path) -> str:
    compiled = REPO_ROOT / view_cfg["compiled_dir"]
    public = view_ckpt_dir / "public_bundles"
    city_key = str(view_cfg["city_key"])
    paths: list[Path] = [_SRC_DIR / "multisource_zoning" / "registry.json"]
    if (public / "ref_col_meta.json").is_file():
        paths.append(public / "ref_col_meta.json")
    for district in view_cfg["districts"]:
        pb_npz = public / f"{district}.npz"
        if pb_npz.is_file():
            paths.append(pb_npz)
    paths.extend(
        sorted(
            Path(m.__file__)
            for name, m in sys.modules.items()
            if name.startswith("multisource_zoning.") and getattr(m, "__file__", "").endswith(".py")
        )
    )
    if view_cfg.get("policy_cnf_path"):
        paths.append(REPO_ROOT / view_cfg["policy_cnf_path"])
    for cat_dir in (REPO_ROOT / "data" / "tabular_catalog", REPO_ROOT / "data" / city_key / "tabular_catalog"):
        if cat_dir.is_dir():
            for csv_name in ("policy.csv", "schools.csv", "sites.csv"):
                cp = cat_dir / csv_name
                if cp.is_file():
                    paths.append(cp)
    raw_dir = REPO_ROOT / "data" / city_key / "raw"
    raw_map_dir = raw_dir / "map"
    if raw_map_dir.is_dir():
        paths.extend(sorted(p for p in raw_map_dir.iterdir() if p.is_file()))
    for district in view_cfg["districts"]:
        paths.extend([compiled / f"{district}_pack.pkl.gz", compiled / f"{district}_neural.npz"])
        dist_raw = raw_dir / district
        if dist_raw.is_dir():
            paths.extend(sorted(p for p in dist_raw.iterdir() if p.is_file()))
    dedup_paths = list(dict.fromkeys(p.resolve() for p in paths))
    entries = []
    for p in dedup_paths:
        try:
            key = p.relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            key = p.name
        entries.append((key, sha256_file(p)))
    return _json_sha([str(DEVICE), entries])


def _fold_checkpoints(ckpt_root: Path, view_id: str, target: str, seeds: list[int]) -> dict[str, str]:
    names = ["fold_calibration.json", *(f"{b}_seed{s}.ubj" for b in BRANCH_NAMES for s in seeds)]
    paths = [Path(view_id) / target / name for name in names]
    if not all((ckpt_root / p).is_file() for p in paths):
        return {}
    return {p.as_posix(): sha256_file(ckpt_root / p) for p in paths}


def _inputs_match_for_resume(cached_inputs: Any, current_inputs: dict[str, Any]) -> bool:
    if not isinstance(cached_inputs, dict):
        return False
    req_keys = ("mode", "view", "target", "arms", "public_and_code_sha256", "sources")
    return all(cached_inputs.get(k) == current_inputs.get(k) for k in req_keys)


def _read_fold_cache(path: Path, inputs: dict, checkpoints: dict) -> dict | None:
    if not checkpoints or not path.is_file():
        return None
    try:
        doc = read_json(path)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None  # An interrupted write is an unfinished fold.
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != "pace_zone_fold_v4"
        or not _inputs_match_for_resume(doc.get("inputs"), inputs)
        or doc.get("checkpoints") != checkpoints
    ):
        return None
    result = doc.get("result")
    return result if isinstance(result, dict) and _json_sha(result) == doc.get("result_sha256") else None


def _prune_stale_fold_ubjs(fold_ckpt_dir: Path, seeds: list[int]) -> None:
    if not fold_ckpt_dir.is_dir():
        return
    valid_names = {f"{b}_seed{int(s)}.ubj" for b in BRANCH_NAMES for s in seeds}
    for ubj_p in fold_ckpt_dir.glob("*.ubj"):
        if ubj_p.name not in valid_names:
            ubj_p.unlink()


def run_view(
    view_cfg: dict[str, Any],
    registry: dict[str, Any],
    catalogs: dict[str, Any] | None,
    *,
    mode: str,
    ckpt_root: Path,
    stage1_out: Path,
    resume: bool,
    manifest_expected: dict[str, str] | None,
    ckpt_sha_out: dict[str, str],
) -> dict[str, Any]:
    t0 = time.monotonic()
    view_id = str(view_cfg["view_id"])
    city_key = str(view_cfg["city_key"])
    seeds = [int(s) for s in registry["seeds"]]
    view_ckpt_dir = ckpt_root / view_id
    pred_path = stage1_out / "predictions" / f"predictions_{view_id}.json"

    set_audit_stage("public_inputs", None, active_view=view_id)
    print(f"\n=== [PACE-Zone Pure Single-Tree Stage-1 `{mode}`] Loading `{view_id}` (device={DEVICE}) ===", flush=True)
    compiled = load_compiled_city_view(view_cfg, registry)
    districts = [str(d) for d in compiled["districts"]]
    packs_h = compiled["u_hard_g1"]
    ph_10 = compiled["g2_grid_packs"][(1.0, 0.0)][1]
    neural_u = compiled["neural_u"]

    if mode == "reload":
        expected_view_shas = None
        if manifest_expected is not None:
            pref = f"{view_id}/"
            expected_view_shas = {
                k[len(pref) :]: v for k, v in manifest_expected.items() if k.startswith(pref)
            }
        bundles_by_d = load_pace_city_bundles_cache(
            districts, view_ckpt_dir, expected_shas=expected_view_shas
        )
        print(
            f"  Loaded cached PACE public bundles for {city_key}: "
            f"{[(d, bundles_by_d[d]['vocab_size'], bundles_by_d[d]['n_polygons'], len(bundles_by_d[d]['cozone_pairs']) // 2) for d in districts]}",
            flush=True,
        )
    else:
        assert catalogs is not None
        bundles_by_d = compile_pace_city_bundles(
            REPO_ROOT,
            view_cfg,
            packs_h,
            neural_u,
            catalogs,
            DEVICE,
            g2_anchor_packs=ph_10,
            hard_anchor_packs=ph_10,
        )
        pub_dir = view_ckpt_dir / "public_bundles"
        fcache_dir = stage1_out / "fold_cache"
        existing_fcaches = sorted(fcache_dir.glob(f"{view_id}_*.json")) if (resume and fcache_dir.is_dir()) else []
        has_existing_pub = (
            bool(existing_fcaches)
            and (pub_dir / "ref_col_meta.json").is_file()
            and all((pub_dir / f"{d}.npz").is_file() for d in districts)
        )
        if has_existing_pub:
            probe_sha = _view_input_sha(view_cfg, view_ckpt_dir)
            matched_cache = False
            for fc in existing_fcaches:
                try:
                    doc = read_json(fc)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(doc, dict) and isinstance(doc.get("inputs"), dict) and doc["inputs"].get("public_and_code_sha256") == probe_sha:
                    matched_cache = True
                    break
            has_existing_pub = matched_cache
        if has_existing_pub:
            bundle_shas = {"public_bundles/ref_col_meta.json": sha256_file(pub_dir / "ref_col_meta.json")}
            for d in districts:
                bundle_shas[f"public_bundles/{d}.npz"] = sha256_file(pub_dir / f"{d}.npz")
        else:
            bundle_shas = save_pace_city_bundles_cache(bundles_by_d, view_ckpt_dir)
        for rel_k, sha_v in bundle_shas.items():
            ckpt_sha_out[f"{view_id}/{rel_k}"] = sha_v
        print(
            f"  Compiled PACE bundles for {city_key}: "
            f"{[(d, bundles_by_d[d]['vocab_size'], bundles_by_d[d]['n_polygons'], len(bundles_by_d[d]['cozone_pairs']) // 2) for d in districts]}",
            flush=True,
        )

    attach_public_cozone_to_packs(packs_h, bundles_by_d)
    attach_public_cozone_to_packs(ph_10, bundles_by_d)
    extra_coz = {d: set(tuple(p) for p in bundles_by_d[d]["cozone_pairs"]) for d in districts}

    # Precompute clean base features once per district (pure single-tree `sync_geo`, zero `af_geo`)
    precomputed_base: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for d in districts:
        nq_d = len(packs_h[d]["coords"])
        ft = build_gpu_task(neural_u[d], np.arange(nq_d), DEVICE)
        precomputed_base[d] = extract_sync_ref_competitive_features(
            ft,
            bundles_by_d[d]["ref_col_meta"],
            DEVICE,
            elig_mask=bundles_by_d[d]["elig_s"],
        )
        del ft

    all_rows_out: list[dict[str, Any]] = []
    fold_audits: dict[str, Any] = {}
    fold_cache_dir = stage1_out / "fold_cache"
    view_sha = _view_input_sha(view_cfg, view_ckpt_dir)
    loso_cache: dict[Any, Any] = {}

    for target in districts:
        f_ckpt = fold_cache_dir / f"{view_id}_{target}.json"
        ft0 = time.monotonic()
        sources = [d for d in districts if d != target]
        src_sup_sha_map = {}
        purged_cross_rows: dict[str, list[str]] = {}
        if mode != "reload":
            src_sup = load_three_source_supervision(compiled, view_cfg, sources, target, fingerprint=True)
            src_sup_sha_map = {sd: src_sup[sd]["source_sha256"] for sd in sources}
            src_sup, purged_cross_rows = purge_cross_district_source_supervision(src_sup, packs_h, [target])
        cache_inputs = {
            "mode": mode,
            "view": view_id,
            "target": target,
            "arms": list(PACE_ARMS),
            "public_and_code_sha256": view_sha,
            "sources": src_sup_sha_map,
        }
        checkpoint_shas = {}
        if mode == "reload" or (resume and f_ckpt.is_file()):
            checkpoint_shas = _fold_checkpoints(ckpt_root, view_id, target, seeds)
        if mode == "reload" and (
            not checkpoint_shas
            or manifest_expected is None
            or any(manifest_expected.get(key) != sha for key, sha in checkpoint_shas.items())
        ):
            raise ValueError(f"Missing or mismatched sealed checkpoints for {view_id}/{target}")
        cached = _read_fold_cache(f_ckpt, cache_inputs, checkpoint_shas) if resume else None
        if cached is not None:
            fold_audits[target] = cached["fold_audit"]
            all_rows_out.extend(cached["rows"])
            ckpt_sha_out.update(checkpoint_shas)
            set_audit_stage("infer_target", target=target, active_view=view_id)
            print(f"  [Resume {view_id} -> {target}] {len(cached['rows'])} verified rows", flush=True)
            continue

        pk_tgt_h = packs_h[target]
        tgt_queries = pk_tgt_h["target_candidate_queries"]
        orig_man = pk_tgt_h.get("decision_manifest")
        fold_ckpt_dir = view_ckpt_dir / target

        if mode == "reload":
            # Pure Single-Tree checkpoint reload: ZERO `source_supervision/*.npz` opens, ZERO `af_geo`, ZERO `tau0` gate!
            set_audit_stage("infer_target", target=target, active_view=view_id)
            fcal_path = fold_ckpt_dir / "fold_calibration.json"
            fcal_doc = read_json(fcal_path)
            src_sup_sha_map = dict(fcal_doc.get("source_supervision_sha256", {}))
            purged_cross_rows = dict(fcal_doc.get("purged_cross_district_source_rows", {}))

            xb_tgt, _ = precomputed_base[target]
            xg_tgt = np.concatenate(
                [xb_tgt, bundles_by_d[target]["geo_prior24"], bundles_by_d[target]["geotopo14_clean"]],
                axis=-1,
            )
            lg_geo_tgt = predict_pace_target_branch_3seeds(fcal_doc["branches"]["sync_geo"], xg_tgt, fold_ckpt_dir)
            m2_primary = {
                "architecture": "pure_single_tree_sync_geo",
                "alpha_prop": 0.0,
                "tgt_lg": lg_geo_tgt[tgt_queries].astype(np.float32),
                "tgt_at": None,
            }
            cal_primary = dict(fcal_doc["decoder_calibration"])
            tpk_primary = prepare_pace_target_pack_from_cal(
                ph_10[target], None, extra_coz[target]
            )
        else:
            _prune_stale_fold_ubjs(fold_ckpt_dir, seeds)
            if mode == "refresh_calibration":
                fcal_path = fold_ckpt_dir / "fold_calibration.json"
                fcal_doc = read_json(fcal_path)
                res_sync_geo = reload_pace_sync_ref_xgb_3seeds(
                    fcal_doc["branches"]["sync_geo"],
                    sources,
                    target,
                    packs_h,
                    neural_u,
                    bundles_by_d,
                    src_sup,
                    fold_ckpt_dir,
                    DEVICE,
                    use_geoprior_and_geotopo=True,
                    precomputed_base=precomputed_base,
                )
                for sm in res_sync_geo["seed_metas"]:
                    ckpt_sha_out[f"{view_id}/{target}/{sm['ubj_file']}"] = str(sm["ubj_sha256"])
            else:
                res_sync_geo = fit_pace_sync_ref_xgb_3seeds(
                    seeds,
                    sources,
                    target,
                    packs_h,
                    neural_u,
                    bundles_by_d,
                    src_sup,
                    DEVICE,
                    use_geoprior_and_geotopo=True,
                    precomputed_base=precomputed_base,
                    ckpt_fold_dir=fold_ckpt_dir,
                )
                for sm in res_sync_geo["seed_metas"]:
                    ckpt_sha_out[f"{view_id}/{target}/{sm['ubj_file']}"] = str(sm["ubj_sha256"])

            oof_margins = compute_source_loso_oof_margins(
                seeds,
                sources,
                packs_h,
                neural_u,
                bundles_by_d,
                src_sup,
                DEVICE,
                precomputed_base=precomputed_base,
                loso_cache=loso_cache,
                include_af=False,
                held_out_outer=[target],
            )

            # Pure Single-Tree PACE-Zone (`sync_geo` only, locked `hard` decoder, zero `af_geo`, zero `tau0` gate)
            m2_primary = calibrate_pace_scorer_on_sources(
                sources,
                target,
                tgt_queries,
                packs_h,
                bundles_by_d,
                src_sup,
                res_sync_geo,
                oof_margins=oof_margins,
            )
            tpk_primary, cal_primary = calibrate_pace_g1_decoder(
                ph_10,
                None,
                src_sup,
                sources,
                target,
                m2_primary["va_lg"],
                m2_primary["va_at"],
                extra_cozone_by_d=extra_coz,
                oof_lg=m2_primary["oof_lg"],
            )
            del oof_margins

            fcal_doc = {
                "schema": "pace_zone_fold_calibration_v5_single_tree",
                "architecture": "pure_single_tree_sync_geo",
                "view_id": view_id,
                "target": target,
                "sources": sources,
                "source_supervision_sha256": src_sup_sha_map,
                "purged_cross_district_source_rows": purged_cross_rows,
                "seeds": seeds,
                "nthread": 8,
                "branches": {
                    "sync_geo": res_sync_geo["seed_metas"],
                },
                "scorer_calibration": {
                    "architecture": "pure_single_tree_sync_geo",
                    "alpha_prop": 0.0,
                },
                "decoder_calibration": _serialize_cal_reloadable(cal_primary),
            }
            fcal_path = fold_ckpt_dir / "fold_calibration.json"
            write_stage1_json(fcal_path, fcal_doc, ckpt_root)
            ckpt_sha_out[f"{view_id}/{target}/fold_calibration.json"] = sha256_file(fcal_path)
            del res_sync_geo, src_sup

        # Switch to `infer_target` BEFORE decoding held-out target
        set_audit_stage("infer_target", target=target, active_view=view_id)

        pr_pri, aud_pri, conf_pri = decode_pace_target(
            tpk_primary,
            cal_primary,
            tgt_queries,
            m2_primary["tgt_lg"],
            m2_primary["tgt_at"],
            arm_label="PACEZone_XGB",
            orig_manifest=orig_man,
            return_confidences=True,
        )
        assert aud_pri["policy_violations"] == 0 and aud_pri["empty_predictions"] == 0

        fold_audits[target] = {
            "mode": mode,
            "architecture": "pure_single_tree_sync_geo",
            "sources": sources,
            "source_supervision_sha256": src_sup_sha_map,
            "purged_cross_district_source_rows": purged_cross_rows,
            "n_target_queries": int(len(tgt_queries)),
            "selected_alpha_prop": 0.0,
            "nodiff_alpha_prop": 0.0,
            "arm_audits": {
                "PACEZone_XGB": aud_pri,
            },
            "calibrated_decoders": {
                "PACEZone_XGB": serialize_cal_slim(cal_primary),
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
                "predictions": {
                    "PACEZone_XGB": pr_pri[ri],
                },
                "confidences": {
                    "PACEZone_XGB": conf_pri[ri],
                },
            })

        if mode != "reload":
            checkpoint_shas = _fold_checkpoints(ckpt_root, view_id, target, seeds)
        result = {"fold_audit": fold_audits[target], "rows": fold_rows}
        write_stage1_json(
            f_ckpt,
            {
                "schema": "pace_zone_fold_v4",
                "inputs": cache_inputs,
                "checkpoints": checkpoint_shas,
                "result_sha256": _json_sha(result),
                "result": result,
            },
            stage1_out,
        )
        all_rows_out.extend(fold_rows)

        print(
            f"  [{view_id} -> {target}] n={len(tgt_queries)} | "
            f"arch=single_tree(sync_geo), tau_rc={cal_primary.get('tau_rc')} | ({fold_audits[target]['elapsed_sec']}s)",
            flush=True,
        )
        gc.collect()

    out_doc = {
        "schema": "pace_zone_final_stage1_v5_single_tree",
        "architecture": "pure_single_tree_sync_geo",
        "mode": mode,
        "view_id": view_id,
        "city_key": city_key,
        "seeds": seeds,
        "arms": list(PACE_ARMS),
        "n_rows": len(all_rows_out),
        "fold_audits": fold_audits,
        "rows": all_rows_out,
    }
    write_stage1_json(pred_path, out_doc, stage1_out)
    del compiled, bundles_by_d, precomputed_base, loso_cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "view_id": view_id,
        "pred_file": pred_path.relative_to(stage1_out).as_posix(),
        "pred_sha256": sha256_file(pred_path),
        "n_rows": len(all_rows_out),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def main(argv: list[str] | None = None) -> None:
    t0 = time.monotonic()
    args = _INIT_ARGS if (argv is None and _INIT_ARGS is not None) else _parse_args(argv)
    stage1_out, ckpt_root = (
        (STAGE1_OUT, CKPT_ROOT)
        if (argv is None and _INIT_ARGS is not None)
        else _resolve_and_guard_cli(args)
    )
    mode = "refresh_calibration" if args.mode == "reload" and args.refresh_calibration else str(args.mode)
    reg = resolve_active_registry(args)
    n_folds = sum(len(v["districts"]) for v in reg["views"])
    exp_ubj = expected_ubj_booster_count(reg)
    assert n_folds > 0 and exp_ubj == n_folds * len(BRANCH_NAMES) * len(reg["seeds"]), (
        f"Expected {n_folds * len(BRANCH_NAMES) * len(reg['seeds'])} UBJ boosters across {n_folds} folds, got {exp_ubj}"
    )
    set_audit_stage("public_inputs", None, active_view="catalog")

    manifest_expected: dict[str, str] | None = None
    catalogs: dict[str, Any] | None = None
    if mode != "retrain":
        man_path = ckpt_root / "manifest.json"
        if not man_path.is_file():
            raise FileNotFoundError(
                f"Missing PACE-Zone checkpoint manifest at {man_path}. Run with `--mode retrain --overwrite-checkpoints` first."
            )
        man_doc = read_json(man_path)
        assert int(man_doc.get("ubj_booster_count", 0)) == exp_ubj, (
            f"Expected {exp_ubj} UBJ boosters in {man_path}, got {man_doc.get('ubj_booster_count')}"
        )
        manifest_expected = dict(man_doc["files_sha256"])
    if mode != "reload":
        catalogs = load_public_catalogs(REPO_ROOT, city_keys=[v["city_key"] for v in reg["views"]])

    ckpt_sha_out: dict[str, str] = {}
    view_summaries = [
        run_view(
            v,
            reg,
            catalogs,
            mode=mode,
            ckpt_root=ckpt_root,
            stage1_out=stage1_out,
            resume=bool(args.resume),
            manifest_expected=manifest_expected,
            ckpt_sha_out=ckpt_sha_out,
        )
        for v in reg["views"]
    ]

    set_audit_stage("seal", None, active_view="seal")
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if mode != "reload":
        ubj_keys = [k for k in ckpt_sha_out if k.endswith(".ubj")]
        ubj_cnt = len(ubj_keys)
        assert ubj_cnt == exp_ubj, f"Expected {exp_ubj} saved .ubj files, got {ubj_cnt}"
        assert all(Path(k).name.startswith("sync_geo_") for k in ubj_keys), (
            "Forbidden non-`sync_geo` booster found in Pure Single-Tree PACE-Zone checkpoints!"
        )
        ckpt_manifest = {
            "schema": "pace_zone_checkpoints_manifest_v5_single_tree",
            "architecture": "pure_single_tree_sync_geo",
            "created_utc": now_utc,
            "nthread": 8,
            "branches": list(BRANCH_NAMES),
            "seeds": [int(s) for s in reg["seeds"]],
            "ubj_booster_count": ubj_cnt,
            "total_tracked_files": len(ckpt_sha_out),
            "files_sha256": dict(sorted(ckpt_sha_out.items())),
        }
        write_stage1_json(ckpt_root / "manifest.json", ckpt_manifest, ckpt_root)

    sup_by_fold = get_opened_supervision_by_fold()
    opened_doc = {
        "schema": "pace_zone_opened_files_audit_v4",
        "created_utc": now_utc,
        "mode": mode,
        "opened_files_count": len(_GUARD_STATE["opened_files"]),
        "opened_files": sorted(_GUARD_STATE["opened_files"]),
        "opened_by_view": {k: sorted(v) for k, v in sorted(_GUARD_STATE["opened_by_view"].items())},
        "opened_supervision_by_fold": sup_by_fold,
    }
    audit_path = stage1_out / "opened_files_audit.json"
    write_stage1_json(audit_path, opened_doc, stage1_out)

    seal_doc = {
        "schema": "pace_zone_stage1_seal_v5_single_tree",
        "architecture": "pure_single_tree_sync_geo",
        "created_utc": now_utc,
        "mode": mode,
        "script_sha256": sha256_file(Path(__file__)),
        "checkpoints_manifest_sha256": sha256_file(ckpt_root / "manifest.json"),
        "opened_files_audit_sha256": sha256_file(audit_path),
        "arms": list(PACE_ARMS),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "views": view_summaries,
    }
    write_stage1_json(stage1_out / "seal_stage1.json", seal_doc, stage1_out)
    print(f"\n[DONE] Sealed PACE-Zone Pure Single-Tree Stage-1 (`{mode}`) in {seal_doc['elapsed_sec']}s -> {stage1_out}", flush=True)


if __name__ == "__main__":
    main()
