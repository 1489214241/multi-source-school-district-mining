"""Stage-2 Gate-A Auditor & Exact Two-City (`5,807g`) / Hangzhou (`3,561g`) Evaluator for `PACE-Zone` Pure Single-Tree (`run_pace_zone_stage2.py`).

1. Gate-A Strict Anti-Leakage & Fold-Isolation Audit (`audit_pace_stage1`):
   - Dynamically verifies all registered city views (`n_folds` x `1` branch (`sync_geo`) x `3` seeds =
     `24` `.ubj` boosters on Shenzhen+Changsha or `12` on Hangzhou, with `0` `af_geo` boosters, `0`
     `sync_ref` boosters, `0` `tau0` reachability-gate scalars, and `0` `beta_geo` parameters).
   - Enforces strict input-whitelist post-hoc verification on `opened_files_audit.json` (blocking all `data/gold/`,
     `docs/evidence_ledgers/`, `.local-only/` backups, `labels.csv`, `label_status.csv`, and any `outputs/` directory
     outside `stage1_dir`) and verifies `opened_supervision_by_fold` has zero held-out target `.npz` reads.
   - Verifies 0 policy violations, 0 empty sets, and locked `hard` policy channel across all folds.
2. Gate-B Exact Rational (`Fraction`) & 10,000x `1 km` Paired Spatial-Block Bootstrap Evaluation:
   - Loads Shenzhen (`2,045g`) Gold directly from `data/gold/shenzhen/source_labels/` with mandatory
     `source_labels_sha256.json` verification, plus Changsha (`3,762g`) Gold from `data/gold/changsha/` (`5,807g` total),
     and optional Hangzhou (`3,561g`) Gold from `data/gold/hangzhou/tabular_labels/`.
   - Partitions `Unknown_3252g` and `Known_2555g` at the estate-group level (`all(rule_known)`) so
     `3,252 + 2,555 == 5,807` with zero double-counting of mixed multi-site groups.
   - Evaluates `PACEZone_XGB` alongside live single-factor Pure Single-Tree ablations (`Abl_NoPolicyRules`,
     `Abl_NoNeighborVote`, `Abl_MarginalDecoder`, open-rule vs Expected-Jaccard confidence certificates) and
     external baselines (`SASetTree`, `SetTabM_AutoRegime`, `SetTabM_KnownRegime`, fair same-decoder
     `MGeo_Plus_Mod3`, `MGeo_RuleFiltered`, `MGeo_End2End`, `B3_HistGBDT`, `B2_BarrierLabelProp`,
     `B1_SpatialKNN`, `B0_PolicyOnly`, plus clearly annotated `[Gen1-OldSup]` `Fair_XGBoost` / `GBeST` references).
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
from fractions import Fraction
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT_GUESS = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT_GUESS / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning import decoder_core as DEC  # noqa: E402
from multisource_zoning.audit_guard import (  # noqa: E402
    REPO_ROOT,
    load_registry,
    read_json,
    set_audit_stage,
    sha256_file,
)
from multisource_zoning.baselines import (  # noqa: E402
    calibrate_marginal_on_sources,
    decode_marginal_target,
    decode_pure_threshold_site,
)
from multisource_zoning.decoder import (  # noqa: E402
    calibrate_pace_hard_decoder,
    decode_target_unified,
)
from multisource_zoning.evaluator import (  # noqa: E402
    CS_DS,
    SZ_DS,
    aggregate_groups_v13,
    audit_opened_files_strict,
    compute_aurc,
    compute_city_keff,
    compute_macro_2city,
    load_verified_sz_gold_map,
    paired_spatial_bootstrap_10000,
    partition_rows_by_group_known,
    write_json_checked,
)
from multisource_zoning.mgeo_replay import calibrate_mgeo_mod3, load_mgeo_target_scores, verify_file  # noqa: E402
from multisource_zoning.pace_zone import (  # noqa: E402
    attach_public_cozone_to_packs,
    extract_sync_ref_competitive_features,
    load_pace_city_bundles_cache,
    purge_cross_district_source_supervision,
    reload_pace_sync_ref_xgb_3seeds,
)
from multisource_zoning.schemas import sigmoid_np  # noqa: E402
from multisource_zoning.set_tabm import build_gpu_task  # noqa: E402
from multisource_zoning.v13_data import (  # noqa: E402
    attach_source_val_preds,
    compute_marginal_confidences,
    load_compiled_city_view,
    load_three_source_supervision,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PACE_ARMS: tuple[str, ...] = (
    "PACEZone_XGB",
)

HZ_DS: tuple[str, ...] = ("拱墅区", "萧山区", "富阳区", "临安区")

HANGZHOU_VIEW_CFG: dict[str, Any] = {
    "view_id": "hangzhou_pure_policy",
    "city_key": "hangzhou",
    "city_name_zh": "杭州",
    "split_id": "hangzhou_pure_policy_full",
    "pack_family": "pack_type_h",
    "city_regime": "auto_zero_decl",
    "districts": list(HZ_DS),
    "compiled_dir": "data/hangzhou/compiled_v13",
    "source_supervision_dir": "data/hangzhou/source_supervision",
    "policy_cnf_path": None,
    "checkpoints_dir": "checkpoints/hangzhou",
    "expected_stage1_rows": 3659,
    "expected_scored_rows": 3562,
    "expected_scored_groups": 3561,
}

ABLATION_ARMS: tuple[str, ...] = (
    "Abl_MarginalDecoder",
    "Abl_NoNeighborVote",
    "Abl_NoPolicyRules",
)

EXTERNAL_BASELINE_ORDER: tuple[str, ...] = (
    "SASetTree",
    "SetTabM_AutoRegime",
    "SetTabM_KnownRegime",
    "Fair_XGBoost_AutoRegime",
    "GBeST_ICML21_AutoRegime",
    "B3_HistGBDT",
    "MGeo_Plus_Mod3",
    "B1_SpatialKNN",
    "B2_BarrierLabelProp",
    "B0_PolicyOnly",
    "MGeo_RuleFiltered",
    "MGeo_End2End",
)

GEN1_OLDSUP_ARMS: frozenset[str] = frozenset({
    "SASetTree",
    "Fair_XGBoost_AutoRegime",
    "GBeST_ICML21_AutoRegime",
})


def _expected_ubj_count(registry: dict[str, Any]) -> int:
    return sum(len(v["districts"]) for v in registry["views"]) * 1 * len(registry["seeds"])


def _resolve_stage2_registry(seal: dict[str, Any]) -> dict[str, Any]:
    base_reg = dict(load_registry())
    known_by_vid = {str(v["view_id"]): dict(v) for v in base_reg["views"]}
    known_by_vid["hangzhou_pure_policy"] = dict(HANGZHOU_VIEW_CFG)
    sealed_vids = [str(v["view_id"]) for v in seal.get("views", ())]
    if sealed_vids and all(vid in known_by_vid for vid in sealed_vids):
        base_reg["views"] = [known_by_vid[vid] for vid in sealed_vids]
    return base_reg


def load_verified_hz_gold_map() -> dict[tuple[str, str], list[str]]:
    lbl_dir = REPO_ROOT / "data" / "gold" / "hangzhou" / "tabular_labels"
    with (lbl_dir / "label_status.csv").open(encoding="utf-8-sig", newline="") as f:
        status_rows = list(csv.DictReader(f))
    mapped_keys = {(str(r["district"]), str(r["site_id"])) for r in status_rows if r["status"] == "mapped"}
    assert len(mapped_keys) == 3562, f"Expected 3,562 mapped Hangzhou Gold sites, got {len(mapped_keys)}"
    hz_gold: dict[tuple[str, str], list[str]] = {}
    with (lbl_dir / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        lbl_rows = list(csv.DictReader(f))
    assert len(lbl_rows) == 4002, f"Expected 4,002 Hangzhou Gold positive pairs, got {len(lbl_rows)}"
    for r in lbl_rows:
        k = (str(r["district"]), str(r["site_id"]))
        hz_gold.setdefault(k, []).append(str(r["school_id"]))
    assert set(hz_gold.keys()) == mapped_keys, "Hangzhou labels.csv keys != mapped label_status.csv keys"
    return {k: sorted(set(v)) for k, v in hz_gold.items()}


def audit_pace_stage1(stage1_dir: Path, verif_dir: Path, ckpt_root: Path) -> dict[str, Any]:
    seal_p = stage1_dir / "seal_stage1.json"
    opened_p = stage1_dir / "opened_files_audit.json"
    if not seal_p.is_file():
        raise FileNotFoundError(f"Missing Stage-1 seal: {seal_p}")
    seal = read_json(seal_p)
    opened = read_json(opened_p)

    reg = _resolve_stage2_registry(seal)
    exp_ubj = _expected_ubj_count(reg)
    exp_views = {str(v["view_id"]): v for v in reg["views"]}
    exp_total_rows = sum(int(v["expected_stage1_rows"]) for v in reg["views"])

    issues: list[str] = []
    if sha256_file(opened_p) != seal["opened_files_audit_sha256"]:
        issues.append("opened_files_audit.json SHA-256 mismatch")
    mode = seal["mode"]
    if mode not in {"reload", "retrain", "refresh_calibration"} or opened.get("mode") != mode:
        issues.append("Inconsistent Stage-1 run mode in seal and access audit")
    if mode in {"retrain", "refresh_calibration"}:
        expected_sources = {
            f"{vid}/{target}": {f"{v['source_supervision_dir']}/{s}.npz" for s in v["districts"] if s != target}
            for vid, v in exp_views.items() for target in v["districts"]
        }
        seen = {fold: set(paths) for fold, paths in opened.get("opened_supervision_by_fold", {}).items()}
        if seen != expected_sources:
            issues.append("Source-supervised Stage-1 audit does not cover the three source districts for every fold")

    ckpt_man = ckpt_root / "manifest.json"
    ubj_verified = 0
    sync_ref_boosters = 0
    af_geo_boosters = 0
    beta_geo_in_cal = 0
    gate_tau0_in_cal = 0
    if not ckpt_man.is_file():
        issues.append(f"Missing checkpoint manifest: {ckpt_man}")
    else:
        if "checkpoints_manifest_sha256" in seal and sha256_file(ckpt_man) != seal["checkpoints_manifest_sha256"]:
            issues.append(f"{ckpt_man} SHA-256 mismatch vs seal_stage1.json")
        man_doc = read_json(ckpt_man)
        if int(man_doc.get("ubj_booster_count", 0)) != exp_ubj:
            issues.append(f"Expected {exp_ubj} `.ubj` boosters in manifest, got {man_doc.get('ubj_booster_count')}")
        files_sha = man_doc.get("files_sha256", {})
        for rel_f, exp_sha in files_sha.items():
            fp = ckpt_root / rel_f
            if not fp.is_file() or sha256_file(fp) != exp_sha:
                issues.append(f"Checkpoint file missing or SHA-256 mismatch: {fp}")
            elif str(rel_f).endswith(".ubj"):
                ubj_verified += 1
                fn_b = Path(rel_f).name
                if "sync_ref" in fn_b:
                    sync_ref_boosters += 1
                    issues.append(f"Forbidden `sync_ref` booster in Pure Single-Tree manifest: {rel_f}")
                if "af_geo" in fn_b:
                    af_geo_boosters += 1
                    issues.append(f"Forbidden `af_geo` booster in Pure Single-Tree manifest: {rel_f}")
        disk_ubjs = sorted(p.relative_to(ckpt_root).as_posix() for p in ckpt_root.rglob("*.ubj"))
        man_ubjs = sorted(k for k in files_sha if str(k).endswith(".ubj"))
        if disk_ubjs != man_ubjs:
            issues.append(f"Disk `.ubj` files ({len(disk_ubjs)}) != manifest `.ubj` files ({len(man_ubjs)})")
        if any("sync_ref" in Path(k).name for k in disk_ubjs):
            sync_ref_boosters += sum(1 for k in disk_ubjs if "sync_ref" in Path(k).name)
            issues.append("Forbidden `sync_ref` `.ubj` file present on disk under checkpoints directory")
        if any("af_geo" in Path(k).name for k in disk_ubjs):
            af_geo_boosters += sum(1 for k in disk_ubjs if "af_geo" in Path(k).name)
            issues.append("Forbidden `af_geo` `.ubj` file present on disk under checkpoints directory")
        if ubj_verified != exp_ubj:
            issues.append(f"Expected {exp_ubj} verified `.ubj` files on disk, found {ubj_verified}")
        for vid, v in exp_views.items():
            for d_nm in v["districts"]:
                fc_p = ckpt_root / vid / str(d_nm) / "fold_calibration.json"
                if not fc_p.is_file():
                    issues.append(f"Missing fold_calibration.json: {fc_p}")
                    continue
                fc_doc = read_json(fc_p)
                br_keys = set(fc_doc.get("branches", {}).keys())
                if br_keys != {"sync_geo"}:
                    issues.append(f"Expected single branch {{'sync_geo'}} in {fc_p}, got {sorted(br_keys)}")
                sc_doc = fc_doc.get("scorer_calibration", {})
                if isinstance(sc_doc, dict) and "beta_geo" in sc_doc:
                    beta_geo_in_cal += 1
                    issues.append(f"Unexpected `beta_geo` parameter in Pure Single-Tree fold_calibration.json: {fc_p}")
                if isinstance(sc_doc, dict) and ("tau0" in sc_doc or "tau_s" in sc_doc):
                    gate_tau0_in_cal += 1
                    issues.append(f"Unexpected `tau0`/`tau_s` gate parameter in Pure Single-Tree fold_calibration.json: {fc_p}")

    issues.extend(
        audit_opened_files_strict(
            opened,
            stage1_dir=stage1_dir,
            registry=reg,
            ckpt_dirs_allowed=(ckpt_root,),
            require_zero_supervision_on_reload=True,
            stage1_mode=str(seal.get("mode", "")),
        )
    )

    seal_views = {str(v["view_id"]): v for v in seal.get("views", ())}
    if set(seal_views.keys()) != set(exp_views.keys()):
        issues.append(f"Registered views {sorted(exp_views)} != sealed views {sorted(seal_views)}")

    active_arms = tuple(seal.get("arms", PACE_ARMS))
    with (REPO_ROOT / "data/tabular_catalog/sites.csv").open(encoding="utf-8-sig") as f:
        public_sites = list(csv.DictReader(f))
    hz_sites_csv = REPO_ROOT / "data/hangzhou/tabular_catalog/sites.csv"
    if "hangzhou_pure_policy" in seal_views and hz_sites_csv.is_file():
        with hz_sites_csv.open(encoding="utf-8-sig") as f:
            public_sites.extend(list(csv.DictReader(f)))
    tot_rows = 0
    zero_pol_viol = True
    for vid, v in seal_views.items():
        if vid not in exp_views:
            continue
        pf = stage1_dir / v["pred_file"]
        if not pf.is_file() or sha256_file(pf) != v["pred_sha256"]:
            issues.append(f"Prediction SHA-256 mismatch: {pf}")
            continue
        pdoc = read_json(pf)
        if pdoc.get("mode") != mode or any(fa.get("mode") != mode for fa in pdoc["fold_audits"].values()):
            issues.append(f"Run mode in {vid} predictions differs from sealed mode {mode}")
        tot_rows += len(pdoc["rows"])
        expected_sites = {(r["district"], r["site_id"], int(r["row_index"]), r["group_id"])
                          for r in public_sites if r["city"] == exp_views[vid]["city_name_zh"]}
        sealed_sites = {(r["district"], r["site_id"], int(r["q"]), r["group"]) for r in pdoc["rows"]}
        if len(pdoc["rows"]) != len(expected_sites) or sealed_sites != expected_sites:
            issues.append(f"Public sites, row indices or group assignments differ from the catalog in {vid}")
        exp_ds = {str(d) for d in exp_views[vid]["districts"]}
        if set(pdoc["fold_audits"].keys()) != exp_ds:
            issues.append(f"District fold mismatch in {vid}: {set(pdoc['fold_audits'].keys())} != {exp_ds}")
        for d_name, fa in pdoc["fold_audits"].items():
            if "selected_beta_geo" in fa or "beta_geo" in fa:
                beta_geo_in_cal += 1
                issues.append(f"Unexpected `beta_geo` field in {vid}/{d_name} fold_audits")
            if "selected_tau0" in fa or "tau0" in fa or "selected_tau_s" in fa:
                gate_tau0_in_cal += 1
                issues.append(f"Unexpected `tau0`/`tau_s` gate field in {vid}/{d_name} fold_audits")
            for ak in active_arms:
                aa = fa["arm_audits"][ak]
                if int(aa["policy_violations"]) != 0 or int(aa["empty_predictions"]) != 0:
                    zero_pol_viol = False
                    issues.append(f"Audit violation in {vid}/{d_name}/{ak}: {aa}")
                c_dec = fa["calibrated_decoders"][ak]
                if c_dec.get("chosen_policy_channel") != "hard":
                    issues.append(f"Unlocked policy channel in {vid}/{d_name}/{ak}: {c_dec.get('chosen_policy_channel')}")
        for row in pdoc["rows"]:
            for ak in active_arms:
                if not row["predictions"].get(ak):
                    issues.append(f"Empty/missing prediction at {vid}/{row['district']}/{row['site_id']} ({ak})")

    if tot_rows != exp_total_rows:
        issues.append(f"Expected {exp_total_rows} Stage-1 public rows, found {tot_rows}")

    passed = len(issues) == 0
    rep = {
        "schema": "pace_zone_gate_a_audit_v6_single_tree",
        "architecture": "pure_single_tree_sync_geo",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "PASSED": passed,
        "passed": passed,
        "issues": issues,
        "stage1_mode": seal.get("mode", "reload"),
        "stage1_seal_sha256": sha256_file(seal_p),
        "opened_files_checked": len(opened["opened_files"]),
        "opened_supervision_folds_checked": len(opened.get("opened_supervision_by_fold", {})),
        "ubj_boosters_verified": ubj_verified,
        "sync_ref_boosters_found": sync_ref_boosters,
        "af_geo_boosters_found": af_geo_boosters,
        "zero_sync_ref_boosters": sync_ref_boosters == 0,
        "zero_af_geo_boosters": af_geo_boosters == 0,
        "zero_beta_geo_in_calibrations": beta_geo_in_cal == 0,
        "zero_gate_tau0_in_calibrations": gate_tau0_in_cal == 0,
        "total_rows_verified": tot_rows,
        "zero_policy_violations": zero_pol_viol,
        "stage1_elapsed_sec": seal["elapsed_sec"],
    }
    verif_dir.mkdir(parents=True, exist_ok=True)
    write_json_checked(verif_dir / "gate_a_audit.json", rep, verif_dir)
    write_json_checked(verif_dir / "gate_a_pace_zone_audit.json", rep, verif_dir)
    assert rep["passed"], f"Gate-A FAILED: {issues}"
    return rep


def _build_zero_neighbor_vote_pack(u_pack: dict[str, Any], default_lk: float) -> dict[str, Any]:
    u_pack.setdefault("_feas_cache", {})
    u_pack.setdefault("_obs_tuple_cache", {})
    out = {k: v for k, v in u_pack.items() if not k.startswith("_")}
    out["_feas_cache"] = u_pack["_feas_cache"]
    out["_obs_tuple_cache"] = u_pack["_obs_tuple_cache"]
    if "_public_cozone_pairs" in u_pack:
        out["_public_cozone_pairs"] = u_pack["_public_cozone_pairs"]
    out["unit_weights_all"] = np.zeros_like(u_pack["unit_weights_all"], dtype=np.float32)
    if u_pack.get("unit_weights_by_k") is not None:
        out["unit_weights_by_k"] = {k: np.zeros_like(v, dtype=np.float32) for k, v in u_pack["unit_weights_by_k"].items()}
    out["ok_votes"] = np.zeros_like(u_pack["ok_votes"], dtype=np.float32)
    out["unb_pos"] = np.zeros_like(u_pack["unb_pos"], dtype=np.float32)
    out["local_ref_k"] = np.full_like(u_pack["local_ref_k"], float(default_lk), dtype=np.float32)
    if "has_same_comm_ref" in u_pack:
        out["has_same_comm_ref"] = np.zeros_like(u_pack["has_same_comm_ref"], dtype=np.float32)
    if "same_comm_vote" in u_pack:
        out["same_comm_vote"] = np.zeros_like(u_pack["same_comm_vote"], dtype=np.float32)
    return out


def _calibrate_mod3_no_neighbor_vote(
    packs_h: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calibrate `v9_learned_energy` Module-03 with local neighbor reference evidence stripped."""
    src_regime = DEC.compute_source_empirical_regime_stats(packs_h, src_sup_by_sd, sources)
    dist_priors = {
        d: DEC.compute_district_pool_regime_prior(packs_h[d], src_regime)
        for d in [*sources, target]
    }
    z_packs = {
        d: _build_zero_neighbor_vote_pack(
            packs_h[d],
            1.0 + min(0.8, float(dist_priors[d]["pi_dist_free_multi"])),
        )
        for d in [*sources, target]
    }
    tpk_z, cal_z = calibrate_pace_hard_decoder(
        z_packs,
        src_sup_by_sd,
        sources,
        target,
        allow_neighbor_ref=False,
    )
    cal_z["selected_pubref_weights"] = [0.0, 0.0]
    return tpk_z, cal_z


def _replay_single_factor_ablations_and_mgeo_mod3(
    registry: dict[str, Any],
    ckpt_root: Path,
    pace_preds_by_city: dict[str, dict[tuple[str, str], list[str]]],
) -> tuple[
    dict[str, dict[tuple[str, str], dict[str, list[str]]]],
    dict[str, dict[tuple[str, str], float]],
    dict[str, dict[tuple[str, str], tuple[list[str], float]]],
]:
    """Deterministically replay core single-factor ablations on sealed `.ubj` boosters & `MGeo_Plus_Mod3`."""
    abl_preds_by_city: dict[str, dict[tuple[str, str], dict[str, list[str]]]] = {}
    marg_conf_by_city: dict[str, dict[tuple[str, str], float]] = {}
    mgeo_mod3_by_city: dict[str, dict[tuple[str, str], tuple[list[str], float]]] = {}

    mgeo_stage_dir = REPO_ROOT / "outputs" / "mgeo_calibrated_20261203" / "stage1_blind"
    seal_path = mgeo_stage_dir / "seal_stage1.json"
    mgeo_views = {v["city"]: v for v in read_json(seal_path)["views"]} if seal_path.is_file() else {}

    for vcfg in registry["views"]:
        vid = str(vcfg["view_id"])
        ck = str(vcfg["city_key"])
        view_ckpt_dir = ckpt_root / vid
        compiled = load_compiled_city_view(vcfg, registry)
        districts = [str(d) for d in compiled["districts"]]
        packs_h = compiled["u_hard_g1"]
        ph_10 = compiled["g2_grid_packs"][(1.0, 0.0)][1]
        neural_u = compiled["neural_u"]

        bundles_by_d = load_pace_city_bundles_cache(districts, view_ckpt_dir)
        attach_public_cozone_to_packs(packs_h, bundles_by_d)
        attach_public_cozone_to_packs(ph_10, bundles_by_d)
        extra_coz = {d: set(tuple(p) for p in bundles_by_d[d]["cozone_pairs"]) for d in districts}

        precomputed_base: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for d in districts:
            nq_d = len(packs_h[d]["coords"])
            ft = build_gpu_task(neural_u[d], np.arange(nq_d), DEVICE)
            precomputed_base[d] = extract_sync_ref_competitive_features(
                ft, bundles_by_d[d]["ref_col_meta"], DEVICE, elig_mask=bundles_by_d[d]["elig_s"]
            )
            del ft

        city_abl: dict[tuple[str, str], dict[str, list[str]]] = {}
        city_mconf: dict[tuple[str, str], float] = {}
        city_mgeo_m3: dict[tuple[str, str], tuple[list[str], float]] = {}

        for target in districts:
            sources = [d for d in districts if d != target]
            fold_ckpt_dir = view_ckpt_dir / target
            fcal_doc = read_json(fold_ckpt_dir / "fold_calibration.json")

            set_audit_stage(
                "train_source",
                target=target,
                allowed_sup_dir=compiled["sup_dir"],
                allowed_sources=sources,
                active_view=vid,
            )
            src_sup_raw = load_three_source_supervision(compiled, vcfg, sources, target)
            src_sup, _ = purge_cross_district_source_supervision(src_sup_raw, packs_h, [target])

            assert set(fcal_doc["branches"].keys()) == {"sync_geo"}, (
                f"Expected pure single-tree `sync_geo` branch in {fold_ckpt_dir}, got {sorted(fcal_doc['branches'])}"
            )
            res_sync_geo = reload_pace_sync_ref_xgb_3seeds(
                fcal_doc["branches"]["sync_geo"], sources, target, packs_h, neural_u,
                bundles_by_d, src_sup, fold_ckpt_dir, DEVICE,
                use_geoprior_and_geotopo=True, precomputed_base=precomputed_base,
            )

            sc_cfg = fcal_doc.get("scorer_calibration", {})
            assert "beta_geo" not in sc_cfg and "tau0" not in sc_cfg, (
                f"Unexpected legacy gate parameter in {fold_ckpt_dir}/fold_calibration.json: {sorted(sc_cfg)}"
            )

            psi_ones = {d: np.ones(len(packs_h[d]["coords"]), dtype=np.float32) for d in districts}
            pk_t = packs_h[target]
            tgt_queries = pk_t["target_candidate_queries"]
            orig_man = pk_t.get("decision_manifest")

            va_lg = {sd: res_sync_geo["va_lg"][sd].astype(np.float32) for sd in sources}
            va_probs = {sd: sigmoid_np(va_lg[sd]) for sd in sources}
            tgt_lg = res_sync_geo["full_lg"][target][tgt_queries].astype(np.float32)
            tgt_probs = sigmoid_np(tgt_lg)

            # 1) Marginal threshold decoder (with symbolic policy rules)
            marg_multi, marg_tau, _ = calibrate_marginal_on_sources(ph_10, src_sup, sources, va_probs, policy_rules=True)
            # 2) Pure threshold readout WITHOUT symbolic policy rules & co-zoning
            norule_multi, norule_tau, _ = calibrate_marginal_on_sources(ph_10, src_sup, sources, va_probs, policy_rules=False)
            # 3) Module-03 WITHOUT neighbor set voting
            tpk_novote, cal_novote = _calibrate_mod3_no_neighbor_vote(
                ph_10, attach_source_val_preds(src_sup, sources, va_lg, {sd: None for sd in sources}), sources, target
            )

            # 4) Fair same-decoder `MGeo_Plus_Mod3` (if sealed MGeo fold outputs exist and match active `va_idx`)
            mgeo_fold_dir = mgeo_stage_dir / "folds" / ck / target
            mgeo_cal_bundle = None
            if ck in ("shenzhen", "changsha") and ck in mgeo_views and target in mgeo_views[ck].get("folds", {}):
                mgeo_cal_bundle = calibrate_mgeo_mod3(
                    mgeo_fold_dir, mgeo_views[ck]["folds"][target], ph_10, src_sup_raw,
                    sources, target, psi_ones, extra_coz,
                )

            # Exit `train_source` BEFORE decoding held-out target
            set_audit_stage("infer_target", target=target, active_view=vid)

            pr_marg, _ = decode_marginal_target(
                ph_10[target], tgt_queries, tgt_probs, marg_multi, marg_tau, arm_label="Abl_MarginalDecoder", orig_manifest=orig_man
            )
            sch_ids = pk_t["school_ids"]
            pr_norule = [
                [sch_ids[i] for i in decode_pure_threshold_site(tgt_probs[ri], norule_tau, norule_multi)]
                for ri in range(len(tgt_queries))
            ]
            pr_novote, _ = decode_target_unified(
                tpk_novote, cal_novote, tgt_queries, tgt_lg, None, arm_label="Abl_NoNeighborVote", orig_manifest=orig_man
            )

            pace_fold_preds = [pace_preds_by_city[ck][(target, str(pk_t["site_ids"][int(q)]))] for q in tgt_queries]
            mconfs = compute_marginal_confidences(pk_t, tgt_queries, tgt_lg, pace_fold_preds)

            if mgeo_cal_bundle is not None:
                tpk_mg, cal_mg, mg_info = mgeo_cal_bundle
                mg_tgt_lg = load_mgeo_target_scores(mgeo_fold_dir, mg_info, pk_t)
                pr_mg3, _, conf_mg3 = decode_target_unified(
                    tpk_mg, cal_mg, tgt_queries, mg_tgt_lg, None, arm_label="MGeo_Plus_Mod3",
                    orig_manifest=orig_man, return_confidences=True,
                )
                for ri, q in enumerate(tgt_queries):
                    key = (target, str(pk_t["site_ids"][int(q)]))
                    city_mgeo_m3[key] = (pr_mg3[ri], round(float(conf_mg3[ri]), 6))

            for ri, q in enumerate(tgt_queries):
                key = (target, str(pk_t["site_ids"][int(q)]))
                city_abl[key] = {
                    "Abl_MarginalDecoder": pr_marg[ri],
                    "Abl_NoNeighborVote": pr_novote[ri],
                    "Abl_NoPolicyRules": pr_norule[ri],
                }
                city_mconf[key] = float(mconfs[ri])

        abl_preds_by_city[ck] = city_abl
        marg_conf_by_city[ck] = city_mconf
        if city_mgeo_m3:
            mgeo_mod3_by_city[ck] = city_mgeo_m3

    set_audit_stage("stage2_eval", None, active_view="stage2")
    return abl_preds_by_city, marg_conf_by_city, mgeo_mod3_by_city


def _load_external_baseline_predictions(
    city_key: str,
) -> tuple[dict[tuple[str, str], dict[str, list[str]]], dict[tuple[str, str], float]]:
    """Load sealed external baselines for `city_key` (`shenzhen` or `changsha`) when present on disk."""
    vid = f"{city_key}_pure_policy"
    ext_by_key: dict[tuple[str, str], dict[str, list[str]]] = collections.defaultdict(dict)
    settabm_conf_by_key: dict[tuple[str, str], float] = {}

    # 1. Classical & Set-TabM baselines (`outputs/stage1_blind`)
    s1_p = REPO_ROOT / "outputs" / "stage1_blind" / "predictions" / f"predictions_{vid}.json"
    if s1_p.is_file():
        for r in read_json(s1_p)["rows"]:
            k = (str(r["district"]), str(r["site_id"]))
            ps = r["predictions"]
            for ak in ("SetTabM_AutoRegime", "SetTabM_KnownRegime", "B3_HistGBDT", "B2_BarrierLabelProp", "B1_SpatialKNN", "B0_PolicyOnly"):
                if ak in ps:
                    ext_by_key[k][ak] = ps[ak]
            if "ej_conf_auto" in r:
                settabm_conf_by_key[k] = float(r["ej_conf_auto"])

    # 2. SA-SetTree & Fair_XGBoost (`outputs/custom_tree_study_20261130`)
    ct_p = REPO_ROOT / "outputs" / "custom_tree_study_20261130" / "stage1_blind" / "predictions" / f"predictions_{vid}.json"
    if ct_p.is_file():
        for r in read_json(ct_p)["rows"]:
            k = (str(r["district"]), str(r["site_id"]))
            ps = r["predictions"]
            if "SA_SetTree_AutoRegime" in ps:
                ext_by_key[k]["SASetTree"] = ps["SA_SetTree_AutoRegime"]
            if "Fair_XGBoost_AutoRegime" in ps:
                ext_by_key[k]["Fair_XGBoost_AutoRegime"] = ps["Fair_XGBoost_AutoRegime"]

    # 3. GBeST (`outputs/degbest_study_20261130`)
    gb_p = REPO_ROOT / "outputs" / "degbest_study_20261130" / "stage1_blind" / "predictions" / f"predictions_{vid}.json"
    if gb_p.is_file():
        for r in read_json(gb_p)["rows"]:
            k = (str(r["district"]), str(r["site_id"]))
            ps = r["predictions"]
            if "GBeST_ICML21_AutoRegime" in ps:
                ext_by_key[k]["GBeST_ICML21_AutoRegime"] = ps["GBeST_ICML21_AutoRegime"]

    # 4. Calibrated MGeo (`outputs/mgeo_calibrated_20261203`)
    mg_p = REPO_ROOT / "outputs" / "mgeo_calibrated_20261203" / "stage1_blind" / "predictions" / f"predictions_{vid}.json"
    if mg_p.is_file():
        mg_seal = read_json(mg_p.parents[1] / "seal_stage1.json")
        mg_view = next(v for v in mg_seal["views"] if v["city"] == city_key)
        verify_file(mg_p, mg_view["sha256"])
        for r in read_json(mg_p)["rows"]:
            k = (str(r["district"]), str(r["site_id"]))
            ps = r["predictions"]
            for ak in ("MGeo_RuleFiltered", "MGeo_End2End"):
                if ak in ps:
                    ext_by_key[k][ak] = ps[ak]
            if "B0_PolicyOnly" not in ext_by_key[k] and "B0_PolicyOnly" in ps:
                ext_by_key[k]["B0_PolicyOnly"] = ps["B0_PolicyOnly"]

    return ext_by_key, settabm_conf_by_key


def compute_group_win_loss(rows: list[dict[str, Any]], cand_arm: str, ctrl_arm: str) -> dict[str, int]:
    by_g: dict[tuple[str, str], list[tuple[float, float, bool]]] = collections.defaultdict(list)
    for r in rows:
        gk = (f"{r['city_tag']}::{r['district']}", str(r["group"]))
        ys = set(r["gold"])
        pa = set(r["predictions"][cand_arm])
        pb = set(r["predictions"][ctrl_arm])
        ja = float(Fraction(len(pa & ys), len(pa | ys))) if (pa or ys) else 1.0
        jb = float(Fraction(len(pb & ys), len(pb | ys))) if (pb or ys) else 1.0
        by_g[gk].append((ja, jb, pa != pb))

    wins = losses = neutral_flips = unchanged = 0
    for items in by_g.values():
        m_a = sum(x[0] for x in items) / len(items)
        m_b = sum(x[1] for x in items) / len(items)
        any_chg = any(x[2] for x in items)
        if m_a > m_b + 1e-9:
            wins += 1
        elif m_a < m_b - 1e-9:
            losses += 1
        elif any_chg:
            neutral_flips += 1
        else:
            unchanged += 1
    return {
        "groups": len(by_g),
        "changed_groups": wins + losses + neutral_flips,
        "wins": wins,
        "losses": losses,
        "neutral_flips": neutral_flips,
        "net_wins": wins - losses,
    }


def _fmt_p(pval: float) -> str:
    return "<0.0001" if pval < 0.0001 else f"{pval:.4f}"


def _write_markdown_summary(
    out_md: Path,
    gate_a: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    macro_2c: dict[str, dict[str, float]],
    aurc: dict[str, dict[str, Any]],
    by_district: dict[str, dict[str, Any]],
    by_district_unk: dict[str, dict[str, Any]],
    by_district_kno: dict[str, dict[str, Any]],
    boot: dict[str, dict[str, Any]],
    ext_arms: list[str],
    abl_arms: list[str],
) -> None:
    m_all = metrics["Pooled_SZ_CS_5807g"]
    m_unk = metrics["Unknown_3252g"]
    m_kno = metrics["Known_2555g"]
    m_sp = metrics["Sparse_432g"]
    m_sz = metrics["Shenzhen_2045g"]
    m_cs = metrics["Changsha_3762g"]
    full = m_all["PACEZone_XGB"]
    rules = boot["Pooled_SZ_CS_5807g"]["Abl_MarginalDecoder_vs_Abl_NoPolicyRules"]

    lines = [
        "# `PACE-Zone` 定稿版两城八区留一区盲测核验报告（深圳 `2,045g` + 长沙 `3,762g` = `5,807g`）",
        "",
        "## 一、严格输入白名单与按折隔离审计状态（Gate-A）",
        "",
        f"- **Gate-A 零泄漏盲测审计**：`PASSED={gate_a['passed']}`（共核查 `{gate_a['opened_files_checked']}` 个读取文件、按折监督审计 `{gate_a['opened_supervision_folds_checked']}` 折，0 违规读取 Gold/历史备份/核验账本，0 目标区监督泄漏）",
        f"- **全量预测规模与合规性**：`{gate_a['total_rows_verified']:,}` 条公开查询行，政策硬约束违例数 `0`，空集预测数 `0`，`8/8` 折锁定 `hard` 政策通道，`{gate_a['ubj_boosters_verified']}` 份纯单树 `.ubj` 确定性模型权重（`0` 份 `af_geo`、`0` 份 `sync_ref`、`0` 处 `tau0`/`beta_geo` 门控参数）SHA-256 100% 校验通过",
        f"- **评测真值与组级无重分区**：深圳 `data/gold/shenzhen/source_labels/`（SHA-256 强制验签，`2,045g`）+ 长沙 `changsha_complete_gold.json`（`3,762g`）= **`5,807` 组**；组级 `Unknown ({m_unk['PACEZone_XGB']['groups']:,}g) + Known ({m_kno['PACEZone_XGB']['groups']:,}g) == {m_all['PACEZone_XGB']['groups']:,}g`；低密度稀疏难例 `Sparse = {m_sp['PACEZone_XGB']['groups']:,}g`",
        "",
        "## 二、两城八区主模型与外部基线全景对比（`5,807` 核验小区组）",
        "",
        "Ex 先算每个小区组中学校名单完全正确的点位比例，再对所有组等权平均。括号内单独统计所有点位都判对的组数。"
        f"主模型的组均 Exact 为 {full['exact_pct']:.2f}%，整组全对比例为 "
        f"{full['exact_full_groups']:,}/{full['groups']:,} = {full['exact_full_group_pct']:.2f}%。",
        "",
        "| 方法配置 | `5,807g` J% / Ex% (`Exact组`) | Set-F1% / P% / R% | 两城宏平均 J% | 未知 `3,252g` J% / Ex% | 已知 `2,555g` J% | 稀疏 `432g` J% | 深圳 `2,045g` J% / Ex% | 长沙 `3,762g` J% / Ex% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ak in ["PACEZone_XGB", *ext_arms]:
        tag = " `[Gen1-OldSup]`" if ak in GEN1_OLDSUP_ARMS else ""
        lines.append(
            f"| `{ak}`{tag} | **{m_all[ak]['jaccard_pct']:.2f}%** / {m_all[ak]['exact_pct']:.2f}% (`{m_all[ak]['exact_full_groups']}`) | "
            f"{m_all[ak]['f1_pct']:.2f} / {m_all[ak]['precision_pct']:.2f} / {m_all[ak]['recall_pct']:.2f} | "
            f"{macro_2c[ak]['macro_jaccard_pct']:.2f}% | "
            f"{m_unk[ak]['jaccard_pct']:.2f}% / {m_unk[ak]['exact_pct']:.2f}% | "
            f"{m_kno[ak]['jaccard_pct']:.2f}% | {m_sp[ak]['jaccard_pct']:.2f}% | "
            f"{m_sz[ak]['jaccard_pct']:.2f}% / {m_sz[ak]['exact_pct']:.2f}% | "
            f"{m_cs[ak]['jaccard_pct']:.2f}% / {m_cs[ak]['exact_pct']:.2f}% |"
        )
    if any(ak in GEN1_OLDSUP_ARMS for ak in ext_arms):
        lines.append("")
        lines.append("> 注（基线监督版本如实声明）：标有 `[Gen1-OldSup]` 的 `SASetTree`、`Fair_XGBoost_AutoRegime`（`outputs/custom_tree_study_20261130`）与 `GBeST_ICML21_AutoRegime`（`outputs/degbest_study_20261130`）为 2026-11-30/12-01 封存的历史预测，基于深圳 Gold 去防御修复（2026-12-02）前的旧版源区监督，未随本次同步重跑；`SetTabM_*` 复用历史 `.pt` 权重（深圳 2026-12-02、长沙 2026-11-29 训练），仅在本次同步后的源区监督上重新校准解码器；`MGeo_*` 为 2026-12-03 封存（早于长沙 `22` 行监督同步）；`B0`–`B3` 已在同步后的源区监督与真实阻隔 `B2` 上全量重跑。`MGeo_Plus_Mod3` 为将封存 `MGeo` 校准对数几率接入完全相同 Module-03 Expected-Jaccard 解码器的公平同解码器对照。")

    lines.extend([
        "",
        "## 三、相同单树打分权重下的解码与约束对照",
        "",
        "`Abl_NoPolicyRules` 同时采用独立边际阈值并关闭解码时的政策约束。`Abl_MarginalDecoder` 保留政策硬约束但改用逐校独立边际阈值解码。"
        "`Abl_NoNeighborVote` 移除局部近邻参考证据（关闭近邻候选集合、近邻似然项与局部近邻规模统计）并重新校准无近邻菜单。",
        "",
        f"单独检验边际解码时的政策约束时，配对比较 `Abl_MarginalDecoder` 与 `Abl_NoPolicyRules`。"
        f"两者使用相同学校分数和阈值搜索范围，分别在源区校准。ΔJ 为 {rules['delta_jaccard_pp']:+.2f} 个百分点，"
        f"95% CI [{rules['ci95_pp'][0]:+.2f}, {rules['ci95_pp'][1]:+.2f}]，双侧 p 为 {_fmt_p(rules['p_value_two_sided'])}。",
        "",
        "| 消融变体 / 对照 | `5,807g` J% / Ex% (`Exact组`) | Set-F1% / P% / R% | 未知 `3,252g` J% | 深圳 `2,045g` J% | 长沙 `3,762g` J% | `PACEZone_XGB` 相对增益 ΔJ [95% CI], 双侧 `p` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **`PACEZone_XGB` (Full vFinal)** | **{m_all['PACEZone_XGB']['jaccard_pct']:.2f}%** / **{m_all['PACEZone_XGB']['exact_pct']:.2f}%** (`{m_all['PACEZone_XGB']['exact_full_groups']}`) | "
        f"{m_all['PACEZone_XGB']['f1_pct']:.2f} / {m_all['PACEZone_XGB']['precision_pct']:.2f} / {m_all['PACEZone_XGB']['recall_pct']:.2f} | "
        f"**{m_unk['PACEZone_XGB']['jaccard_pct']:.2f}%** | **{m_sz['PACEZone_XGB']['jaccard_pct']:.2f}%** | **{m_cs['PACEZone_XGB']['jaccard_pct']:.2f}%** | — (Reference) |",
    ])
    for ak in abl_arms:
        b = boot["Pooled_SZ_CS_5807g"][f"PACEZone_XGB_vs_{ak}"]
        lines.append(
            f"| `{ak}` | {m_all[ak]['jaccard_pct']:.2f}% / {m_all[ak]['exact_pct']:.2f}% (`{m_all[ak]['exact_full_groups']}`) | "
            f"{m_all[ak]['f1_pct']:.2f} / {m_all[ak]['precision_pct']:.2f} / {m_all[ak]['recall_pct']:.2f} | "
            f"{m_unk[ak]['jaccard_pct']:.2f}% | {m_sz[ak]['jaccard_pct']:.2f}% | {m_cs[ak]['jaccard_pct']:.2f}% | "
            f"`{b['delta_jaccard_pp']:+.2f} pp` `[{b['ci95_pp'][0]:+.2f}, {b['ci95_pp'][1]:+.2f}]`, 双侧 p `{_fmt_p(b['p_value_two_sided'])}` |"
        )

    lines.extend([
        "",
        "## 四、配对空间分块 Bootstrap 显著性检验（`PACEZone_XGB` vs 外部基线，10,000 次 1 km 分块重采样）",
        "",
        "| 对照方法 (`Control`) | `5,807g` ΔJ (pp) [95% CI] | 双侧 `p` (ΔJ) | `5,807g` ΔEx (pp) [95% CI] | 双侧 `p` (ΔEx) | 未知 `3,252g` ΔJ (pp), `p` | 净胜组 (`+W / -L`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ak in ext_arms:
        b_all = boot["Pooled_SZ_CS_5807g"][f"PACEZone_XGB_vs_{ak}"]
        b_unk = boot["Unknown_3252g"][f"PACEZone_XGB_vs_{ak}"]
        wl = b_all["win_loss"]
        lines.append(
            f"| `{ak}` | `{b_all['delta_jaccard_pp']:+.2f}` `[{b_all['ci95_pp'][0]:+.2f}, {b_all['ci95_pp'][1]:+.2f}]` | "
            f"`{_fmt_p(b_all['p_value_two_sided'])}` | "
            f"`{b_all['delta_exact_pp']:+.2f}` `[{b_all['exact_ci95_pp'][0]:+.2f}, {b_all['exact_ci95_pp'][1]:+.2f}]` | "
            f"`{_fmt_p(b_all['exact_p_value_two_sided'])}` | "
            f"`{b_unk['delta_jaccard_pp']:+.2f}` (双侧 p `{_fmt_p(b_unk['p_value_two_sided'])}`) | "
            f"`+{wl['wins']} / -{wl['losses']}` |"
        )
    if "MGeo_Plus_Mod3_vs_MGeo_RuleFiltered" in boot["Pooled_SZ_CS_5807g"]:
        bm = boot["Pooled_SZ_CS_5807g"]["MGeo_Plus_Mod3_vs_MGeo_RuleFiltered"]
        bmu = boot["Unknown_3252g"]["MGeo_Plus_Mod3_vs_MGeo_RuleFiltered"]
        wlm = bm["win_loss"]
        lines.append(
            f"| `MGeo_Plus_Mod3 vs MGeo_RuleFiltered` | `{bm['delta_jaccard_pp']:+.2f}` `[{bm['ci95_pp'][0]:+.2f}, {bm['ci95_pp'][1]:+.2f}]` | "
            f"`{_fmt_p(bm['p_value_two_sided'])}` | "
            f"`{bm['delta_exact_pp']:+.2f}` `[{bm['exact_ci95_pp'][0]:+.2f}, {bm['exact_ci95_pp'][1]:+.2f}]` | "
            f"`{_fmt_p(bm['exact_p_value_two_sided'])}` | "
            f"`{bmu['delta_jaccard_pp']:+.2f}` (双侧 p `{_fmt_p(bmu['p_value_two_sided'])}`) | "
            f"`+{wlm['wins']} / -{wlm['losses']}` |"
        )

    lines.extend([
        "",
        "## 五、同置信度桶期望无偏选择性风险覆盖率（Exact Tie-Averaged `AURC`，越低越优）",
        "",
        "| 置信度证书 / 方法 | `5,807g` J-AURC / Ex-AURC (%) | 未知 `3,252g` J-AURC / Ex-AURC (%) | 已知 `2,555g` J-AURC (%) | 深圳 `2,045g` J-AURC / Ex-AURC (%) | 长沙 `3,762g` J-AURC / Ex-AURC (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ck_name in aurc["Pooled_SZ_CS_5807g"]:
        a_all = aurc["Pooled_SZ_CS_5807g"][ck_name]
        a_unk = aurc["Unknown_3252g"][ck_name]
        a_kno = aurc["Known_2555g"][ck_name]
        a_sz = aurc["Shenzhen_2045g"][ck_name]
        a_cs = aurc["Changsha_3762g"][ck_name]
        lines.append(
            f"| `{ck_name}` | **{a_all['aurc_jaccard_risk_pct']:.2f}%** / {a_all['aurc_exact_risk_pct']:.2f}% | "
            f"{a_unk['aurc_jaccard_risk_pct']:.2f}% / {a_unk['aurc_exact_risk_pct']:.2f}% | "
            f"{a_kno['aurc_jaccard_risk_pct']:.2f}% | "
            f"{a_sz['aurc_jaccard_risk_pct']:.2f}% / {a_sz['aurc_exact_risk_pct']:.2f}% | "
            f"{a_cs['aurc_jaccard_risk_pct']:.2f}% / {a_cs['aurc_exact_risk_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 六、八个行政区分折完整明细（`All / Unknown / Known`）",
        "",
        "| 城市::行政区 | 组数 (`All / Unk / Kno`) | `PACEZone_XGB` J% / Ex% (`#g`) | Set-F1% / P% / R% | 未知 J% / 已知 J% | `SetTabM_Auto` J% | `SASetTree` J% | `MGeo_Plus_Mod3` J% | `B0_PolicyOnly` J% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dk, dv in by_district.items():
        pz = dv["PACEZone_XGB"]
        pz_u = by_district_unk[dk]["PACEZone_XGB"]
        pz_k = by_district_kno[dk]["PACEZone_XGB"]
        st_j = f"{dv['SetTabM_AutoRegime']['jaccard_pct']:.2f}%" if "SetTabM_AutoRegime" in dv else "—"
        sa_j = f"{dv['SASetTree']['jaccard_pct']:.2f}%" if "SASetTree" in dv else "—"
        mg_j = f"{dv['MGeo_Plus_Mod3']['jaccard_pct']:.2f}%" if "MGeo_Plus_Mod3" in dv else "—"
        b0_j = f"{dv['B0_PolicyOnly']['jaccard_pct']:.2f}%" if "B0_PolicyOnly" in dv else "—"
        lines.append(
            f"| `{dk}` | `{pz['groups']} / {pz_u['groups']} / {pz_k['groups']}` | "
            f"**{pz['jaccard_pct']:.2f}%** / {pz['exact_pct']:.2f}% (`{pz['exact_full_groups']}`) | "
            f"{pz['f1_pct']:.2f} / {pz['precision_pct']:.2f} / {pz['recall_pct']:.2f} | "
            f"{pz_u['jaccard_pct']:.2f}% / {pz_k['jaccard_pct']:.2f}% | "
            f"{st_j} | {sa_j} | {mg_j} | {b0_j} |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _evaluate_hangzhou_rows(
    hz_doc: dict[str, Any],
    site_name: dict[tuple[str, str], str],
    abl_hz: dict[tuple[str, str], dict[str, list[str]]],
    mconf_hz: dict[tuple[str, str], float],
    sec_arm: str,
) -> dict[str, Any]:
    hz_gold = load_verified_hz_gold_map()
    hz_packs, hz_keff = compute_city_keff("hangzhou", HZ_DS)
    hz_rows: list[dict[str, Any]] = []
    for r in hz_doc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in hz_gold:
            continue
        d, sid = key
        q = int(r["q"])
        pk = hz_packs[d]
        rr = pk["rule_records"][q]
        rk_bool = bool(rr["rule_known"] and rr["rule_school_ids"])
        p_dict = {
            **dict(r["predictions"]),
            **abl_hz[key],
        }
        conf_pri = float(r["confidences"]["PACEZone_XGB"])
        hz_rows.append({
            "city_tag": "Hangzhou",
            "district": d,
            "site_id": sid,
            "name": site_name.get(key, sid),
            "group": str(r["group"]),
            "xy": pk["coords"][q].tolist(),
            "gold": hz_gold[key],
            "rule_known": rk_bool,
            "k_eff": float(hz_keff[d][q]),
            "conf_primary": conf_pri,
            "conf_open_hard1": 1.0 if rk_bool else conf_pri,
            "conf_pace_marg": float(mconf_hz[key]),
            "conf_secondary": float(r["confidences"][sec_arm]),
            "predictions": p_dict,
        })

    keys = {(r["district"], r["site_id"]) for r in hz_rows}
    groups = {(r["district"], r["group"]) for r in hz_rows}
    if keys != hz_gold.keys() or len(keys) != len(hz_rows) or len(hz_rows) != 3562 or len(groups) != 3561:
        raise ValueError(f"Hangzhou scored sites/groups mismatch: rows={len(hz_rows)}, groups={len(groups)}")

    unk_hz, kno_hz = partition_rows_by_group_known(hz_rows)
    sp_hz = [r for r in unk_hz if float(r["k_eff"]) < 0.20]
    hz_arms = list(dict.fromkeys(["PACEZone_XGB", *ABLATION_ARMS, *([sec_arm] if sec_arm != "PACEZone_XGB" else [])]))
    slices = {
        "Hangzhou_3561g": hz_rows,
        "Hangzhou_Unknown": unk_hz,
        "Hangzhou_Known": kno_hz,
        "Hangzhou_Sparse": sp_hz,
    }
    hz_metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in hz_arms} for sk, rl in slices.items()}
    hz_aurc = {
        sk: {
            "PACEZone_XGB": compute_aurc(rl, "PACEZone_XGB", "conf_primary"),
            "PACEZone_Conf_OpenRuleHard1": compute_aurc(rl, "PACEZone_XGB", "conf_open_hard1"),
            "PACEZone_Conf_MarginalProb": compute_aurc(rl, "PACEZone_XGB", "conf_pace_marg"),
        }
        for sk, rl in slices.items() if rl
    }
    hz_by_d, hz_by_du, hz_by_dk = {}, {}, {}
    for d in HZ_DS:
        sub = [r for r in hz_rows if r["district"] == d]
        sub_u, sub_k = partition_rows_by_group_known(sub)
        dk = f"Hangzhou::{d}"
        hz_by_d[dk] = {a: aggregate_groups_v13(sub, a) for a in hz_arms}
        hz_by_du[dk] = {a: aggregate_groups_v13(sub_u, a) for a in hz_arms}
        hz_by_dk[dk] = {a: aggregate_groups_v13(sub_k, a) for a in hz_arms}
    hz_boot = {}
    for sk in ("Hangzhou_3561g", "Hangzhou_Unknown"):
        rl = slices[sk]
        b_map = {}
        for ctrl in hz_arms:
            if ctrl == "PACEZone_XGB":
                continue
            b_res = paired_spatial_bootstrap_10000(rl, "PACEZone_XGB", ctrl)
            b_res["win_loss"] = compute_group_win_loss(rl, "PACEZone_XGB", ctrl)
            b_map[f"PACEZone_XGB_vs_{ctrl}"] = b_res
        hz_boot[sk] = b_map
    return {
        "fold_audits": hz_doc["fold_audits"],
        "metrics": hz_metrics,
        "aurc_risk_coverage": hz_aurc,
        "by_district": hz_by_d,
        "by_district_unknown": hz_by_du,
        "by_district_known": hz_by_dk,
        "paired_bootstrap_10000": hz_boot,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score sealed PACE-Zone vFinal predictions on the two-city (`5,807g`) and optional Hangzhou (`3,562g`) benchmarks.")
    parser.add_argument("--output-dir", type=Path, help="Write the ledger and report to this directory.")
    parser.add_argument("--stage1-dir", type=Path, help="Score the sealed predictions from this Stage-1 directory.")
    parser.add_argument("--ckpt-dir", type=Path, default=None, help="PACE-Zone checkpoint directory (defaults to `checkpoints/pace_zone`).")
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    study_dir = Path(os.environ.get("PACE_ZONE_STUDY_DIR", REPO_ROOT / "outputs" / "pace_zone_final_20261203")).resolve()
    stage1_dir = args.stage1_dir.resolve() if args.stage1_dir else study_dir / "stage1_blind"
    verif_dir = args.output_dir.resolve() if args.output_dir else stage1_dir.parent / "verification"
    ckpt_root = args.ckpt_dir.expanduser().resolve() if args.ckpt_dir is not None else (REPO_ROOT / "checkpoints" / "pace_zone").resolve()

    gate_a = audit_pace_stage1(stage1_dir, verif_dir, ckpt_root)
    seal_doc = read_json(stage1_dir / "seal_stage1.json")
    reg = _resolve_stage2_registry(seal_doc)
    sealed_vids = {str(v["view_id"]) for v in seal_doc.get("views", ())}
    stage1_arms = tuple(seal_doc.get("arms", PACE_ARMS))
    sec_arm = stage1_arms[1] if len(stage1_arms) > 1 else "PACEZone_XGB"

    print(
        f"[Gate-A PASSED] {gate_a['opened_files_checked']} files checked, "
        f"{gate_a['ubj_boosters_verified']} .ubj verified, total_rows={gate_a['total_rows_verified']}, mode={gate_a['stage1_mode']}",
        flush=True,
    )

    site_name: dict[tuple[str, str], str] = {}
    with open(REPO_ROOT / "data" / "tabular_catalog" / "sites.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            site_name[(r["district"], r["site_id"])] = r["name"]
    hz_sites_csv = REPO_ROOT / "data" / "hangzhou" / "tabular_catalog" / "sites.csv"
    if "hangzhou_pure_policy" in sealed_vids and hz_sites_csv.is_file():
        with hz_sites_csv.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                site_name[(r["district"], r["site_id"])] = r["name"]

    if sealed_vids == {"hangzhou_pure_policy"}:
        hz_doc = read_json(stage1_dir / "predictions" / "predictions_hangzhou_pure_policy.json")
        pace_preds_hz = {
            "hangzhou": {(str(r["district"]), str(r["site_id"])): r["predictions"]["PACEZone_XGB"] for r in hz_doc["rows"]}
        }
        abl_by_city, mconf_by_city, _ = _replay_single_factor_ablations_and_mgeo_mod3(reg, ckpt_root, pace_preds_hz)
        hz_eval = _evaluate_hangzhou_rows(
            hz_doc, site_name, abl_by_city["hangzhou"], mconf_by_city["hangzhou"], sec_arm
        )
        hz_ledger = {
            "schema": "pace_zone_hangzhou_3561g_ledger_v4",
            "scored_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "framework_name": "PACE-Zone vFinal (Hangzhou Four-District Pure-Policy Benchmark: 3,561g / 3,562r)",
            "gate_a": gate_a,
            **hz_eval,
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }
        write_json_checked(verif_dir / "pace_zone_hangzhou_ledger.json", hz_ledger, verif_dir)
        m_hz = hz_eval["metrics"]["Hangzhou_3561g"]["PACEZone_XGB"]
        print(
            f"\n=== [Hangzhou_3561g] J={m_hz['jaccard_pct']:.2f}% | Ex={m_hz['exact_pct']:.2f}% ({m_hz['exact_full_groups']}g) | F1={m_hz['f1_pct']:.2f}% ===",
            flush=True,
        )
        for dk, dv in hz_eval["by_district"].items():
            pv = dv["PACEZone_XGB"]
            print(f"  {dk:18s}: J={pv['jaccard_pct']:.2f}% | Ex={pv['exact_pct']:.2f}% ({pv['exact_full_groups']}/{pv['groups']}g)", flush=True)
        return

    sz_doc = read_json(stage1_dir / "predictions" / "predictions_shenzhen_pure_policy.json")
    cs_doc = read_json(stage1_dir / "predictions" / "predictions_changsha_pure_policy.json")
    hz_doc_opt = (
        read_json(stage1_dir / "predictions" / "predictions_hangzhou_pure_policy.json")
        if "hangzhou_pure_policy" in sealed_vids
        else None
    )
    pace_preds_by_city = {
        "shenzhen": {(str(r["district"]), str(r["site_id"])): r["predictions"]["PACEZone_XGB"] for r in sz_doc["rows"]},
        "changsha": {(str(r["district"]), str(r["site_id"])): r["predictions"]["PACEZone_XGB"] for r in cs_doc["rows"]},
    }
    if hz_doc_opt is not None:
        pace_preds_by_city["hangzhou"] = {
            (str(r["district"]), str(r["site_id"])): r["predictions"]["PACEZone_XGB"] for r in hz_doc_opt["rows"]
        }

    abl_by_city, mconf_by_city, mgeo_mod3_by_city = _replay_single_factor_ablations_and_mgeo_mod3(
        reg, ckpt_root, pace_preds_by_city
    )
    ext_sz, st_conf_sz = _load_external_baseline_predictions("shenzhen")
    ext_cs, st_conf_cs = _load_external_baseline_predictions("changsha")

    # 1. Shenzhen (`2,045g` Gold from `data/gold/shenzhen/source_labels/` + SHA-256 verification)
    sz_gold_2045 = load_verified_sz_gold_map()
    sz_packs, sz_keff = compute_city_keff("shenzhen", SZ_DS)
    sz_rows: list[dict[str, Any]] = []
    for r in sz_doc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in sz_gold_2045:
            continue
        d, sid = key
        q = int(r["q"])
        pk = sz_packs[d]
        rr = pk["rule_records"][q]
        rk_bool = bool(rr["rule_known"] and rr["rule_school_ids"])
        p_dict = {
            **dict(r["predictions"]),
            **abl_by_city["shenzhen"][key],
            **ext_sz.get(key, {}),
        }
        conf_mg3 = None
        if "shenzhen" in mgeo_mod3_by_city and key in mgeo_mod3_by_city["shenzhen"]:
            p_dict["MGeo_Plus_Mod3"], conf_mg3 = mgeo_mod3_by_city["shenzhen"][key]
        conf_pri = float(r["confidences"]["PACEZone_XGB"])
        rec: dict[str, Any] = {
            "city_tag": "Shenzhen",
            "district": d,
            "site_id": sid,
            "name": site_name.get(key, sid),
            "group": str(r["group"]),
            "xy": pk["coords"][q].tolist(),
            "gold": sz_gold_2045[key],
            "rule_known": rk_bool,
            "k_eff": float(sz_keff[d][q]),
            "conf_primary": conf_pri,
            "conf_open_hard1": 1.0 if rk_bool else conf_pri,
            "conf_pace_marg": float(mconf_by_city["shenzhen"][key]),
            "conf_secondary": float(r["confidences"][sec_arm]),
            "predictions": p_dict,
        }
        if key in st_conf_sz:
            rec["conf_settabm"] = st_conf_sz[key]
        if conf_mg3 is not None:
            rec["conf_mgeo_mod3"] = conf_mg3
        sz_rows.append(rec)

    # 2. Changsha (`3,762g` Gold from `data/gold/changsha/changsha_complete_gold.json`)
    cs_gold_doc = read_json(REPO_ROOT / "data" / "gold" / "changsha" / "changsha_complete_gold.json")
    cs_gold = {(str(x["district"]), str(x["site_id"])): list(x["schools"]) for x in cs_gold_doc["entries"]}
    cs_packs, cs_keff = compute_city_keff("changsha", CS_DS)
    cs_rows: list[dict[str, Any]] = []
    for r in cs_doc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in cs_gold:
            continue
        d, sid = key
        q = int(r["q"])
        pk = cs_packs[d]
        rk_bool = str(q) in pk["decision_manifest"]["known"]
        p_dict = {
            **dict(r["predictions"]),
            **abl_by_city["changsha"][key],
            **ext_cs.get(key, {}),
        }
        conf_mg3 = None
        if "changsha" in mgeo_mod3_by_city and key in mgeo_mod3_by_city["changsha"]:
            p_dict["MGeo_Plus_Mod3"], conf_mg3 = mgeo_mod3_by_city["changsha"][key]
        conf_pri = float(r["confidences"]["PACEZone_XGB"])
        rec = {
            "city_tag": "Changsha",
            "district": d,
            "site_id": sid,
            "name": site_name.get(key, sid),
            "group": str(pk["groups"][q]),
            "xy": pk["coords"][q].tolist(),
            "gold": cs_gold[key],
            "rule_known": rk_bool,
            "k_eff": float(cs_keff[d][q]),
            "conf_primary": conf_pri,
            "conf_open_hard1": 1.0 if rk_bool else conf_pri,
            "conf_pace_marg": float(mconf_by_city["changsha"][key]),
            "conf_secondary": float(r["confidences"][sec_arm]),
            "predictions": p_dict,
        }
        if key in st_conf_cs:
            rec["conf_settabm"] = st_conf_cs[key]
        if conf_mg3 is not None:
            rec["conf_mgeo_mod3"] = conf_mg3
        cs_rows.append(rec)

    pooled_rows = [*sz_rows, *cs_rows]
    cfg_by_city = {v["city_key"]: v for v in reg["views"]}
    for city, rows, gold in (("shenzhen", sz_rows, sz_gold_2045), ("changsha", cs_rows, cs_gold)):
        cfg = cfg_by_city[city]
        keys = {(r["district"], r["site_id"]) for r in rows}
        groups = {(r["district"], r["group"]) for r in rows}
        if (keys != gold.keys() or len(keys) != len(rows) or len(rows) != cfg["expected_scored_rows"]
                or len(groups) != cfg["expected_scored_groups"]):
            raise ValueError(f"Scored sites or groups differ from the locked cohort in {cfg['city_key']}")
    unk_pooled, kno_pooled = partition_rows_by_group_known(pooled_rows)
    unk_sz, kno_sz = partition_rows_by_group_known(sz_rows)
    unk_cs, kno_cs = partition_rows_by_group_known(cs_rows)

    ext_arms = [
        ak for ak in EXTERNAL_BASELINE_ORDER
        if all(ak in r["predictions"] for r in pooled_rows)
    ]
    abl_arms = [*ABLATION_ARMS]
    if sec_arm not in abl_arms and sec_arm != "PACEZone_XGB":
        abl_arms.append(sec_arm)
    eval_arms = list(dict.fromkeys(["PACEZone_XGB", *abl_arms, *ext_arms]))

    primary_slices: dict[str, list[dict[str, Any]]] = {
        "Pooled_SZ_CS_5807g": pooled_rows,
        "Unknown_3252g": unk_pooled,
        "Known_2555g": kno_pooled,
        "Sparse_432g": [r for r in unk_pooled if float(r["k_eff"]) < 0.20],
        "Shenzhen_2045g": sz_rows,
        "Shenzhen_Unknown_1064g": unk_sz,
        "Shenzhen_Known_981g": kno_sz,
        "Shenzhen_Sparse_386g": [r for r in unk_sz if float(r["k_eff"]) < 0.20],
        "Changsha_3762g": cs_rows,
        "Changsha_Unknown_2188g": unk_cs,
        "Changsha_Known_1574g": kno_cs,
        "Changsha_Sparse_46g": [r for r in unk_cs if float(r["k_eff"]) < 0.20],
    }

    metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in eval_arms} for sk, rl in primary_slices.items()}
    assert (
        metrics["Unknown_3252g"]["PACEZone_XGB"]["groups"] + metrics["Known_2555g"]["PACEZone_XGB"]["groups"]
        == metrics["Pooled_SZ_CS_5807g"]["PACEZone_XGB"]["groups"]
    ), "Group-level Known/Unknown partition does not sum to Pooled_SZ_CS_5807g!"

    # Backward-compatible slice aliases
    metrics["Pooled_SZ_CS_Unknown_3252g"] = metrics["Unknown_3252g"]
    metrics["Pooled_SZ_CS_Sparse_432g"] = metrics["Sparse_432g"]
    metrics["Shenzhen_All_2045g"] = metrics["Shenzhen_2045g"]
    metrics["Changsha_All_3762g"] = metrics["Changsha_3762g"]

    macro_2c = {
        a: compute_macro_2city(metrics["Shenzhen_2045g"][a], metrics["Changsha_3762g"][a])
        for a in eval_arms
    }

    aurc_slices = (
        "Pooled_SZ_CS_5807g",
        "Unknown_3252g",
        "Known_2555g",
        "Sparse_432g",
        "Shenzhen_2045g",
        "Changsha_3762g",
    )
    has_st_conf = "SetTabM_AutoRegime" in ext_arms and all("conf_settabm" in r for r in pooled_rows)
    has_mg3_conf = "MGeo_Plus_Mod3" in ext_arms and all("conf_mgeo_mod3" in r for r in pooled_rows)
    aurc: dict[str, dict[str, Any]] = {}
    for sk in aurc_slices:
        rl = primary_slices[sk]
        sc_aurc: dict[str, Any] = {
            "PACEZone_XGB": compute_aurc(rl, "PACEZone_XGB", "conf_primary"),
            "PACEZone_Conf_OpenRuleHard1": compute_aurc(rl, "PACEZone_XGB", "conf_open_hard1"),
            "PACEZone_Conf_MarginalProb": compute_aurc(rl, "PACEZone_XGB", "conf_pace_marg"),
        }
        if sec_arm != "PACEZone_XGB":
            sc_aurc[sec_arm] = compute_aurc(rl, sec_arm, "conf_secondary")
        if has_st_conf:
            sc_aurc["SetTabM_AutoRegime"] = compute_aurc(rl, "SetTabM_AutoRegime", "conf_settabm")
        if has_mg3_conf:
            sc_aurc["MGeo_Plus_Mod3"] = compute_aurc(rl, "MGeo_Plus_Mod3", "conf_mgeo_mod3")
        aurc[sk] = sc_aurc

    by_district: dict[str, dict[str, Any]] = {}
    by_district_unk: dict[str, dict[str, Any]] = {}
    by_district_kno: dict[str, dict[str, Any]] = {}
    for city_tag, ds_list, c_rows in (("Shenzhen", SZ_DS, sz_rows), ("Changsha", CS_DS, cs_rows)):
        for d in ds_list:
            sub = [r for r in c_rows if r["district"] == d]
            sub_u, sub_k = partition_rows_by_group_known(sub)
            dk = f"{city_tag}::{d}"
            by_district[dk] = {a: aggregate_groups_v13(sub, a) for a in eval_arms}
            by_district_unk[dk] = {a: aggregate_groups_v13(sub_u, a) for a in eval_arms}
            by_district_kno[dk] = {a: aggregate_groups_v13(sub_k, a) for a in eval_arms}

    boot: dict[str, dict[str, Any]] = {}
    boot_slices = (
        "Pooled_SZ_CS_5807g",
        "Unknown_3252g",
        "Known_2555g",
        "Sparse_432g",
        "Shenzhen_2045g",
        "Changsha_3762g",
    )
    for sk in boot_slices:
        rl = primary_slices[sk]
        b_map: dict[str, Any] = {}
        for ctrl in [*abl_arms, *ext_arms]:
            if ctrl == "PACEZone_XGB":
                continue
            b_res = paired_spatial_bootstrap_10000(rl, "PACEZone_XGB", ctrl)
            b_res["win_loss"] = compute_group_win_loss(rl, "PACEZone_XGB", ctrl)
            b_map[f"PACEZone_XGB_vs_{ctrl}"] = b_res
        if "MGeo_Plus_Mod3" in ext_arms and "MGeo_RuleFiltered" in ext_arms:
            bm = paired_spatial_bootstrap_10000(rl, "MGeo_Plus_Mod3", "MGeo_RuleFiltered")
            bm["win_loss"] = compute_group_win_loss(rl, "MGeo_Plus_Mod3", "MGeo_RuleFiltered")
            b_map["MGeo_Plus_Mod3_vs_MGeo_RuleFiltered"] = bm
        rule_pair = paired_spatial_bootstrap_10000(rl, "Abl_MarginalDecoder", "Abl_NoPolicyRules")
        rule_pair["win_loss"] = compute_group_win_loss(rl, "Abl_MarginalDecoder", "Abl_NoPolicyRules")
        b_map["Abl_MarginalDecoder_vs_Abl_NoPolicyRules"] = rule_pair
        boot[sk] = b_map

    hz_eval_opt = (
        _evaluate_hangzhou_rows(
            hz_doc_opt, site_name, abl_by_city["hangzhou"], mconf_by_city["hangzhou"], sec_arm
        )
        if hz_doc_opt is not None
        else None
    )
    fold_audits_out: dict[str, Any] = {
        "shenzhen": sz_doc["fold_audits"],
        "changsha": cs_doc["fold_audits"],
    }
    if hz_eval_opt is not None:
        fold_audits_out["hangzhou"] = hz_eval_opt["fold_audits"]

    ledger = {
        "schema": "pace_zone_final_sz_cs_5807g_ledger_v4",
        "scored_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "framework_name": "PACE-Zone vFinal (Two-City Pure-Policy Benchmark: Shenzhen 2,045g + Changsha 3,762g = 5,807g)",
        "gen1_old_supervision_arms": sorted(GEN1_OLDSUP_ARMS & set(ext_arms)),
        "gate_a": gate_a,
        "fold_audits": fold_audits_out,
        "metrics": metrics,
        "macro_2city": macro_2c,
        "aurc_risk_coverage": aurc,
        "by_district": by_district,
        "by_district_unknown": by_district_unk,
        "by_district_known": by_district_kno,
        "paired_bootstrap_10000": boot,
        **({"hangzhou_3562g": hz_eval_opt} if hz_eval_opt is not None else {}),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    out_ledger = verif_dir / "pace_zone_final_ledger.json"
    write_json_checked(out_ledger, ledger, verif_dir)

    out_md = verif_dir / "PACE_Zone定型版评测报告.md"
    _write_markdown_summary(
        out_md, gate_a, metrics, macro_2c, aurc,
        by_district, by_district_unk, by_district_kno, boot, ext_arms, abl_arms,
    )

    for sk in ("Pooled_SZ_CS_5807g", "Unknown_3252g", "Known_2555g", "Sparse_432g"):
        print(f"\n=== [{sk}] (groups={metrics[sk]['PACEZone_XGB']['groups']}) ===", flush=True)
        for a in eval_arms:
            v = metrics[sk][a]
            b_info = ""
            if a != "PACEZone_XGB" and f"PACEZone_XGB_vs_{a}" in boot[sk]:
                b = boot[sk][f"PACEZone_XGB_vs_{a}"]
                wl = b["win_loss"]
                b_info = (
                    f" | PACE vs {a}: ΔJ={b['delta_jaccard_pp']:+.2f}pp "
                    f"[{b['ci95_pp'][0]:+.2f},{b['ci95_pp'][1]:+.2f}], p={_fmt_p(b['p_value_two_sided'])}, +{wl['wins']}/-{wl['losses']}"
                )
            print(
                f"  {a:24s}: J={v['jaccard_pct']:.2f}% | Ex={v['exact_pct']:.2f}% ({v['exact_full_groups']}g) | "
                f"F1={v['f1_pct']:.2f}%{b_info}",
                flush=True,
            )
    print(
        f"\n[Unbiased AURC] Pooled_SZ_CS_5807g J_AURC={aurc['Pooled_SZ_CS_5807g']['PACEZone_XGB']['aurc_jaccard_risk_pct']:.2f}% "
        f"(Ex_AURC={aurc['Pooled_SZ_CS_5807g']['PACEZone_XGB']['aurc_exact_risk_pct']:.2f}% | "
        f"OpenRuleHard1={aurc['Pooled_SZ_CS_5807g']['PACEZone_Conf_OpenRuleHard1']['aurc_jaccard_risk_pct']:.2f}%), "
        f"Unknown_3252g J_AURC={aurc['Unknown_3252g']['PACEZone_XGB']['aurc_jaccard_risk_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
