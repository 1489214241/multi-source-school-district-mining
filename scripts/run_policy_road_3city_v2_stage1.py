"""Stage-1 Gold-Blind 12-Fold Runner: Unified 3-City Policy Road-Name & Boundary Fix V2 (`7,569g`).

Executes a strictly controlled 7-arm comparison per backbone (`SASetTree` & `Hybrid`) across all
3 cities / 12 districts (`9,772` public sites; `7,569` scored residential groups) under `audit_guard.py`:

  1. `*_Frozen_Orig`: Exact unmodified frozen base model (`0 / 9,772` replay mismatches).
  2. `*_Orig_OldChain`: `Frozen_Orig` + old `road_chain.py` (`15` schools, `w=1.50`).
  3. `*_Orig_V1Chain`: `Frozen_Orig` + V1 `policy_road_audit.json` (`32` schools, exact V1 replay).
  4. `*_Orig_V2Chain`: `Frozen_Orig` + unified 3-city V2 chain evidence (`64` schools: SZ `14`, CS `31`, HZ `19`).
  5. `*_StreetBlock_R1`: Exact Round-1 `StreetBlock_Joint` (`0 / 9,772` replay mismatches).
  6. `*_StreetBlock_R1_V2Chain`: Clean `StreetBlock_R1` + unified 3-city V2 chain evidence (no `DivFix` noise).
  7. `*_StreetBlock_DivFix_V2Chain`: `StreetBlock_DivFix` (V2 dividers) + unified 3-city V2 chain evidence.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import pickle
import re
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

DEFAULT_STUDY_DIR = ROOT / "outputs" / "policy_road_3city_v2_20261202"
PRIOR_R1_STAGE1 = ROOT / "outputs" / "street_block_joint_20261202" / "stage1_blind"
PRIOR_V1_STUDY = ROOT / "outputs" / "policy_road_fix_20261202"
PRIOR_BASE_CACHE = ROOT / "outputs" / "street_block_joint_20261202" / "base_cache"

FIXED_CHAIN_WEIGHT = 1.50

STUDY_ARMS = (
    "SASetTree_Frozen_Orig",
    "SASetTree_Orig_OldChain",
    "SASetTree_Orig_V1Chain",
    "SASetTree_Orig_V2Chain",
    "SASetTree_StreetBlock_R1",
    "SASetTree_StreetBlock_R1_V2Chain",
    "SASetTree_StreetBlock_DivFix_V2Chain",
    "Hybrid_Frozen_Orig",
    "Hybrid_Orig_OldChain",
    "Hybrid_Orig_V1Chain",
    "Hybrid_Orig_V2Chain",
    "Hybrid_StreetBlock_R1",
    "Hybrid_StreetBlock_R1_V2Chain",
    "Hybrid_StreetBlock_DivFix_V2Chain",
    "B0_PolicyOnly",
)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify_prior_seals_and_cache(
    pub_geom_file: Path,
) -> tuple[
    dict[str, dict[tuple[str, str], tuple[int, dict[str, Any]]]],
    dict[str, dict[tuple[str, str], tuple[int, dict[str, Any]]]],
    dict[str, str],
    dict[str, Any],
    dict[str, Any],
]:
    seal_p = PRIOR_R1_STAGE1 / "seal_stage1.json"
    aud_p = PRIOR_R1_STAGE1 / "opened_files_audit.json"
    seal = read_json(seal_p)
    if sha256_file(aud_p) != seal["opened_files_audit_sha256"]:
        raise ValueError("Prior R1 opened_files_audit SHA-256 mismatch")

    by_view_r1: dict[str, dict[tuple[str, str], tuple[int, dict[str, Any]]]] = {}
    hashes: dict[str, str] = {
        seal_p.relative_to(ROOT).as_posix(): sha256_file(seal_p),
        aud_p.relative_to(ROOT).as_posix(): sha256_file(aud_p),
        pub_geom_file.relative_to(ROOT).as_posix(): sha256_file(pub_geom_file),
    }
    for v in seal["views"]:
        pf = PRIOR_R1_STAGE1 / v["pred_file"]
        if sha256_file(pf) != v["pred_sha256"]:
            raise ValueError(f"Prior R1 prediction SHA-256 mismatch: {pf}")
        hashes[pf.relative_to(ROOT).as_posix()] = v["pred_sha256"]
        doc = read_json(pf)
        tbl: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
        d_counters: dict[str, int] = {}
        for r in doc["rows"]:
            d_k = str(r["district"])
            loc_i = d_counters.get(d_k, 0)
            d_counters[d_k] = loc_i + 1
            tbl[(d_k, str(r["site_id"]))] = (loc_i, r)
        by_view_r1[str(v["view_id"])] = tbl

    # Verify V1 Stage-1 seal & public geometry hash
    v1_seal_p = PRIOR_V1_STUDY / "stage1_blind" / "seal_stage1.json"
    v1_contract_p = PRIOR_V1_STUDY / "stage1_blind" / "contract.json"
    v1_geom_p = PRIOR_V1_STUDY / "public_geometry" / "policy_road_audit.json"
    v1_seal = read_json(v1_seal_p)
    v1_contract = read_json(v1_contract_p)
    if sha256_file(v1_contract_p) != v1_seal["contract_sha256"]:
        raise ValueError("Prior V1 contract SHA-256 mismatch")
    exp_v1_geom_h = v1_contract["prior_and_cache_seals"][v1_geom_p.relative_to(ROOT).as_posix()]
    if sha256_file(v1_geom_p) != exp_v1_geom_h:
        raise ValueError("Prior V1 public geometry SHA-256 mismatch")
    hashes[v1_seal_p.relative_to(ROOT).as_posix()] = sha256_file(v1_seal_p)
    hashes[v1_geom_p.relative_to(ROOT).as_posix()] = exp_v1_geom_h

    by_view_v1: dict[str, dict[tuple[str, str], tuple[int, dict[str, Any]]]] = {}
    for v in v1_seal["views"]:
        pf = PRIOR_V1_STUDY / "stage1_blind" / v["pred_file"]
        if sha256_file(pf) != v["pred_sha256"]:
            raise ValueError(f"Prior V1 prediction SHA-256 mismatch: {pf}")
        hashes[pf.relative_to(ROOT).as_posix()] = v["pred_sha256"]
        doc = read_json(pf)
        tbl_v1: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
        d_counters_v1: dict[str, int] = {}
        for r in doc["rows"]:
            d_k = str(r["district"])
            loc_i = d_counters_v1.get(d_k, 0)
            d_counters_v1[d_k] = loc_i + 1
            tbl_v1[(d_k, str(r["site_id"]))] = (loc_i, r)
        by_view_v1[str(v["view_id"])] = tbl_v1

    cman_p = PRIOR_BASE_CACHE / "cache_manifest.json"
    cman = read_json(cman_p)
    hashes[cman_p.relative_to(ROOT).as_posix()] = sha256_file(cman_p)
    for fk, frec in cman["folds"].items():
        fp = ROOT / str(frec["rel_path"])
        if sha256_file(fp) != frec["sha256"]:
            raise ValueError(f"Base cache SHA-256 mismatch for {fk}: {fp}")
        hashes[str(frec["rel_path"])] = str(frec["sha256"])

    v1_pub_doc = read_json(v1_geom_p)
    v2_pub_doc = read_json(pub_geom_file)
    for rel_in, exp_h in v2_pub_doc["input_hashes"].items():
        if sha256_file(ROOT / rel_in) != exp_h:
            raise ValueError(f"V2 public geometry input SHA-256 mismatch: {rel_in}")

    return by_view_r1, by_view_v1, hashes, v1_pub_doc, v2_pub_doc


def _tpk_map_for_cal(compiled: dict[str, Any], cal: dict[str, Any]) -> dict[str, dict[str, Any]]:
    w_key = tuple(cal["selected_pubref_weights"])
    ch_idx = {"soft": 0, "hard": 1}[cal["chosen_policy_channel"]]
    return compiled["g2_grid_packs"][w_key][ch_idx]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    args = ap.parse_args()

    study_dir = args.study_dir.resolve()
    pub_geom_file = study_dir / "public_geometry" / "policy_road_audit.json"
    stage1_out = study_dir / "stage1_blind"
    if (stage1_out / "seal_stage1.json").exists():
        raise FileExistsError(f"Stage-1 already sealed at {stage1_out / 'seal_stage1.json'}")

    stage1_out.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=stage1_out)

    import numpy as np
    import shapely
    import torch

    from multisource_zoning.decoder import decode_target_unified
    from multisource_zoning.policy_road_resolver import (
        build_chain_feasibility_mask,
        build_district_road_chain_evidence,
        extract_policy_dividers_repaired,
        load_raw_osm_aliases,
    )
    from multisource_zoning.road_chain import PAT as OLD_CHAIN_PAT, compile_chain as compile_chain_old
    from multisource_zoning.schemas import sigmoid_np
    from multisource_zoning.set_tabm import (
        SetTabMNet,
        attach_precomputed_uncensored_feats,
        build_fold_gpu_cache,
        build_gpu_task,
        infer_set_tabm,
        reload_set_tabm_3seeds,
    )
    from multisource_zoning.spatial_barrier import recover_exact_campus_xy_from_pack
    from multisource_zoning.street_block_joint import (
        blend_conditional_logits,
        build_district_street_block_bundle,
        build_eligibility_mask,
        compute_query_confidence,
        precompute_conditional_joint_field,
        select_joint_alpha_on_sources,
    )
    from multisource_zoning.v13_data import load_compiled_city_view, load_three_source_supervision

    t_global = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    registry = load_registry()
    seeds = [int(s) for s in registry["seeds"]]

    set_guard_stage("public_inputs", None, None, active_view="contract_init")
    prior_r1_tables, prior_v1_tables, prior_hashes, v1_pub_doc, v2_pub_doc = verify_prior_seals_and_cache(pub_geom_file)
    policy_rows = list(csv.DictReader((ROOT / "data/tabular_catalog/policy.csv").open(encoding="utf-8-sig")))

    code_files = [
        Path(__file__).resolve(),
        ROOT / "scripts/prepare_policy_road_3city_v2.py",
        ROOT / "src/multisource_zoning/policy_road_resolver.py",
        ROOT / "src/multisource_zoning/street_block_joint.py",
        ROOT / "src/multisource_zoning/road_chain.py",
        ROOT / "src/multisource_zoning/spatial_barrier.py",
        ROOT / "src/multisource_zoning/decoder.py",
        ROOT / "src/multisource_zoning/set_tabm.py",
        ROOT / "src/multisource_zoning/v13_data.py",
        ROOT / "src/multisource_zoning/audit_guard.py",
        ROOT / "src/multisource_zoning/registry.json",
    ]
    contract = {
        "schema": "policy_road_3city_v2_stage1_contract_v1",
        "protocol": "pure_policy_full_cohort_12fold_lodo_gold_blind_controlled",
        "arms": list(STUDY_ARMS),
        "fixed_hyperparameters": {
            "StreetBlock_Joint_alpha_grid": [0.55, 0.75, 0.95],
            "fixed_road_strength": 1.20,
            "fixed_face_kappa": 0.90,
            "fixed_chain_weight": FIXED_CHAIN_WEIGHT,
        },
        "seeds": seeds,
        "device": str(device),
        "target_label_access": False,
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

        print(f"\n=== [PolicyRoad3CityV2 Stage-1 Blind] View `{view_id}` (device={device}) ===", flush=True)
        set_guard_stage("public_inputs", None, None, active_view=view_id)
        compiled = load_compiled_city_view(view_cfg, registry)
        packs_h = compiled["u_hard_g1"]
        neural_u = compiled["neural_u"]

        osm_path = ROOT / f"data/{city}/raw/map/osm_lines.pkl"
        ways_all = pickle.loads(osm_path.read_bytes())
        way_geoms_all = [shapely.LineString(w["xy"]) if len(w["xy"]) >= 2 else shapely.LineString() for w in ways_all]
        city_wtree = shapely.STRtree(way_geoms_all)

        raw_json_p = ROOT / f"data/{city}/raw/map/roads_osm.json"
        alias_map = load_raw_osm_aliases(raw_json_p if raw_json_p.is_file() else None)
        osm_names = {
            str(w.get("name") or "").strip()
            for w in ways_all
            if str(w.get("name") or "").strip() and not bool(w.get("tunnel", False))
        }

        sb_old = {}
        sb_divfix_v2 = {}
        ev_old_chain = {}
        ev_v1_chain = {}
        ev_v2_chain = {}
        district_geom_stats = {}

        for d in districts:
            pk_d = packs_h[d]
            pol_p = ROOT / f"data/{city}/raw/{d}/policy_text.txt"
            pol_lines = pol_p.read_text(encoding="utf-8").splitlines() if pol_p.exists() else [r["text"] for r in policy_rows if r["district"] == d]

            sb_old[d] = build_district_street_block_bundle(pk_d, ways_all, city_wtree, pol_lines)
            new_divs = extract_policy_dividers_repaired(pol_lines, osm_names, alias_to_main=alias_map)
            synth_div_lines = [f"{nm}以东" for nm in sorted(new_divs.keys())]
            sb_divfix_v2[d] = build_district_street_block_bundle(pk_d, ways_all, city_wtree, synth_div_lines)

            elig_open_d, _ = build_eligibility_mask(pk_d, neural_u[d])
            elig_full_d = build_chain_feasibility_mask(pk_d, neural_u[d])

            ev_v1, v1_details = build_district_road_chain_evidence(pk_d, elig_open_d, v1_pub_doc["accepted_by_city"][city])
            ev_v2, v2_details = build_district_road_chain_evidence(pk_d, elig_full_d, v2_pub_doc["accepted_by_city"][city])
            ev_v1_chain[d] = ev_v1
            ev_v2_chain[d] = ev_v2

            campuses = recover_exact_campus_xy_from_pack(pk_d)
            by_sid: dict[str, list[str]] = {}
            for r in policy_rows:
                if r["district"] == d:
                    by_sid.setdefault(r["school_id"], []).append(r["text"])
            old_recs = []
            for sid, texts in sorted(by_sid.items()):
                if sid not in pk_d["school_ids"]:
                    continue
                si = pk_d["school_ids"].index(sid)
                if not pk_d["valid_camp"][si]:
                    continue
                full_t = "\n".join(texts)
                brs = [p.strip() for p in re.split(r"\n|(?:^|[。；;])\s*\d+[.、]", full_t) if len(OLD_CHAIN_PAT.findall(p)) >= 4]
                for br in brs:
                    try:
                        _, o_inf = compile_chain_old(br, ways_all, campuses[si])
                        old_recs.append({
                            "district": d, "school_id": sid, "school_name": sid,
                            "full_policy": full_t, "total_policy_branches": max(len(OLD_CHAIN_PAT.findall(full_t)) // 4, 1),
                            "general_regional_scope": True, "uncertainty_buffer_m": 0.0, **o_inf,
                        })
                    except ValueError:
                        pass
            ev_o, old_details = build_district_road_chain_evidence(pk_d, elig_open_d, old_recs)
            ev_old_chain[d] = ev_o

            district_geom_stats[d] = {
                "dividers_old": sb_old[d].audit["policy_dividers"],
                "dividers_v2": sb_divfix_v2[d].audit["policy_dividers"],
                "old_chain_schools": len(old_details),
                "v1_chain_schools": len(v1_details),
                "v2_chain_schools": len(v2_details),
                "v1_pos_unknown_sites": int((ev_v1 > 0).any(axis=1).sum()),
                "v2_pos_unknown_sites": int((ev_v2 > 0).any(axis=1).sum()),
            }
            print(
                f"  [Geom {city}/{d}] dividers: {sb_old[d].audit['policy_dividers']} -> {sb_divfix_v2[d].audit['policy_dividers']} | "
                f"schools: {len(old_details)} -> {len(v1_details)} -> {len(v2_details)} "
                f"(pos_unk: {district_geom_stats[d]['v1_pos_unknown_sites']} -> {district_geom_stats[d]['v2_pos_unknown_sites']})",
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

            fold_gpu = build_fold_gpu_cache(sources, neural_u, packs_h, src_sup, neural_u[target], tgt_queries, device)
            res_tm = reload_set_tabm_3seeds(
                seeds=seeds, sources=sources, packs_by_sd=packs_h, src_sup=src_sup,
                fold_gpu=fold_gpu, ckpt_fold_dir=ckdir, device=device,
            )
            del fold_gpu
            fold_reload_err = float(res_tm["max_reload_err"])
            view_max_err = max(view_max_err, fold_reload_err)
            global_max_reload_err = max(global_max_reload_err, fold_reload_err)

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

            base_fc = pickle.loads((PRIOR_BASE_CACHE / city / f"fold_{target}.pkl").read_bytes())
            sa_cal = base_fc["sa_cal"]
            hyb_cal = base_fc["hyb_cal"]
            sa_tpk_map = _tpk_map_for_cal(compiled, sa_cal)
            hyb_tpk_map = _tpk_map_for_cal(compiled, hyb_cal)

            sa_src_full, hyb_src_full = {}, {}
            aligned_sa_va_lg, aligned_hyb_va_lg, aligned_va_at = {}, {}, {}
            for sd in sources:
                va_i = src_sup[sd]["va_idx"]
                c_sa_lg = base_fc["sa_va_lg"][sd]
                c_hyb_lg = base_fc["hyb_va_lg"][sd]
                c_at = base_fc["sa_va_at"][sd]
                live_lg = res_tm["va_lg"][sd]
                live_at = res_tm["va_at"][sd]

                if len(c_sa_lg) == len(va_i) and c_at.shape == live_at.shape:
                    a_sa, a_hyb, a_at = c_sa_lg, c_hyb_lg, c_at
                else:
                    a_sa = live_lg.copy()
                    a_hyb = live_lg.copy()
                    a_at = live_at.copy()
                    c_tm_lg = 2.0 * c_hyb_lg - c_sa_lg
                    used_rc = np.zeros(len(c_tm_lg), dtype=bool)
                    for j_live in range(len(va_i)):
                        dists = np.max(np.abs(c_tm_lg - live_lg[j_live][None, :]), axis=1)
                        dists[used_rc] = np.inf
                        best_rc = int(np.argmin(dists))
                        if dists[best_rc] < 1e-2:
                            used_rc[best_rc] = True
                            a_sa[j_live] = c_sa_lg[best_rc]
                            a_hyb[j_live] = c_hyb_lg[best_rc]
                            if c_at.shape[1] == live_at.shape[1]:
                                a_at[j_live] = c_at[best_rc]

                aligned_sa_va_lg[sd] = a_sa
                aligned_hyb_va_lg[sd] = a_hyb
                aligned_va_at[sd] = a_at

                sa_f = tm_src_full[sd].copy()
                sa_f[va_i] = a_sa
                sa_src_full[sd] = sa_f

                hyb_f = tm_src_full[sd].copy()
                hyb_f[va_i] = a_hyb
                hyb_src_full[sd] = hyb_f

            set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=fold_key)

            elig_open_tgt, _ = build_eligibility_mask(pk_tgt, neural_u[target])
            elig_full_tgt = build_chain_feasibility_mask(pk_tgt, neural_u[target])

            sids = pk_tgt["site_ids"]
            grps = pk_tgt["groups"]
            prior_view_r1 = prior_r1_tables[view_id]
            prior_view_v1 = prior_v1_tables[view_id]
            same_tgt_cohort = len(base_fc["sa_tgt_lg"]) == len(tgt_queries)
            if same_tgt_cohort:
                sa_tgt_lg_aligned = base_fc["sa_tgt_lg"]
                hyb_tgt_lg_aligned = base_fc["hyb_tgt_lg"]
                sa_tgt_at_aligned = base_fc["sa_tgt_at"]
            else:
                align_idx = [prior_view_r1[(target, str(sids[int(q)]))][0] for q in tgt_queries]
                sa_tgt_lg_aligned = base_fc["sa_tgt_lg"][align_idx]
                hyb_tgt_lg_aligned = base_fc["hyb_tgt_lg"][align_idx]
                sa_tgt_at_aligned = base_fc["sa_tgt_at"][align_idx]

            decoded_arms: dict[str, list[list[str]]] = {}
            arm_audits: list[dict[str, Any]] = []
            selected_alphas: dict[str, dict[str, Any]] = {}
            changed_public_sites: dict[str, int] = {}

            for bb_label, src_full_map, va_lg_map, va_at_map, tpk_map, cal_obj, tgt_base_lg, tgt_at in (
                ("SASetTree", sa_src_full, aligned_sa_va_lg, aligned_va_at, sa_tpk_map, sa_cal, sa_tgt_lg_aligned, sa_tgt_at_aligned),
                ("Hybrid", hyb_src_full, aligned_hyb_va_lg, aligned_va_at, hyb_tpk_map, hyb_cal, hyb_tgt_lg_aligned, sa_tgt_at_aligned),
            ):
                tpk_tgt = tpk_map[target]

                sol_r1_src, qg_r1_src, sol_div_src, qg_div_src = {}, {}, {}, {}
                for sd in sources:
                    sol_r1_src[sd], qg_r1_src[sd] = precompute_conditional_joint_field(
                        packs_h[sd], neural_u[sd], sb_old[sd], src_full_map[sd],
                        use_roads=True, scope_mask=src_sup[sd]["scope_mask"],
                    )
                    sol_div_src[sd], qg_div_src[sd] = precompute_conditional_joint_field(
                        packs_h[sd], neural_u[sd], sb_divfix_v2[sd], src_full_map[sd],
                        use_roads=True, scope_mask=src_sup[sd]["scope_mask"],
                    )

                al_r1, sc_r1 = select_joint_alpha_on_sources(
                    sources, packs_h, tpk_map, cal_obj, src_sup, va_lg_map, va_at_map,
                    sol_r1_src, qg_r1_src, alpha_grid=(0.55, 0.75, 0.95),
                )
                al_div, sc_div = select_joint_alpha_on_sources(
                    sources, packs_h, tpk_map, cal_obj, src_sup, va_lg_map, va_at_map,
                    sol_div_src, qg_div_src, alpha_grid=(0.55, 0.75, 0.95),
                )
                selected_alphas[bb_label] = {
                    "alpha_r1": al_r1, "src_scores_r1": sc_r1,
                    "alpha_divfix_v2": al_div, "src_scores_divfix_v2": sc_div,
                }

                p0_tgt = sigmoid_np(tgt_base_lg)
                conf_open_q = compute_query_confidence(p0_tgt, elig_open_tgt[tgt_queries])
                u_gate_open_q = ((1.0 - np.clip(conf_open_q, 0.0, 0.92)) ** 0.85).astype(np.float32)

                conf_full_q = compute_query_confidence(p0_tgt, elig_full_tgt[tgt_queries])
                u_gate_full_q = ((1.0 - np.clip(conf_full_q, 0.0, 0.92)) ** 0.85).astype(np.float32)

                old_ch_q = ev_old_chain[target][tgt_queries]
                v1_ch_q = ev_v1_chain[target][tgt_queries]
                v2_ch_q = ev_v2_chain[target][tgt_queries]

                # 1. Frozen_Orig
                pr_orig, aud_orig = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, tgt_base_lg, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_Frozen_Orig", orig_manifest=orig_man,
                )
                # 2. Orig + OldChain
                lg_oc = tgt_base_lg + (FIXED_CHAIN_WEIGHT * u_gate_open_q[:, None] * old_ch_q).astype(np.float32)
                pr_oc, aud_oc = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_oc, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_Orig_OldChain", orig_manifest=orig_man,
                )
                # 3. Orig + V1Chain (exact V1 replay)
                lg_v1c = tgt_base_lg + (FIXED_CHAIN_WEIGHT * u_gate_open_q[:, None] * v1_ch_q).astype(np.float32)
                pr_v1c, aud_v1c = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_v1c, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_Orig_V1Chain", orig_manifest=orig_man,
                )
                # 4. Orig + V2Chain (3-city unified V2 + full feasibility mask)
                lg_v2c = tgt_base_lg + (FIXED_CHAIN_WEIGHT * u_gate_full_q[:, None] * v2_ch_q).astype(np.float32)
                pr_v2c, aud_v2c = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_v2c, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_Orig_V2Chain", orig_manifest=orig_man,
                )
                # 5. StreetBlock_R1 (exact Round-1 replay)
                sol_r1_t, qg_r1_t = precompute_conditional_joint_field(
                    pk_tgt, neural_u[target], sb_old[target], tgt_base_lg, use_roads=True
                )
                lg_r1_t = blend_conditional_logits(tgt_base_lg, sol_r1_t, qg_r1_t, alpha=al_r1)
                pr_r1, aud_r1 = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_r1_t, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_StreetBlock_R1", orig_manifest=orig_man,
                )
                # 6. StreetBlock_R1_V2Chain (clean R1 + V2Chain, no DivFix noise)
                lg_r1_v2c = lg_r1_t + (FIXED_CHAIN_WEIGHT * u_gate_full_q[:, None] * v2_ch_q).astype(np.float32)
                pr_r1_v2c, aud_r1_v2c = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_r1_v2c, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_StreetBlock_R1_V2Chain", orig_manifest=orig_man,
                )
                # 7. StreetBlock_DivFix_V2Chain
                sol_div_t, qg_div_t = precompute_conditional_joint_field(
                    pk_tgt, neural_u[target], sb_divfix_v2[target], tgt_base_lg, use_roads=True
                )
                lg_div_t = blend_conditional_logits(tgt_base_lg, sol_div_t, qg_div_t, alpha=al_div)
                lg_div_v2c = lg_div_t + (FIXED_CHAIN_WEIGHT * u_gate_full_q[:, None] * v2_ch_q).astype(np.float32)
                pr_div_v2c, aud_div_v2c = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_div_v2c, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_StreetBlock_DivFix_V2Chain", orig_manifest=orig_man,
                )

                decoded_arms[f"{bb_label}_Frozen_Orig"] = pr_orig
                decoded_arms[f"{bb_label}_Orig_OldChain"] = pr_oc
                decoded_arms[f"{bb_label}_Orig_V1Chain"] = pr_v1c
                decoded_arms[f"{bb_label}_Orig_V2Chain"] = pr_v2c
                decoded_arms[f"{bb_label}_StreetBlock_R1"] = pr_r1
                decoded_arms[f"{bb_label}_StreetBlock_R1_V2Chain"] = pr_r1_v2c
                decoded_arms[f"{bb_label}_StreetBlock_DivFix_V2Chain"] = pr_div_v2c
                arm_audits.extend([aud_orig, aud_oc, aud_v1c, aud_v2c, aud_r1, aud_r1_v2c, aud_div_v2c])

                changed_public_sites[f"{bb_label}_V2Chain_vs_Orig"] = sum(a != b for a, b in zip(pr_v2c, pr_orig))
                changed_public_sites[f"{bb_label}_R1_V2Chain_vs_R1"] = sum(a != b for a, b in zip(pr_r1_v2c, pr_r1))
                changed_public_sites[f"{bb_label}_V2Chain_vs_V1Chain_on_Orig"] = sum(a != b for a, b in zip(pr_v2c, pr_v1c))

            for ax in arm_audits:
                if ax["policy_violations"] != 0 or ax["empty_predictions"] != 0:
                    raise ValueError(f"Policy or empty violation in {fold_key}: {ax}")

            fold_rows: list[dict[str, Any]] = []
            r1_graph_dedup_diffs = 0

            for ri, q in enumerate(tgt_queries):
                qi = int(q)
                k_sid = (target, str(sids[qi]))
                old_preds_r1 = prior_view_r1[k_sid][1]["predictions"]
                old_preds_v1 = prior_view_v1[k_sid][1]["predictions"]

                if decoded_arms["SASetTree_Frozen_Orig"][ri] != old_preds_r1["SASetTree_Frozen_Orig"]:
                    raise AssertionError(f"SASetTree_Frozen_Orig mismatch at {k_sid}")
                if decoded_arms["Hybrid_Frozen_Orig"][ri] != old_preds_r1["Hybrid_Frozen_Orig"]:
                    raise AssertionError(f"Hybrid_Frozen_Orig mismatch at {k_sid}")
                if decoded_arms["SASetTree_Orig_V1Chain"][ri] != old_preds_v1["SASetTree_Orig_RepairedChain"]:
                    raise AssertionError(f"SASetTree_Orig_V1Chain mismatch at {k_sid}")
                if decoded_arms["Hybrid_Orig_V1Chain"][ri] != old_preds_v1["Hybrid_Orig_RepairedChain"]:
                    raise AssertionError(f"Hybrid_Orig_V1Chain mismatch at {k_sid}")

                if same_tgt_cohort:
                    if decoded_arms["SASetTree_StreetBlock_R1"][ri] != old_preds_r1["SASetTree_StreetBlock_Joint"]:
                        raise AssertionError(f"SASetTree_StreetBlock_R1 mismatch at {k_sid}")
                    if decoded_arms["Hybrid_StreetBlock_R1"][ri] != old_preds_r1["Hybrid_StreetBlock_Joint"]:
                        raise AssertionError(f"Hybrid_StreetBlock_R1 mismatch at {k_sid}")
                else:
                    if decoded_arms["SASetTree_StreetBlock_R1"][ri] != old_preds_r1["SASetTree_StreetBlock_Joint"]:
                        r1_graph_dedup_diffs += 1

                preds_row = {a_k: decoded_arms[a_k][ri] for a_k in STUDY_ARMS if a_k != "B0_PolicyOnly"}
                preds_row["B0_PolicyOnly"] = old_preds_r1["B0_PolicyOnly"]
                fold_rows.append({
                    "district": target,
                    "site_id": str(sids[qi]),
                    "q": qi,
                    "group": str(grps[qi]),
                    "predictions": preds_row,
                })

            opened_in_fold = sorted(_GUARD_STATE["opened_by_view"].get(fold_key, set()))
            sup_reads = [p for p in opened_in_fold if "source_supervision" in p]
            if any(Path(p).stem == target for p in sup_reads):
                raise PermissionError(f"CRITICAL LEAKAGE: target supervision read in {fold_key}: {sup_reads}")

            f_elapsed = round(time.monotonic() - ft0, 2)
            fold_audits[target] = {
                "sources": sources,
                "target_rows": len(fold_rows),
                "same_tgt_cohort_as_prior_r1": same_tgt_cohort,
                "r1_graph_dedup_diffs": r1_graph_dedup_diffs,
                "elapsed_sec": f_elapsed,
                "set_tabm_max_reload_err": fold_reload_err,
                "set_tabm_ckpt_sha256": res_tm["ckpt_sha256"],
                "source_supervision_hashes": sup_hashes,
                "supervision_reads": sup_reads,
                "zero_violations_all_arms": True,
                "exact_r1_orig_v1_replay": True,
                "selected_alphas": selected_alphas,
                "changed_public_sites": changed_public_sites,
                "geom_stats": district_geom_stats[target],
            }
            view_rows.extend(fold_rows)
            print(
                f"  [Fold {fold_key} OK in {f_elapsed:.1f}s] rows={len(fold_rows)} "
                f"| SA chg(R1_V2_vs_R1={changed_public_sites['SASetTree_R1_V2Chain_vs_R1']}, "
                f"V2_vs_V1_on_Orig={changed_public_sites['SASetTree_V2Chain_vs_V1Chain_on_Orig']})",
                flush=True,
            )

        pred_rel = f"predictions/predictions_{view_id}.json"
        pred_out = stage1_out / pred_rel
        atomic_write_json(
            pred_out,
            {
                "schema": "policy_road_3city_v2_stage1_view_predictions_v1",
                "view_id": view_id,
                "city_key": city,
                "contract_sha256": contract_tag,
                "arms": list(STUDY_ARMS),
                "max_reload_err": view_max_err,
                "elapsed_sec": round(time.monotonic() - t_view, 2),
                "fold_audits": fold_audits,
                "rows": view_rows,
            },
        )
        views_manifest.append({
            "view_id": view_id,
            "pred_file": pred_rel,
            "pred_sha256": sha256_file(pred_out),
            "rows": len(view_rows),
            "max_reload_err": view_max_err,
        })

    audit_path = stage1_out / "opened_files_audit.json"
    atomic_write_json(
        audit_path,
        {
            "opened_files": sorted(_GUARD_STATE["opened_files"]),
            "opened_by_view": {k: sorted(v) for k, v in sorted(_GUARD_STATE["opened_by_view"].items())},
        },
    )
    seal_path = stage1_out / "seal_stage1.json"
    atomic_write_json(
        seal_path,
        {
            "schema": "policy_road_3city_v2_stage1_seal_v1",
            "sealed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "contract_sha256": contract_tag,
            "opened_files_audit_sha256": sha256_file(audit_path),
            "max_reload_err": global_max_reload_err,
            "elapsed_sec": round(time.monotonic() - t_global, 2),
            "views": views_manifest,
        },
    )
    print(f"\n[SEALED] Stage-1 V2 complete at {seal_path} (total {time.monotonic() - t_global:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
