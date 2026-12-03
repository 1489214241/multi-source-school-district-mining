"""Stage-1 Gold-Blind 12-Fold Runner: Policy Road-Name & Boundary Recognition Fix (`7,559g`).

Executes a strictly controlled 6-arm comparison per backbone (`SASetTree` & `Hybrid`) across all
3 cities / 12 districts (`9,772` public sites; `7,559` scored residential groups) under `audit_guard.py`:

  1. `*_Frozen_Orig`: Exact unmodified frozen base model (`0 / 9,772` replay mismatches vs sealed Stage-1).
  2. `*_Orig_OldChain`: `Frozen_Orig` + old `road_chain.py` signed boundary evidence (uncertainty-gated, `w=1.50`).
  3. `*_Orig_RepairedChain`: `Frozen_Orig` + repaired `policy_road_resolver.py` chain evidence (`w=1.50`).
  4. `*_StreetBlock_R1`: Exact Round-1 `StreetBlock_Joint` (`0 / 9,772` replay mismatches vs `street_block_joint_20261202`).
  5. `*_StreetBlock_DivFix`: `StreetBlock_Joint` with `+146` repaired policy-salient divider roads (`278 -> 424`).
  6. `*_StreetBlock_PolicyRoadFix`: `StreetBlock_DivFix` + repaired policy road-chain evidence (`15 -> 32` schools).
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

DEFAULT_STUDY_DIR = ROOT / "outputs" / "policy_road_fix_20261202"
PRIOR_R1_STAGE1 = ROOT / "outputs" / "street_block_joint_20261202" / "stage1_blind"
PRIOR_BASE_CACHE = ROOT / "outputs" / "street_block_joint_20261202" / "base_cache"

FIXED_CHAIN_WEIGHT = 1.50

STUDY_ARMS = (
    "SASetTree_Frozen_Orig",
    "SASetTree_Orig_OldChain",
    "SASetTree_Orig_RepairedChain",
    "SASetTree_StreetBlock_R1",
    "SASetTree_StreetBlock_DivFix",
    "SASetTree_StreetBlock_PolicyRoadFix",
    "Hybrid_Frozen_Orig",
    "Hybrid_Orig_OldChain",
    "Hybrid_Orig_RepairedChain",
    "Hybrid_StreetBlock_R1",
    "Hybrid_StreetBlock_DivFix",
    "Hybrid_StreetBlock_PolicyRoadFix",
    "B0_PolicyOnly",
)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify_prior_r1_and_cache(pub_geom_file: Path) -> tuple[dict[str, dict[tuple[str, str, int, str], dict[str, Any]]], dict[str, str], dict[str, Any]]:
    seal_p = PRIOR_R1_STAGE1 / "seal_stage1.json"
    aud_p = PRIOR_R1_STAGE1 / "opened_files_audit.json"
    seal = read_json(seal_p)
    if sha256_file(aud_p) != seal["opened_files_audit_sha256"]:
        raise ValueError("Prior R1 opened_files_audit SHA-256 mismatch")

    by_view: dict[str, dict[tuple[str, str, int, str], dict[str, Any]]] = {}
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
        tbl: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        for r in doc["rows"]:
            tbl[(str(r["district"]), str(r["site_id"]), int(r["q"]), str(r["group"]))] = r
        by_view[str(v["view_id"])] = tbl

    cman_p = PRIOR_BASE_CACHE / "cache_manifest.json"
    cman = read_json(cman_p)
    hashes[cman_p.relative_to(ROOT).as_posix()] = sha256_file(cman_p)
    for fk, frec in cman["folds"].items():
        fp = ROOT / str(frec["rel_path"])
        if sha256_file(fp) != frec["sha256"]:
            raise ValueError(f"Base cache SHA-256 mismatch for {fk}: {fp}")
        hashes[str(frec["rel_path"])] = str(frec["sha256"])

    pub_doc = read_json(pub_geom_file)
    for rel_in, exp_h in pub_doc["input_hashes"].items():
        if sha256_file(ROOT / rel_in) != exp_h:
            raise ValueError(f"Public geometry input SHA-256 mismatch: {rel_in}")

    return by_view, hashes, pub_doc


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
    prior_r1_tables, prior_hashes, pub_doc = verify_prior_r1_and_cache(pub_geom_file)
    policy_rows = list(csv.DictReader((ROOT / "data/tabular_catalog/policy.csv").open(encoding="utf-8-sig")))

    code_files = [
        Path(__file__).resolve(),
        ROOT / "scripts/prepare_policy_road_fixes.py",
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
        "schema": "policy_road_fix_stage1_contract_v1",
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

        print(f"\n=== [PolicyRoadFix Stage-1 Blind] View `{view_id}` (device={device}) ===", flush=True)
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
        sb_divfix = {}
        ev_old_chain = {}
        ev_repaired_chain = {}
        district_geom_stats = {}

        for d in districts:
            pk_d = packs_h[d]
            pol_p = ROOT / f"data/{city}/raw/{d}/policy_text.txt"
            pol_lines = pol_p.read_text(encoding="utf-8").splitlines() if pol_p.exists() else [r["text"] for r in policy_rows if r["district"] == d]

            sb_old[d] = build_district_street_block_bundle(pk_d, ways_all, city_wtree, pol_lines)
            new_divs = extract_policy_dividers_repaired(pol_lines, osm_names, alias_to_main=alias_map)
            synth_div_lines = [f"{nm}以东" for nm in sorted(new_divs.keys())]
            sb_divfix[d] = build_district_street_block_bundle(pk_d, ways_all, city_wtree, synth_div_lines)

            elig_d, _ = build_eligibility_mask(pk_d, neural_u[d])
            ev_rep, rep_details = build_district_road_chain_evidence(pk_d, elig_d, pub_doc["accepted_by_city"][city])
            ev_repaired_chain[d] = ev_rep

            # Old `road_chain.py` baseline evidence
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
            ev_o, old_details = build_district_road_chain_evidence(pk_d, elig_d, old_recs)
            ev_old_chain[d] = ev_o

            district_geom_stats[d] = {
                "dividers_old": sb_old[d].audit["policy_dividers"],
                "dividers_repaired": sb_divfix[d].audit["policy_dividers"],
                "old_chain_schools": len(old_details),
                "repaired_chain_schools": len(rep_details),
                "repaired_pos_unknown_sites": int((ev_rep > 0).any(axis=1).sum()),
            }
            print(
                f"  [Geom {city}/{d}] dividers: {sb_old[d].audit['policy_dividers']} -> {sb_divfix[d].audit['policy_dividers']} | "
                f"chain_schools: {len(old_details)} -> {len(rep_details)} (pos_unk={district_geom_stats[d]['repaired_pos_unknown_sites']})",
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

            # 1. Live 3-seed Set-TabM reload (`max_reload_err == 0.0`) for source background logits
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

                if len(c_sa_lg) == len(va_i):
                    a_sa, a_hyb, a_at = c_sa_lg, c_hyb_lg, c_at
                else:
                    # Align cached validation rows (e.g. 173 -> 174 after Shenzhen Gold-defense audit added 1 val row)
                    a_sa = live_lg.copy()
                    a_hyb = live_lg.copy()
                    a_at = live_at.copy()
                    used = np.zeros(len(va_i), dtype=bool)
                    for r_c in range(len(c_at)):
                        dists = np.max(np.abs(live_at - c_at[r_c][None, :]), axis=1)
                        dists[used] = np.inf
                        best_j = int(np.argmin(dists))
                        used[best_j] = True
                        a_sa[best_j] = c_sa_lg[r_c]
                        a_hyb[best_j] = c_hyb_lg[r_c]
                        a_at[best_j] = c_at[r_c]

                aligned_sa_va_lg[sd] = a_sa
                aligned_hyb_va_lg[sd] = a_hyb
                aligned_va_at[sd] = a_at

                sa_f = tm_src_full[sd].copy()
                sa_f[va_i] = a_sa
                sa_src_full[sd] = sa_f

                hyb_f = tm_src_full[sd].copy()
                hyb_f[va_i] = a_hyb
                hyb_src_full[sd] = hyb_f

            # Lock guard (`allow_supervision=False`) BEFORE any source alpha calibration / target decoding!
            set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=fold_key)

            elig_tgt, _ = build_eligibility_mask(pk_tgt, neural_u[target])

            decoded_arms: dict[str, list[list[str]]] = {}
            arm_audits: list[dict[str, Any]] = []
            selected_alphas: dict[str, dict[str, Any]] = {}
            changed_public_sites: dict[str, int] = {}

            for bb_label, src_full_map, va_lg_map, va_at_map, tpk_map, cal_obj, tgt_base_lg, tgt_at in (
                ("SASetTree", sa_src_full, aligned_sa_va_lg, aligned_va_at, sa_tpk_map, sa_cal, base_fc["sa_tgt_lg"], base_fc["sa_tgt_at"]),
                ("Hybrid", hyb_src_full, aligned_hyb_va_lg, aligned_va_at, hyb_tpk_map, hyb_cal, base_fc["hyb_tgt_lg"], base_fc["sa_tgt_at"]),
            ):
                tpk_tgt = tpk_map[target]

                # Source alpha calibration for R1 (`sb_old`) and DivFix (`sb_divfix`)
                sol_r1_src, qg_r1_src, sol_div_src, qg_div_src = {}, {}, {}, {}
                for sd in sources:
                    sol_r1_src[sd], qg_r1_src[sd] = precompute_conditional_joint_field(
                        packs_h[sd], neural_u[sd], sb_old[sd], src_full_map[sd],
                        use_roads=True, scope_mask=src_sup[sd]["scope_mask"],
                    )
                    sol_div_src[sd], qg_div_src[sd] = precompute_conditional_joint_field(
                        packs_h[sd], neural_u[sd], sb_divfix[sd], src_full_map[sd],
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
                    "alpha_divfix": al_div, "src_scores_divfix": sc_div,
                }

                # Per-site uncertainty gate `(1 - clip(conf_q, 0, 0.92))^0.85` on target
                p0_tgt = sigmoid_np(tgt_base_lg)
                # Note: `tgt_queries` has length `len(pk_tgt['coords'])` or subset; index `elig_tgt[tgt_queries]`
                elig_q = elig_tgt[tgt_queries]
                conf_q = compute_query_confidence(p0_tgt, elig_q)
                u_gate_q = ((1.0 - np.clip(conf_q, 0.0, 0.92)) ** 0.85).astype(np.float32)

                old_ch_q = ev_old_chain[target][tgt_queries]
                rep_ch_q = ev_repaired_chain[target][tgt_queries]

                # 1. Frozen_Orig
                pr_orig, aud_orig = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, tgt_base_lg, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_Frozen_Orig", orig_manifest=orig_man,
                )
                # 2. Orig + OldChain
                lg_oc = tgt_base_lg + (FIXED_CHAIN_WEIGHT * u_gate_q[:, None] * old_ch_q).astype(np.float32)
                pr_oc, aud_oc = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_oc, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_Orig_OldChain", orig_manifest=orig_man,
                )
                # 3. Orig + RepairedChain
                lg_rc = tgt_base_lg + (FIXED_CHAIN_WEIGHT * u_gate_q[:, None] * rep_ch_q).astype(np.float32)
                pr_rc, aud_rc = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_rc, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_Orig_RepairedChain", orig_manifest=orig_man,
                )
                # 4. StreetBlock_R1 (exact Round-1 replay!)
                sol_r1_t, qg_r1_t = precompute_conditional_joint_field(
                    pk_tgt, neural_u[target], sb_old[target], tgt_base_lg, use_roads=True
                )
                lg_r1_t = blend_conditional_logits(tgt_base_lg, sol_r1_t, qg_r1_t, alpha=al_r1)
                pr_r1, aud_r1 = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_r1_t, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_StreetBlock_R1", orig_manifest=orig_man,
                )
                # 5. StreetBlock_DivFix (+146 repaired policy divider roads)
                sol_div_t, qg_div_t = precompute_conditional_joint_field(
                    pk_tgt, neural_u[target], sb_divfix[target], tgt_base_lg, use_roads=True
                )
                lg_div_t = blend_conditional_logits(tgt_base_lg, sol_div_t, qg_div_t, alpha=al_div)
                pr_div, aud_div = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_div_t, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_StreetBlock_DivFix", orig_manifest=orig_man,
                )
                # 6. StreetBlock_PolicyRoadFix (DivFix + RepairedChain)
                lg_prf_t = lg_div_t + (FIXED_CHAIN_WEIGHT * u_gate_q[:, None] * rep_ch_q).astype(np.float32)
                pr_prf, aud_prf = decode_target_unified(
                    tpk_tgt, cal_obj, tgt_queries, lg_prf_t, tgt_at,
                    ablation_regime=cal_obj.get("ablation_regime"), arm_label=f"{bb_label}_StreetBlock_PolicyRoadFix", orig_manifest=orig_man,
                )

                decoded_arms[f"{bb_label}_Frozen_Orig"] = pr_orig
                decoded_arms[f"{bb_label}_Orig_OldChain"] = pr_oc
                decoded_arms[f"{bb_label}_Orig_RepairedChain"] = pr_rc
                decoded_arms[f"{bb_label}_StreetBlock_R1"] = pr_r1
                decoded_arms[f"{bb_label}_StreetBlock_DivFix"] = pr_div
                decoded_arms[f"{bb_label}_StreetBlock_PolicyRoadFix"] = pr_prf
                arm_audits.extend([aud_orig, aud_oc, aud_rc, aud_r1, aud_div, aud_prf])

                changed_public_sites[f"{bb_label}_RepairedChain_vs_Orig"] = sum(a != b for a, b in zip(pr_rc, pr_orig))
                changed_public_sites[f"{bb_label}_PolicyRoadFix_vs_R1"] = sum(a != b for a, b in zip(pr_prf, pr_r1))
                changed_public_sites[f"{bb_label}_DivFix_vs_R1"] = sum(a != b for a, b in zip(pr_div, pr_r1))

            for ax in arm_audits:
                if ax["policy_violations"] != 0 or ax["empty_predictions"] != 0:
                    raise ValueError(f"Policy or empty violation in {fold_key}: {ax}")

            sids = pk_tgt["site_ids"]
            grps = pk_tgt["groups"]
            prior_view_tbl = prior_r1_tables[view_id]
            fold_rows: list[dict[str, Any]] = []

            for ri, q in enumerate(tgt_queries):
                qi = int(q)
                k_row = (target, str(sids[qi]), qi, str(grps[qi]))
                old_preds = prior_view_tbl[k_row]["predictions"]
                # Verify 100% exact replay identity for BOTH Frozen_Orig AND StreetBlock_R1!
                if decoded_arms["SASetTree_Frozen_Orig"][ri] != old_preds["SASetTree_Frozen_Orig"]:
                    raise AssertionError(f"SASetTree_Frozen_Orig mismatch at {k_row}")
                if decoded_arms["Hybrid_Frozen_Orig"][ri] != old_preds["Hybrid_Frozen_Orig"]:
                    raise AssertionError(f"Hybrid_Frozen_Orig mismatch at {k_row}")
                if decoded_arms["SASetTree_StreetBlock_R1"][ri] != old_preds["SASetTree_StreetBlock_Joint"]:
                    raise AssertionError(f"SASetTree_StreetBlock_R1 mismatch at {k_row}")
                if decoded_arms["Hybrid_StreetBlock_R1"][ri] != old_preds["Hybrid_StreetBlock_Joint"]:
                    raise AssertionError(f"Hybrid_StreetBlock_R1 mismatch at {k_row}")

                preds_row = {a_k: decoded_arms[a_k][ri] for a_k in STUDY_ARMS if a_k != "B0_PolicyOnly"}
                preds_row["B0_PolicyOnly"] = old_preds["B0_PolicyOnly"]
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
                "elapsed_sec": f_elapsed,
                "set_tabm_max_reload_err": fold_reload_err,
                "set_tabm_ckpt_sha256": res_tm["ckpt_sha256"],
                "source_supervision_hashes": sup_hashes,
                "supervision_reads": sup_reads,
                "zero_violations_all_arms": True,
                "exact_r1_and_orig_replay": True,
                "selected_alphas": selected_alphas,
                "changed_public_sites": changed_public_sites,
                "geom_stats": district_geom_stats[target],
            }
            view_rows.extend(fold_rows)
            print(
                f"  [Fold {fold_key} OK in {f_elapsed:.1f}s] rows={len(fold_rows)} "
                f"| SA chg(Chain={changed_public_sites['SASetTree_RepairedChain_vs_Orig']}, "
                f"Fix_vs_R1={changed_public_sites['SASetTree_PolicyRoadFix_vs_R1']})",
                flush=True,
            )

        pred_rel = f"predictions/predictions_{view_id}.json"
        pred_out = stage1_out / pred_rel
        atomic_write_json(
            pred_out,
            {
                "schema": "policy_road_fix_stage1_view_predictions_v1",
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
            "schema": "policy_road_fix_stage1_seal_v1",
            "sealed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "contract_sha256": contract_tag,
            "opened_files_audit_sha256": sha256_file(audit_path),
            "max_reload_err": global_max_reload_err,
            "elapsed_sec": round(time.monotonic() - t_global, 2),
            "views": views_manifest,
        },
    )
    print(f"\n[SEALED] Stage-1 complete at {seal_path} (total {time.monotonic() - t_global:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
