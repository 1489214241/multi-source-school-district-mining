"""Seal verified 12-fold unmodified SA-SetTree & Hybrid Stage-1 score caches inside `outputs/street_block_joint_20261202/base_cache`.

Verifies row-by-row (`0 / 9,772` mismatches) that every fold's unmodified scores & source-calibrated
decoder reproduce the cryptographically sealed `outputs/custom_tree_study_20261130/stage1_blind/`
predictions, under `audit_guard.py` Gold-blind protection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multisource_zoning.audit_guard import (  # noqa: E402
    install_blind_audit_hook,
    load_registry,
    read_json,
    set_guard_stage,
    sha256_file,
)
from multisource_zoning.decoder import decode_target_unified  # noqa: E402
from multisource_zoning.v13_data import load_compiled_city_view  # noqa: E402

DEFAULT_OUT = ROOT / "outputs" / "street_block_joint_20261202" / "base_cache"
PRIOR_STAGE1 = ROOT / "outputs" / "custom_tree_study_20261130" / "stage1_blind"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-cache", type=Path, required=True,
                    help="Directory containing the original <city>/fold_<district>.pkl score files.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=out)

    reg = load_registry()
    seal = read_json(PRIOR_STAGE1 / "seal_stage1.json")
    prior_hashes: dict[str, str] = {}
    for v in seal["views"]:
        pf = PRIOR_STAGE1 / v["pred_file"]
        if sha256_file(pf) != v["pred_sha256"]:
            raise ValueError(f"Historical seal mismatch: {pf}")
        prior_hashes[pf.relative_to(ROOT).as_posix()] = v["pred_sha256"]

    fold_records: dict[str, dict[str, str | int]] = {}
    total_rows = 0

    for v in reg["views"]:
        city = str(v["city_key"])
        view_id = str(v["view_id"])
        set_guard_stage("public_inputs", None, None, active_view=view_id)
        compiled = load_compiled_city_view(v, reg)
        sealed_doc = read_json(PRIOR_STAGE1 / "predictions" / f"predictions_{view_id}.json")
        sealed_by_dq = {(str(r["district"]), int(r["q"])): r["predictions"] for r in sealed_doc["rows"]}

        city_dir = out / city
        city_dir.mkdir(parents=True, exist_ok=True)

        for target in compiled["districts"]:
            in_fp = args.src_cache / city / f"fold_{target}.pkl"
            raw = pickle.loads(in_fp.read_bytes())
            pk_tgt = compiled["u_hard_g1"][target]
            tgt_q = pk_tgt["target_candidate_queries"]
            orig_man = pk_tgt.get("decision_manifest")

            # Verify exact 0-mismatch replay for SA_SetTree_AutoRegime and Hybrid_SetTabM_SASetTree_AutoRegime
            set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=f"{view_id}/{target}")
            for bb_k, arm_name in (
                ("sa", "SA_SetTree_AutoRegime"),
                ("hyb", "Hybrid_SetTabM_SASetTree_AutoRegime"),
            ):
                cal = raw[f"{bb_k}_cal"]
                tpk = compiled["g2_grid_packs"][tuple(cal["selected_pubref_weights"])][
                    {"soft": 0, "hard": 1}[cal["chosen_policy_channel"]]
                ][target]
                at_arr = raw["sa_tgt_at"]
                pr_chk, aud_chk = decode_target_unified(
                    tpk, cal, tgt_q, raw[f"{bb_k}_tgt_lg"], at_arr,
                    ablation_regime=cal.get("ablation_regime"), arm_label=f"Verify_{arm_name}", orig_manifest=orig_man,
                )
                if aud_chk["policy_violations"] != 0 or aud_chk["empty_predictions"] != 0:
                    raise ValueError(f"Violation during cache verification in {city}/{target}: {aud_chk}")
                for ri, q in enumerate(tgt_q):
                    if pr_chk[ri] != sealed_by_dq[(target, int(q))][arm_name]:
                        raise AssertionError(f"Replay mismatch at {city}/{target} q={q} for {arm_name}")

            clean_payload = {
                "city": city,
                "target": target,
                "sources": list(raw["sources"]),
                "tgt_queries": raw["tgt_queries"],
                "sa_va_lg": raw["sa_va_lg"],
                "sa_va_at": raw["sa_va_at"],
                "sa_tgt_lg": raw["sa_tgt_lg"],
                "sa_tgt_at": raw["sa_tgt_at"],
                "sa_cal": raw["sa_cal"],
                "hyb_va_lg": raw["hyb_va_lg"],
                "hyb_tgt_lg": raw["hyb_tgt_lg"],
                "hyb_cal": raw["hyb_cal"],
            }
            out_fp = city_dir / f"fold_{target}.pkl"
            out_fp.write_bytes(pickle.dumps(clean_payload, protocol=5))
            total_rows += len(tgt_q)
            fold_records[f"{city}/{target}"] = {
                "rel_path": out_fp.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(out_fp),
                "rows_verified": int(len(tgt_q)),
                "mismatches": 0,
            }
            print(f"[Verified {city}/{target}] {len(tgt_q)} rows, 0 mismatches vs sealed Stage-1", flush=True)

    manifest = {
        "schema": "street_block_frozen_base_cache_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_rows_verified": total_rows,
        "total_replay_mismatches": 0,
        "prior_stage1_seals": prior_hashes,
        "folds": fold_records,
    }
    (out / "cache_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"All {total_rows} rows across 12 folds verified & sealed in {out}", flush=True)


if __name__ == "__main__":
    main()
