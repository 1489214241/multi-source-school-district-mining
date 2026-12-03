"""Stage-2 Independent Auditor & Shenzhen (2,045g) + Changsha (3,762g) Evaluator for SparseRef-V2."""
from __future__ import annotations

import collections
import csv
import datetime
from fractions import Fraction
import gzip
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT_GUESS = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT_GUESS / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.audit_guard import REPO_ROOT, read_json, sha256_file  # noqa: E402
from multisource_zoning.evaluator import (  # noqa: E402
    CS_DS,
    SZ_DS,
    aggregate_groups_v13,
    paired_spatial_bootstrap_10000,
    record_metrics_frac,
    write_json_checked,
)
from multisource_zoning.reference_distance import build_line_indexes, reference_distances  # noqa: E402

ARMS = [
    "Arm2_NoRefFeasible_XGB",
    "Base_XGB_Auto",
    "Base_SetTabM_Auto",
    "V1_SparseAware_XGB",
    "V1_SparseAware_Ensemble",
    "V2_SparseAware_XGB",
    "V2_SparseAware_Ensemble",
]


def audit_v2_stage1(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
    seal_p = stage1_dir / "seal_stage1.json"
    opened_p = stage1_dir / "opened_files_audit.json"
    seal = read_json(seal_p)
    opened = read_json(opened_p)

    issues: list[str] = []
    if sha256_file(opened_p) != seal["opened_files_audit_sha256"]:
        issues.append("opened_files_audit.json SHA-256 mismatch")

    forbidden = (
        "/gold/",
        "\\gold\\",
        "data/gold",
        "深圳gold去防御修复",
        "dropin_gold",
        "source_labels",
        "complete_gold",
        "官方学区范围",
        "小区_学校gold",
        ".geojson",
        "verification",
    )
    for fp in opened["opened_files"]:
        low = str(fp).lower()
        if any(tok in low for tok in forbidden):
            issues.append(f"Forbidden path opened in Stage-1: {fp}")

    tot_rows = 0
    for v in seal["views"]:
        pf = stage1_dir / v["pred_file"]
        if sha256_file(pf) != v["pred_sha256"]:
            issues.append(f"Prediction SHA mismatch: {pf}")
        pdoc = read_json(pf)
        tot_rows += len(pdoc["rows"])
        for row in pdoc["rows"]:
            for ak, ps in row["predictions"].items():
                if not ps:
                    issues.append(f"Empty prediction at {v['view_id']}/{row['district']}/{row['site_id']} ({ak})")

    rep = {
        "schema": "sparse_ref_v2_gate_a_audit_v1",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(issues) == 0,
        "issues": issues,
        "stage1_seal_sha256": sha256_file(seal_p),
        "opened_files_checked": len(opened["opened_files"]),
        "total_rows_verified": tot_rows,
        "stage1_elapsed_sec": seal["elapsed_sec"],
    }
    write_json_checked(verif_dir / "gate_a_audit.json", rep, verif_dir)
    assert rep["passed"], f"Gate-A FAILED: {issues}"
    return rep


def _compute_keff_for_city(city_key: str, ds_list: list[str]) -> tuple[dict[str, dict], dict[str, np.ndarray], dict[str, np.ndarray]]:
    with open(REPO_ROOT / "data" / city_key / "raw" / "map" / "osm_lines.pkl", "rb") as f:
        osm_lines = pickle.load(f)
    line_idx = build_line_indexes(osm_lines)
    packs, keffs, mineucs = {}, {}, {}
    for d in ds_list:
        with gzip.open(REPO_ROOT / "data" / city_key / "compiled_v13" / f"{d}_pack.pkl.gz", "rb") as f:
            pk = pickle.load(f)["u_hard_g1"]
        packs[d] = pk
        d_euc, d_bar, _ = reference_distances(pk, line_idx)
        s_bar = np.sort(d_bar, axis=1)[:, : min(16, d_bar.shape[1])] if d_bar.shape[1] > 0 else np.full((len(pk["coords"]), 1), np.inf)
        w_bar = np.where(np.isfinite(s_bar), np.exp(-s_bar / 450.0), 0.0)
        keffs[d] = w_bar.sum(axis=1).astype(np.float64)
        mineucs[d] = np.min(d_euc, axis=1) if d_euc.shape[1] > 0 else np.full(len(pk["coords"]), np.inf)
    return packs, keffs, mineucs


def main() -> None:
    t0 = time.monotonic()
    v2_dir = REPO_ROOT / "outputs" / "sparse_ref_v2_20261202"
    stage1_v2 = v2_dir / "stage1_blind"
    verif_v2 = v2_dir / "verification"
    stage1_v1 = REPO_ROOT / "outputs" / "sparse_ref_study_20261202" / "stage1_blind"

    gate_a = audit_v2_stage1(stage1_v2, verif_v2)

    sch_name = {}
    with open(REPO_ROOT / "data" / "tabular_catalog" / "schools.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sch_name[r["school_id"]] = r["name"]
    site_name = {}
    with open(REPO_ROOT / "data" / "tabular_catalog" / "sites.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            site_name[(r["district"], r["site_id"])] = r["name"]

    # Load V1 predictions for side-by-side comparison
    v1_sz = {
        (str(r["district"]), str(r["site_id"])): r["predictions"]
        for r in read_json(stage1_v1 / "predictions" / "predictions_shenzhen_pure_policy.json")["rows"]
    }
    v1_cs = {
        (str(r["district"]), str(r["site_id"])): r["predictions"]
        for r in read_json(stage1_v1 / "predictions" / "predictions_changsha_pure_policy.json")["rows"]
    }

    # 1. Shenzhen (2,045g updated Gold)
    sz_gold_2045 = {}
    dropin = REPO_ROOT / "outputs" / "深圳Gold去防御修复_20261202" / "dropin_gold_shenzhen" / "source_labels"
    for d in SZ_DS:
        for row in read_json(dropin / f"{d}.json"):
            if row.get("schools"):
                sz_gold_2045[(d, str(row["site_id"]))] = sorted(set(row["schools"]))

    sz_packs, sz_keff, sz_mineuc = _compute_keff_for_city("shenzhen", SZ_DS)
    v2_sz_doc = read_json(stage1_v2 / "predictions" / "predictions_shenzhen_pure_policy.json")
    sz_rows = []
    base_xgb_diffs = 0
    base_tabm_diffs = 0
    for r in v2_sz_doc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in sz_gold_2045:
            continue
        d, sid = key
        q = int(r["q"])
        pk = sz_packs[d]
        rr = pk["rule_records"][q]
        p_v1 = v1_sz[key]
        p_v2 = r["predictions"]
        if p_v2["Base_XGB_Auto"] != p_v1["Base_XGB_Auto"]:
            base_xgb_diffs += 1
        if p_v2["Base_SetTabM_Auto"] != p_v1["Base_SetTabM_Auto"]:
            base_tabm_diffs += 1
        sz_rows.append({
            "city_tag": "Shenzhen",
            "district": d,
            "site_id": sid,
            "name": site_name.get(key, sid),
            "group": str(r["group"]),
            "xy": pk["coords"][q].tolist(),
            "gold": sz_gold_2045[key],
            "rule_known": bool(rr["rule_known"] and rr["rule_school_ids"]),
            "k_eff": float(sz_keff[d][q]),
            "min_euc": float(sz_mineuc[d][q]),
            "psi_v2": float(r["psi_v2"]),
            "predictions": {
                "Arm2_NoRefFeasible_XGB": p_v1["Arm2_NoRefFeasible_XGB"],
                "Base_XGB_Auto": p_v2["Base_XGB_Auto"],
                "Base_SetTabM_Auto": p_v2["Base_SetTabM_Auto"],
                "V1_SparseAware_XGB": p_v1["SparseAware_XGB_Auto"],
                "V1_SparseAware_Ensemble": p_v1["SparseAware_Ensemble_Auto"],
                "V2_SparseAware_XGB": p_v2["V2_SparseAware_XGB"],
                "V2_SparseAware_Ensemble": p_v2["V2_SparseAware_Ensemble"],
            },
        })

    # 2. Changsha (3,762g)
    cs_gold_doc = read_json(REPO_ROOT / "data" / "gold" / "changsha" / "changsha_complete_gold.json")
    cs_gold = {(str(x["district"]), str(x["site_id"])): list(x["schools"]) for x in cs_gold_doc["entries"]}
    cs_packs, cs_keff, cs_mineuc = _compute_keff_for_city("changsha", CS_DS)
    v2_cs_doc = read_json(stage1_v2 / "predictions" / "predictions_changsha_pure_policy.json")
    cs_rows = []
    for r in v2_cs_doc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in cs_gold:
            continue
        d, sid = key
        q = int(r["q"])
        pk = cs_packs[d]
        p_v1 = v1_cs[key]
        p_v2 = r["predictions"]
        if p_v2["Base_XGB_Auto"] != p_v1["Base_XGB_Auto"]:
            base_xgb_diffs += 1
        if p_v2["Base_SetTabM_Auto"] != p_v1["Base_SetTabM_Auto"]:
            base_tabm_diffs += 1
        cs_rows.append({
            "city_tag": "Changsha",
            "district": d,
            "site_id": sid,
            "name": site_name.get(key, sid),
            "group": str(pk["groups"][q]),
            "xy": pk["coords"][q].tolist(),
            "gold": cs_gold[key],
            "rule_known": str(q) in pk["decision_manifest"]["known"],
            "k_eff": float(cs_keff[d][q]),
            "min_euc": float(cs_mineuc[d][q]),
            "psi_v2": float(r["psi_v2"]),
            "predictions": {
                "Arm2_NoRefFeasible_XGB": p_v1["Arm2_NoRefFeasible_XGB"],
                "Base_XGB_Auto": p_v2["Base_XGB_Auto"],
                "Base_SetTabM_Auto": p_v2["Base_SetTabM_Auto"],
                "V1_SparseAware_XGB": p_v1["SparseAware_XGB_Auto"],
                "V1_SparseAware_Ensemble": p_v1["SparseAware_Ensemble_Auto"],
                "V2_SparseAware_XGB": p_v2["V2_SparseAware_XGB"],
                "V2_SparseAware_Ensemble": p_v2["V2_SparseAware_Ensemble"],
            },
        })

    sz_unk = [r for r in sz_rows if not r["rule_known"]]
    cs_unk = [r for r in cs_rows if not r["rule_known"]]

    slices = {
        "SZ_All_2045g": sz_rows,
        "SZ_Unknown_1064g": sz_unk,
        "SZ_UltraSparse_lt005_156g": [r for r in sz_unk if r["k_eff"] < 0.05],
        "SZ_SemiSparse_005_020_230g": [r for r in sz_unk if 0.05 <= r["k_eff"] < 0.20],
        "SZ_AllSparse_lt020_386g": [r for r in sz_unk if r["k_eff"] < 0.20],
        "SZ_Dense_ge020_678g": [r for r in sz_unk if r["k_eff"] >= 0.20],
        "CS_All_3762g": cs_rows,
        "CS_Unknown_2188g": cs_unk,
        "CS_UltraSparse_lt005_25g": [r for r in cs_unk if r["k_eff"] < 0.05],
        "CS_AllSparse_lt020_46g": [r for r in cs_unk if r["k_eff"] < 0.20],
        "Pooled_SZ_CS_5807g": [*sz_rows, *cs_rows],
    }

    metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in ARMS} for sk, rl in slices.items()}

    boot = {}
    for sk in ("SZ_All_2045g", "SZ_Unknown_1064g", "SZ_AllSparse_lt020_386g", "SZ_SemiSparse_005_020_230g", "SZ_UltraSparse_lt005_156g", "CS_All_3762g", "CS_Unknown_2188g", "CS_UltraSparse_lt005_25g", "Pooled_SZ_CS_5807g"):
        rl = slices[sk]
        boot[sk] = {
            "V2_XGB_vs_Base_XGB": paired_spatial_bootstrap_10000(rl, "V2_SparseAware_XGB", "Base_XGB_Auto"),
            "V2_Ens_vs_Base_XGB": paired_spatial_bootstrap_10000(rl, "V2_SparseAware_Ensemble", "Base_XGB_Auto"),
            "V2_Ens_vs_V1_Ens": paired_spatial_bootstrap_10000(rl, "V2_SparseAware_Ensemble", "V1_SparseAware_Ensemble"),
            "V2_Ens_vs_Base_TabM": paired_spatial_bootstrap_10000(rl, "V2_SparseAware_Ensemble", "Base_SetTabM_Auto"),
        }

    # Check the concrete previously-harmed cases!
    watch_names = {
        "观禧花园", "大信花园", "富通天骏", "优品建筑", "中环花园", "和平大厦", "福景花园",
        "横岭一区", "海源城", "佳华沙湖广场", "大水坑", "紫匯花園", "观汇御景", "龙华公寓",
        "佳兆业天墅", "城发恒伟北城首府A区", "城发恒伟北城首府B区", "湘粮国际", "金霞小区",
    }
    case_recheck = []
    for r in [*sz_unk, *cs_unk]:
        if r["name"] in watch_names:
            jb = float(record_metrics_frac(r["predictions"]["Base_XGB_Auto"], r["gold"])[0])
            jv1 = float(record_metrics_frac(r["predictions"]["V1_SparseAware_Ensemble"], r["gold"])[0])
            jv2x = float(record_metrics_frac(r["predictions"]["V2_SparseAware_XGB"], r["gold"])[0])
            jv2e = float(record_metrics_frac(r["predictions"]["V2_SparseAware_Ensemble"], r["gold"])[0])
            case_recheck.append({
                "city": r["city_tag"],
                "district": r["district"],
                "name": r["name"],
                "psi_v2": r["psi_v2"],
                "Base_XGB": round(jb, 2),
                "V1_Ens": round(jv1, 2),
                "V2_XGB": round(jv2x, 2),
                "V2_Ens": round(jv2e, 2),
                "gold_names": [sch_name[s] for s in r["gold"]],
                "v2_ens_names": [sch_name[s] for s in r["predictions"]["V2_SparseAware_Ensemble"]],
            })

    ledger = {
        "schema": "sparse_ref_v2_sz_cs_ledger_v1",
        "scored_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_a": gate_a,
        "base_xgb_multithread_tie_diffs": base_xgb_diffs,
        "base_tabm_reload_diffs": base_tabm_diffs,
        "metrics": metrics,
        "paired_bootstrap_10000": boot,
        "case_recheck": case_recheck,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json_checked(verif_v2 / "sparse_ref_v2_sz_cs_ledger.json", ledger, verif_v2)

    print(f"\n[Audit] Gate-A PASSED | Base_SetTabM diffs={base_tabm_diffs} | Base_XGB hist-tie diffs={base_xgb_diffs}", flush=True)
    print("\n=== [SparseRef-V2 SHENZHEN (2,045g) & CHANGSHA (3,762g) SUMMARY] ===", flush=True)
    for sk, m_d in metrics.items():
        print(f"\n[{sk}] (groups={m_d['Base_XGB_Auto']['groups']}):", flush=True)
        for a in ARMS:
            v = m_d[a]
            print(f"  {a:26s}: J={v['jaccard_pct']:.2f}% | Ex={v['exact_pct']:.2f}% ({v['exact_full_groups']}g)", flush=True)

    print("\n=== [Key Paired Bootstrap (V2_Ens vs Base_XGB & V1_Ens)] ===", flush=True)
    for sk, bd in boot.items():
        b_base = bd["V2_Ens_vs_Base_XGB"]
        b_v1 = bd["V2_Ens_vs_V1_Ens"]
        print(
            f"  {sk:28s}: vs Base_XGB={b_base['delta_jaccard_pp']:+.2f}pp [{b_base['ci95_pp'][0]:+.2f},{b_base['ci95_pp'][1]:+.2f}] (+{b_base['improved_groups']}/-{b_base['harmed_groups']}) | "
            f"vs V1_Ens={b_v1['delta_jaccard_pp']:+.2f}pp (+{b_v1['improved_groups']}/-{b_v1['harmed_groups']})",
            flush=True,
        )

    print("\n=== [Watchlist Case Recheck] ===", flush=True)
    for c in case_recheck:
        print(f"  [{c['district']}] {c['name']:14s} (psi={c['psi_v2']:.2f}): Base={c['Base_XGB']:.2f} | V1={c['V1_Ens']:.2f} -> V2_XGB={c['V2_XGB']:.2f} / V2_Ens={c['V2_Ens']:.2f} | V2_pred={c['v2_ens_names']}", flush=True)


if __name__ == "__main__":
    main()
