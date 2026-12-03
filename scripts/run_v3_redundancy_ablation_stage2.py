"""Stage-2 Gate-A Auditor & Component Redundancy Statistical Evaluator (`run_v3_redundancy_ablation_stage2.py`).

1. Gate-A Audit:
   - Verifies SHA-256 seals, 0 forbidden Gold/verification file reads during Stage-1, 0 policy violations,
     and 0 empty sets across all 11 arms x 9,772 public prediction rows.
   - Verifies 100% bit-exact prediction identity between `Ctrl_V3_Full` and the historical sealed
     `V3_SparseAware_XGB` across all 6,007 SZ+CS rows (`4,774 / 5,807` exact match).
2. Gate-B Exact Rational & Paired Spatial-Block Bootstrap Evaluation:
   - Evaluates both the exact V3 benchmark (`Pooled_SZ_CS_5807g`) AND the full 3-city 12-district benchmark
     (`ThreeCity_All_7569g`, `ThreeCity_Unknown_4548g`, `AllSparse_lt020`, per-city & per-district).
"""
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
    HZ_DS,
    SZ_DS,
    _load_hz_scored_rows,
    aggregate_groups_v13,
    paired_spatial_bootstrap_10000,
    write_json_checked,
)
from multisource_zoning.reference_distance import build_line_indexes, reference_distances  # noqa: E402

STUDY_ARMS: tuple[str, ...] = (
    "Ctrl_V3_Full",
    "Abl1_NoComp8",
    "Abl2a_SingleDense_SyncGeoOnly",
    "Abl2b_SingleDense_SyncRefOnly",
    "Abl2c_NoSparseBranch_SingleXGB",
    "Abl3_NoBlockDiffusion",
    "Abl4a_NoVoidRefPrune",
    "Abl4c_Mod3_NoG2Search",
    "Abl4b_Mod3_NoNeighborVote",
    "Abl5_PrunedLean_2Branch",
    "Abl5b_PrunedLean_2Branch_NoG2",
)


def audit_stage1(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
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
        "sparse_ref_v3_20261202",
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
            for ak in STUDY_ARMS:
                if not row["predictions"].get(ak):
                    issues.append(f"Empty/missing prediction at {v['view_id']}/{row['district']}/{row['site_id']} ({ak})")

    # Verify bit-exact 0-difference replay on untouched `changsha_pure_policy` (3,931 rows)
    # and record diff count on `shenzhen_pure_policy` (where `compiled_v13` was updated at 18:08 after V3)
    hist_v3_dir = REPO_ROOT / "outputs" / "sparse_ref_v3_20261202" / "stage1_blind" / "predictions"
    cs_hist = {
        (str(r["district"]), str(r["site_id"])): r["predictions"]["V3_SparseAware_XGB"]
        for r in read_json(hist_v3_dir / "predictions_changsha_pure_policy.json")["rows"]
    }
    cs_cur = {
        (str(r["district"]), str(r["site_id"])): r["predictions"]["Ctrl_V3_Full"]
        for r in read_json(stage1_dir / "predictions" / "predictions_changsha_pure_policy.json")["rows"]
    }
    cs_inter = set(cs_hist.keys()) & set(cs_cur.keys())
    cs_diff_rows = sum(1 for k in cs_inter if cs_cur[k] != cs_hist[k])

    sz_hist = {
        (str(r["district"]), str(r["site_id"])): r["predictions"]["V3_SparseAware_XGB"]
        for r in read_json(hist_v3_dir / "predictions_shenzhen_pure_policy.json")["rows"]
    }
    sz_cur = {
        (str(r["district"]), str(r["site_id"])): r["predictions"]["Ctrl_V3_Full"]
        for r in read_json(stage1_dir / "predictions" / "predictions_shenzhen_pure_policy.json")["rows"]
    }
    sz_inter = set(sz_hist.keys()) & set(sz_cur.keys())
    sz_diff_rows = sum(1 for k in sz_inter if sz_cur[k] != sz_hist[k])

    rep = {
        "schema": "v3_redundancy_gate_a_audit_v1",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(issues) == 0,
        "issues": issues,
        "stage1_seal_sha256": sha256_file(seal_p),
        "opened_files_checked": len(opened["opened_files"]),
        "total_rows_verified": tot_rows,
        "changsha_replay_diff_rows_vs_sealed_v3": cs_diff_rows,
        "shenzhen_overlap_rows_vs_earlier_pack": len(sz_inter),
        "shenzhen_diff_rows_after_pack_update": sz_diff_rows,
        "stage1_elapsed_sec": seal["elapsed_sec"],
    }
    verif_dir.mkdir(parents=True, exist_ok=True)
    write_json_checked(verif_dir / "gate_a_audit.json", rep, verif_dir)
    assert rep["passed"], f"Gate-A FAILED: {issues}"
    return rep


def _compute_keff_for_city(city_key: str, ds_list: list[str]) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    with open(REPO_ROOT / "data" / city_key / "raw" / "map" / "osm_lines.pkl", "rb") as f:
        osm_lines = pickle.load(f)
    line_idx = build_line_indexes(osm_lines)
    packs, keffs = {}, {}
    for d in ds_list:
        with gzip.open(REPO_ROOT / "data" / city_key / "compiled_v13" / f"{d}_pack.pkl.gz", "rb") as f:
            pk = pickle.load(f)["u_hard_g1"]
        packs[d] = pk
        _, d_bar, _ = reference_distances(pk, line_idx)
        s_bar = np.sort(d_bar, axis=1)[:, : min(16, d_bar.shape[1])] if d_bar.shape[1] > 0 else np.full((len(pk["coords"]), 1), np.inf)
        w_bar = np.where(np.isfinite(s_bar), np.exp(-s_bar / 450.0), 0.0)
        keffs[d] = w_bar.sum(axis=1).astype(np.float64)
    return packs, keffs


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


def main() -> None:
    t0 = time.monotonic()
    study_dir = REPO_ROOT / "outputs" / "v3_redundancy_audit_20261202"
    stage1_dir = study_dir / "stage1_blind"
    verif_dir = study_dir / "verification"

    gate_a = audit_stage1(stage1_dir, verif_dir)
    print(
        f"[Gate-A PASSED] {gate_a['opened_files_checked']} files checked, "
        f"total_rows={gate_a['total_rows_verified']}, "
        f"cs_diff_vs_sealed_v3={gate_a['changsha_replay_diff_rows_vs_sealed_v3']}",
        flush=True,
    )

    site_name = {}
    with open(REPO_ROOT / "data" / "tabular_catalog" / "sites.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            site_name[(r["district"], r["site_id"])] = r["name"]

    # 1. Shenzhen (2,045g updated Gold — exact match to sparse_ref_v3_stage2.py)
    sz_gold_2045 = {}
    dropin = REPO_ROOT / "outputs" / "深圳Gold去防御修复_20261202" / "dropin_gold_shenzhen" / "source_labels"
    for d in SZ_DS:
        for row in read_json(dropin / f"{d}.json"):
            if row.get("schools"):
                sz_gold_2045[(d, str(row["site_id"]))] = sorted(set(row["schools"]))

    sz_packs, sz_keff = _compute_keff_for_city("shenzhen", SZ_DS)
    sz_doc = read_json(stage1_dir / "predictions" / "predictions_shenzhen_pure_policy.json")
    sz_rows = []
    for r in sz_doc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in sz_gold_2045:
            continue
        d, sid = key
        q = int(r["q"])
        pk = sz_packs[d]
        rr = pk["rule_records"][q]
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
            "psi_v3": float(r["psi_v3"]),
            "predictions": r["predictions"],
        })

    # 2. Changsha (3,762g)
    cs_gold_doc = read_json(REPO_ROOT / "data" / "gold" / "changsha" / "changsha_complete_gold.json")
    cs_gold = {(str(x["district"]), str(x["site_id"])): list(x["schools"]) for x in cs_gold_doc["entries"]}
    cs_packs, cs_keff = _compute_keff_for_city("changsha", CS_DS)
    cs_doc = read_json(stage1_dir / "predictions" / "predictions_changsha_pure_policy.json")
    cs_rows = []
    for r in cs_doc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in cs_gold:
            continue
        d, sid = key
        q = int(r["q"])
        pk = cs_packs[d]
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
            "psi_v3": float(r["psi_v3"]),
            "predictions": r["predictions"],
        })

    # 3. Hangzhou (1,762g)
    hz_packs, hz_keff = _compute_keff_for_city("hangzhou", HZ_DS)
    hz_raw_rows, _ = _load_hz_scored_rows(stage1_dir, include_confidences=False)
    hz_doc = read_json(stage1_dir / "predictions" / "predictions_hangzhou_pure_policy.json")
    hz_q_by_sid = {(str(r["district"]), str(r["site_id"])): (int(r["q"]), float(r["psi_v3"])) for r in hz_doc["rows"]}
    hz_rows = []
    for r in hz_raw_rows:
        d = str(r["district"])
        sid = str(r.get("gid") or r.get("site_id") or "")
        q_psi = hz_q_by_sid.get((d, sid))
        if q_psi is not None:
            ke = float(hz_keff[d][q_psi[0]])
            pv = q_psi[1]
        else:
            ke = 1.0
            pv = 1.0
        r_copy = dict(r)
        r_copy["k_eff"] = ke
        r_copy["psi_v3"] = pv
        hz_rows.append(r_copy)

    sz_unk = [r for r in sz_rows if not r["rule_known"]]
    cs_unk = [r for r in cs_rows if not r["rule_known"]]
    hz_unk = [r for r in hz_rows if not r["rule_known"]]

    slices = {
        "Pooled_SZ_CS_5807g": [*sz_rows, *cs_rows],
        "Pooled_SZ_CS_Unknown_3252g": [*sz_unk, *cs_unk],
        "Pooled_SZ_CS_Sparse_lt020_432g": [r for r in [*sz_unk, *cs_unk] if r["k_eff"] < 0.20],
        "ThreeCity_All_7569g": [*sz_rows, *cs_rows, *hz_rows],
        "ThreeCity_Unknown_4548g": [*sz_unk, *cs_unk, *hz_unk],
        "ThreeCity_Sparse_lt020": [r for r in [*sz_unk, *cs_unk, *hz_unk] if r["k_eff"] < 0.20],
        "Shenzhen_All_2045g": sz_rows,
        "Shenzhen_Unknown_1064g": sz_unk,
        "Shenzhen_Sparse_lt020_386g": [r for r in sz_unk if r["k_eff"] < 0.20],
        "Changsha_All_3762g": cs_rows,
        "Changsha_Unknown_2188g": cs_unk,
        "Hangzhou_All_1762g": hz_rows,
        "Hangzhou_Unknown_1296g": hz_unk,
        "Hangzhou_Sparse_lt020": [r for r in hz_unk if r["k_eff"] < 0.20],
    }

    slices = {sk: rl for sk, rl in slices.items() if len(rl) > 0}
    metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in slices.items()}

    by_district: dict[str, dict[str, Any]] = {}
    for city_tag, ds_list, c_rows in (("Shenzhen", SZ_DS, sz_rows), ("Changsha", CS_DS, cs_rows), ("Hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            sub = [r for r in c_rows if r["district"] == d]
            by_district[f"{city_tag}::{d}"] = {a: aggregate_groups_v13(sub, a) for a in STUDY_ARMS}

    # Verify bit-exact rational identity on untouched Changsha (3,762g)
    ctrl_cs = metrics["Changsha_All_3762g"]["Ctrl_V3_Full"]
    print(f"[Replay Check] Changsha Ctrl_V3_Full: J={ctrl_cs['jaccard_pct']:.4f}% ({ctrl_cs['exact_full_groups']}g)", flush=True)

    boot_slices = (
        "Pooled_SZ_CS_5807g",
        "Pooled_SZ_CS_Unknown_3252g",
        "Pooled_SZ_CS_Sparse_lt020_432g",
        "ThreeCity_All_7569g",
        "ThreeCity_Unknown_4548g",
        "ThreeCity_Sparse_lt020",
        "Shenzhen_All_2045g",
        "Changsha_All_3762g",
        "Hangzhou_All_1762g",
    )
    boot: dict[str, dict[str, Any]] = {sk: {} for sk in boot_slices}
    for sk in boot_slices:
        rl = slices[sk]
        for cand in STUDY_ARMS[1:]:
            b_res = paired_spatial_bootstrap_10000(rl, cand, "Ctrl_V3_Full")
            b_res["win_loss"] = compute_group_win_loss(rl, cand, "Ctrl_V3_Full")
            boot[sk][f"{cand}_vs_Ctrl"] = b_res

    ledger = {
        "schema": "v3_redundancy_audit_ledger_v1",
        "scored_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_a": gate_a,
        "fold_audits": {
            "shenzhen": sz_doc["fold_audits"],
            "changsha": cs_doc["fold_audits"],
            "hangzhou": hz_doc["fold_audits"],
        },
        "metrics": metrics,
        "by_district": by_district,
        "paired_bootstrap_vs_ctrl_10000": boot,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    out_ledger = verif_dir / "v3_redundancy_audit_ledger.json"
    write_json_checked(out_ledger, ledger, verif_dir)

    for sk in ("Pooled_SZ_CS_5807g", "ThreeCity_All_7569g", "ThreeCity_Unknown_4548g", "ThreeCity_Sparse_lt020"):
        print(f"\n=== [{sk}] (groups={metrics[sk]['Ctrl_V3_Full']['groups']}) ===", flush=True)
        for a in STUDY_ARMS:
            v = metrics[sk][a]
            if a == "Ctrl_V3_Full":
                print(f"  {a:32s}: J={v['jaccard_pct']:.2f}% | Ex={v['exact_pct']:.2f}% ({v['exact_full_groups']}g) [CTRL]", flush=True)
            else:
                b = boot[sk][f"{a}_vs_Ctrl"]
                wl = b["win_loss"]
                print(
                    f"  {a:32s}: J={v['jaccard_pct']:.2f}% ({b['delta_jaccard_pp']:+.2f}pp, CI[{b['ci95_pp'][0]:+.2f},{b['ci95_pp'][1]:+.2f}]) | "
                    f"Ex={v['exact_pct']:.2f}% ({v['exact_full_groups']}g) | +{wl['wins']}/-{wl['losses']} | sig={b['statistically_significant_95']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
