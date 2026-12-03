"""Stage-2 Gate-A Auditor & Single-Shot `7,559g` Policy Road-Name Fix Evaluator (`run_policy_road_fix_stage2.py`).

Verifies Gate-A anti-leakage, SHA-256 seals, per-fold 3-source supervision isolation, zero policy/empty
violations, and exact `0 / 9,772` replay identity for BOTH `*_Frozen_Orig` AND `*_StreetBlock_R1`,
then evaluates the controlled arms across:
  - Full `7,559` scored residential groups (`Shenzhen 2,035g`, `Changsha 3,762g`, `Hangzhou 1,762g`)
  - `4,542` `Rule-Unknown` residential groups
  - All 12 individual districts + exact changed residential cases (especially Hangzhou conjoined road clauses).
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multisource_zoning.audit_guard import load_registry, read_json, sha256_file  # noqa: E402
from multisource_zoning.evaluator import (  # noqa: E402
    CS_DS,
    HZ_DS,
    SZ_DS,
    _load_cs_scored_rows,
    _load_hz_scored_rows,
    _load_sz_scored_rows,
    aggregate_groups_v13,
    paired_spatial_bootstrap_10000,
    write_json_checked,
)

DEFAULT_STUDY_DIR = ROOT / "outputs" / "policy_road_fix_20261202"

STUDY_ARMS = [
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
]

BOOTSTRAP_PAIRS = [
    # 1. Incremental Gain of Policy-Road Fix over R1 (`StreetBlock_Joint`)
    ("SA_PolicyRoadFix_vs_R1", "SASetTree_StreetBlock_PolicyRoadFix", "SASetTree_StreetBlock_R1"),
    ("SA_DivFix_vs_R1", "SASetTree_StreetBlock_DivFix", "SASetTree_StreetBlock_R1"),
    ("SA_ChainOnTopOfDivFix", "SASetTree_StreetBlock_PolicyRoadFix", "SASetTree_StreetBlock_DivFix"),
    ("HYB_PolicyRoadFix_vs_R1", "Hybrid_StreetBlock_PolicyRoadFix", "Hybrid_StreetBlock_R1"),
    ("HYB_DivFix_vs_R1", "Hybrid_StreetBlock_DivFix", "Hybrid_StreetBlock_R1"),
    # 2. Direct Isolated Parser Fix on Frozen_Orig (`RepairedChain` vs `OldChain` & `Frozen_Orig`)
    ("SA_RepairedChain_vs_OldChain", "SASetTree_Orig_RepairedChain", "SASetTree_Orig_OldChain"),
    ("SA_RepairedChain_vs_Orig", "SASetTree_Orig_RepairedChain", "SASetTree_Frozen_Orig"),
    ("HYB_RepairedChain_vs_OldChain", "Hybrid_Orig_RepairedChain", "Hybrid_Orig_OldChain"),
    ("HYB_RepairedChain_vs_Orig", "Hybrid_Orig_RepairedChain", "Hybrid_Frozen_Orig"),
    # 3. End-to-End Gain over Frozen_Orig
    ("SA_PolicyRoadFix_vs_Orig", "SASetTree_StreetBlock_PolicyRoadFix", "SASetTree_Frozen_Orig"),
    ("HYB_PolicyRoadFix_vs_Orig", "Hybrid_StreetBlock_PolicyRoadFix", "Hybrid_Frozen_Orig"),
]


def audit_stage1(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
    seal_path = stage1_dir / "seal_stage1.json"
    contract_path = stage1_dir / "contract.json"
    audit_path = stage1_dir / "opened_files_audit.json"

    seal = read_json(seal_path)
    opened = read_json(audit_path)
    registry = load_registry()

    issues: list[str] = []
    if sha256_file(contract_path) != seal["contract_sha256"]:
        issues.append("contract.json SHA-256 mismatch")
    if sha256_file(audit_path) != seal["opened_files_audit_sha256"]:
        issues.append("opened_files_audit.json SHA-256 mismatch")

    forbidden_tokens = (
        "/gold/", "\\gold\\", "/verification/", "\\verification\\",
        "polygons.json", "官方学区范围", "小区_学校gold", "complete_gold", ".geojson", "labels.csv",
    )
    for fp in opened["opened_files"]:
        low = fp.lower()
        if any(tok in low for tok in forbidden_tokens):
            issues.append(f"Forbidden path opened in Stage-1: {fp}")

    ckpts_verified = 0
    max_reload_err = 0.0
    reg_views = {v["view_id"]: v for v in registry["views"]}

    for v in seal["views"]:
        vid = v["view_id"]
        pf = stage1_dir / v["pred_file"]
        if sha256_file(pf) != v["pred_sha256"]:
            issues.append(f"Prediction SHA-256 mismatch: {pf}")
        pdoc = read_json(pf)
        max_reload_err = max(max_reload_err, float(pdoc["max_reload_err"]))
        expected_ds = set(reg_views[vid]["districts"])
        if set(pdoc["fold_audits"].keys()) != expected_ds:
            issues.append(f"Missing districts in {vid}")

        for target, fa in pdoc["fold_audits"].items():
            if not fa.get("zero_violations_all_arms", False):
                issues.append(f"Policy/empty violation flag false in {vid}/{target}")
            if not fa.get("exact_r1_and_orig_replay", False):
                issues.append(f"R1/Orig replay flag false in {vid}/{target}")
            sup_stems = {Path(p).stem for p in fa.get("supervision_reads", [])}
            if target in sup_stems or sup_stems != (expected_ds - {target}):
                issues.append(f"Source supervision isolation failure in {vid}/{target}: {sup_stems}")
            ckpts_verified += len(fa["set_tabm_ckpt_sha256"])

        for row in pdoc["rows"]:
            for arm_k in STUDY_ARMS:
                if not row["predictions"].get(arm_k):
                    issues.append(f"Empty/missing prediction at {vid} {row['district']}/{row['site_id']} ({arm_k})")

    if ckpts_verified != 36:
        issues.append(f"Expected 36 verified Set-TabM checkpoints, got {ckpts_verified}")
    if max_reload_err > 0.0:
        issues.append(f"Non-zero Set-TabM reload error: {max_reload_err}")

    rep = {
        "schema": "policy_road_fix_gate_a_audit_v1",
        "audited_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(issues) == 0,
        "issues": issues,
        "stage1_seal_sha256": sha256_file(seal_path),
        "contract_sha256": seal["contract_sha256"],
        "opened_files_checked": len(opened["opened_files"]),
        "checkpoints_verified": ckpts_verified,
        "max_reload_err": max_reload_err,
        "per_fold_source_supervision_isolation": len(issues) == 0,
        "zero_policy_and_empty_violations": len(issues) == 0,
        "stage1_elapsed_sec": seal["elapsed_sec"],
    }
    verif_dir.mkdir(parents=True, exist_ok=True)
    write_json_checked(verif_dir / "gate_a_policy_road_fix_audit.json", rep, verif_dir)
    if not rep["passed"]:
        raise AssertionError(f"Gate-A FAILED: {issues}")
    return rep


def compute_group_win_loss(rows: list[dict], cand_arm: str, ctrl_arm: str) -> dict[str, int]:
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    args = ap.parse_args()

    study_dir = args.study_dir.resolve()
    stage1_dir = study_dir / "stage1_blind"
    verif_dir = study_dir / "verification"

    gate_a = audit_stage1(stage1_dir, verif_dir)
    print(f"[Gate-A PASSED] {gate_a['opened_files_checked']} files checked, 0 violations, max_reload_err={gate_a['max_reload_err']}", flush=True)

    sz_rows = _load_sz_scored_rows(stage1_dir, include_confidences=False)
    cs_rows = _load_cs_scored_rows(stage1_dir, include_confidences=False)
    hz_rows, _ = _load_hz_scored_rows(stage1_dir, include_confidences=False)
    all_rows = sz_rows + cs_rows + hz_rows
    unk_rows = [r for r in all_rows if not r["rule_known"]]

    metrics_7559 = {a: aggregate_groups_v13(all_rows, a) for a in STUDY_ARMS}
    metrics_unk = {a: aggregate_groups_v13(unk_rows, a) for a in STUDY_ARMS}
    metrics_city = {
        "shenzhen": {a: aggregate_groups_v13(sz_rows, a) for a in STUDY_ARMS},
        "changsha": {a: aggregate_groups_v13(cs_rows, a) for a in STUDY_ARMS},
        "hangzhou": {a: aggregate_groups_v13(hz_rows, a) for a in STUDY_ARMS},
    }
    hz_unk_rows = [r for r in hz_rows if not r["rule_known"]]
    metrics_hz_unk = {a: aggregate_groups_v13(hz_unk_rows, a) for a in STUDY_ARMS}

    by_district: dict[str, dict[str, Any]] = {}
    for city_tag, ds_list, c_rows in (("shenzhen", SZ_DS, sz_rows), ("changsha", CS_DS, cs_rows), ("hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            d_sub = [r for r in c_rows if r["district"] == d]
            by_district[f"{city_tag}/{d}"] = {a: aggregate_groups_v13(d_sub, a) for a in STUDY_ARMS}

    paired_7559: dict[str, Any] = {}
    paired_unk: dict[str, Any] = {}
    paired_hz: dict[str, Any] = {}
    for label, cand, ctrl in BOOTSTRAP_PAIRS:
        b_all = paired_spatial_bootstrap_10000(all_rows, cand, ctrl)
        b_all["win_loss"] = compute_group_win_loss(all_rows, cand, ctrl)
        paired_7559[label] = b_all

        b_unk = paired_spatial_bootstrap_10000(unk_rows, cand, ctrl)
        b_unk["win_loss"] = compute_group_win_loss(unk_rows, cand, ctrl)
        paired_unk[label] = b_unk

        b_hz = paired_spatial_bootstrap_10000(hz_rows, cand, ctrl)
        b_hz["win_loss"] = compute_group_win_loss(hz_rows, cand, ctrl)
        paired_hz[label] = b_hz

    # Record concrete changed residential cases (`PolicyRoadFix` vs `R1` and `RepairedChain` vs `Orig`)
    import csv
    site_names = {(r["city"], r["district"], r["site_id"]): r["name"] for r in csv.DictReader((ROOT / "data/tabular_catalog/sites.csv").open(encoding="utf-8-sig"))}
    school_names = {(r["district"], r["school_id"]): r["name"] for r in csv.DictReader((ROOT / "data/tabular_catalog/schools.csv").open(encoding="utf-8-sig"))}
    # Also load Hangzhou raw site & school names
    for d in HZ_DS:
        for r in read_json(ROOT / f"data/hangzhou/raw/{d}/sites.json"):
            site_names[("hangzhou", d, str(r["site_id"]))] = str(r["name"])
        for r in read_json(ROOT / f"data/hangzhou/raw/{d}/schools.json"):
            school_names[(d, str(r["school_id"]))] = str(r["school_name"])

    def _snames(d: str, sids: list[str]) -> list[str]:
        return [school_names.get((d, s), s) for s in sids]

    changed_cases = []
    for r in all_rows:
        p = r["predictions"]
        if (
            set(p["SASetTree_StreetBlock_PolicyRoadFix"]) != set(p["SASetTree_StreetBlock_R1"])
            or set(p["SASetTree_Orig_RepairedChain"]) != set(p["SASetTree_Frozen_Orig"])
            or set(p["Hybrid_StreetBlock_PolicyRoadFix"]) != set(p["Hybrid_StreetBlock_R1"])
        ):
            sid_key = r.get("gid", r.get("site_id", ""))
            ys = set(r["gold"])
            def _j(arm_k: str) -> float:
                ps = set(p[arm_k])
                return round(len(ps & ys) / len(ps | ys), 4) if (ps or ys) else 1.0
            changed_cases.append({
                "city": r["city_tag"],
                "district": r["district"],
                "site_id": sid_key,
                "site_name": site_names.get((r["city_tag"], r["district"], str(sid_key)), str(sid_key)),
                "group": r["group"],
                "rule_known": bool(r["rule_known"]),
                "gold": _snames(r["district"], r["gold"]),
                "SA_Orig": _snames(r["district"], p["SASetTree_Frozen_Orig"]),
                "SA_RepairedChain": _snames(r["district"], p["SASetTree_Orig_RepairedChain"]),
                "SA_R1": _snames(r["district"], p["SASetTree_StreetBlock_R1"]),
                "SA_DivFix": _snames(r["district"], p["SASetTree_StreetBlock_DivFix"]),
                "SA_PolicyRoadFix": _snames(r["district"], p["SASetTree_StreetBlock_PolicyRoadFix"]),
                "jaccard": {
                    "SA_Orig": _j("SASetTree_Frozen_Orig"),
                    "SA_RepairedChain": _j("SASetTree_Orig_RepairedChain"),
                    "SA_R1": _j("SASetTree_StreetBlock_R1"),
                    "SA_DivFix": _j("SASetTree_StreetBlock_DivFix"),
                    "SA_PolicyRoadFix": _j("SASetTree_StreetBlock_PolicyRoadFix"),
                    "HYB_R1": _j("Hybrid_StreetBlock_R1"),
                    "HYB_PolicyRoadFix": _j("Hybrid_StreetBlock_PolicyRoadFix"),
                },
            })

    ledger = {
        "schema": "policy_road_fix_7559g_ledger_v1",
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_a": gate_a,
        "pooled_7559g": metrics_7559,
        "unknown_4542g": metrics_unk,
        "by_city": metrics_city,
        "hangzhou_unknown": metrics_hz_unk,
        "by_district": by_district,
        "paired_7559g": paired_7559,
        "paired_unknown_4542g": paired_unk,
        "paired_hangzhou_1762g": paired_hz,
        "changed_scored_cases_count": len(changed_cases),
    }
    write_json_checked(verif_dir / "policy_road_fix_7559g_ledger.json", ledger, verif_dir)
    write_json_checked(verif_dir / "changed_scored_cases.json", changed_cases, verif_dir)

    print("\n=== Pooled 7,559g & Unknown 4,542g Summary ===")
    for a in STUDY_ARMS:
        if a == "B0_PolicyOnly":
            continue
        m_all = metrics_7559[a]
        m_unk = metrics_unk[a]
        m_hz = metrics_city["hangzhou"][a]
        print(
            f"  {a:<38} | 7559g J={m_all['jaccard_pct']:.2f}% (Exact={m_all['exact_full_groups']}) "
            f"| Unk J={m_unk['jaccard_pct']:.2f}% | HZ J={m_hz['jaccard_pct']:.2f}%",
            flush=True,
        )

    print("\n=== Key Paired Comparisons (7,559g & Hangzhou 1,762g) ===")
    for label, _, _ in BOOTSTRAP_PAIRS:
        p_all = paired_7559[label]
        wl_all = p_all["win_loss"]
        p_hz = paired_hz[label]
        wl_hz = p_hz["win_loss"]
        print(
            f"  {label:<28} | 7559g: {p_all['delta_jaccard_pp']:+.4f} pp {p_all['ci95_pp']} "
            f"({wl_all['wins']}W/{wl_all['losses']}L, sig={p_all['statistically_significant_95']}) "
            f"| HZ: {p_hz['delta_jaccard_pp']:+.4f} pp ({wl_hz['wins']}W/{wl_hz['losses']}L)",
            flush=True,
        )


if __name__ == "__main__":
    main()
