"""Stage-2 Gate-A Auditor & Single-Shot `7,559g` 3-Arm Controlled Evaluator (`run_street_block_stage2.py`).

Verifies Gate-A anti-leakage, SHA-256 seals, per-fold 3-source supervision isolation, zero policy/empty
violations, and exact 0-mismatch identity between Arm 1 (`*_Frozen_Orig`) and the sealed historical baselines,
then evaluates the three controlled arms (`Frozen_Orig` vs `NoRoad_Joint` vs `StreetBlock_Joint`) across:
  - Full `7,559` scored residential groups (`Shenzhen 2,035g`, `Changsha 3,762g`, `Hangzhou 1,762g`)
  - Policy-unlocked `4,542` `Rule-Unknown` residential groups
  - All 12 individual districts
  - `10,000`-draw `1 km` spatial-block paired bootstrap 95% CIs + group Win/Loss/Tie counts.
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import sys
import time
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
    compute_aurc,
    paired_spatial_bootstrap_10000,
    write_json_checked,
)

DEFAULT_STUDY_DIR = ROOT / "outputs" / "street_block_joint_20261202"

STUDY_ARMS = [
    "Hybrid_Frozen_Orig",
    "Hybrid_NoRoad_Joint",
    "Hybrid_StreetBlock_Joint",
    "SASetTree_Frozen_Orig",
    "SASetTree_NoRoad_Joint",
    "SASetTree_StreetBlock_Joint",
    "SetTabM_Frozen_Orig",
    "SetTabM_NoRoad_Joint",
    "SetTabM_StreetBlock_Joint",
    "B0_PolicyOnly",
]

BOOTSTRAP_PAIRS = [
    # Primary Causal Question: Pure Road + Street-Block Extra Contribution (Arm 3 vs Arm 2)
    ("Hybrid_Road_vs_NoRoad", "Hybrid_StreetBlock_Joint", "Hybrid_NoRoad_Joint"),
    ("SASetTree_Road_vs_NoRoad", "SASetTree_StreetBlock_Joint", "SASetTree_NoRoad_Joint"),
    ("SetTabM_Road_vs_NoRoad", "SetTabM_StreetBlock_Joint", "SetTabM_NoRoad_Joint"),
    # End-to-End Gain over Frozen Original Model (Arm 3 vs Arm 1)
    ("Hybrid_StreetBlock_vs_FrozenOrig", "Hybrid_StreetBlock_Joint", "Hybrid_Frozen_Orig"),
    ("SASetTree_StreetBlock_vs_FrozenOrig", "SASetTree_StreetBlock_Joint", "SASetTree_Frozen_Orig"),
    ("SetTabM_StreetBlock_vs_FrozenOrig", "SetTabM_StreetBlock_Joint", "SetTabM_Frozen_Orig"),
    # Road-Free Spatial Joint Judgment Control vs Frozen Original (Arm 2 vs Arm 1)
    ("Hybrid_NoRoad_vs_FrozenOrig", "Hybrid_NoRoad_Joint", "Hybrid_Frozen_Orig"),
    ("SASetTree_NoRoad_vs_FrozenOrig", "SASetTree_NoRoad_Joint", "SASetTree_Frozen_Orig"),
    ("SetTabM_NoRoad_vs_FrozenOrig", "SetTabM_NoRoad_Joint", "SetTabM_Frozen_Orig"),
]


def audit_street_block_stage1(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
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
            if not fa.get("exact_frozen_replay_all_3_backbones", False):
                issues.append(f"Frozen replay identity flag false in {vid}/{target}")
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
        "schema": "street_block_joint_gate_a_audit_v1",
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
    write_json_checked(verif_dir / "gate_a_street_block_audit.json", rep, verif_dir)
    if not rep["passed"]:
        raise AssertionError(f"Gate-A FAILED: {issues}")
    return rep


def load_all_scored_rows(stage1_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    sz_rows = _load_sz_scored_rows(stage1_dir, include_confidences=False)
    cs_rows = _load_cs_scored_rows(stage1_dir, include_confidences=False)
    hz_rows, _ = _load_hz_scored_rows(stage1_dir, include_confidences=False)

    sz_map = {(str(r["district"]), str(r["site_id"])): r for r in read_json(stage1_dir / "predictions/predictions_shenzhen_pure_policy.json")["rows"]}
    cs_map = {(str(r["district"]), str(r["site_id"])): r for r in read_json(stage1_dir / "predictions/predictions_changsha_pure_policy.json")["rows"]}
    hz_map = {(str(r["district"]), str(r["site_id"])): r for r in read_json(stage1_dir / "predictions/predictions_hangzhou_pure_policy.json")["rows"]}

    conf_keys = (
        "ej_hybrid_orig", "ej_hybrid_noroad", "ej_hybrid_road",
        "ej_sasettree_orig", "ej_sasettree_noroad", "ej_sasettree_road",
        "ej_settabm_orig", "ej_settabm_noroad", "ej_settabm_road",
    )
    for r in sz_rows:
        pr = sz_map[(r["district"], r["site_id"])]
        for ck in conf_keys:
            r[ck] = float(pr[ck])
    for r in cs_rows:
        pr = cs_map[(r["district"], r["site_id"])]
        for ck in conf_keys:
            r[ck] = float(pr[ck])
    for r in hz_rows:
        pr = hz_map[(r["district"], r["gid"])]
        for ck in conf_keys:
            r[ck] = float(pr[ck])
    return sz_rows, cs_rows, hz_rows


def compute_group_win_loss(rows: list[dict], cand_arm: str, ctrl_arm: str) -> dict[str, int]:
    """Compute exact group-level Win / Loss / Tie / Changed counts between `cand_arm` and `ctrl_arm`."""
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

    t0 = time.monotonic()
    study_dir = args.study_dir.resolve()
    stage1_dir = study_dir / "stage1_blind"
    verif_dir = study_dir / "verification"

    gate_a = audit_street_block_stage1(stage1_dir, verif_dir)
    sz_rows, cs_rows, hz_rows = load_all_scored_rows(stage1_dir)
    pooled_rows = [*sz_rows, *cs_rows, *hz_rows]

    scopes = {"Shenzhen": sz_rows, "Changsha": cs_rows, "Hangzhou": hz_rows, "Pooled_7559g": pooled_rows}
    metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in scopes.items()}
    unk_scopes = {sk: [r for r in rl if not r["rule_known"]] for sk, rl in scopes.items()}
    unk_metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in unk_scopes.items()}

    macro_3c = {
        a: {
            "macro_jaccard_pct": round(sum(metrics[c][a]["jaccard_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
            "macro_exact_pct": round(sum(metrics[c][a]["exact_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
            "unk_macro_jaccard_pct": round(sum(unk_metrics[c][a]["jaccard_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
        }
        for a in STUDY_ARMS
    }

    by_district: dict[str, Any] = {}
    for cname, ds_list, rlist in (("Shenzhen", SZ_DS, sz_rows), ("Changsha", CS_DS, cs_rows), ("Hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            sub = [r for r in rlist if r["district"] == d]
            by_district[f"{cname}::{d}"] = {a: aggregate_groups_v13(sub, a) for a in STUDY_ARMS}

    paired_boot: dict[str, Any] = {}
    paired_boot_unk: dict[str, Any] = {}
    win_loss_all: dict[str, Any] = {}
    win_loss_unk: dict[str, Any] = {}

    for sk, rlist in scopes.items():
        paired_boot[sk] = {}
        paired_boot_unk[sk] = {}
        win_loss_all[sk] = {}
        win_loss_unk[sk] = {}
        u_list = unk_scopes[sk]
        for label_b, cand_a, ctrl_a in BOOTSTRAP_PAIRS:
            paired_boot[sk][label_b] = paired_spatial_bootstrap_10000(rlist, cand_a, ctrl_a)
            paired_boot_unk[sk][label_b] = paired_spatial_bootstrap_10000(u_list, cand_a, ctrl_a)
            win_loss_all[sk][label_b] = compute_group_win_loss(rlist, cand_a, ctrl_a)
            win_loss_unk[sk][label_b] = compute_group_win_loss(u_list, cand_a, ctrl_a)

    aurc = {
        "Hybrid_Frozen_Orig": compute_aurc(pooled_rows, "Hybrid_Frozen_Orig", "ej_hybrid_orig"),
        "Hybrid_NoRoad_Joint": compute_aurc(pooled_rows, "Hybrid_NoRoad_Joint", "ej_hybrid_noroad"),
        "Hybrid_StreetBlock_Joint": compute_aurc(pooled_rows, "Hybrid_StreetBlock_Joint", "ej_hybrid_road"),
        "SASetTree_Frozen_Orig": compute_aurc(pooled_rows, "SASetTree_Frozen_Orig", "ej_sasettree_orig"),
        "SASetTree_NoRoad_Joint": compute_aurc(pooled_rows, "SASetTree_NoRoad_Joint", "ej_sasettree_noroad"),
        "SASetTree_StreetBlock_Joint": compute_aurc(pooled_rows, "SASetTree_StreetBlock_Joint", "ej_sasettree_road"),
        "SetTabM_Frozen_Orig": compute_aurc(pooled_rows, "SetTabM_Frozen_Orig", "ej_settabm_orig"),
        "SetTabM_NoRoad_Joint": compute_aurc(pooled_rows, "SetTabM_NoRoad_Joint", "ej_settabm_noroad"),
        "SetTabM_StreetBlock_Joint": compute_aurc(pooled_rows, "SetTabM_StreetBlock_Joint", "ej_settabm_road"),
    }

    ledger = {
        "schema": "street_block_joint_7559g_master_ledger_v1",
        "scored_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "gate_a": gate_a,
        "metrics_by_scope": metrics,
        "rule_unknown_subset": unk_metrics,
        "macro_3city": macro_3c,
        "by_district": by_district,
        "paired_bootstrap_10000_all": paired_boot,
        "paired_bootstrap_10000_unknown": paired_boot_unk,
        "win_loss_all": win_loss_all,
        "win_loss_unknown": win_loss_unk,
        "selective_aurc_7559g": aurc,
    }
    write_json_checked(verif_dir / "street_block_7559g_ledger.json", ledger, verif_dir)

    print("\n=== [Gate-A PASSED] 3-Arm Controlled Results on 7,559g (All) & 4,542g (Rule-Unknown) ===", flush=True)
    for a in STUDY_ARMS[:-1]:
        p_all = metrics["Pooled_7559g"][a]
        p_unk = unk_metrics["Pooled_7559g"][a]
        m3 = macro_3c[a]
        print(
            f"  {a:<28s} | 7559g J={p_all['jaccard_pct']:6.2f}% (Ex={p_all['exact_pct']:6.2f}%, {p_all['exact_full_groups']}g) "
            f"| Unk 4542g J={p_unk['jaccard_pct']:6.2f}% | 3C-Macro={m3['macro_jaccard_pct']:6.2f}% "
            f"(SZ={metrics['Shenzhen'][a]['jaccard_pct']:5.2f} CS={metrics['Changsha'][a]['jaccard_pct']:5.2f} HZ={metrics['Hangzhou'][a]['jaccard_pct']:5.2f})",
            flush=True,
        )

    print("\n--- Key Paired 1km Block-Bootstrap Comparisons (Pooled 7,559g & Unknown 4,542g) ---", flush=True)
    for label_b, _, _ in BOOTSTRAP_PAIRS:
        ba = paired_boot["Pooled_7559g"][label_b]
        bu = paired_boot_unk["Pooled_7559g"][label_b]
        wla = win_loss_all["Pooled_7559g"][label_b]
        print(
            f"  {label_b:<36s} | All dJ={ba['delta_jaccard_pp']:+6.3f}pp [{ba['ci95_pp'][0]:+6.3f}, {ba['ci95_pp'][1]:+6.3f}] "
            f"(W/L={wla['wins']}/{wla['losses']}, net={wla['net_wins']:+d}, sig={ba['statistically_significant_95']}) "
            f"| Unk dJ={bu['delta_jaccard_pp']:+6.3f}pp [{bu['ci95_pp'][0]:+6.3f}, {bu['ci95_pp'][1]:+6.3f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
