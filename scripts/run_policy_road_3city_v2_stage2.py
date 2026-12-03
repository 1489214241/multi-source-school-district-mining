"""Stage-2 Gate-A Auditor & Single-Shot `7,569g` Unified 3-City Policy Road V2 Evaluator.

Verifies Gate-A anti-leakage, SHA-256 seals, per-fold 3-source supervision isolation, zero policy/empty
violations, and exact `0 / 9,772` replay identity for `*_Frozen_Orig`, `*_StreetBlock_R1`, AND `*_Orig_V1Chain`,
then evaluates all arms across:
  - Full `7,569` scored residential groups (`Shenzhen 2,045g`, `Changsha 3,762g`, `Hangzhou 1,762g`)
  - `4,548` `Rule-Unknown` residential groups
  - Per-city paired `10,000`-draw `1 km` spatial-block bootstrap (`Shenzhen`, `Changsha`, `Hangzhou`)
  - Per-city road-box interior audit (`rule_known` rate & `R1` baseline accuracy inside the `64` active road boxes).
"""
from __future__ import annotations

import argparse
import collections
import csv
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import sys
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon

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
from multisource_zoning.v13_data import load_compiled_city_view  # noqa: E402

DEFAULT_STUDY_DIR = ROOT / "outputs" / "policy_road_3city_v2_20261202"

STUDY_ARMS = [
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
]

BOOTSTRAP_PAIRS = [
    ("SA_R1_V2Chain_vs_R1", "SASetTree_StreetBlock_R1_V2Chain", "SASetTree_StreetBlock_R1"),
    ("SA_DivFix_V2Chain_vs_R1", "SASetTree_StreetBlock_DivFix_V2Chain", "SASetTree_StreetBlock_R1"),
    ("HYB_R1_V2Chain_vs_R1", "Hybrid_StreetBlock_R1_V2Chain", "Hybrid_StreetBlock_R1"),
    ("HYB_DivFix_V2Chain_vs_R1", "Hybrid_StreetBlock_DivFix_V2Chain", "Hybrid_StreetBlock_R1"),
    ("SA_V2Chain_vs_V1Chain_on_Orig", "SASetTree_Orig_V2Chain", "SASetTree_Orig_V1Chain"),
    ("SA_V2Chain_vs_OldChain_on_Orig", "SASetTree_Orig_V2Chain", "SASetTree_Orig_OldChain"),
    ("HYB_V2Chain_vs_V1Chain_on_Orig", "Hybrid_Orig_V2Chain", "Hybrid_Orig_V1Chain"),
    ("HYB_V2Chain_vs_OldChain_on_Orig", "Hybrid_Orig_V2Chain", "Hybrid_Orig_OldChain"),
    ("SA_R1_V2Chain_vs_Orig", "SASetTree_StreetBlock_R1_V2Chain", "SASetTree_Frozen_Orig"),
    ("HYB_R1_V2Chain_vs_Orig", "Hybrid_StreetBlock_R1_V2Chain", "Hybrid_Frozen_Orig"),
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
            if not fa.get("exact_r1_orig_v1_replay", False):
                issues.append(f"R1/Orig/V1 replay flag false in {vid}/{target}")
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
        "schema": "policy_road_3city_v2_gate_a_audit_v1",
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
    write_json_checked(verif_dir / "gate_a_policy_road_3city_v2_audit.json", rep, verif_dir)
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


def compute_city_box_interior_audit(
    all_rows: list[dict[str, Any]],
    pub_geom_doc: dict[str, Any],
) -> dict[str, Any]:
    """Quantify why road-box coverage converts differently across Shenzhen, Changsha, and Hangzhou."""
    registry = load_registry()
    coord_lookup: dict[tuple[str, str, str], np.ndarray] = {}
    for vcfg in registry["views"]:
        city = str(vcfg["city_key"])
        comp = load_compiled_city_view(vcfg, registry)
        for d in vcfg["districts"]:
            pk = comp["u_hard_g1"][d]
            for sid, xy in zip(pk["site_ids"], pk["coords"]):
                coord_lookup[(city, d, str(sid))] = np.asarray(xy, dtype=np.float64)

    out: dict[str, Any] = {}
    for city_key in ("shenzhen", "changsha", "hangzhou"):
        c_rows = [r for r in all_rows if str(r["city_tag"]).lower() == city_key]
        polys_by_d: dict[str, list[Polygon]] = collections.defaultdict(list)
        active_schools: set[tuple[str, str]] = set()
        for rec in pub_geom_doc["accepted_by_city"][city_key]:
            if rec.get("campus_inside") and rec.get("general_regional_scope"):
                polys_by_d[rec["district"]].append(Polygon(rec["boundary_xy"]))
                active_schools.add((rec["district"], rec["school_id"]))

        union_by_d = {d: shapely.union_all(ps) for d, ps in polys_by_d.items() if ps}
        in_box_rows = []
        for r in c_rows:
            d = r["district"]
            if d not in union_by_d:
                continue
            sid_key = str(r.get("gid", r.get("site_id", "")))
            xy = coord_lookup.get((city_key, d, sid_key))
            if xy is not None and shapely.covers(union_by_d[d], shapely.Point(xy)):
                in_box_rows.append(r)

        in_box_unk = [r for r in in_box_rows if not r["rule_known"]]
        r1_exact_on_unk = sum(
            set(r["predictions"]["SASetTree_StreetBlock_R1"]) == set(r["gold"]) for r in in_box_unk
        )
        v2_exact_on_unk = sum(
            set(r["predictions"]["SASetTree_StreetBlock_R1_V2Chain"]) == set(r["gold"]) for r in in_box_unk
        )
        out[city_key] = {
            "active_compiled_schools": len(active_schools),
            "total_scored_rows_in_city": len(c_rows),
            "scored_rows_inside_boxes": len(in_box_rows),
            "rule_known_inside_boxes": len(in_box_rows) - len(in_box_unk),
            "rule_known_rate_inside_boxes_pct": round(
                100.0 * (len(in_box_rows) - len(in_box_unk)) / max(len(in_box_rows), 1), 2
            ),
            "rule_unknown_inside_boxes": len(in_box_unk),
            "sa_r1_already_exact_on_box_unknown": r1_exact_on_unk,
            "sa_r1_already_exact_pct": round(100.0 * r1_exact_on_unk / max(len(in_box_unk), 1), 2),
            "sa_r1_v2chain_exact_on_box_unknown": v2_exact_on_unk,
            "sa_r1_v2chain_exact_pct": round(100.0 * v2_exact_on_unk / max(len(in_box_unk), 1), 2),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    args = ap.parse_args()

    study_dir = args.study_dir.resolve()
    stage1_dir = study_dir / "stage1_blind"
    verif_dir = study_dir / "verification"
    pub_geom_doc = read_json(study_dir / "public_geometry" / "policy_road_audit.json")

    gate_a = audit_stage1(stage1_dir, verif_dir)
    print(f"[Gate-A PASSED] {gate_a['opened_files_checked']} files checked, 0 violations, max_reload_err={gate_a['max_reload_err']}", flush=True)

    sz_rows = _load_sz_scored_rows(stage1_dir, include_confidences=False)
    cs_rows = _load_cs_scored_rows(stage1_dir, include_confidences=False)
    hz_rows, _ = _load_hz_scored_rows(stage1_dir, include_confidences=False)
    all_rows = sz_rows + cs_rows + hz_rows
    unk_rows = [r for r in all_rows if not r["rule_known"]]

    metrics_all = {a: aggregate_groups_v13(all_rows, a) for a in STUDY_ARMS}
    metrics_unk = {a: aggregate_groups_v13(unk_rows, a) for a in STUDY_ARMS}
    metrics_city = {
        "shenzhen": {a: aggregate_groups_v13(sz_rows, a) for a in STUDY_ARMS},
        "changsha": {a: aggregate_groups_v13(cs_rows, a) for a in STUDY_ARMS},
        "hangzhou": {a: aggregate_groups_v13(hz_rows, a) for a in STUDY_ARMS},
    }
    metrics_city_unk = {
        "shenzhen": {a: aggregate_groups_v13([r for r in sz_rows if not r["rule_known"]], a) for a in STUDY_ARMS},
        "changsha": {a: aggregate_groups_v13([r for r in cs_rows if not r["rule_known"]], a) for a in STUDY_ARMS},
        "hangzhou": {a: aggregate_groups_v13([r for r in hz_rows if not r["rule_known"]], a) for a in STUDY_ARMS},
    }

    by_district: dict[str, dict[str, Any]] = {}
    for city_tag, ds_list, c_rows in (("shenzhen", SZ_DS, sz_rows), ("changsha", CS_DS, cs_rows), ("hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            d_sub = [r for r in c_rows if r["district"] == d]
            by_district[f"{city_tag}/{d}"] = {a: aggregate_groups_v13(d_sub, a) for a in STUDY_ARMS}

    paired_all: dict[str, Any] = {}
    paired_unk: dict[str, Any] = {}
    paired_by_city: dict[str, dict[str, Any]] = {"shenzhen": {}, "changsha": {}, "hangzhou": {}}
    for label, cand, ctrl in BOOTSTRAP_PAIRS:
        b_all = paired_spatial_bootstrap_10000(all_rows, cand, ctrl)
        b_all["win_loss"] = compute_group_win_loss(all_rows, cand, ctrl)
        paired_all[label] = b_all

        b_unk = paired_spatial_bootstrap_10000(unk_rows, cand, ctrl)
        b_unk["win_loss"] = compute_group_win_loss(unk_rows, cand, ctrl)
        paired_unk[label] = b_unk

        for c_name, c_sub in (("shenzhen", sz_rows), ("changsha", cs_rows), ("hangzhou", hz_rows)):
            b_c = paired_spatial_bootstrap_10000(c_sub, cand, ctrl)
            b_c["win_loss"] = compute_group_win_loss(c_sub, cand, ctrl)
            paired_by_city[c_name][label] = b_c

    box_interior_audit = compute_city_box_interior_audit(all_rows, pub_geom_doc)

    site_names = {(r["city"].lower(), r["district"], r["site_id"]): r["name"] for r in csv.DictReader((ROOT / "data/tabular_catalog/sites.csv").open(encoding="utf-8-sig"))}
    school_names = {(r["district"], r["school_id"]): r["name"] for r in csv.DictReader((ROOT / "data/tabular_catalog/schools.csv").open(encoding="utf-8-sig"))}
    for c_raw, ds_raw in (("shenzhen", SZ_DS), ("changsha", CS_DS), ("hangzhou", HZ_DS)):
        for d in ds_raw:
            sp = ROOT / f"data/{c_raw}/raw/{d}/sites.json"
            if sp.is_file():
                for r in read_json(sp):
                    if isinstance(r, dict) and "site_id" in r and "name" in r:
                        site_names[(c_raw, d, str(r["site_id"]))] = str(r["name"])
            schp = ROOT / f"data/{c_raw}/raw/{d}/schools.json"
            if schp.is_file():
                for r in read_json(schp):
                    if isinstance(r, dict) and "school_id" in r:
                        school_names[(d, str(r["school_id"]))] = str(r.get("school_name") or r.get("name") or r["school_id"])

    def _snames(d: str, sids: list[str]) -> list[str]:
        return [school_names.get((d, s), s) for s in sids]

    changed_cases = []
    for r in all_rows:
        p = r["predictions"]
        if (
            set(p["SASetTree_StreetBlock_R1_V2Chain"]) != set(p["SASetTree_StreetBlock_R1"])
            or set(p["SASetTree_StreetBlock_DivFix_V2Chain"]) != set(p["SASetTree_StreetBlock_R1"])
            or set(p["SASetTree_Orig_V2Chain"]) != set(p["SASetTree_Orig_V1Chain"])
            or set(p["Hybrid_StreetBlock_R1_V2Chain"]) != set(p["Hybrid_StreetBlock_R1"])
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
                "site_name": site_names.get((str(r["city_tag"]).lower(), r["district"], str(sid_key)), str(sid_key)),
                "group": r["group"],
                "rule_known": bool(r["rule_known"]),
                "gold": _snames(r["district"], r["gold"]),
                "SA_Orig": _snames(r["district"], p["SASetTree_Frozen_Orig"]),
                "SA_Orig_V1Chain": _snames(r["district"], p["SASetTree_Orig_V1Chain"]),
                "SA_Orig_V2Chain": _snames(r["district"], p["SASetTree_Orig_V2Chain"]),
                "SA_R1": _snames(r["district"], p["SASetTree_StreetBlock_R1"]),
                "SA_R1_V2Chain": _snames(r["district"], p["SASetTree_StreetBlock_R1_V2Chain"]),
                "SA_DivFix_V2Chain": _snames(r["district"], p["SASetTree_StreetBlock_DivFix_V2Chain"]),
                "HYB_R1": _snames(r["district"], p["Hybrid_StreetBlock_R1"]),
                "HYB_R1_V2Chain": _snames(r["district"], p["Hybrid_StreetBlock_R1_V2Chain"]),
                "jaccard": {
                    "SA_Orig": _j("SASetTree_Frozen_Orig"),
                    "SA_Orig_V1Chain": _j("SASetTree_Orig_V1Chain"),
                    "SA_Orig_V2Chain": _j("SASetTree_Orig_V2Chain"),
                    "SA_R1": _j("SASetTree_StreetBlock_R1"),
                    "SA_R1_V2Chain": _j("SASetTree_StreetBlock_R1_V2Chain"),
                    "SA_DivFix_V2Chain": _j("SASetTree_StreetBlock_DivFix_V2Chain"),
                    "HYB_R1": _j("Hybrid_StreetBlock_R1"),
                    "HYB_R1_V2Chain": _j("Hybrid_StreetBlock_R1_V2Chain"),
                },
            })

    ledger = {
        "schema": "policy_road_3city_v2_7569g_ledger_v1",
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_a": gate_a,
        "pooled_7569g": metrics_all,
        "unknown_4548g": metrics_unk,
        "by_city": metrics_city,
        "by_city_unknown": metrics_city_unk,
        "by_district": by_district,
        "paired_7569g": paired_all,
        "paired_unknown_4548g": paired_unk,
        "paired_by_city": paired_by_city,
        "box_interior_audit_by_city": box_interior_audit,
        "changed_scored_cases_count": len(changed_cases),
    }
    write_json_checked(verif_dir / "policy_road_3city_v2_ledger.json", ledger, verif_dir)
    write_json_checked(verif_dir / "changed_scored_cases.json", changed_cases, verif_dir)

    print("\n=== Pooled 7,569g, Unknown 4,548g & 3-City Summary ===")
    for a in STUDY_ARMS:
        if a == "B0_PolicyOnly":
            continue
        m_all = metrics_all[a]
        m_unk = metrics_unk[a]
        m_sz = metrics_city["shenzhen"][a]
        m_cs = metrics_city["changsha"][a]
        m_hz = metrics_city["hangzhou"][a]
        print(
            f"  {a:<38} | All={m_all['jaccard_pct']:.2f}% (Ex={m_all['exact_full_groups']}) "
            f"| Unk={m_unk['jaccard_pct']:.2f}% | SZ={m_sz['jaccard_pct']:.2f}% CS={m_cs['jaccard_pct']:.2f}% HZ={m_hz['jaccard_pct']:.2f}%",
            flush=True,
        )

    print("\n=== 3-City Road-Box Interior Audit ===")
    for c_k, b_aud in box_interior_audit.items():
        print(f"  {c_k:<10}: {b_aud}", flush=True)

    print("\n=== Key Paired Comparisons (7,569g & Per-City Win/Loss) ===")
    for label, _, _ in BOOTSTRAP_PAIRS:
        p_all = paired_all[label]
        wl_all = p_all["win_loss"]
        wl_sz = paired_by_city["shenzhen"][label]["win_loss"]
        wl_cs = paired_by_city["changsha"][label]["win_loss"]
        wl_hz = paired_by_city["hangzhou"][label]["win_loss"]
        print(
            f"  {label:<30} | All: {p_all['delta_jaccard_pp']:+.4f} pp {p_all['ci95_pp']} "
            f"({wl_all['wins']}W/{wl_all['losses']}L, sig={p_all['statistically_significant_95']}) "
            f"| SZ {wl_sz['wins']}W/{wl_sz['losses']}L | CS {wl_cs['wins']}W/{wl_cs['losses']}L | HZ {wl_hz['wins']}W/{wl_hz['losses']}L",
            flush=True,
        )


if __name__ == "__main__":
    main()
