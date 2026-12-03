"""Stage-2 Independent Auditor & Full-Cohort (`7,559g` / `4,542g Unknown`) Evaluator for Module-01 Ablation.

Performs:
1. Gate-A Independent Anti-Leakage & Feasibility Audit on `outputs/module1_policy_ablation_20261202/stage1_blind/`:
   - Verifies SHA-256 hashes of `opened_files_audit.json` and all 3 `predictions_{view_id}.json` files.
   - Asserts `0` Gold / polygon / verification file accesses during Stage-1.
   - Asserts `0` policy violations across all feasible arms (`B0`, `Arm2..Arm5`) and `0` empty predictions across all 6 arms,
     while explicitly quantifying how many policy rules/exclusions/co-zoning constraints unconstrained `Arm1_DirectRaw_XGB` breaks.
2. Gate-B Exact `fractions.Fraction` Full-Cohort (`7,559g`), `Rule-Unknown` (`4,542g`), and `Rule-Known` (`3,026g`) Evaluation:
   - Pooled + Shenzhen (`2,035g`) + Changsha (`3,762g`) + Hangzhou (`1,762g`, live `STRtree` official polygon replay) + 12 districts.
   - `10,000`-draw `1 km` spatial-block paired bootstrap 95% CIs (both Jaccard `ΔJ` and Exact-Set `ΔEx`, plus improved/harmed/tied groups)
     for every single-factor step (`Arm2 vs Arm1`, `Arm3 vs Arm2`, `Arm3 vs Arm1`, `Arm4 vs Arm3`, `Arm5 vs Arm4`, `Arm5 vs Arm1`, `Arm5 vs B0`).
   - Reproducibility check of `Arm5_FullFramework_XGB_Auto` against sealed `Fair_XGBoost_AutoRegime`.
"""
from __future__ import annotations

import collections
import datetime
from fractions import Fraction
import gzip
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np
import shapely
from shapely.geometry import shape
from shapely.strtree import STRtree

_SCRIPT_REPO = Path(__file__).resolve().parents[1]
_SRC_DIR = _SCRIPT_REPO / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.audit_guard import REPO_ROOT, read_json, sha256_file  # noqa: E402
from multisource_zoning.decoder_core import close_set_indices  # noqa: E402
from multisource_zoning.evaluator import (  # noqa: E402
    CS_DS,
    HZ_DS,
    SZ_DS,
    aggregate_groups_v13,
    compute_aurc,
    paired_spatial_bootstrap_10000,
    record_metrics_frac,
    write_json_checked,
)

STUDY_ARMS = [
    "B0_PolicyOnly",
    "Arm1_DirectRaw_XGB",
    "Arm2_AddRulesCoZone_XGB",
    "Arm3_AddPolicyRef_XGB",
    "Arm4_FullCompiled_Marginal_XGB",
    "Arm5_FullFramework_XGB_Auto",
]


def audit_module1_stage1(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
    seal_path = stage1_dir / "seal_stage1.json"
    audit_path = stage1_dir / "opened_files_audit.json"
    if not seal_path.is_file():
        raise FileNotFoundError(f"Missing Stage-1 seal: {seal_path}")
    seal = read_json(seal_path)
    opened = read_json(audit_path)

    issues: list[str] = []
    if sha256_file(audit_path) != seal["opened_files_audit_sha256"]:
        issues.append("opened_files_audit.json SHA-256 mismatch")

    forbidden_tokens = (
        "/gold/",
        "\\gold\\",
        "data/gold",
        "polygons.json",
        "官方学区范围",
        "小区_学校gold",
        "source_labels",
        "complete_gold",
        ".geojson",
        "verification",
    )
    for fp in opened["opened_files"]:
        low = str(fp).lower()
        if any(tok in low for tok in forbidden_tokens):
            issues.append(f"Forbidden path opened in Stage-1: {fp}")

    total_public_rows = 0
    for v in seal["views"]:
        pf = stage1_dir / v["pred_file"]
        if not pf.is_file() or sha256_file(pf) != v["pred_sha256"]:
            issues.append(f"Prediction SHA-256 mismatch: {pf}")
            continue
        pdoc = read_json(pf)
        total_public_rows += len(pdoc["rows"])
        for d, fa in pdoc["fold_audits"].items():
            if not fa.get("zero_violations_feasible_arms", False):
                issues.append(f"Feasible arm policy/empty violation in {v['view_id']}/{d}")
        for row in pdoc["rows"]:
            for arm_k in STUDY_ARMS:
                p_set = row["predictions"].get(arm_k, [])
                if not p_set:
                    issues.append(f"Empty prediction at {v['view_id']} {row['district']}/{row['site_id']} ({arm_k})")

    if total_public_rows != 9772:
        issues.append(f"Expected 9,772 public prediction rows, found {total_public_rows}")

    rep = {
        "schema": "module1_policy_ablation_gate_a_audit_v1",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(issues) == 0,
        "issues": issues,
        "stage1_seal_sha256": sha256_file(seal_path),
        "opened_files_checked": len(opened["opened_files"]),
        "total_public_rows_verified": total_public_rows,
        "zero_feasible_policy_and_empty_violations": len(issues) == 0,
        "stage1_elapsed_sec": seal["elapsed_sec"],
    }
    write_json_checked(verif_dir / "gate_a_audit.json", rep, verif_dir)
    assert rep["passed"], f"Gate-A FAILED: {issues}"
    return rep


def _load_packs_for_city(city_key: str, ds_list: list[str]) -> dict[str, dict[str, Any]]:
    packs: dict[str, dict[str, Any]] = {}
    for d in ds_list:
        with gzip.open(REPO_ROOT / "data" / city_key / "compiled_v13" / f"{d}_pack.pkl.gz", "rb") as f:
            packs[d] = pickle.load(f)["u_hard_g1"]
    return packs


def _count_policy_violations_public(
    stage1_dir: Path,
    packs_all: dict[tuple[str, str], dict[str, Any]],
    *,
    arms: list[str] | None = None,
    records_by_city: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, dict[str, int]]:
    """Quantify explicit policy violations on the supplied public sites and arms."""
    arms = STUDY_ARMS if arms is None else arms
    stats = {
        a: {
            "total_rows": 0,
            "violating_rows": 0,
            "any_issue_rows": 0,
            "rule_known_mismatch": 0,
            "excluded_school_predicted": 0,
            "missing_mandatory_include": 0,
            "broken_cozoning_closure": 0,
        }
        for a in arms
    }
    view_specs = [
        ("shenzhen", "predictions_shenzhen_pure_policy.json"),
        ("changsha", "predictions_changsha_pure_policy.json"),
        ("hangzhou", "predictions_hangzhou_pure_policy.json"),
    ]
    if records_by_city is None:
        records_by_city = {city: read_json(stage1_dir / "predictions" / fn)["rows"] for city, fn in view_specs}
    for city_k, records in records_by_city.items():
        for row in records:
            d = str(row["district"])
            q = int(row["q"] if "q" in row else row["query_index"])
            pk = packs_all[(city_k, d)]
            sch_ids = pk["school_ids"]
            by_s = {s: i for i, s in enumerate(sch_ids)}
            rr = pk["rule_records"][q]
            inc = set(pk["inc_sets"][q])
            exc = set(pk["exc_sets"][q])
            edges = pk["site_edges_list"][q]

            locked_idx: set[int] | None = None
            is_closed_rk = bool(rr["rule_known"] and rr["rule_school_ids"] and not rr.get("superset_open", False))
            if rr["rule_known"] and rr["rule_school_ids"]:
                ks = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
                cl = list(close_set_indices(ks, inc | ks, exc - ks, edges)) or sorted(ks)
                locked_idx = set(cl)

            manifest = pk.get("decision_manifest")
            m_excl: set[str] = set()
            m_inc: set[str] = set()
            m_edges: list[tuple[str, str]] = []
            if manifest is not None and "checked_policy" in manifest:
                sid = manifest["site_ids"][q]
                packet = manifest["checked_policy"]
                facts = packet["sites"].get(sid, {})
                if "forbidden" in manifest:
                    forb_orig = np.asarray(manifest["forbidden"][q], dtype=bool)
                    prohibited = {sch_ids[i] for i in np.flatnonzero(forb_orig)} & {sch_ids[i] for i in exc}
                else:
                    prohibited = {sch_ids[i] for i in exc}
                m_edges = [*packet["shared"], *facts.get("shared", ())]
                m_excl = set(prohibited) | set(facts.get("exclude", ()))
                while True:
                    add_e = {a_s for a_s, b_s in m_edges if b_s in m_excl} - m_excl
                    if not add_e:
                        break
                    m_excl.update(add_e)
                unresolved = set(facts.get("include", ())) & m_excl
                m_inc = set(facts.get("include", ())) - unresolved

            for a in arms:
                st = stats[a]
                st["total_rows"] += 1
                pred_set = set(row["predictions"][a])
                pred_idx = {by_s[s] for s in pred_set if s in by_s}

                rk_bad = is_closed_rk and locked_idx is not None and pred_idx != locked_idx
                exc_bad = bool(pred_idx & exc) or bool(pred_set & m_excl)
                inc_bad = (not (inc <= pred_idx)) or bool(m_inc - pred_set)
                coz_bad = any(a_i in pred_idx and b_i not in exc and b_i not in pred_idx for a_i, b_i in edges) or any(
                    b_s not in pred_set for a_s, b_s in m_edges if a_s in pred_set and b_s not in m_excl
                )

                if rk_bad:
                    st["rule_known_mismatch"] += 1
                if exc_bad:
                    st["excluded_school_predicted"] += 1
                if inc_bad:
                    st["missing_mandatory_include"] += 1
                if coz_bad:
                    st["broken_cozoning_closure"] += 1
                if exc_bad or inc_bad or coz_bad or not pred_set:
                    st["violating_rows"] += 1
                if rk_bad or exc_bad or inc_bad or coz_bad or not pred_set:
                    st["any_issue_rows"] += 1
    return stats


def _load_all_scored_rows(
    stage1_dir: Path, packs_all: dict[tuple[str, str], dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    # 1. Shenzhen (2,035g)
    sz_gold_dir = REPO_ROOT / "data" / "gold" / "shenzhen"
    sz_freeze = read_json(sz_gold_dir / "source_labels_sha256.json")
    sz_gold: dict[tuple[str, str], list[str]] = {}
    for d in SZ_DS:
        p = sz_gold_dir / "source_labels" / f"{d}.json"
        assert sha256_file(p) == sz_freeze[f"{d}.json"], f"Shenzhen Gold SHA mismatch: {d}"
        for row in read_json(p):
            if row.get("schools"):
                sz_gold[(d, str(row["site_id"]))] = sorted(set(row["schools"]))

    sz_pdoc = read_json(stage1_dir / "predictions" / "predictions_shenzhen_pure_policy.json")
    sz_rows: list[dict[str, Any]] = []
    for r in sz_pdoc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in sz_gold:
            continue
        d, sid = key
        q = int(r.get("q", r["query_index"]))
        pk = packs_all[("shenzhen", d)]
        rr = pk["rule_records"][q]
        sz_rows.append({
            "city_tag": "Shenzhen",
            "district": d,
            "site_id": sid,
            "group": str(r["group"]),
            "xy": pk["coords"][q].tolist(),
            "gold": sz_gold[key],
            "rule_known": bool(rr["rule_known"] and rr["rule_school_ids"]),
            "is_multi_gold": len(sz_gold[key]) >= 2,
            "ej_conf_arm5": float(r["ej_conf_arm5"]),
            "predictions": dict(r["predictions"]),
        })

    # 2. Changsha (3,762g)
    cs_gold_doc = read_json(REPO_ROOT / "data" / "gold" / "changsha" / "changsha_complete_gold.json")
    cs_gold = {(str(x["district"]), str(x["site_id"])): list(x["schools"]) for x in cs_gold_doc["entries"]}
    cs_pdoc = read_json(stage1_dir / "predictions" / "predictions_changsha_pure_policy.json")
    cs_rows: list[dict[str, Any]] = []
    for r in cs_pdoc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in cs_gold:
            continue
        d, sid = key
        q = int(r.get("q", r["query_index"]))
        pk = packs_all[("changsha", d)]
        cs_rows.append({
            "city_tag": "Changsha",
            "district": d,
            "site_id": sid,
            "group": str(pk["groups"][q]),
            "xy": pk["coords"][q].tolist(),
            "gold": cs_gold[key],
            "rule_known": str(q) in pk["decision_manifest"]["known"],
            "is_multi_gold": len(cs_gold[key]) >= 2,
            "ej_conf_arm5": float(r["ej_conf_arm5"]),
            "predictions": dict(r["predictions"]),
        })

    # 3. Hangzhou (1,762g) with live STRtree official polygon replay
    hz_gold_dir = REPO_ROOT / "data" / "gold" / "hangzhou"
    hz_raw_dir = REPO_ROOT / "data" / "hangzhou" / "raw"
    hz_pdoc = read_json(stage1_dir / "predictions" / "predictions_hangzhou_pure_policy.json")
    hz_pred_by_key = {(str(r["district"]), str(r["site_id"])): r for r in hz_pdoc["rows"]}
    hz_rows: list[dict[str, Any]] = []

    for d in HZ_DS:
        buildings = {str(r["building_id"]): r for r in read_json(hz_raw_dir / d / "buildings.json")}
        sites = read_json(hz_raw_dir / d / "sites.json")
        pk = packs_all[("hangzhou", d)]

        features = read_json(hz_gold_dir / d / "官方学区范围.json")["features"]
        geoms = [shape(f["geometry"]) for f in features]
        mapped = [str(f["properties"]["school_id"]) for f in features]
        scope = set(mapped)
        frozen = {
            str(r["coordinate_group_id"]): sorted(r["point_school_ids"])
            for r in read_json(hz_gold_dir / d / "小区_学校Gold.json")
        }

        pts = shapely.points([buildings[str(r["building_ids"][0])]["coordinates_gcj02"] for r in sites])
        qr, sr = STRtree(geoms).query(pts, predicate="intersects")
        replay: dict[int, set[str]] = collections.defaultdict(set)
        for qi, si in zip(qr, sr):
            replay[int(qi)].add(mapped[int(si)])

        for q, r in enumerate(sites):
            gid = str(r["coordinate_group_id"])
            truth = sorted(replay[q])
            assert truth == frozen.get(gid, []), f"Hangzhou polygon replay mismatch at {d}/{gid}"
            if not truth or r["cross_district"]:
                continue
            pr_row = hz_pred_by_key[(d, gid)]
            raw_p_dict = dict(pr_row["predictions"])
            scoped_p_dict = {k: sorted(set(v) & scope) for k, v in raw_p_dict.items()}
            rr = pk["rule_records"][q]
            rk_flag = bool(rr["rule_known"] and rr["rule_school_ids"])
            for bid in r["building_ids"]:
                hz_rows.append({
                    "city_tag": "Hangzhou",
                    "district": d,
                    "site_id": str(bid),
                    "gid": gid,
                    "group": str(r["group_id"]),
                    "xy": [float(r["x"]), float(r["y"])],
                    "gold": truth,
                    "rule_known": rk_flag,
                    "is_multi_gold": len(truth) >= 2,
                    "ej_conf_arm5": float(pr_row["ej_conf_arm5"]),
                    "predictions": scoped_p_dict,
                })

    return sz_rows, cs_rows, hz_rows


def paired_spatial_bootstrap_exact_10000(
    rows: list[dict[str, Any]],
    arm_cand: str,
    arm_ctrl: str,
    *,
    draws: int = 10000,
    block_m: float = 1000.0,
    seed: int = 20261127,
) -> dict[str, Any]:
    """10,000-draw 1km spatial-block paired bootstrap for Exact-Set Match (`ΔEx pp`)."""
    by_g: dict[tuple[str, str], list[tuple[Fraction, float, float]]] = collections.defaultdict(list)
    for r in rows:
        ma = record_metrics_frac(r["predictions"][arm_cand], r["gold"])
        mb = record_metrics_frac(r["predictions"][arm_ctrl], r["gold"])
        gk = (f"{r['city_tag']}::{r['district']}", str(r["group"]))
        by_g[gk].append((ma[3] - mb[3], float(r["xy"][0]), float(r["xy"][1])))

    g_keys = sorted(by_g.keys())
    n_g = len(g_keys)
    deltas_frac = [sum((x[0] for x in by_g[k]), Fraction(0, 1)) / len(by_g[k]) for k in g_keys]
    exact_delta = sum(deltas_frac, Fraction(0, 1)) / n_g

    blocks: dict[str, dict[tuple[int, int], list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for idx, k in enumerate(g_keys):
        items = by_g[k]
        mx = sum(x[1] for x in items) / len(items)
        my = sum(x[2] for x in items) / len(items)
        blk = (int(math.floor(mx / block_m)), int(math.floor(my / block_m)))
        blocks[k[0]][blk].append(float(deltas_frac[idx]) * 100.0)

    rng = np.random.default_rng(seed)
    numer = np.zeros(draws, dtype=np.float64)
    denom = np.zeros(draws, dtype=np.float64)
    for d_key in sorted(blocks.keys()):
        b_list = [v for _, v in sorted(blocks[d_key].items())]
        sums = np.array([sum(v) for v in b_list], dtype=np.float64)
        cnts = np.array([len(v) for v in b_list], dtype=np.float64)
        picks = rng.integers(0, len(b_list), size=(draws, len(b_list)))
        numer += sums[picks].sum(axis=1)
        denom += cnts[picks].sum(axis=1)

    boot = numer / np.maximum(denom, 1.0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "delta_exact_pp": round(float(exact_delta * 100), 4),
        "ci95_exact_pp": [round(float(lo), 4), round(float(hi), 4)],
        "statistically_significant_exact_95": bool(lo > 0.0 or hi < 0.0),
        "improved_exact_groups": sum(1 for d in deltas_frac if d > 0),
        "harmed_exact_groups": sum(1 for d in deltas_frac if d < 0),
        "tied_exact_groups": sum(1 for d in deltas_frac if d == 0),
    }


def _cardinality_regime_diagnostics(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    single_rows = [r for r in rows if not r["is_multi_gold"]]
    multi_rows = [r for r in rows if r["is_multi_gold"]]
    false_multi = sum(1 for r in single_rows if len(set(r["predictions"][arm])) >= 2)
    multi_exact = sum(1 for r in multi_rows if set(r["predictions"][arm]) == set(r["gold"]))
    multi_rec = [
        len(set(r["predictions"][arm]) & set(r["gold"])) / max(1, len(set(r["gold"])))
        for r in multi_rows
    ]
    return {
        "single_gold_records": len(single_rows),
        "false_multi_pred_on_single": false_multi,
        "false_multi_rate_pct": round(100.0 * false_multi / max(1, len(single_rows)), 2),
        "multi_gold_records": len(multi_rows),
        "multi_exact_records": multi_exact,
        "multi_exact_rate_pct": round(100.0 * multi_exact / max(1, len(multi_rows)), 2),
        "multi_recall_pct": round(100.0 * (sum(multi_rec) / max(1, len(multi_rec))), 2),
    }


def main() -> None:
    t0 = time.monotonic()
    study_dir = REPO_ROOT / "outputs" / "module1_policy_ablation_20261202"
    stage1_dir = study_dir / "stage1_blind"
    verif_dir = study_dir / "verification"

    gate_a = audit_module1_stage1(stage1_dir, verif_dir)

    packs_all: dict[tuple[str, str], dict[str, Any]] = {}
    for ck, d_list in (("shenzhen", SZ_DS), ("changsha", CS_DS), ("hangzhou", HZ_DS)):
        for d, pk in _load_packs_for_city(ck, d_list).items():
            packs_all[(ck, d)] = pk

    policy_viol_public = _count_policy_violations_public(stage1_dir, packs_all)
    for feas_arm in (
        "B0_PolicyOnly",
        "Arm2_AddRulesCoZone_XGB",
        "Arm3_AddPolicyRef_XGB",
        "Arm4_FullCompiled_Marginal_XGB",
        "Arm5_FullFramework_XGB_Auto",
    ):
        assert policy_viol_public[feas_arm]["violating_rows"] == 0, (
            f"Unexpected policy violation in {feas_arm}: {policy_viol_public[feas_arm]}"
        )

    sz_rows, cs_rows, hz_rows = _load_all_scored_rows(stage1_dir, packs_all)
    pooled_rows = [*sz_rows, *cs_rows, *hz_rows]

    scopes = {"Shenzhen": sz_rows, "Changsha": cs_rows, "Hangzhou": hz_rows, "Pooled_7559g": pooled_rows}
    unk_scopes = {sk: [r for r in rl if not r["rule_known"]] for sk, rl in scopes.items()}
    rk_scopes = {sk: [r for r in rl if r["rule_known"]] for sk, rl in scopes.items()}

    metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in scopes.items()}
    unk_metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in unk_scopes.items()}
    rk_metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in rk_scopes.items()}

    macro_3c = {
        a: {
            "macro_jaccard_pct": round(
                sum(metrics[c][a]["jaccard_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4
            ),
            "macro_exact_pct": round(
                sum(metrics[c][a]["exact_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4
            ),
        }
        for a in STUDY_ARMS
    }

    by_district: dict[str, Any] = {}
    by_district_unk: dict[str, Any] = {}
    for cname, ds_list, rlist in (("Shenzhen", SZ_DS, sz_rows), ("Changsha", CS_DS, cs_rows), ("Hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            sub = [r for r in rlist if r["district"] == d]
            sub_u = [r for r in sub if not r["rule_known"]]
            by_district[f"{cname}::{d}"] = {a: aggregate_groups_v13(sub, a) for a in STUDY_ARMS}
            by_district_unk[f"{cname}::{d}"] = {a: aggregate_groups_v13(sub_u, a) for a in STUDY_ARMS}

    cardinality_diag = {a: _cardinality_regime_diagnostics(pooled_rows, a) for a in STUDY_ARMS}
    cardinality_diag_unk = {a: _cardinality_regime_diagnostics(unk_scopes["Pooled_7559g"], a) for a in STUDY_ARMS}

    pairs = [
        ("Arm2_vs_Arm1_RulesCoZone", "Arm2_AddRulesCoZone_XGB", "Arm1_DirectRaw_XGB"),
        ("Arm3_vs_Arm2_PolicyRefField", "Arm3_AddPolicyRef_XGB", "Arm2_AddRulesCoZone_XGB"),
        ("Arm3_vs_Arm1_Module1Total", "Arm3_AddPolicyRef_XGB", "Arm1_DirectRaw_XGB"),
        ("Arm4_vs_Arm3_Module2AndFineBoundary", "Arm4_FullCompiled_Marginal_XGB", "Arm3_AddPolicyRef_XGB"),
        ("Arm5_vs_Arm4_Module3AutoRegime", "Arm5_FullFramework_XGB_Auto", "Arm4_FullCompiled_Marginal_XGB"),
        ("Arm5_vs_Arm1_FullFrameworkGain", "Arm5_FullFramework_XGB_Auto", "Arm1_DirectRaw_XGB"),
        ("Arm5_vs_B0_PolicyOnly", "Arm5_FullFramework_XGB_Auto", "B0_PolicyOnly"),
    ]

    paired_boot_all: dict[str, dict[str, Any]] = {}
    for sk, rlist in scopes.items():
        paired_boot_all[sk] = {}
        for pk_name, cand, ctrl in pairs:
            jb = paired_spatial_bootstrap_10000(rlist, cand, ctrl)
            eb = paired_spatial_bootstrap_exact_10000(rlist, cand, ctrl)
            paired_boot_all[sk][pk_name] = {**jb, **eb}

    paired_boot_unk: dict[str, dict[str, Any]] = {}
    for sk, rlist in unk_scopes.items():
        paired_boot_unk[sk] = {}
        for pk_name, cand, ctrl in pairs:
            jb = paired_spatial_bootstrap_10000(rlist, cand, ctrl)
            eb = paired_spatial_bootstrap_exact_10000(rlist, cand, ctrl)
            paired_boot_unk[sk][pk_name] = {**jb, **eb}

    aurc_arm5 = compute_aurc(pooled_rows, "Arm5_FullFramework_XGB_Auto", "ej_conf_arm5")

    # Cross-check reproducibility against sealed `Fair_XGBoost_AutoRegime` if available
    repro_check: dict[str, Any] = {"checked": False}
    prev_ledger_p = REPO_ROOT / "outputs" / "custom_tree_study_20261130" / "verification" / "custom_tree_7559g_ledger.json"
    if prev_ledger_p.is_file():
        prev = read_json(prev_ledger_p)
        prev_xgb = prev["metrics_by_scope"]["Pooled_7559g"]["Fair_XGBoost_AutoRegime"]
        cur_arm5 = metrics["Pooled_7559g"]["Arm5_FullFramework_XGB_Auto"]
        repro_check = {
            "checked": True,
            "prev_Fair_XGBoost_rational_jaccard": prev_xgb["rational_jaccard"],
            "cur_Arm5_rational_jaccard": cur_arm5["rational_jaccard"],
            "exact_rational_match": (
                prev_xgb["rational_jaccard"] == cur_arm5["rational_jaccard"]
                and prev_xgb["rational_exact"] == cur_arm5["rational_exact"]
            ),
        }

    ledger = {
        "schema": "module1_policy_ablation_7559g_ledger_v1",
        "scored_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_a": gate_a,
        "reproducibility_vs_sealed_fair_xgboost": repro_check,
        "policy_violations_on_9772_public_rows": policy_viol_public,
        "metrics_by_scope": metrics,
        "rule_unknown_subset_4542g": unk_metrics,
        "rule_known_subset_3026g": rk_metrics,
        "macro_3city": macro_3c,
        "cardinality_diagnostics_all": cardinality_diag,
        "cardinality_diagnostics_unknown": cardinality_diag_unk,
        "by_district_all": by_district,
        "by_district_unknown": by_district_unk,
        "paired_bootstrap_10000_all": paired_boot_all,
        "paired_bootstrap_10000_unknown": paired_boot_unk,
        "selective_aurc_arm5": aurc_arm5,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json_checked(verif_dir / "module1_ablation_ledger.json", ledger, verif_dir)

    # Build Chinese Markdown verification report
    v_arm1 = policy_viol_public["Arm1_DirectRaw_XGB"]
    md = [
        "# 模块 ①（符号政策编译 + 跨小区参照转导）单因子严格盲测消融报告（`7,559` 组 / `12` 折 × `3` 种子）",
        "",
        f"- **Gate-A 零泄漏审计**：`passed = {gate_a['passed']}`；Stage-1 读取 `{gate_a['opened_files_checked']}` 个公开文件（`0` 次访问 `data/gold/` 与任何验证文件），SHA-256 封存校验通过。",
        f"- **可复现性对账**：`Arm5_FullFramework_XGB_Auto` 与历史封存 `Fair_XGBoost_AutoRegime` 有理数精确一致 = `{repro_check.get('exact_rational_match')}`（`{metrics['Pooled_7559g']['Arm5_FullFramework_XGB_Auto']['jaccard_pct']:.4f}%` J / `{metrics['Pooled_7559g']['Arm5_FullFramework_XGB_Auto']['exact_pct']:.4f}%` Ex）。",
        f"- **不加模块 ①-A 时的真实政策违规灾难**：即便把同行政区标识、楼盘精确/核心词匹配、排除词匹配、四至路网方位等 `27` 维原始政策+地图特征直接喂给 `3-seed XGBoost`（`Arm1_DirectRaw_XGB`），在全量 `9,772` 个公开预测点位上仍发生 **`{v_arm1['violating_rows']:,}` 次显式政策约束违规**（误选明确排除学校 `{v_arm1['excluded_school_predicted']:,}` 次、漏选必含学校 `{v_arm1['missing_mandatory_include']:,}` 次、破坏共片绑定 `{v_arm1['broken_cozoning_closure']:,}` 次；另有 `{v_arm1['rule_known_mismatch']:,}` 次与明确闭式规则直判不一致）；而接入模块 ①-A 后的 `Arm2 ~ Arm5` 全部严格降至 **`0` 次政策约束违规**。",
        "",
        "## 一、全量 `7,559` 组与纯未知难例 `4,542` 组受控阶梯总表",
        "",
        "| 实验臂（全部同为 `3-seed XGBoost` 同超参） | 公开政策违规数 (`9,772`行) | 深圳 (`2,035g`) J% / Ex% | 长沙 (`3,762g`) J% / Ex% | 杭州 (`1,762g`) J% / Ex% | 全量 `7,559g` J% / Ex% | 纯未知 `4,542g` J% / Ex% | 单校误判多校率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in STUDY_ARMS:
        sz, cs, hz = metrics["Shenzhen"][a], metrics["Changsha"][a], metrics["Hangzhou"][a]
        pl, uk = metrics["Pooled_7559g"][a], unk_metrics["Pooled_7559g"][a]
        vcnt = policy_viol_public[a]["violating_rows"]
        fmr = cardinality_diag[a]["false_multi_rate_pct"]
        md.append(
            f"| `{a}` | `{vcnt:,}` | {sz['jaccard_pct']:.2f} / {sz['exact_pct']:.2f} | "
            f"{cs['jaccard_pct']:.2f} / {cs['exact_pct']:.2f} | "
            f"{hz['jaccard_pct']:.2f} / {hz['exact_pct']:.2f} | "
            f"**{pl['jaccard_pct']:.2f} / {pl['exact_pct']:.2f}** | "
            f"**{uk['jaccard_pct']:.2f} / {uk['exact_pct']:.2f}** | {fmr:.2f}% |"
        )

    md.extend([
        "",
        "## 二、单因子归因配对空间分块 Bootstrap 检验（`10,000` 次 `1 km` 空间块重采样）",
        "",
        "### 2.1 全量 `7,559` 组逐级净增益",
        "",
        "| 逐步受控对比（仅改变单一模块） | `7,559g` ΔJ (pp) [95% CI] | `7,559g` ΔEx (pp) [95% CI] | 显著 | 净变好 / 变差组数 | 深圳 ΔJ | 长沙 ΔJ | 杭州 ΔJ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pk_name, _, _ in pairs:
        bp = paired_boot_all["Pooled_7559g"][pk_name]
        bsz = paired_boot_all["Shenzhen"][pk_name]
        bcs = paired_boot_all["Changsha"][pk_name]
        bhz = paired_boot_all["Hangzhou"][pk_name]
        sig = "是" if bp["statistically_significant_95"] else "否"
        md.append(
            f"| `{pk_name}` | `{bp['delta_jaccard_pp']:+.2f}` `[{bp['ci95_pp'][0]:+.2f}, {bp['ci95_pp'][1]:+.2f}]` | "
            f"`{bp['delta_exact_pp']:+.2f}` `[{bp['ci95_exact_pp'][0]:+.2f}, {bp['ci95_exact_pp'][1]:+.2f}]` | {sig} | "
            f"`+{bp['improved_groups']} / -{bp['harmed_groups']}` | "
            f"`{bsz['delta_jaccard_pp']:+.2f}` | `{bcs['delta_jaccard_pp']:+.2f}` | `{bhz['delta_jaccard_pp']:+.2f}` |"
        )

    md.extend([
        "",
        "### 2.2 纯未知难例 `4,542` 组（政策未直接锁定小区）逐级净增益",
        "",
        "| 逐步受控对比（仅改变单一模块） | `4,542g` ΔJ (pp) [95% CI] | `4,542g` ΔEx (pp) [95% CI] | 显著 | 净变好 / 变差组数 | 深圳难例 ΔJ | 长沙难例 ΔJ | 杭州难例 ΔJ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pk_name, _, _ in pairs:
        bp = paired_boot_unk["Pooled_7559g"][pk_name]
        bsz = paired_boot_unk["Shenzhen"][pk_name]
        bcs = paired_boot_unk["Changsha"][pk_name]
        bhz = paired_boot_unk["Hangzhou"][pk_name]
        sig = "是" if bp["statistically_significant_95"] else "否"
        md.append(
            f"| `{pk_name}` | `{bp['delta_jaccard_pp']:+.2f}` `[{bp['ci95_pp'][0]:+.2f}, {bp['ci95_pp'][1]:+.2f}]` | "
            f"`{bp['delta_exact_pp']:+.2f}` `[{bp['ci95_exact_pp'][0]:+.2f}, {bp['ci95_exact_pp'][1]:+.2f}]` | {sig} | "
            f"`+{bp['improved_groups']} / -{bp['harmed_groups']}` | "
            f"`{bsz['delta_jaccard_pp']:+.2f}` | `{bcs['delta_jaccard_pp']:+.2f}` | `{bhz['delta_jaccard_pp']:+.2f}` |"
        )

    md.extend([
        "",
        "## 三、12 个行政区逐区全量与未知难例 Jaccard% 明细",
        "",
        "| 城市::行政区 | 全量组数 / 未知组数 | `B0_PolicyOnly` | `Arm1_DirectRaw` | `Arm2_+Rules` | `Arm3_+PolicyRef` | `Arm4_FullMarginal` | `Arm5_FullAuto` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dk in by_district:
        dv = by_district[dk]
        du = by_district_unk[dk]
        md.append(
            f"| `{dk}` | {dv['Arm5_FullFramework_XGB_Auto']['groups']} / {du['Arm5_FullFramework_XGB_Auto']['groups']} | "
            f"{dv['B0_PolicyOnly']['jaccard_pct']:.2f} ({du['B0_PolicyOnly']['jaccard_pct']:.2f}) | "
            f"{dv['Arm1_DirectRaw_XGB']['jaccard_pct']:.2f} ({du['Arm1_DirectRaw_XGB']['jaccard_pct']:.2f}) | "
            f"{dv['Arm2_AddRulesCoZone_XGB']['jaccard_pct']:.2f} ({du['Arm2_AddRulesCoZone_XGB']['jaccard_pct']:.2f}) | "
            f"{dv['Arm3_AddPolicyRef_XGB']['jaccard_pct']:.2f} ({du['Arm3_AddPolicyRef_XGB']['jaccard_pct']:.2f}) | "
            f"{dv['Arm4_FullCompiled_Marginal_XGB']['jaccard_pct']:.2f} ({du['Arm4_FullCompiled_Marginal_XGB']['jaccard_pct']:.2f}) | "
            f"**{dv['Arm5_FullFramework_XGB_Auto']['jaccard_pct']:.2f} ({du['Arm5_FullFramework_XGB_Auto']['jaccard_pct']:.2f})** |"
        )

    (verif_dir / "模块一政策编译与跨小区参照实测报告.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n=== [Stage-2 MODULE-01 ABLATION 7,559g & 4,542g EVALUATION PASS] ===", flush=True)
    for a in STUDY_ARMS:
        pl = metrics["Pooled_7559g"][a]
        uk = unk_metrics["Pooled_7559g"][a]
        sz = metrics["Shenzhen"][a]
        cs = metrics["Changsha"][a]
        hz = metrics["Hangzhou"][a]
        vcnt = policy_viol_public[a]["violating_rows"]
        print(
            f"  {a:32s}: Viol={vcnt:4d} | SZ={sz['jaccard_pct']:.2f}%/{sz['exact_pct']:.2f}% | "
            f"CS={cs['jaccard_pct']:.2f}%/{cs['exact_pct']:.2f}% | HZ={hz['jaccard_pct']:.2f}%/{hz['exact_pct']:.2f}% | "
            f"All7559={pl['jaccard_pct']:.2f}%/{pl['exact_pct']:.2f}% | Unk4542={uk['jaccard_pct']:.2f}%/{uk['exact_pct']:.2f}%",
            flush=True,
        )
    print("\n  [Key Single-Factor Paired Bootstrap (All 7,559g / Unknown 4,542g)]:", flush=True)
    for pk_name, _, _ in pairs:
        ba = paired_boot_all["Pooled_7559g"][pk_name]
        bu = paired_boot_unk["Pooled_7559g"][pk_name]
        print(
            f"    {pk_name:36s}: All ΔJ={ba['delta_jaccard_pp']:+.2f}pp [{ba['ci95_pp'][0]:+.2f},{ba['ci95_pp'][1]:+.2f}] "
            f"ΔEx={ba['delta_exact_pp']:+.2f}pp (+{ba['improved_groups']}/-{ba['harmed_groups']}) | "
            f"Unk ΔJ={bu['delta_jaccard_pp']:+.2f}pp [{bu['ci95_pp'][0]:+.2f},{bu['ci95_pp'][1]:+.2f}] "
            f"ΔEx={bu['delta_exact_pp']:+.2f}pp (+{bu['improved_groups']}/-{bu['harmed_groups']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
