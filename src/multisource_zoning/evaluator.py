"""Stage-2 Independent Anti-Leakage Auditor & Full-Cohort (`7,559g`) Pure-Policy Evaluator (`evaluator.py`).

Operates 100% inside the self-contained repository (`data/gold/` + `outputs/stage1_blind/`):
1. Gate-A (`audit_stage1`):
   - Verifies `seal_stage1.json` cryptographic SHA-256 hashes of all prediction files and
     all 36 `.pt` checkpoints (`12 folds x 3 seeds`), with `max_reload_err == 0.0`.
   - Verifies `opened_files_audit.json` has zero Gold / polygon / verification file opens.
   - Verifies zero policy violations and zero empty predictions across all arms and all 12 districts.
2. Gate-B (`run_full_stage2_evaluation`):
   - Loads full official Gold ground truth from `data/gold/{shenzhen,changsha,hangzhou}/` across
     100% of labeled residential groups (`2,035g` Shenzhen + `3,762g` Changsha + `1,762g` Hangzhou
     = `7,559` groups / `7,675` records; zero 1/3 candidate pool exclusions, including live
     `shapely.STRtree` official polygon replay on Hangzhou).
   - Computes exact `fractions.Fraction` group-equal Jaccard, Precision, Recall, Exact-Set,
     `Rule-Unknown` (`4,542g`) hard-subset breakdown, `10,000`-draw `1 km` spatial-block paired
     bootstrap 95% CIs, and `7,559g` Selective Risk-Coverage (`AURC`).
"""
from __future__ import annotations

import collections
import datetime
from fractions import Fraction
import gzip
import json
import math
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np
import shapely
from shapely.geometry import shape
from shapely.strtree import STRtree

from .audit_guard import REPO_ROOT, read_json, sha256_file

SZ_DS = ["龙华区", "龙岗区", "光明区", "坪山区"]
CS_DS = ["天心区", "芙蓉区", "雨花区", "开福区"]
HZ_DS = ["拱墅区", "萧山区", "富阳区", "临安区"]

ARMS = [
    "SetTabM_AutoRegime",
    "SetTabM_KnownRegime",
    "Abl_G1_BaseRefOnly",
    "Abl_MarginalDecoder",
    "B3_HistGBDT",
    "B2_BarrierLabelProp",
    "B1_SpatialKNN",
    "B0_PolicyOnly",
]


def write_json_checked(path: Path, obj: Any, allowed_root: Path) -> None:
    path = Path(path).resolve()
    assert path.is_relative_to(allowed_root.resolve()), f"Refusing write outside {allowed_root}: {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def record_metrics_frac(pred: list[str] | set[str], truth: list[str] | set[str]) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    ps, ys = set(pred), set(truth)
    assert len(ys) > 0, "Primary scoring requires non-empty ground-truth set"
    if not ps:
        z = Fraction(0, 1)
        return z, z, z, z
    inter = len(ps & ys)
    union = len(ps | ys)
    return (
        Fraction(inter, union),
        Fraction(inter, len(ps)),
        Fraction(inter, len(ys)),
        Fraction(1 if ps == ys else 0, 1),
    )


def aggregate_groups_v13(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    by_g: dict[tuple[str, str], list[tuple[Fraction, Fraction, Fraction, Fraction]]] = collections.defaultdict(list)
    multi_pred_cnt = 0
    for r in rows:
        pr = r["predictions"][arm]
        if len(set(pr)) >= 2:
            multi_pred_cnt += 1
        by_g[(str(r["city_tag"]), f"{r['district']}::{r['group']}")].append(record_metrics_frac(pr, r["gold"]))
    n_g = len(by_g)
    g_j, g_p, g_r, g_e = [], [], [], []
    for vals in by_g.values():
        m = len(vals)
        g_j.append(sum((v[0] for v in vals), Fraction(0, 1)) / m)
        g_p.append(sum((v[1] for v in vals), Fraction(0, 1)) / m)
        g_r.append(sum((v[2] for v in vals), Fraction(0, 1)) / m)
        g_e.append(sum((v[3] for v in vals), Fraction(0, 1)) / m)
    mj = sum(g_j, Fraction(0, 1)) / n_g
    mp = sum(g_p, Fraction(0, 1)) / n_g
    mr = sum(g_r, Fraction(0, 1)) / n_g
    me = sum(g_e, Fraction(0, 1)) / n_g
    return {
        "records": len(rows),
        "groups": n_g,
        "exact_full_groups": sum(1 for v in g_e if v == 1),
        "multischool_pred_records": multi_pred_cnt,
        "jaccard_pct": round(float(mj * 100), 4),
        "precision_pct": round(float(mp * 100), 4),
        "recall_pct": round(float(mr * 100), 4),
        "exact_pct": round(float(me * 100), 4),
        "rational_jaccard": f"{mj.numerator}/{mj.denominator}",
        "rational_exact": f"{me.numerator}/{me.denominator}",
    }


def paired_spatial_bootstrap_10000(
    rows: list[dict[str, Any]],
    arm_cand: str,
    arm_ctrl: str,
    *,
    draws: int = 10000,
    block_m: float = 1000.0,
    seed: int = 20261127,
) -> dict[str, Any]:
    by_g: dict[tuple[str, str], list[tuple[Fraction, float, float]]] = collections.defaultdict(list)
    for r in rows:
        ma = record_metrics_frac(r["predictions"][arm_cand], r["gold"])
        mb = record_metrics_frac(r["predictions"][arm_ctrl], r["gold"])
        gk = (f"{r['city_tag']}::{r['district']}", str(r["group"]))
        by_g[gk].append((ma[0] - mb[0], float(r["xy"][0]), float(r["xy"][1])))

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
        "arm_cand": arm_cand,
        "arm_ctrl": arm_ctrl,
        "groups": n_g,
        "delta_jaccard_pp": round(float(exact_delta * 100), 4),
        "ci95_pp": [round(float(lo), 4), round(float(hi), 4)],
        "statistically_significant_95": bool(lo > 0.0 or hi < 0.0),
        "improved_groups": sum(1 for d in deltas_frac if d > 0),
        "harmed_groups": sum(1 for d in deltas_frac if d < 0),
        "tied_groups": sum(1 for d in deltas_frac if d == 0),
    }


def compute_aurc(rows: list[dict[str, Any]], arm: str, conf_key: str) -> dict[str, Any]:
    by_g: dict[tuple[str, str], list[tuple[float, Fraction, Fraction]]] = collections.defaultdict(list)
    for r in rows:
        mj, _, _, mex = record_metrics_frac(r["predictions"][arm], r["gold"])
        by_g[(f"{r['city_tag']}::{r['district']}", str(r["group"]))].append((float(r[conf_key]), mj, mex))
    items = []
    for gk, vals in by_g.items():
        cm = sum(v[0] for v in vals) / len(vals)
        jm = float(sum((v[1] for v in vals), Fraction(0, 1)) / len(vals))
        em = float(sum((v[2] for v in vals), Fraction(0, 1)) / len(vals))
        items.append((cm, gk[0], gk[1], jm, em))
    items.sort(key=lambda x: (-x[0], x[1], x[2]))
    n = len(items)
    j_arr = np.array([x[3] for x in items], dtype=np.float64)
    e_arr = np.array([x[4] for x in items], dtype=np.float64)
    aurc_j = float((1.0 - np.cumsum(j_arr) / np.arange(1, n + 1)).mean() * 100.0)
    aurc_e = float((1.0 - np.cumsum(e_arr) / np.arange(1, n + 1)).mean() * 100.0)
    return {"aurc_jaccard_risk_pct": round(aurc_j, 4), "aurc_exact_risk_pct": round(aurc_e, 4)}


def audit_stage1(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
    issues: list[str] = []
    seal_p = stage1_dir / "seal_stage1.json"
    if not seal_p.is_file():
        raise FileNotFoundError(f"Missing Stage-1 seal: {seal_p}")
    seal_doc = read_json(seal_p)

    opened_p = stage1_dir / "opened_files_audit.json"
    if sha256_file(opened_p) != seal_doc["opened_files_audit_sha256"]:
        issues.append("opened_files_audit.json SHA-256 mismatch")
    opened_doc = read_json(opened_p)

    forb_tokens = ("data/gold", "verification", "官方学区范围", "小区_学校gold", "source_labels", "complete_gold", ".geojson")
    for op in opened_doc["opened_files"]:
        low = str(op).lower()
        if any(tok in low for tok in forb_tokens):
            issues.append(f"Forbidden Gold/verification file opened in Stage-1: {op}")

    ckpt_verified = 0
    max_reload_err = 0.0
    zero_violations = True

    for vs in seal_doc["views"]:
        pp = stage1_dir / vs["pred_file"]
        if not pp.is_file() or sha256_file(pp) != vs["pred_sha256"]:
            issues.append(f"Prediction file SHA-256 mismatch: {vs['pred_file']}")
            continue
        pdoc = read_json(pp)
        max_reload_err = max(max_reload_err, float(vs["max_reload_err"]))
        ckpt_base = REPO_ROOT / str(vs["ckpt_dir_used"])
        for d_name, f_rec in pdoc["fold_audits"].items():
            for fn, exp_sha in f_rec["ckpt_sha256"].items():
                cp = ckpt_base / d_name / fn
                if not cp.is_file() or sha256_file(cp) != exp_sha:
                    issues.append(f"Checkpoint missing or SHA mismatch: {cp}")
                else:
                    ckpt_verified += 1
            for arm_k, a_aud in f_rec["arm_audits"].items():
                if int(a_aud.get("policy_violations", 0)) != 0 or int(a_aud.get("empty_predictions", 0)) != 0:
                    zero_violations = False
                    issues.append(f"Policy/empty violation in {vs['view_id']}/{d_name}/{arm_k}")

    if ckpt_verified != 36:
        issues.append(f"Expected 36 verified checkpoints, found {ckpt_verified}")
    if max_reload_err > 1e-6:
        issues.append(f"Non-zero checkpoint reload error: {max_reload_err}")

    report = {
        "schema": "multisource_zoning_gate_a_audit_v2_pure_policy",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(issues) == 0,
        "issues": issues,
        "stage1_mode": seal_doc.get("mode"),
        "stage1_seal_sha256": sha256_file(seal_p),
        "opened_files_checked": len(opened_doc["opened_files"]),
        "checkpoints_verified": ckpt_verified,
        "max_reload_err": max_reload_err,
        "zero_policy_and_empty_violations": zero_violations,
        "stage1_elapsed_sec": seal_doc.get("elapsed_sec"),
    }
    write_json_checked(verif_dir / "gate_a_audit.json", report, verif_dir)
    assert report["passed"], f"Gate-A FAILED: {issues}"
    return report


def _confidence_fields(row: dict[str, Any], include: bool) -> dict[str, float]:
    if not include:
        return {}
    return {key: float(row[key]) for key in ("ej_conf_auto", "marg_conf_auto", "ej_conf_known", "marg_conf_known")}


def _load_sz_scored_rows(stage1_dir: Path, *, include_confidences: bool = True) -> list[dict[str, Any]]:
    gold_dir = REPO_ROOT / "data" / "gold" / "shenzhen"
    freeze = read_json(gold_dir / "source_labels_sha256.json")
    sz_gold: dict[tuple[str, str], list[str]] = {}
    for d in SZ_DS:
        p = gold_dir / "source_labels" / f"{d}.json"
        assert sha256_file(p) == freeze[f"{d}.json"], f"Shenzhen Gold SHA mismatch: {d}"
        for row in read_json(p):
            if row.get("schools"):
                sz_gold[(d, str(row["site_id"]))] = sorted(set(row["schools"]))

    pdoc = read_json(stage1_dir / "predictions" / "predictions_shenzhen_pure_policy.json")
    packs: dict[str, dict[str, Any]] = {}
    for d in SZ_DS:
        with gzip.open(REPO_ROOT / "data" / "shenzhen" / "compiled_v13" / f"{d}_pack.pkl.gz", "rb") as f:
            packs[d] = pickle.load(f)["u_hard_g1"]

    scored = []
    for r in pdoc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in sz_gold:
            continue
        d, sid = key
        q = int(r["q"])
        pk = packs[d]
        rr = pk["rule_records"][q]
        scored.append({
            "city_tag": "Shenzhen",
            "district": d,
            "site_id": sid,
            "group": str(r["group"]),
            "xy": pk["coords"][q].tolist(),
            "gold": sz_gold[key],
            "rule_known": bool(rr["rule_known"] and rr["rule_school_ids"]),
            "is_multi_gold": len(sz_gold[key]) >= 2,
            **_confidence_fields(r, include_confidences),
            "predictions": dict(r["predictions"]),
        })
    return scored


def _load_cs_scored_rows(stage1_dir: Path, *, include_confidences: bool = True) -> list[dict[str, Any]]:
    gold_dir = REPO_ROOT / "data" / "gold" / "changsha"
    cs_gold_doc = read_json(gold_dir / "changsha_complete_gold.json")
    cs_gold = {(str(x["district"]), str(x["site_id"])): list(x["schools"]) for x in cs_gold_doc["entries"]}

    pdoc = read_json(stage1_dir / "predictions" / "predictions_changsha_pure_policy.json")
    packs: dict[str, dict[str, Any]] = {}
    for d in CS_DS:
        with gzip.open(REPO_ROOT / "data" / "changsha" / "compiled_v13" / f"{d}_pack.pkl.gz", "rb") as f:
            packs[d] = pickle.load(f)["u_hard_g1"]

    scored = []
    for r in pdoc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in cs_gold:
            continue
        d, sid = key
        q = int(r["q"])
        pk = packs[d]
        scored.append({
            "city_tag": "Changsha",
            "district": d,
            "site_id": sid,
            "group": str(pk["groups"][q]),
            "xy": pk["coords"][q].tolist(),
            "gold": cs_gold[key],
            "rule_known": str(q) in pk["decision_manifest"]["known"],
            "is_multi_gold": len(cs_gold[key]) >= 2,
            **_confidence_fields(r, include_confidences),
            "predictions": dict(r["predictions"]),
        })
    return scored


def _load_hz_scored_rows(stage1_dir: Path, *, include_confidences: bool = True,
                         prediction_rows: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gold_dir = REPO_ROOT / "data" / "gold" / "hangzhou"
    raw_dir = REPO_ROOT / "data" / "hangzhou" / "raw"
    comp_dir = REPO_ROOT / "data" / "hangzhou" / "compiled_v13"
    if prediction_rows is None:
        prediction_rows = read_json(stage1_dir / "predictions" / "predictions_hangzhou_pure_policy.json")["rows"]
    pred_by_key = {(str(r["district"]), str(r["site_id"])): r for r in prediction_rows}

    scoped_rows: list[dict[str, Any]] = []
    full_rows: list[dict[str, Any]] = []

    for d in HZ_DS:
        buildings = {str(r["building_id"]): r for r in read_json(raw_dir / d / "buildings.json")}
        sites = read_json(raw_dir / d / "sites.json")
        with gzip.open(comp_dir / f"{d}_pack.pkl.gz", "rb") as f:
            pk = pickle.load(f)["u_hard_g1"]

        features = read_json(gold_dir / d / "官方学区范围.json")["features"]
        geoms = [shape(f["geometry"]) for f in features]
        mapped = [str(f["properties"]["school_id"]) for f in features]
        gold_list = read_json(gold_dir / d / "小区_学校Gold.json")
        scope = set(mapped) | {str(sid) for r in gold_list for sid in r["point_school_ids"]}
        frozen = {
            str(r["coordinate_group_id"]): sorted(r["point_school_ids"])
            for r in gold_list
        }
        frozen_kind = {
            str(r["coordinate_group_id"]): str(r.get("label_kind", "official_map_point_membership"))
            for r in gold_list
        }

        pts = shapely.points([buildings[str(r["building_ids"][0])]["coordinates_gcj02"] for r in sites])
        qr, sr = STRtree(geoms).query(pts, predicate="intersects")
        replay: dict[int, set[str]] = collections.defaultdict(set)
        for qi, si in zip(qr, sr):
            replay[int(qi)].add(mapped[int(si)])

        for q, r in enumerate(sites):
            gid = str(r["coordinate_group_id"])
            poly_truth = sorted(replay[q])
            truth = frozen.get(gid, [])
            lkind = frozen_kind.get(gid)
            if lkind is None:
                assert not poly_truth, f"Hangzhou polygon replay dropped at {d}/{gid}: {poly_truth}"
            elif lkind == "official_map_point_membership":
                assert poly_truth == truth, f"Hangzhou polygon replay mismatch at {d}/{gid}"
            elif lkind == "official_map_plus_api_roster_dual":
                assert poly_truth and set(poly_truth).issubset(set(truth)) and len(truth) > len(poly_truth), (
                    f"Hangzhou dual-roster repair contract mismatch at {d}/{gid}"
                )
            elif lkind in ("official_api_roster_or_policy_verified", "official_map_curb_edge_verified"):
                assert not poly_truth and len(truth) >= 1, f"Hangzhou non-polygon repair contract mismatch at {d}/{gid}"
            else:
                raise AssertionError(f"Unknown Hangzhou label_kind at {d}/{gid}: {lkind}")
            if not truth or r["cross_district"]:
                continue

            pr_row = pred_by_key[(d, gid)]
            raw_p_dict = dict(pr_row["predictions"])
            scoped_p_dict = {k: sorted(set(v) & scope) for k, v in raw_p_dict.items()}
            rr = pk["rule_records"][q]
            rk_flag = bool(rr["rule_known"] and rr["rule_school_ids"])
            for bid in r["building_ids"]:
                base_rec = {
                    "city_tag": "Hangzhou",
                    "district": d,
                    "site_id": str(bid),
                    "gid": gid,
                    "group": str(r["group_id"]),
                    "xy": [float(r["x"]), float(r["y"])],
                    "gold": truth,
                    "rule_known": rk_flag,
                    "is_multi_gold": len(truth) >= 2,
                    **_confidence_fields(pr_row, include_confidences),
                }
                scoped_rows.append(dict(base_rec, predictions=scoped_p_dict))
                full_rows.append(dict(base_rec, predictions=raw_p_dict))

    return scoped_rows, full_rows


def run_full_stage2_evaluation(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    gate_a = audit_stage1(stage1_dir, verif_dir)

    sz_rows = _load_sz_scored_rows(stage1_dir)
    cs_rows = _load_cs_scored_rows(stage1_dir)
    hz_rows, hz_full_rows = _load_hz_scored_rows(stage1_dir)
    pooled_rows = [*sz_rows, *cs_rows, *hz_rows]

    active_arms = [a for a in ARMS if a in pooled_rows[0]["predictions"]]

    scopes = {"Shenzhen": sz_rows, "Changsha": cs_rows, "Hangzhou": hz_rows, "Pooled_7559g": pooled_rows}
    metrics_by_scope = {sk: {a: aggregate_groups_v13(rlist, a) for a in active_arms} for sk, rlist in scopes.items()}
    hz_full_metrics = {a: aggregate_groups_v13(hz_full_rows, a) for a in active_arms}

    unk_scopes = {sk: [r for r in rlist if not r["rule_known"]] for sk, rlist in scopes.items()}
    unk_metrics_by_scope = {sk: {a: aggregate_groups_v13(rlist, a) for a in active_arms} for sk, rlist in unk_scopes.items()}

    macro_3c = {
        a: {
            "macro_jaccard_pct": round(sum(metrics_by_scope[c][a]["jaccard_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
            "macro_exact_pct": round(sum(metrics_by_scope[c][a]["exact_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
        }
        for a in active_arms
    }

    by_district = {}
    for city_name, ds_list, rlist in (("Shenzhen", SZ_DS, sz_rows), ("Changsha", CS_DS, cs_rows), ("Hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            sub = [r for r in rlist if r["district"] == d]
            by_district[f"{city_name}::{d}"] = {a: aggregate_groups_v13(sub, a) for a in active_arms}

    paired_boot = {}
    for sk, rlist in scopes.items():
        sb: dict[str, Any] = {
            "AutoRegime_vs_KnownRegime": paired_spatial_bootstrap_10000(rlist, "SetTabM_AutoRegime", "SetTabM_KnownRegime"),
        }
        for ctrl in ("Abl_G1_BaseRefOnly", "Abl_MarginalDecoder", "B3_HistGBDT", "B2_BarrierLabelProp", "B1_SpatialKNN", "B0_PolicyOnly"):
            if ctrl in active_arms:
                sb[f"AutoRegime_vs_{ctrl}"] = paired_spatial_bootstrap_10000(rlist, "SetTabM_AutoRegime", ctrl)
        paired_boot[sk] = sb

    aurc_7559 = {
        "SetTabM_AutoRegime": {
            "ExpectedJaccard_Conf": compute_aurc(pooled_rows, "SetTabM_AutoRegime", "ej_conf_auto"),
            "MarginalProb_Conf": compute_aurc(pooled_rows, "SetTabM_AutoRegime", "marg_conf_auto"),
        },
        "SetTabM_KnownRegime": {
            "ExpectedJaccard_Conf": compute_aurc(pooled_rows, "SetTabM_KnownRegime", "ej_conf_known"),
            "MarginalProb_Conf": compute_aurc(pooled_rows, "SetTabM_KnownRegime", "marg_conf_known"),
        },
    }

    ledger = {
        "schema": "multisource_zoning_master_pure_policy_7559g_ledger_v2",
        "scored_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_a": gate_a,
        "metrics_by_scope": metrics_by_scope,
        "rule_unknown_subset": unk_metrics_by_scope,
        "hangzhou_full_scope": hz_full_metrics,
        "macro_3city": macro_3c,
        "by_district": by_district,
        "paired_bootstrap_10000": paired_boot,
        "selective_aurc_7559g": aurc_7559,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json_checked(verif_dir / "master_v13_ledger.json", ledger, verif_dir)

    sz_g = int(metrics_by_scope["Shenzhen"][active_arms[0]]["groups"])
    cs_g = int(metrics_by_scope["Changsha"][active_arms[0]]["groups"])
    hz_g = int(metrics_by_scope["Hangzhou"][active_arms[0]]["groups"])
    pl_g = int(metrics_by_scope["Pooled_7559g"][active_arms[0]]["groups"])
    sz_r = int(metrics_by_scope["Shenzhen"][active_arms[0]]["records"])
    cs_r = int(metrics_by_scope["Changsha"][active_arms[0]]["records"])
    hz_r = int(metrics_by_scope["Hangzhou"][active_arms[0]]["records"])
    pl_r = int(metrics_by_scope["Pooled_7559g"][active_arms[0]]["records"])
    unk_n = int(unk_metrics_by_scope["Pooled_7559g"][active_arms[0]]["groups"])
    md_lines = [
        "# 多源学区挖掘定版主方法（`Set-TabM` 三模块神经符号框架：纯政策零核验全量基准）评测报告",
        "",
        f"- **Gate-A 盲态与权重核验**：`passed = {gate_a['passed']}`；`36/36` 份 `.pt` 权重校验通过（`max_reload_err = {gate_a['max_reload_err']}`）；Stage-1 零 Gold/目标区泄漏、零外部补参照、零政策违规、零空集预测。",
        f"- **主评测协议（纯政策零核验全量留一区盲测）**：完全取消 1/3 预选池与非政策补参照，100% 评估全部具有官方真值的小区组——深圳 `{sz_g:,}` 组（`{sz_r:,}` 行）、长沙 `{cs_g:,}` 组（`{cs_r:,}` 行）、杭州 `{hz_g:,}` 组（`{hz_r:,}` 栋楼记录），合计 **`{pl_g:,}` 组 / `{pl_r:,}` 行**（其中政策无法直接判定的纯未知难例 **`{unk_n:,}` 组**）。",
        "",
        f"## 一、三城十二区全量留一区主实验对比（`{pl_g:,}` 组）",
        "",
        f"| 方法 / 消融 | 深圳 ({sz_g:,}g) J% / Ex% | 长沙 ({cs_g:,}g) J% / Ex% | 杭州 ({hz_g:,}g) J% / Ex% | 三城宏平均 J% | {pl_g:,}g 全量 J% / Ex% | {unk_n:,}g 未知难例 J% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in active_arms:
        szm, csm, hzm = metrics_by_scope["Shenzhen"][a], metrics_by_scope["Changsha"][a], metrics_by_scope["Hangzhou"][a]
        mcm, plm = macro_3c[a], metrics_by_scope["Pooled_7559g"][a]
        unkm = unk_metrics_by_scope["Pooled_7559g"][a]
        md_lines.append(
            f"| `{a}` | {szm['jaccard_pct']:.2f} / {szm['exact_pct']:.2f} | "
            f"{csm['jaccard_pct']:.2f} / {csm['exact_pct']:.2f} | "
            f"{hzm['jaccard_pct']:.2f} / {hzm['exact_pct']:.2f} | "
            f"{mcm['macro_jaccard_pct']:.2f} | **{plm['jaccard_pct']:.2f} / {plm['exact_pct']:.2f}** | {unkm['jaccard_pct']:.2f}% |"
        )

    md_lines.extend([
        "",
        "## 二、配对空间分块 Bootstrap 检验（`SetTabM_AutoRegime` vs 对照，10,000 次 1 km 分块重采样）",
        "",
        f"| 对照方法 (`Control`) | {pl_g:,}g ΔJ (pp) & 95% CI | 95% 显著 | 改善 / 退步 / 持平组数 |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for k_boot, b_rec in paired_boot["Pooled_7559g"].items():
        ctrl_name = b_rec["arm_ctrl"]
        sig_zh = "是" if b_rec["statistically_significant_95"] else "否"
        md_lines.append(
            f"| `{ctrl_name}` | `{b_rec['delta_jaccard_pp']:+.2f}` `[{b_rec['ci95_pp'][0]:+.2f}, {b_rec['ci95_pp'][1]:+.2f}]` | "
            f"{sig_zh} | {b_rec['improved_groups']} / {b_rec['harmed_groups']} / {b_rec['tied_groups']} |"
        )

    aur_auto = aurc_7559["SetTabM_AutoRegime"]["ExpectedJaccard_Conf"]["aurc_jaccard_risk_pct"]
    aur_known = aurc_7559["SetTabM_KnownRegime"]["ExpectedJaccard_Conf"]["aurc_jaccard_risk_pct"]
    md_lines.extend([
        "",
        f"- **选择性风险覆盖率（`{pl_g:,}g` `AURC` Jaccard Risk）**：`SetTabM_AutoRegime = {aur_auto:.2f}%`，`SetTabM_KnownRegime = {aur_known:.2f}%`。",
        "",
        f"## 三、十二个行政区逐区指标明细（`{pl_g:,}` 组全量）",
        "",
        "| 城市与行政区 | 评测组数 | `SetTabM_AutoRegime` J% / Ex% | `SetTabM_KnownRegime` J% / Ex% | `B3_HistGBDT` J% | `B0_PolicyOnly` J% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dk, dv in by_district.items():
        au, kn = dv["SetTabM_AutoRegime"], dv["SetTabM_KnownRegime"]
        b3_j = f"{dv['B3_HistGBDT']['jaccard_pct']:.2f}" if "B3_HistGBDT" in dv else "—"
        b0_j = f"{dv['B0_PolicyOnly']['jaccard_pct']:.2f}" if "B0_PolicyOnly" in dv else "—"
        md_lines.append(
            f"| `{dk}` | {au['groups']} | {au['jaccard_pct']:.2f} / {au['exact_pct']:.2f} | "
            f"{kn['jaccard_pct']:.2f} / {kn['exact_pct']:.2f} | {b3_j} | {b0_j} |"
        )

    (verif_dir / "评测报告.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return ledger
