"""Verify the sealed road-channel trial, then score the original Hangzhou cohort."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from multisource_zoning.audit_guard import read_json, sha256_file
from multisource_zoning.evaluator import (
    _load_hz_scored_rows, aggregate_groups_v13, paired_spatial_bootstrap_10000, record_metrics_frac,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def verify(stage1):
    import numpy as np
    seal = read_json(stage1 / "seal.json")
    for rel, digest in seal["files"].items():
        assert sha256_file(stage1 / rel) == digest, f"Changed sealed artifact: {rel}"
    contract = read_json(stage1 / "contract.json")
    for key in ("input_hashes", "code_hashes"):
        for rel, digest in contract[key].items():
            assert sha256_file(ROOT / rel) == digest, f"Changed {key}: {rel}"
    cache_manifest = read_json(ROOT / "outputs/scoped_policy_study/base_cache/cache_manifest.json")
    cache_changes = [rel for rel,digest in cache_manifest["input_hashes"].items() if sha256_file(ROOT / rel) != digest]
    # These two optional decoder extensions predate this trial. All three arms
    # use the same present decoder; baseline predictions must replay exactly.
    assert set(cache_changes) <= {"src/multisource_zoning/decoder_candidates.py", "src/multisource_zoning/decoder_posterior.py"}, cache_changes
    assert cache_manifest["seeds"] == contract["seeds"]
    access = read_json(stage1 / "access.json")
    for p in access["opened_files"]:
        low = p.lower().replace("\\", "/")
        assert not any(s in low for s in ("data/gold/", "/verification/", "官方学区范围", "小区_学校gold", "source_labels", ".geojson")), p
    doc = read_json(stage1 / "predictions/predictions_hangzhou_pure_policy.json")
    view = contract["view"]
    assert doc["arms"] == contract["arms"]
    assert len(doc["rows"]) == view["expected_stage1_rows"]
    assert len({(r["district"], r["site_id"]) for r in doc["rows"]}) == len(doc["rows"])
    for d, audit in doc["fold_audits"].items():
        expected = {f"{view['source_supervision_dir']}/{s}.npz" for s in view["districts"] if s != d}
        opened = {p.replace("\\", "/") for p in access["by_fold"][f"{view['view_id']}/{d}"] if "/source_supervision/" in p.replace("\\", "/")}
        assert opened == expected, (d, opened, expected)
        assert set(audit["sources"]) == set(view["districts"]) - {d}
        assert audit["baseline_replayed"]
        for a in audit["arms"].values():
            assert a["policy_violations"] == a["empty_predictions"] == 0
    matrices = pickle.loads((stage1 / "road_inputs.pkl").read_bytes())
    for d, m in matrices.items():
        np.testing.assert_array_equal(m["real"][m["row_permutation"]][:, m["school_permutation"]], m["shuffled"])
        assert np.isfinite(m["real"]).all() and (m["real"] >= 0).all() and (m["real"] <= 1).all()
    return contract, doc, {"passed": True, "sealed_utc": seal["sealed_utc"], "seal_sha256": sha256_file(stage1 / "seal.json"),
        "fit_and_inference_seconds": seal["seconds"], "opened_files": len(access["opened_files"]),
        "baseline_exact_replay": True, "per_fold_supervision_isolation": True, "zero_policy_and_empty_violations": True,
        "permuted_control_exact_replay": True, "baseline_scorer_and_inputs_hash_match": True,
        "baseline_cache_decoder_code_differences":cache_changes}


def changes(rows, candidate, control):
    groups = defaultdict(list)
    for r in rows:
        groups[r["district"], r["group"]].append(r)
    result = {"changed_groups": 0, "wrong_to_full": 0, "full_to_wrong": 0}
    for rs in groups.values():
        result["changed_groups"] += int(any(set(r["predictions"][candidate]) != set(r["predictions"][control]) for r in rs))
        before = all(record_metrics_frac(r["predictions"][control], r["gold"])[3] == 1 for r in rs)
        after = all(record_metrics_frac(r["predictions"][candidate], r["gold"])[3] == 1 for r in rs)
        result["wrong_to_full"] += int(after and not before)
        result["full_to_wrong"] += int(before and not after)
    return {**paired_spatial_bootstrap_10000(rows, candidate, control), **result}


def run(stage1, out):
    assert not (stage1.is_relative_to(out) or out.is_relative_to(stage1))
    contract, doc, audit = verify(stage1)
    print("Stage-1 seals, source isolation and control replay passed; opening Stage-2 Gold.", flush=True)
    rows, full = _load_hz_scored_rows(stage1, include_confidences=False)
    arms, districts = contract["arms"], contract["view"]["districts"]
    metrics = {a: aggregate_groups_v13(rows, a) for a in arms}
    assert metrics["Baseline"]["records"] == contract["view"]["expected_scored_rows"]
    assert metrics["Baseline"]["groups"] == contract["view"]["expected_scored_groups"]
    prior = read_json(ROOT / "outputs/scoped_policy_study/verification/ledger.json")
    assert metrics["Baseline"] == prior["metrics"]["Baseline"], "Baseline scoring or denominator drift"
    unknown = [r for r in rows if not r["rule_known"]]
    assert aggregate_groups_v13(unknown, "Baseline")["groups"] == 1296
    comparisons = [("RoadChannel", "Baseline"), ("ShuffledRoadChannel", "Baseline"), ("RoadChannel", "ShuffledRoadChannel")]
    paired = {f"{a}_vs_{b}": {"all": changes(rows, a, b), "original_unknown": changes(unknown, a, b),
        "districts": {d: changes([r for r in rows if r["district"] == d], a, b) for d in districts},
        "public_changed_sites": sum(set(r["predictions"][a]) != set(r["predictions"][b]) for r in doc["rows"])} for a, b in comparisons}
    names, schools = {}, {}
    for d in districts:
        names.update({(d,r["site_id"]):r["name"] for r in read_json(ROOT / f"data/hangzhou/raw/{d}/sites.json")})
        schools.update({r["school_id"]:r["school_name"] for r in read_json(ROOT / f"data/hangzhou/raw/{d}/schools.json")})
    by_site = defaultdict(list)
    for r in rows:
        by_site[r["district"], r["gid"]].append(r)
    cases = []
    for raw in doc["rows"]:
        if all(set(raw["predictions"][a]) == set(raw["predictions"]["Baseline"]) for a in arms[1:]):
            continue
        key = raw["district"], raw["site_id"]
        rs = by_site[key]
        cases.append({**raw, "name": names[key], "has_gold": bool(rs),
            "prediction_names": {a:[schools.get(s,s) for s in p] for a,p in raw["predictions"].items()},
            "gold_names": sorted({schools.get(s,s) for r in rs for s in r["gold"]}),
            "scored_records": [{"building_id":r["site_id"], "gold":r["gold"], "predictions":r["predictions"],
                "jaccard":{a:float(record_metrics_frac(r["predictions"][a],r["gold"])[0]) for a in arms}} for r in rs]})
    ledger = {"schema":"road_channel_stage2_v1", "scored_utc":datetime.now(timezone.utc).isoformat(),
        "protocol":"development_only_same_city_lodo_4_districts_original_cohort", "audit":audit,
        "metrics":metrics, "unknown_metrics":{a:aggregate_groups_v13(unknown,a) for a in arms},
        "full_school_scope_diagnostic":{a:aggregate_groups_v13(full,a) for a in arms},
        "districts":{d:{a:aggregate_groups_v13([r for r in rows if r['district']==d],a) for a in arms} for d in districts},
        "paired":paired, "input_audit":read_json(stage1 / "input_audit.json"), "fold_audits":doc["fold_audits"],
        "stage2_code_sha256":sha256_file(Path(__file__)),
        "limits":["Development comparison, not independent confirmation", "Only two scorer consumers of blk_neg changed; neural tensors and original decoder frozen", "Geometry crossing is not proven physical travel obstruction", "No target-based retuning after score opening"]}
    write(out / "ledger.json", ledger)
    write(out / "changed_cases.json", cases)
    for a,m in metrics.items():
        print(a,json.dumps(m,ensure_ascii=False),flush=True)
    for key,p in paired.items():
        print(key,json.dumps(p['all'],ensure_ascii=False),flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1",type=Path,default=ROOT / "outputs/verified_information_20261201/road_stage1")
    ap.add_argument("--out",type=Path,default=ROOT / "outputs/verified_information_20261201/road_verification")
    args=ap.parse_args()
    run(args.stage1.resolve(),args.out.resolve())
