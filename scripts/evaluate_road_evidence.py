"""Evaluate a sealed road-evidence development trial using the original cohort."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from multisource_zoning.audit_guard import read_json, sha256_file
from multisource_zoning.evaluator import _load_hz_scored_rows, aggregate_groups_v13, paired_spatial_bootstrap_10000, record_metrics_frac


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def compare(rows,a,b):
    result = paired_spatial_bootstrap_10000(rows,a,b)
    groups = defaultdict(list)
    for r in rows:
        groups[r["district"],r["group"]].append(r)
    result.update(wrong_to_full=0,full_to_wrong=0,changed_groups=0)
    for rs in groups.values():
        aa = all(set(r["predictions"][a]) == set(r["gold"]) for r in rs)
        bb = all(set(r["predictions"][b]) == set(r["gold"]) for r in rs)
        result["wrong_to_full"] += int(aa and not bb)
        result["full_to_wrong"] += int(bb and not aa)
        result["changed_groups"] += int(any(set(r["predictions"][a]) != set(r["predictions"][b]) for r in rs))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1",type=Path,default=ROOT / "outputs/road_evidence_20261201/stage1")
    ap.add_argument("--out",type=Path,default=ROOT / "outputs/road_evidence_20261201/verification")
    args=ap.parse_args()
    stage1,out=args.stage1.resolve(),args.out.resolve()
    assert not (stage1.is_relative_to(out) or out.is_relative_to(stage1))
    seal=read_json(stage1 / "seal.json")
    for p,h in seal["files"].items():
        assert sha256_file(stage1 / p) == h,p
    contract=read_json(stage1 / "contract.json")
    for p,h in contract["input_hashes"].items():
        assert sha256_file(ROOT / p) == h,p
    access=read_json(stage1 / "access.json")
    for p in access["opened_files"]:
        low=p.lower().replace("\\","/")
        assert not any(x in low for x in ("data/gold/","/verification/",".geojson","official_scope","source_labels","官方学区范围")),p
    doc=read_json(stage1 / "predictions/predictions_hangzhou_pure_policy.json")
    arms=doc["arms"]
    assert arms == contract["arms"]
    assert len(doc["rows"]) == contract["view"]["expected_stage1_rows"]
    assert len({(r["district"],r["site_id"]) for r in doc["rows"]}) == len(doc["rows"])
    for d,audit in doc["fold_audits"].items():
        assert audit["baseline_replayed"]
        assert d not in audit["sources"]
        opened={p for p in access["by_fold"].get(f"hangzhou/{d}",[]) if "/source_supervision/" in p}
        expected={f"{contract['view']['source_supervision_dir']}/{s}.npz" for s in audit["sources"]}
        assert opened == expected,(d,opened,expected)
        for a in audit["arms"].values():
            assert a["policy_violations"] == a["empty_predictions"] == 0
    print("Seals, original baseline and source-only selection verified; opening scoring Gold.",flush=True)
    rows,full=_load_hz_scored_rows(stage1,include_confidences=False)
    metrics={a:aggregate_groups_v13(rows,a) for a in arms}
    baseline=read_json(ROOT / "outputs/verified_information_20261201/road_verification/ledger.json")["metrics"]["Baseline"]
    assert metrics["Baseline"] == baseline
    unknown=[r for r in rows if not r["rule_known"]]
    districts=contract["view"]["districts"]
    pairs=[(a,"Baseline") for a in arms if a != "Baseline"]
    for a,b in (("DirectRoad","DirectNoRoadMatched"),("GraphRoad","GraphNoRoadMatched"),("DirectRoad","NoRoadSelected"),("GraphRoad","NoRoadSelected"),("RoadSelected","NoRoadMatched"),("RoadSelected","ShuffledRoad")):
        if a in arms and b in arms:
            pairs.append((a,b))
    ledger={"schema":"road_evidence_evaluation_v1","protocol":"development_same_city_leave_one_district_out_original_cohort",
            "scored_utc":datetime.now(timezone.utc).isoformat(),"seal_sha256":sha256_file(stage1 / "seal.json"),
            "audit":{"passed":True,"baseline_exact_replay":True,"per_fold_source_supervision_isolation":True,"policy_violations":0,"empty_predictions":0},
            "metrics":metrics,"unknown_metrics":{a:aggregate_groups_v13(unknown,a) for a in arms},
            "full_scope_metrics":{a:aggregate_groups_v13(full,a) for a in arms},
            "districts":{d:{a:aggregate_groups_v13([r for r in rows if r['district']==d],a) for a in arms} for d in districts},
            "paired":{f"{a}_vs_{b}":{"all":compare(rows,a,b),"unknown":compare(unknown,a,b),"districts":{d:compare([r for r in rows if r['district']==d],a,b) for d in districts}} for a,b in pairs},
            "source_selected":{d:a.get("selected") for d,a in doc["fold_audits"].items()},
            "limitations":["Development exploration on previously inspected districts; not independent confirmation", "No target labels enter fitting or source selection", "Road geometry defines statistical separation, not measured travel time"],
            "evaluation_code_sha256":sha256_file(Path(__file__))}
    write(out / "ledger.json",ledger)
    names,schools={},{}
    for d in districts:
        names.update({(d,r["site_id"]):r["name"] for r in read_json(ROOT / f"data/hangzhou/raw/{d}/sites.json")})
        schools.update({r["school_id"]:r["school_name"] for r in read_json(ROOT / f"data/hangzhou/raw/{d}/schools.json")})
    cases=[]
    for r in rows:
        if not any(set(r["predictions"][a]) != set(r["predictions"]["Baseline"]) for a in arms):
            continue
        cases.append({**r,"name":names.get((r["district"],r["gid"]),r["gid"]),
                      "gold_names":[schools.get(s,s) for s in r["gold"]],
                      "prediction_names":{a:[schools.get(s,s) for s in p] for a,p in r["predictions"].items()},
                      "jaccard":{a:float(record_metrics_frac(r["predictions"][a],r["gold"])[0]) for a in arms}})
    write(out / "changed_cases.json",cases)
    for a,m in metrics.items():
        print(a,json.dumps(m,ensure_ascii=False),flush=True)
    for k,p in ledger["paired"].items():
        print(k,json.dumps(p["all"],ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
