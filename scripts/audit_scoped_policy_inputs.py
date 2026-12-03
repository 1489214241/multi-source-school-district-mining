"""Inventory public scoped-policy inputs without reading supervision or Gold."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import pickle
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True
from multisource_zoning.audit_guard import install_blind_audit_hook, load_registry, sha256_file, _GUARD_STATE


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cities", nargs="+", default=["changsha", "shenzhen", "hangzhou"])
    ap.add_argument("--out", type=Path, default=Path("outputs/scoped_policy_study/input_audit"))
    args = ap.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=out)
    rows = list(csv.DictReader((ROOT / "data/tabular_catalog/policy.csv").open(encoding="utf-8-sig")))
    stats, inventory, hashes = {}, [], {}
    for view in load_registry()["views"]:
        city = view["city_key"]
        if city not in args.cities: continue
        rp = ROOT / "data" / city / "raw/map/osm_lines.pkl"
        with rp.open("rb") as f: ways = pickle.load(f)
        names = {w.get("name", "") for w in ways} - {""}
        hashes[rp.relative_to(ROOT).as_posix()] = sha256_file(rp)
        ds = {}
        for d in view["districts"]:
            pp = ROOT / view["compiled_dir"] / f"{d}_pack.pkl.gz"
            with gzip.open(pp, "rb") as f: pk = pickle.load(f)["u_hard_g1"]
            hashes[pp.relative_to(ROOT).as_posix()] = sha256_file(pp)
            qs = pk["target_candidate_queries"]
            kinds = Counter()
            for row in rows:
                if row["city"] != view["city_name_zh"] or row["district"] != d: continue
                t = row["text"]
                tags = []
                for tag, pattern in [
                    ("community_or_village", r"社区|村"), ("between_roads", r"之间|到.{1,12}路段"),
                    ("direction", r"以[东西南北]|[东西南北]侧|[东西南北]至"),
                    ("address_range", r"\d+\s*[-—至~～]\s*\d+.*号|单号|双号"),
                    ("exception_or_building", r"除外|不含|沿.{1,12}路|楼房|\d+幢"),
                    ("compound_path", r"→|一线|延伸|延长"),
                ]:
                    if re.search(pattern, t): tags.append(tag)
                matched_roads = sorted(n for n in names if len(n) >= 2 and n in t and not n.endswith("社区"))
                kinds.update(tags)
                inventory.append({**row, "types": tags, "exact_osm_names": matched_roads,
                    "status": "inventory_only_requires_clause_review",
                    "missing_prerequisites": (["site_community_membership"] if "community_or_village" in tags else [])
                      + (["validated_position_extent"] if "direction" in tags or "between_roads" in tags else [])
                      + (["exception_applicability"] if "exception_or_building" in tags else [])})
            ds[d] = {"public_queries": len(qs), "public_groups": len({str(pk['groups'][int(q)]) for q in qs}),
                "original_rule_known_queries": sum(bool(pk["rule_records"][int(q)]["rule_known"]) for q in qs),
                "policy_type_counts_overlapping": dict(kinds)}
        stats[city] = ds
    policy_path = ROOT / "data/tabular_catalog/policy.csv"
    hashes[policy_path.relative_to(ROOT).as_posix()] = sha256_file(policy_path)
    for name, doc in [("policy_inventory.json", inventory), ("input_audit.json", {
        "schema": "scoped_policy_input_audit_v1", "policy_rows": len(inventory),
        "cities": stats, "input_hashes": hashes, "opened_files": sorted(_GUARD_STATE["opened_files"]),
        "no_gold_or_supervision_loaded": True,
    })]:
        (out / name).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"policy_rows": len(inventory), "cities": stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
