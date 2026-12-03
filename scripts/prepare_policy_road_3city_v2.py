"""Public-input-only builder for Unified 3-City Policy Road-Name & Boundary Chain V2 (`0` Gold access).

Builds deterministic 3-city / 12-district public geometry and full policy-feasibility (`build_chain_feasibility_mask`)
coverage audit at `outputs/policy_road_3city_v2_20261202/public_geometry/policy_road_audit.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import pickle
import re
import sys
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from multisource_zoning.audit_guard import install_blind_audit_hook, load_registry, sha256_file
from multisource_zoning.policy_road_resolver import (
    build_chain_feasibility_mask,
    build_district_road_chain_evidence,
    compile_policy_branch,
    extract_policy_dividers_repaired,
    load_raw_osm_aliases,
)
from multisource_zoning.road_chain import PAT as OLD_CHAIN_PAT, compile_chain as compile_chain_old
from multisource_zoning.spatial_barrier import extract_policy_salient_dividers, recover_exact_campus_xy_from_pack
from multisource_zoning.v13_data import load_compiled_city_view


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "policy_road_3city_v2_20261202" / "public_geometry",
    )
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=out)

    registry = load_registry()
    policy_rows = list(csv.DictReader((ROOT / "data/tabular_catalog/policy.csv").open(encoding="utf-8-sig")))
    school_rows = list(csv.DictReader((ROOT / "data/tabular_catalog/schools.csv").open(encoding="utf-8-sig")))
    school_name_map = {(r["district"], r["school_id"]): r["name"] for r in school_rows}

    summary_by_city: dict[str, Any] = {}
    accepted_by_city: dict[str, list[dict[str, Any]]] = {}
    unresolved_by_city: dict[str, list[dict[str, Any]]] = {}

    for vcfg in registry["views"]:
        city = str(vcfg["city_key"])
        compiled = load_compiled_city_view(vcfg, registry)
        packs = compiled["u_hard_g1"]
        neural_u = compiled["neural_u"]

        osm_path = ROOT / f"data/{city}/raw/map/osm_lines.pkl"
        ways = pickle.loads(osm_path.read_bytes())
        raw_json_p = ROOT / f"data/{city}/raw/map/roads_osm.json"
        alias_map = load_raw_osm_aliases(raw_json_p if raw_json_p.is_file() else None)

        osm_names = {
            str(w.get("name") or "").strip()
            for w in ways
            if str(w.get("name") or "").strip() and not bool(w.get("tunnel", False))
        }

        city_accepted: list[dict[str, Any]] = []
        city_unresolved: list[dict[str, Any]] = []
        old_accepted_cnt = 0
        district_summaries: dict[str, Any] = {}

        for d in vcfg["districts"]:
            pk = packs[d]
            campuses = recover_exact_campus_xy_from_pack(pk)
            d_pol_rows = [r for r in policy_rows if r["district"] == d]
            d_texts = [r["text"] for r in d_pol_rows]

            old_divs = extract_policy_salient_dividers(d_texts, osm_names)
            new_divs = extract_policy_dividers_repaired(d_texts, osm_names, alias_to_main=alias_map)
            added_divs = sorted(set(new_divs.keys()) - set(old_divs.keys()))

            by_sid: dict[str, list[str]] = {}
            for r in d_pol_rows:
                by_sid.setdefault(r["school_id"], []).append(r["text"])

            raw_pjson = ROOT / f"data/{city}/raw/{d}/policy.json"
            raw_sname: dict[str, str] = {}
            if raw_pjson.is_file():
                pdoc = json.loads(raw_pjson.read_text(encoding="utf-8"))
                if isinstance(pdoc, list):
                    for r in pdoc:
                        if isinstance(r, dict) and "school_id" in r and "school_name" in r:
                            raw_sname[str(r["school_id"])] = str(r["school_name"])

            d_old_ok = 0
            d_old_camp_ok = 0
            d_new_ok = 0
            d_new_regional_camp_ok = 0

            for sid, texts in sorted(by_sid.items()):
                if sid not in pk["school_ids"]:
                    continue
                si = pk["school_ids"].index(sid)
                if not pk["valid_camp"][si]:
                    continue
                sname = raw_sname.get(sid) or school_name_map.get((d, sid), sid)
                full_text = "\n".join(texts)
                branches = [
                    p.strip()
                    for p in re.split(r"\n|(?:^|[。；;])\s*\d+[.、]", full_text)
                    if p.strip()
                ]

                for br in branches:
                    if len(OLD_CHAIN_PAT.findall(br)) >= 4:
                        try:
                            _, o_info = compile_chain_old(br, ways, campuses[si])
                            d_old_ok += 1
                            if o_info.get("campus_inside", False):
                                d_old_camp_ok += 1
                                old_accepted_cnt += 1
                        except ValueError:
                            pass

                    try:
                        _, info = compile_policy_branch(br, ways, campuses[si], alias_to_main=alias_map)
                        rec = {
                            "city": city,
                            "district": d,
                            "school_id": sid,
                            "school_name": sname,
                            "full_policy": full_text,
                            "total_policy_branches": len(branches),
                            **info,
                        }
                        city_accepted.append(rec)
                        d_new_ok += 1
                        if info["campus_inside"] and info["general_regional_scope"]:
                            d_new_regional_camp_ok += 1
                    except ValueError as exc:
                        if str(exc) != "fewer than four directional road clauses":
                            city_unresolved.append({
                                "city": city,
                                "district": d,
                                "school_id": sid,
                                "school_name": sname,
                                "branch": br,
                                "reason": str(exc),
                            })

            elig_mask = build_chain_feasibility_mask(pk, neural_u[d])
            ev_mat, ev_details = build_district_road_chain_evidence(pk, elig_mask, city_accepted)
            district_summaries[d] = {
                "old_salient_dividers": len(old_divs),
                "repaired_salient_dividers": len(new_divs),
                "newly_recognized_dividers": added_divs,
                "old_compiled_branches": d_old_ok,
                "old_active_campus_branches": d_old_camp_ok,
                "repaired_compiled_branches": d_new_ok,
                "repaired_active_regional_branches": d_new_regional_camp_ok,
                "active_schools": ev_details,
                "positive_unknown_eligible_sites": int((ev_mat > 0).any(axis=1).sum()),
                "negative_sites": int((ev_mat < 0).any(axis=1).sum()),
            }
            print(
                f"[{city}/{d}] dividers: {len(old_divs)} -> {len(new_divs)} (+{len(added_divs)}) | "
                f"active_chains: {d_old_camp_ok} -> {d_new_regional_camp_ok} ({len(ev_details)} schools) | "
                f"pos_unk_sites={(ev_mat > 0).any(axis=1).sum()}",
                flush=True,
            )

        accepted_by_city[city] = city_accepted
        unresolved_by_city[city] = city_unresolved
        summary_by_city[city] = {
            "old_compiled_branches_total": old_accepted_cnt,
            "repaired_compiled_branches_total": len(city_accepted),
            "repaired_active_regional_branches_total": sum(
                int(r["campus_inside"] and r["general_regional_scope"]) for r in city_accepted
            ),
            "active_schools_total": sum(len(v["active_schools"]) for v in district_summaries.values()),
            "positive_unknown_sites_total": sum(v["positive_unknown_eligible_sites"] for v in district_summaries.values()),
            "unresolved_multi_road_branches": len(city_unresolved),
            "districts": district_summaries,
        }

    tracked_inputs = [
        Path(__file__).resolve(),
        ROOT / "src/multisource_zoning/policy_road_resolver.py",
        ROOT / "data/tabular_catalog/policy.csv",
        ROOT / "data/tabular_catalog/schools.csv",
        ROOT / "data/shenzhen/raw/map/osm_lines.pkl",
        ROOT / "data/shenzhen/raw/map/roads_osm.json",
        ROOT / "data/changsha/raw/map/osm_lines.pkl",
        ROOT / "data/hangzhou/raw/map/osm_lines.pkl",
    ]
    payload = {
        "schema": "repaired_policy_road_public_geometry_3city_v2",
        "summary_by_city": summary_by_city,
        "accepted_by_city": accepted_by_city,
        "unresolved_by_city": unresolved_by_city,
        "input_hashes": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in tracked_inputs if p.is_file()},
    }
    out_file = out / "policy_road_audit.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_file} (sha256={sha256_file(out_file)[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
