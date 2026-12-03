"""Extract archived public geographic facts with exact, phase-preserving joins.

This is an input audit. It does not open school-assignment Gold or train a model.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/verified_information_20261201/source_audit"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def norm(value):
    # Only formatting normalization: no suffix/phase removal or fuzzy matching.
    return re.sub(r"\s+", "", value or "").replace("（", "(").replace("）", ")")


def site_index(district):
    sites = read(ROOT / f"data/hangzhou/raw/{district}/sites.json")
    index = defaultdict(dict)
    for row in sites:
        for name in {row["name"], *row.get("building_names", [])}:
            index[norm(name)][row["site_id"]] = row
    return sites, index


def join(facts, district):
    sites, index = site_index(district)
    joined, unresolved = [], []
    for fact in facts:
        candidates = list(index.get(norm(fact["estate_name"]), {}).values())
        if len(candidates) == 1:
            site = candidates[0]
            joined.append({**fact, "district": district, "site_id": site["site_id"],
                "site_name": site["name"], "site_aliases": site.get("building_names", []),
                "join": "unique_same_district_exact_name_or_existing_alias"})
        else:
            unresolved.append({**fact, "reason": "no_exact_match" if not candidates else "ambiguous_exact_match",
                "candidate_site_ids": [s["site_id"] for s in candidates]})
    return joined, unresolved, {"catalogue_sites": len(sites), "facts": len(facts),
        "matched_facts": len(joined), "matched_sites": len({r["site_id"] for r in joined}),
        "unmatched_facts": len(unresolved), "join_limitation": "Catalogue name alignment, not independent coordinate or 2026 jurisdiction validation"}


def main():
    import pymupdf
    pdf = OUT / "gongshu_property_stars_2025.pdf"
    source = next(x for x in read(OUT / "bulk_source_fetch.json") if x["key"] == "gongshu_property_stars_2025")
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == source["sha256"]
    document = pymupdf.open(pdf)
    facts, page_counts = [], {}
    for pno in range(2, len(document)):
        tables = document[pno].find_tables()
        assert len(tables.tables) == 1, (pno, len(tables.tables))
        rows = tables.tables[0].extract()
        page_counts[pno + 1] = 0
        for row in rows:
            if norm(row[0]) == "序号":
                continue
            assert len(row) == 5 and all(x is not None and norm(x) for x in row), (pno, row)
            ident, street, estate, company, stars = map(norm, row)
            assert ident.isdigit(), (pno, row)
            facts.append({"source_id": "gongshu_property_stars_2025", "source_url": source["url"],
                "source_sha256": source["sha256"], "source_date": "2025-01-09", "assessment_year": 2024,
                "pdf_page": pno + 1, "row_number": int(ident), "estate_name": estate,
                "relation": "recorded_street", "object": street + "街道", "original_street_text": street,
                "property_company": company, "stars": stars,
                "raw_row": row, "limitation": "Street association at source date; not administrative-community or school membership"})
            page_counts[pno + 1] += 1
    assert [r["row_number"] for r in facts] == list(range(1, 373))
    stars = dict(Counter(r["stars"] for r in facts))
    assert stars == {"四星": 35, "三星": 52, "二星": 219, "一星": 66}, stars
    joined, unresolved, coverage = join(facts, "拱墅区")
    street_sets = defaultdict(set)
    for r in joined:
        street_sets[r["site_id"]].add(r["object"])
    assert all(len(x) == 1 for x in street_sets.values()), "Contradictory street joins"
    write("gongshu_property_rows.json", facts)
    write("gongshu_property_joined.json", joined)
    write("gongshu_property_unmatched.json", unresolved)

    profiles = read(OUT / "community_profiles.json")
    by_name = {p["name"]: p for p in profiles}
    lists = {"五柳社区": ["筑境花园", "伊顿庄园"], "民主社区": ["锦福家园", "锦和家园", "青城山语间", "颐和山庄", "西子玫瑰园", "桃李春风", "岛上锦源", "麒麟山庄", "锦绣钱塘", "大华西野风韵"]}
    explicit = []
    for community, names in lists.items():
        p = by_name[community]
        raw_path = OUT / f"{community}.html"
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == p["sha256"]
        for name in names:
            assert name in p["text"]
            explicit.append({"source_id": f"linan_jinbei_{community}", "source_url": p["url"],
                "source_sha256": p["sha256"], "source_date": "2019-06-26", "estate_name": name,
                "relation": "explicit_community_membership", "object": community,
                "quote": "辖区由筑境花园、伊顿庄园2个住宅小区" if community == "五柳社区" else "辖区内有锦福家园、锦和家园2个安置小区；青城山语间、颐和山庄、西子玫瑰园、桃李春风、岛上锦源、麒麟山庄、锦绣钱塘、大华西野风韵8个住宅小区。",
                "limitation": "Explicit 2019 membership; continuation to 2026 is not established"})
    pj, pu, pc = join(explicit, "临安区")
    write("jinbei_explicit_membership_facts.json", explicit)
    write("jinbei_explicit_membership_joined.json", pj)
    write("jinbei_explicit_membership_unmatched.json", pu)
    fy_source = next(x for x in read(OUT / "extra_sources_fetch.json") if x["key"] == "fuyang_good_homes_2021")
    fy_html = OUT / "fuyang_good_homes_2021.html"
    assert fy_source["status"] == 200
    assert hashlib.sha256(fy_html.read_bytes()).hexdigest() == fy_source["sha256"]
    fy_text = (OUT / "fuyang_good_homes_2021.txt").read_text(encoding="utf8")
    fy_pairs = [("富春江滨府","城西社区"), ("迎宾首府","东兴社区"), ("北都荟公寓","新汇社区"),
        ("新山水御园","东吴社区"), ("容大·五环城市花园","金秋社区"), ("天河花苑","江滨社区"),
        ("梓树花苑","梓树村"), ("施家园花苑","东坞山村"), ("雁沙公寓","中沙村")]
    fy_facts = []
    for estate, community in fy_pairs:
        assert community + estate in fy_text
        fy_facts.append({"source_id":fy_source["key"], "source_url":fy_source["url"], "source_sha256":fy_source["sha256"],
            "source_date":"2021-12-03", "estate_name":estate, "relation":"explicit_community_or_village_membership",
            "object":community, "quote":community + estate,
            "limitation":"2021 local newspaper list; continuation to 2026 and school membership are not established"})
    fj, fu, fc = join(fy_facts, "富阳区")
    write("fuyang_membership_facts.json", fy_facts)
    write("fuyang_membership_joined.json", fj)
    write("fuyang_membership_unmatched.json", fu)

    # Applicability check uses public policy and existing rule records, never Gold.
    import gzip, pickle
    policy_alignment = []
    for district, group in (("拱墅区",joined),("临安区",pj),("富阳区",fj)):
        with gzip.open(ROOT / f"data/hangzhou/compiled_v13/{district}_pack.pkl.gz", "rb") as f:
            pack = pickle.load(f)["u_hard_g1"]
        rules = dict(zip(pack["site_ids"],pack["rule_records"]))
        policy = (ROOT / f"data/hangzhou/raw/{district}/policy_text.txt").read_text(encoding="utf8")
        blocks = policy.split("\n## ")
        for fact in group:
            rr = rules[fact["site_id"]]
            policy_alignment.append({"district":district, "site_id":fact["site_id"], "name":fact["site_name"],
                "source_id":fact["source_id"], "relation":fact["relation"], "object":fact["object"],
                "original_rule_known":bool(rr["rule_known"] and rr["rule_school_ids"]),
                "public_policy_mentions_object":fact["object"] in policy,
                "policy_blocks_mentioning_object":[b.strip() for b in blocks if fact["object"] in b],
                "interpretation":"Text occurrence is an applicability lead, not proof that all clause conditions hold"})
    write("public_policy_alignment.json",policy_alignment)
    placeholders = [p["name"] for p in profiles if "暂无内容可显示" in p["text"]]
    summary = {"schema": "verified_public_input_audit_v1", "gold_used": False, "model_run_with_new_public_sources": False,
        "gongshu_property": {**coverage, "page_row_counts": page_counts, "stars": stars,
            "street_count": len({r["object"] for r in facts}), "pdf_visual_checks": [3, 13],
            "phase_preserved": True, "street_conflicts_in_unique_joins": 0},
        "jinbei_profiles": {"profiles_requested": len(profiles), "http_200": sum(p["status"] == 200 for p in profiles),
            "placeholder_pages": placeholders, "actual_content_pages": len(profiles) - len(placeholders),
            "explicit_membership": pc, "used_communities": list(lists)},
        "fuyang_2021_list":fc,
        "repeat_access": {r["key"]:{"status":r.get("status"),"sha256":r.get("sha256"),
            "byte_identical_to_initial":r.get("sha256")==original} for r in read(OUT / "repeat_and_followup_fetch.json")
            for original in [source["sha256"] if r["key"]=="property_repeat" else by_name["五柳社区"]["sha256"] if r["key"]=="wuliu_repeat" else by_name["民主社区"]["sha256"]]
            if r["key"] in {"property_repeat","wuliu_repeat","minzhu_repeat"}},
        "public_policy_alignment": {d:{"matched_sites":len({r["site_id"] for r in policy_alignment if r["district"]==d}),
            "sites_with_object_in_policy":len({r["site_id"] for r in policy_alignment if r["district"]==d and r["public_policy_mentions_object"]}),
            "original_unknown_sites_with_object_in_policy":len({r["site_id"] for r in policy_alignment if r["district"]==d and r["public_policy_mentions_object"] and not r["original_rule_known"]})}
            for d in ("拱墅区","临安区","富阳区")},
        "matching_normalization": "Whitespace and full-width parentheses only; retain phase/building scope; existing exact catalogue aliases allowed",
        "not_verified": ["Future source uptime", "Complete citywide coverage", "2026 continuity of dated relations", "Accuracy gain from these new public-source facts"]}
    write("source_coverage.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("JINBEI_MATCHES", json.dumps([{k:r[k] for k in ("estate_name", "object", "site_name")} for r in pj], ensure_ascii=False))
    print("FUYANG_MATCHES", json.dumps([{k:r[k] for k in ("estate_name", "object", "site_name")} for r in fj], ensure_ascii=False))


if __name__ == "__main__":
    main()
