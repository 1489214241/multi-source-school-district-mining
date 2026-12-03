"""Build the first Hangzhou geographic-evidence snapshot from archived public sources.

Only exact normalized catalogue names/recorded aliases are joined. All geographic
sources in this pilot predate the 2026 policy and therefore supply soft evidence.
Unsupported policy qualifiers stay unknown. No target answers are loaded.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import pickle
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.dont_write_bytecode = True
from multisource_zoning.audit_guard import install_blind_audit_hook, sha256_file, _GUARD_STATE
from multisource_zoning.scoped_policy import compile_scoped_clauses, evaluate_scoped_clauses, atom_keys


def norm(s):
    return re.sub(r"[\s·•]", "", str(s)).replace("（", "(").replace("）", ")")


def atom(key, modality): return {"op": "atom", "key": key, "modality": modality}


def road_condition(detail):
    detail = detail.strip().removesuffix("部分").replace("到", "至").replace("与", "至")
    between = re.fullmatch(r"(.+?路)至(.+?路)(?:之间|段)", detail)
    if between:
        return atom("between:" + between[1] + ":" + between[2] + ":y", "geometry")
    parts = re.split(r"[、，,]", detail)
    cs = []
    for part in parts:
        m = re.fullmatch(r"(.+?)(?:以)?([东西南北])(?:侧)?", part.strip())
        if not m: return {"op": "unknown", "reason": "unparsed_qualifier", "text": detail}
        cs.append(atom("side:" + m[1] + ":" + m[2], "geometry"))
    return cs[0] if len(cs) == 1 else {"op": "and", "children": cs}


def proposal(row, community):
    """Parse only the local community qualifier; uncertain scope is retained."""
    t = row["text"]; start = t.find(community)
    if start < 0: return None
    after = t[start + len(community):]
    exprs = [atom("community:" + community, "community")]
    fragment = community
    previous = re.split(r"[、，,；;。\n]", t[:start])[-1]
    # A directional prefix can scope the named community, even outside parentheses.
    prefix = re.search(r"([^、，,；;。\n]+(?:路|街|道))以([东西南北])的?$", previous)
    if prefix:
        exprs.append(atom("side:" + prefix[1] + ":" + prefix[2], "geometry"))
        fragment = t[start-len(prefix[0]):start+len(community)]
    elif re.search(r"以[东西南北]|区域|所辖|除外|不含|片区", previous):
        exprs.append({"op": "unknown", "reason": "unparsed_prefix", "text": previous})
    qualifier = re.match(r"(?:部分)?[（(]([^（）()]*)[）)]", after)
    if qualifier:
        fragment += qualifier[0]
        detail = qualifier[1]
        if detail in ("南", "北") and prefix:
            pass
        elif not re.search(r"之间|[东西南北]|除外|不含|原|筹|组|户", detail):
            # Listed estates are sufficient cases; do not assume the list proves
            # unrestricted coverage of the whole administrative community.
            names = detail.removeprefix("含")
            exprs.append(atom("named_any:" + names, "address"))
        elif "不含" in detail or "除外" in detail:
            exprs.append(atom("exception:" + detail, "exception"))
        else:
            exprs.append(road_condition(detail))
    elif after.startswith(("部分", "南", "北", "中", "（", "(")):
        exprs.append({"op": "unknown", "reason": "unresolved_community_subset", "text": after[:40]})
    elif after and not re.match(r"[、，,；;。\s]|适龄儿童|的户籍|的常住|及|和|全部|所辖|内", after):
        exprs.append({"op": "unknown", "reason": "unparsed_suffix", "text": after[:40]})
    return {"district": row["district"], "school_id": row["school_id"], "entry": row["entry"],
        "fragment": fragment, "expr": {"op": "and", "children": exprs},
        "review_basis": "literal community mention plus conservative local qualifier template"}


def crossings(ways, name, point, axis):
    vals=[]; fixed=0 if axis=="y" else 1; moving=1-fixed
    for way in ways.get(name, []):
        xy=way["xy"]
        for a,b in zip(xy[:-1],xy[1:]):
            if a[fixed] == b[fixed]: continue
            frac=(point[fixed]-a[fixed])/(b[fixed]-a[fixed])
            if 0<=frac<=1: vals.append(float(a[moving]+frac*(b[moving]-a[moving])))
    return vals


def geometry_observation(key, ways, point):
    parts=key.split(":")
    if parts[0]=="side":
        _,name,side=parts; axis="y" if side in ("南","北") else "x"
        vals=crossings(ways,name,point,axis)
        sign=1 if side in ("北","东") else -1
        delta=[sign*(point[1 if axis=="y" else 0]-v) for v in vals]
        nominal=1 if delta and min(delta)>0 else (-1 if delta and max(delta)<0 else 0)
        details={"road":name,"axis":axis,"signed_distances_m":delta}
    else:
        _,a,b,axis=parts
        av,bv=crossings(ways,a,point,axis),crossings(ways,b,point,axis)
        x=point[1 if axis=="y" else 0]
        checks=[min(u,v)<x<max(u,v) for u in av for v in bv]
        nominal=1 if checks and all(checks) else (-1 if checks and not any(checks) else 0)
        details={"roads":[a,b],"axis":axis,"intersections_a":av,"intersections_b":bv}
    return {"truth":0,"nominal":nominal,"reason":"representative_point_extent_unknown" if nominal else "missing_or_ambiguous_road",
        "source_ids":["hangzhou_osm_snapshot"],"uncertainty_m":None,**details}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=Path("outputs/scoped_policy_study/evidence"))
    args=ap.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    install_blind_audit_hook(write_root=out)
    rows=list(csv.DictReader((ROOT/"data/tabular_catalog/policy.csv").open(encoding="utf-8-sig")))
    school_rows=list(csv.DictReader((ROOT/"data/tabular_catalog/schools.csv").open(encoding="utf-8-sig")))
    src=out/"sources"
    source_specs=[
        ("rail_eia_2023","hangzhou_rail_eia.pdf",2023,"https://epb.hangzhou.gov.cn/attach/0/b83ed4ea12a64951b5097fe424502c11.pdf"),
        ("linan_yearbook_2024","linan_community_yearbook.pdf",2023,"https://zjjcmspublic.oss-cn-hangzhou-zwynet-d01-a.internet.cloud.zj.gov.cn/jcms_files/jcms1/web2242/site/attach/0/76fd3f8aafe741d19ec09f13a1670718.pdf"),
        ("donghe_lizi_2022","donghe_lizi_2022.html",2022,"https://hangzhou.zjol.com.cn/jrsd/bwzg/202204/t20220425_24136316.shtml"),
        ("donghe_chunxiao_2024","donghe_chunxiao_2024.html",2024,"https://hznews.hangzhou.com.cn/shehui/content/2024-04/08/content_8712567.htm"),
        ("jiangyang_profile","jiangyang_profile.html",2023,"https://qsh.lanews.com.cn/content/2019-12/24/content_8990758.htm"),
    ]
    sources={sid:{"source_id":sid,"url":u,"observed_year":year,"policy_year":2026,
        "temporal_status":"continuity_to_2026_unverified","file":str((src/fn).relative_to(ROOT)).replace("\\","/"),
        "sha256":sha256_file(src/fn)} for sid,fn,year,u in source_specs}
    facts=[]
    for r in json.loads((out/"rail_community_rows.json").read_text(encoding="utf-8")):
        m=re.fullmatch(r".+?街道(.+?(?:社区|村))",r["location"])
        if not m or r["district"] not in {"萧山区","拱墅区"}: continue
        for name in r["site_name"].split("、"):
            facts.append({"district":r["district"],"site_name":name,"community":m[1],
                "source_id":"rail_eia_2023","page":r["page"],"source_row":r["source_row"],"observed_year":2023})
    for name,comm in [("青山鹤鸣西区","鹤亭社区"),("星汇花园西区","星汇社区"),("朗香府","秦山社区"),
        ("青山印象府","蒋杨社区"),("云杉郡","太平社区"),("中天珺府","青山社区"),("盛景蔚澜名邸","秦山社区")]:
        facts.append({"district":"临安区","site_name":name,"community":comm,"source_id":"linan_yearbook_2024","page":13,"observed_year":2023})
    for name,sid,year in [("利兹城市公寓","donghe_lizi_2022",2022),("东河春晓","donghe_chunxiao_2024",2024)]:
        facts.append({"district":"拱墅区","site_name":name,"community":"东河社区","source_id":sid,"observed_year":year})
    for name in ["麓语湖苑","青山印象府","丽光城","丽云府","崇文栖云府"]:
        facts.append({"district":"临安区","site_name":name,"community":"蒋杨社区","source_id":"jiangyang_profile","observed_year":2023})
    vocab=defaultdict(set)
    for f in facts:vocab[f["district"]].add(f["community"])
    specs=[]
    for row in rows:
        for comm in sorted(vocab[row["district"]]):
            p=proposal(row,comm)
            if p is None:continue
            # Reuse only an explicitly stated dual-zone pair with unique catalogue names.
            dual=re.search(r"([\u4e00-\u9fff]+小学)(?:与|和)([\u4e00-\u9fff]+小学)实行双学区",row["text"])
            if dual:
                partner=[]
                for name in dual.groups():
                    match=[s["school_id"] for s in school_rows if s["district"]==row["district"] and name in s["name"]]
                    if len(match)==1:partner.extend(match)
                if len(set(partner))==2:
                    p["shared_school_ids"]=sorted(set(partner)-{row["school_id"]});p["shared_basis"]=dual[0]
            specs.append(p)
    compiled=compile_scoped_clauses(rows,{"reviewed_clauses":specs})
    with (ROOT/"data/hangzhou/raw/map/osm_lines.pkl").open("rb") as f:raw_ways=pickle.load(f)
    ways=defaultdict(list)
    for w in raw_ways:
        if w.get("name") and not w.get("tunnel",False):ways[w["name"]].append(w)
    required=defaultdict(set)
    for c in compiled["clauses"]:required[c["district"]].update(atom_keys(c["expr"]))
    sites=[]; joins=[]; missing=[]
    for district in ("拱墅区","萧山区","富阳区","临安区"):
        bs=json.loads((ROOT/f"data/hangzhou/raw/{district}/buildings.json").read_text(encoding="utf-8-sig"))
        aliases=defaultdict(set); names_by_site=defaultdict(set)
        for b in bs:
            names=[b["building_name"],b.get("building_name_original","")]+list(b.get("building_name_aliases",[]))
            for nm in names:
                if isinstance(nm,str) and nm:
                    aliases[norm(nm)].add(b["coordinate_group_id"])
                    names_by_site[b["coordinate_group_id"]].add(norm(nm))
        bysite=defaultdict(list)
        for fact in [f for f in facts if f["district"]==district]:
            match=aliases.get(norm(fact["site_name"]),set())
            if len(match)!=1:
                missing.append({**fact,"reason":"no_exact_catalogue_match" if not match else "ambiguous_name","matches":sorted(match)})
                continue
            sid=next(iter(match));bysite[sid].append(fact);joins.append({**fact,"site_id":sid,"match_basis":"exact_normalized_name_or_recorded_alias"})
        with gzip.open(ROOT/f"data/hangzhou/compiled_v13/{district}_pack.pkl.gz","rb") as f:pk=pickle.load(f)["u_hard_g1"]
        for q in pk["target_candidate_queries"]:
            q=int(q);sid=pk["site_ids"][q];fs=bysite.get(sid,[]);atoms={}
            comms={f["community"] for f in fs}
            for key in required[district]:
                if key.startswith("community:"):
                    comm=key.split(":",1)[1]
                    if len(comms)==1:
                        atoms[key]={"truth":0,"nominal":1 if comm in comms else -1,
                            "reason":"administrative_membership_year_unverified","source_ids":sorted({f["source_id"] for f in fs})}
                    elif len(comms)>1:
                        atoms[key]={"truth":0,"nominal":0,"reason":"conflicting_memberships","source_ids":sorted({f["source_id"] for f in fs})}
                elif key.startswith(("side:","between:")) and fs:
                    atoms[key]=geometry_observation(key,ways,pk["coords"][q])
                elif key.startswith("exception:") and fs:
                    atoms[key]={"truth":0,"nominal":0,"reason":"building_or_frontage_exception_unverified"}
                elif key.startswith("named_any:") and fs:
                    allowed={norm(n) for n in re.split(r"[、，,]",key.split(":",1)[1])}
                    matched=bool(allowed & names_by_site[sid])
                    atoms[key]={"truth":1 if matched else 0,"nominal":1 if matched else 0,
                        "reason":"explicit_named_subset_match" if matched else "named_subset_not_resolved",
                        "source_ids":["public_policy_and_catalogue"]}
            sites.append({"district":district,"site_id":sid,"atoms":atoms})
    evaluated=evaluate_scoped_clauses(sites,compiled)
    summary={"sources":len(sources),"extracted_geographic_facts":len(facts),"joined_facts":len(joins),
        "joined_sites":len({(f['district'],f['site_id']) for f in joins}),"unmatched_facts":len(missing),
        "compiled_fragments":len(compiled["clauses"]),"public_queries":len(sites),
        "raw_support_sites":{mode:sum(bool(e["hints"][mode]["support"]) for e in evaluated) for mode in ("scoped","community","geometry")},
        "hard_include_sites":sum(bool(e["include"]) for e in evaluated),
        "hard_exclude_sites":sum(bool(e["exclude"]) for e in evaluated)}
    for name,doc in {"sources.json":sources,"geographic_facts.json":facts,"joined_facts.json":joins,
        "unmatched_facts.json":missing,"reviewed_clauses.json":specs,"compiled_clauses.json":compiled,
        "site_facts.json":sites,"evaluated_evidence.json":evaluated,"coverage_summary.json":summary,
        "evidence_open_audit.json":{"opened_files":sorted(_GUARD_STATE["opened_files"])} }.items():
        (out/name).write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    for c in compiled["clauses"]:
        print(c["district"],c["school_id"],c["fragment"],json.dumps(c["expr"],ensure_ascii=False))


if __name__=="__main__":main()
