"""Public-input-only survey of reconstructable ordered school boundary chains."""
from pathlib import Path
import json
import pickle
import re
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from multisource_zoning.audit_guard import install_blind_audit_hook,load_registry,sha256_file
from multisource_zoning.v13_data import load_compiled_city_view
from multisource_zoning.spatial_barrier import recover_exact_campus_xy_from_pack
from multisource_zoning.road_chain import compile_chain,PAT


def main():
    out=ROOT/"outputs/road_chain_20261201/public_geometry"
    out.mkdir(parents=True,exist_ok=True)
    install_blind_audit_hook(write_root=out)
    registry=load_registry(); view=next(v for v in registry["views"] if v["city_key"]=="hangzhou")
    compiled=load_compiled_city_view(view,registry)
    ways=pickle.loads((ROOT/"data/hangzhou/raw/map/osm_lines.pkl").read_bytes())
    good,bad=[],[]
    for d in view["districts"]:
        pk=compiled["u_hard_g1"][d]; campuses=recover_exact_campus_xy_from_pack(pk)
        policies=json.loads((ROOT/f"data/hangzhou/raw/{d}/policy.json").read_text(encoding="utf8"))
        for row in policies:
            sid=row["school_id"]
            if sid not in pk["school_ids"]:
                continue
            si=pk["school_ids"].index(sid)
            if not pk["valid_camp"][si]:
                continue
            text=row.get("scope_text") or ""
            parts=[p.strip() for p in re.split(r"\n|(?:^|[。；])\s*\d+[.、]",text) if len(PAT.findall(p))>=4]
            for part in parts:
                base={"district":d,"school_id":sid,"school_name":row["school_name"],"source":row.get("scope_text_source"),"full_policy":text}
                try:
                    poly,info=compile_chain(part,ways,campuses[si])
                    good.append({**base,**info})
                    print("OK",d,row["school_name"],round(info["area_km2"],3),info["campus_inside"],flush=True)
                except ValueError as exc:
                    bad.append({**base,"branch":part,"reason":str(exc)})
                    print("SKIP",d,row["school_name"],str(exc),flush=True)
    files=[Path(__file__),ROOT/"src/multisource_zoning/road_chain.py",ROOT/"data/hangzhou/raw/map/osm_lines.pkl",*sorted((ROOT/"data/hangzhou/raw").glob("*/policy.json"))]
    payload={"schema":"public_policy_road_chain_v1","accepted":good,"unresolved":bad,"input_hashes":{p.relative_to(ROOT).as_posix():sha256_file(p) for p in files}}
    (out/"boundary_routes.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("COMPILED",len(good),"UNRESOLVED",len(bad),flush=True)


if __name__=="__main__":
    main()
