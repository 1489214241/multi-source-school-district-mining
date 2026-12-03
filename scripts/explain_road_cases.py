"""Trace matched road/no-road prediction changes to public road measurements."""
import gzip
import json
import pickle
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import shapely
from multisource_zoning.road_evidence import RoadIndex,ROAD_CLASSES
from multisource_zoning.spatial_barrier import recover_exact_campus_xy_from_pack


def read(p): return json.loads(p.read_text(encoding='utf8'))


def main():
    folder=ROOT/'outputs/road_final_controls_20261201'
    raw={(r['district'],r['site_id']):r for r in read(folder/'stage1/predictions/predictions_hangzhou_pure_policy.json')['rows']}
    selected=[r for r in read(folder/'verification/changed_cases.json') if r['name'] in ['山水美庐','秦望府南一区','浪漫香槟东区']]
    ways=pickle.loads((ROOT/'data/hangzhou/raw/map/osm_lines.pkl').read_bytes())
    filtered=[w for w in ways if w.get('cls') in ROAD_CLASSES and len(w['xy'])>=2]
    index=RoadIndex(ways); result=[]
    for r in selected:
        d=r['district']; p=raw[d,r['gid']]
        with gzip.open(ROOT/f'data/hangzhou/compiled_v13/{d}_pack.pkl.gz','rb') as f: pk=pickle.load(f)['u_hard_g1']
        names={s['school_id']:s['school_name'] for s in read(ROOT/f'data/hangzhou/raw/{d}/schools.json')}
        q=pk['site_ids'].index(r['gid']); campus=recover_exact_campus_xy_from_pack(pk)
        roles={}
        for role,ids in [('old',p['predictions']['Baseline']),('road',p['predictions']['RoadTree'])]:
            if len(ids)!=1: continue
            sid=ids[0]; s=pk['school_ids'].index(sid)
            a,b=pk['coords'][q],campus[s]
            count=index.counts(a[None],b[None])[0]
            wi=index.tree.query(shapely.LineString([a,b]),predicate='crosses')
            crossing=sorted({(filtered[int(i)]['cls'],str(filtered[int(i)].get('name') or filtered[int(i)].get('wid'))) for i in wi})
            roles[role]={'school_id':sid,'school':names[sid],'straight_m':float(np.linalg.norm(a-b)),
                         'road_cost_m':float(index.penalty(a[None],b[None])[0]),
                         'counts':dict(zip(ROAD_CLASSES,count[:4].astype(int).tolist())),
                         'crossed_roads':[{'class':cls,'name':nm} for cls,nm in crossing]}
        result.append({'district':d,'name':r['name'],'site_id':r['gid'],'gold':r['gold_names'],'measurements':roles,
                       'predictions':{a:[names[s] for s in p['predictions'][a]] for a in ['Baseline','RoadTree','NoRoadTree',*[f'RoadTreeSeed{i}' for i in (1,2,3)],*[f'NoRoadTreeSeed{i}' for i in (1,2,3)]]},
                       'note':'Road cost is a model feature in equivalent metres, not measured travel distance. The input ablation supports road contribution; this is not a unique causal feature attribution.'})
    out=ROOT/'outputs/road_method_summary_20261201'; out.mkdir(exist_ok=True)
    (out/'road_case_evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
