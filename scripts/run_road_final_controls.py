"""Fixed road-chain controls, coordinate sensitivity and three-seed replay."""
from datetime import datetime,timezone
from pathlib import Path
import json
import pickle
import sys
import time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from multisource_zoning.audit_guard import _GUARD_STATE,install_blind_audit_hook,load_registry,read_json,set_guard_stage,sha256_file


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    out=ROOT/'outputs/road_final_controls_20261201/stage1'
    if (out/'seal.json').exists(): raise ValueError('Already sealed')
    out.mkdir(parents=True,exist_ok=True); install_blind_audit_hook(write_root=out)
    import numpy as np
    import shapely
    from shapely.geometry import Polygon
    from multisource_zoning.v13_data import load_compiled_city_view,load_three_source_supervision
    from multisource_zoning.road_chain import PAT
    from multisource_zoning.decoder_posterior import decode_target_unified
    registry=load_registry(); view=next(v for v in registry['views'] if v['city_key']=='hangzhou')
    cache=ROOT/'outputs/scoped_policy_study/base_cache'; learned=ROOT/'outputs/road_feature_20261201/stage1'
    chain_dir=ROOT/'outputs/road_chain_20261201/stage1'; geo_file=ROOT/'outputs/road_chain_20261201/public_geometry/boundary_routes.json'
    for folder in (learned,chain_dir):
        for p,h in read_json(folder/'seal.json')['files'].items(): assert sha256_file(folder/p)==h,p
        for p,h in read_json(folder/'contract.json')['input_hashes'].items(): assert sha256_file(ROOT/p)==h,p
    chain=pickle.loads((chain_dir/'evidence.pkl').read_bytes())['real']; geometry=read_json(geo_file)
    arms=['Baseline','RoadTree','NoRoadTree','Chain4','RoadTreeChain4','NoRoadTreeChain4','Chain4Inset30','Chain4Outset30']
    arms += [f'Chain4Shuffle{i}' for i in (1,2,3)]+[f'{a}Seed{i}' for a in ('RoadTree','NoRoadTree') for i in (1,2,3)]
    files=[Path(__file__),*sorted((ROOT/'src/multisource_zoning').glob('*.py')),geo_file,chain_dir/'evidence.pkl',
           *sorted(learned.glob('scores_*.pkl')),*sorted((ROOT/view['compiled_dir']).glob('*')),*sorted(cache.glob('*/*.pkl')),*sorted(cache.glob('*/baseline.json'))]
    contract={'schema':'fixed_road_controls_v1','view':view,'arms':arms,'status':'development_followup_after_initial_results',
              'weight':4,'selection':'one shared middle-strength setting across all districts; previous fixed strengths 1,2,4,8 all reported',
              'negative_controls':'three fixed within-district school-column permutations at nonzero weight4',
              'sensitivity':'erode/dilate each public boundary by 30m, recompute signed evidence; raw road/no-road model replay per each of three seeds',
              'input_hashes':{p.relative_to(ROOT).as_posix():sha256_file(p) for p in files}}
    write(out/'contract.json',contract)
    compiled=load_compiled_city_view(view,registry); packs=compiled['u_hard_g1']
    variants={}
    for d in view['districts']:
        pk=packs[d]; pts=shapely.points(pk['coords'])
        for buffer in (-30,30):
            mat=np.zeros_like(chain[d]); grouped={}
            for r in geometry['accepted']:
                if r['district']==d and r['campus_inside']: grouped.setdefault(r['school_id'],[]).append(r)
            for sid,recs in grouped.items():
                poly=shapely.union_all([Polygon(r['boundary_xy']) for r in recs]).buffer(buffer)
                text=recs[0]['full_policy']; complete=sum(len(r['clauses']) for r in recs)==len(PAT.findall(text)) and not any(x in text for x in ['社区','行政村','及','或者'])
                inside=shapely.covers(poly,pts); dist=shapely.distance(pts,shapely.boundary(poly))
                mat[:,pk['school_ids'].index(sid)]=np.tanh(dist/80.)*np.where(inside,1.,-1. if complete else 0.)
            variants[d,buffer]=mat
    rows,folds=[],{}; started=time.monotonic()
    for di,target in enumerate(view['districts']):
        sources=[d for d in view['districts'] if d!=target]
        sup=load_three_source_supervision(compiled,{**view,'view_id':f'hangzhou/{target}'},sources,target)
        old=read_json(cache/target/'baseline.json'); scores=pickle.loads((cache/target/'scores.pkl').read_bytes()); cal=pickle.loads((cache/target/'decoder.pkl').read_bytes())
        fit=pickle.loads((learned/f'scores_{target}.pkl').read_bytes()); q=np.asarray(scores['target_queries'])
        source_hashes={d:sha256_file(compiled['sup_dir']/f'{d}.npz') for d in sources}; assert source_hashes==old['source_supervision_hashes']
        pk=compiled['g2_grid_packs'][tuple(cal['selected_pubref_weights'])][{'soft':0,'hard':1}[cal['chosen_policy_channel']]][target]
        set_guard_stage('infer_target',target,None,allow_supervision=False,active_view=f'hangzhou/{target}')
        logits={'Baseline':scores['tgt_lg'],'RoadTree':fit['road']['tgt'],'NoRoadTree':fit['plain']['tgt'],
                'Chain4':scores['tgt_lg']+4*chain[target][q],
                'RoadTreeChain4':fit['road']['tgt']+4*chain[target][q],
                'NoRoadTreeChain4':fit['plain']['tgt']+4*chain[target][q],
                'Chain4Inset30':scores['tgt_lg']+4*variants[target,-30][q],
                'Chain4Outset30':scores['tgt_lg']+4*variants[target,30][q]}
        perms={}
        for i in (1,2,3):
            perm=np.random.default_rng(2026120110+100*i+di).permutation(chain[target].shape[1]); perms[str(i)]=perm.tolist()
            logits[f'Chain4Shuffle{i}']=scores['tgt_lg']+4*chain[target][q][:,perm]
            logits[f'RoadTreeSeed{i}']=fit['road']['seed_tgt'][i-1]
            logits[f'NoRoadTreeSeed{i}']=fit['plain']['seed_tgt'][i-1]
        pred,audit={},{}
        for a in arms: pred[a],audit[a]=decode_target_unified(pk,cal,q,logits[a],scores['tgt_at'],arm_label=a)
        assert pred['Baseline']==[r['prediction'] for r in old['rows']]
        fr=[{'district':target,'site_id':packs[target]['site_ids'][int(qi)],'group':str(packs[target]['groups'][int(qi)]),'q':int(qi),'predictions':{a:pred[a][ri] for a in arms}} for ri,qi in enumerate(q)]
        folds[target]={'sources':sources,'source_hashes':source_hashes,'baseline_replayed':True,'selected':4,'permutations':perms,'arms':audit}
        rows.extend(fr); write(out/f'fold_{target}.json',{'rows':fr,'audit':folds[target]})
        print('FOLD COMPLETE',target,round(time.monotonic()-started,1),flush=True)
    write(out/'predictions/predictions_hangzhou_pure_policy.json',{'arms':arms,'rows':rows,'fold_audits':folds})
    for p,h in contract['input_hashes'].items(): assert sha256_file(ROOT/p)==h,p
    write(out/'access.json',{'opened_files':sorted(_GUARD_STATE['opened_files']),'by_fold':{k:sorted(v) for k,v in _GUARD_STATE['opened_by_view'].items()}})
    files=[p for p in out.rglob('*') if p.is_file()]
    write(out/'seal.json',{'sealed_utc':datetime.now(timezone.utc).isoformat(),'seconds':time.monotonic()-started,'files':{p.relative_to(out).as_posix():sha256_file(p) for p in files}})
    print('SEALED',len(rows),flush=True)


if __name__=='__main__': main()
