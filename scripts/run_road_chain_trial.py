"""Road-chain boundary evidence applied to the original scores, source-selected."""
from datetime import datetime,timezone
import argparse
import json
from pathlib import Path
import sys
import pickle
import time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from multisource_zoning.audit_guard import _GUARD_STATE,install_blind_audit_hook,load_registry,read_json,set_guard_stage,sha256_file


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'outputs/road_chain_20261201/stage1')
    args=ap.parse_args(); out=args.out.resolve()
    if (out/'seal.json').exists(): raise ValueError('Already sealed')
    out.mkdir(parents=True,exist_ok=True); install_blind_audit_hook(write_root=out)
    import numpy as np
    import shapely
    from shapely.geometry import Polygon
    from multisource_zoning.v13_data import load_compiled_city_view,load_three_source_supervision
    from multisource_zoning.road_chain import PAT
    from multisource_zoning.decoder_posterior import _decode_site_indices_internal,_score_pred_map_on_sources,decode_target_unified
    registry=load_registry(); view=next(v for v in registry['views'] if v['city_key']=='hangzhou')
    cache=ROOT/'outputs/scoped_policy_study/base_cache'
    geometry_file=ROOT/'outputs/road_chain_20261201/public_geometry/boundary_routes.json'
    data=read_json(geometry_file)
    for p,h in data['input_hashes'].items(): assert sha256_file(ROOT/p)==h,p
    files=[Path(__file__),geometry_file,*sorted((ROOT/'src/multisource_zoning').glob('*.py')),
           *sorted((ROOT/view['compiled_dir']).glob('*')),*sorted(cache.glob('*/*.pkl')),*sorted(cache.glob('*/baseline.json'))]
    arms=['Baseline','Chain1','Chain2','Chain4','Chain8','ChainSelected','ShuffledChain']
    contract={'schema':'road_chain_trial_v1','view':view,'arms':arms,'status':'development_source_only_selection',
              'mechanism':'ordered named-road boundary walk; signed distance smoothed at 80m; preserve all original rule branches',
              'weights':[0.,1.,2.,4.,8.],'negative_control':'fixed independent within-district school-column permutation of boundary evidence',
              'input_hashes':{p.relative_to(ROOT).as_posix():sha256_file(p) for p in files}}
    write(out/'contract.json',contract)
    compiled=load_compiled_city_view(view,registry); packs=compiled['u_hard_g1']
    evidence,shuffle,coverage={},{},{}
    for di,d in enumerate(view['districts']):
        pk=packs[d]; coords=shapely.points(pk['coords']); mat=np.zeros_like(pk['dist_qs'],dtype=np.float32)
        grouped={}
        for r in data['accepted']:
            if r['district']==d and r['campus_inside']:
                grouped.setdefault(r['school_id'],[]).append(r)
        details=[]
        for sid,records in grouped.items():
            si=pk['school_ids'].index(sid)
            poly=shapely.union_all([Polygon(r['boundary_xy']) for r in records])
            inside=shapely.covers(poly,coords); dist=shapely.distance(coords,shapely.boundary(poly))
            # Full geometry is necessary for negative evidence; unresolved OR
            # branches or a mixture with named communities allow positive only.
            text=records[0]['full_policy']
            complete=(sum(len(r['clauses']) for r in records)==len(PAT.findall(text)) and not any(x in text for x in ['社区','行政村','及','或者']))
            raw=np.tanh(dist/80.)*np.where(inside,1.,-1. if complete else 0.)
            mat[:,si]=raw
            details.append({'school_id':sid,'school_name':records[0]['school_name'],'inside_public_sites':int(inside.sum()),'outside_evidence_enabled':complete})
        perm=np.random.default_rng(2026120109+di).permutation(mat.shape[1])
        evidence[d]=mat; shuffle[d]=mat[:,perm]
        coverage[d]={'schools':details,'positive_sites':int((mat>0).any(1).sum()),'negative_sites':int((mat<0).any(1).sum()),'permutation':perm.tolist()}
    write(out/'coverage.json',coverage)
    (out/'evidence.pkl').write_bytes(pickle.dumps({'real':evidence,'shuffled':shuffle},protocol=5))
    rows,folds=[],{}; started=time.monotonic()
    for target in view['districts']:
        sources=[d for d in view['districts'] if d!=target]
        sup=load_three_source_supervision(compiled,{**view,'view_id':f'hangzhou/{target}'},sources,target)
        old=read_json(cache/target/'baseline.json'); scores=pickle.loads((cache/target/'scores.pkl').read_bytes()); cal=pickle.loads((cache/target/'decoder.pkl').read_bytes())
        source_hashes={d:sha256_file(compiled['sup_dir']/f'{d}.npz') for d in sources}
        assert source_hashes==old['source_supervision_hashes']
        assert sha256_file(cache/target/'scores.pkl')==old['scores_sha256']
        assert sha256_file(cache/target/'decoder.pkl')==old['decoder_sha256']
        for d in sources: np.testing.assert_array_equal(sup[d]['va_idx'],scores['source_validation_indices'][d])
        q=np.asarray(scores['target_queries']); np.testing.assert_array_equal(q,packs[target]['target_candidate_queries'])
        dpk=compiled['g2_grid_packs'][tuple(cal['selected_pubref_weights'])][{'soft':0,'hard':1}[cal['chosen_policy_channel']]]
        kw={k:cal[k] for k in ('alpha_sp','base_cfg','disc_cfg','theta','tau_rc','cozoning_prop_cfg','comm_prior_weight','ref_k')}
        best,bm=0.,None; search=[]
        for weight in contract['weights']:
            pred={}
            for d in sources:
                lg=scores['va_lg'][d]+weight*evidence[d][sup[d]['va_idx']]
                for ri,qi in enumerate(sup[d]['va_idx']):
                    pp,_,_=_decode_site_indices_internal(dpk[d],lg[ri],scores['va_at'][d][ri],None,int(qi),cal['source_dist_priors'][d],**kw)
                    pred[d,ri]=set(pp)
            met=_score_pred_map_on_sources(dpk,sup,sources,pred); search.append({'weight':weight,'metrics':met})
            if bm is None or (round(met['jaccard'],8),-weight)>(round(bm['jaccard'],8),-best): best,bm=weight,met
        set_guard_stage('infer_target',target,None,allow_supervision=False,active_view=f'hangzhou/{target}')
        pred,audit={},{}
        for arm,w,m in [('Baseline',0.,evidence[target]),('Chain1',1.,evidence[target]),('Chain2',2.,evidence[target]),('Chain4',4.,evidence[target]),('Chain8',8.,evidence[target]),('ChainSelected',best,evidence[target]),('ShuffledChain',best,shuffle[target])]:
            pred[arm],audit[arm]=decode_target_unified(dpk[target],cal,q,scores['tgt_lg']+w*m[q],scores['tgt_at'],arm_label=arm)
        assert pred['Baseline']==[r['prediction'] for r in old['rows']]
        fr=[{'district':target,'site_id':packs[target]['site_ids'][int(qi)],'group':str(packs[target]['groups'][int(qi)]),'q':int(qi),'predictions':{a:pred[a][ri] for a in arms}} for ri,qi in enumerate(q)]
        folds[target]={'sources':sources,'source_hashes':source_hashes,'baseline_replayed':True,'selected':best,'source_search':search,'arms':audit}
        rows.extend(fr); write(out/f'fold_{target}.json',{'rows':fr,'audit':folds[target]})
        print('FOLD',target,'weight',best,'source_J',bm['jaccard'],flush=True)
    write(out/'predictions/predictions_hangzhou_pure_policy.json',{'arms':arms,'rows':rows,'fold_audits':folds})
    for p,h in contract['input_hashes'].items(): assert sha256_file(ROOT/p)==h,p
    write(out/'access.json',{'opened_files':sorted(_GUARD_STATE['opened_files']),'by_fold':{k:sorted(v) for k,v in _GUARD_STATE['opened_by_view'].items()}})
    files=[p for p in out.rglob('*') if p.is_file()]
    write(out/'seal.json',{'sealed_utc':datetime.now(timezone.utc).isoformat(),'seconds':time.monotonic()-started,'files':{p.relative_to(out).as_posix():sha256_file(p) for p in files}})
    print('SEALED',len(rows),flush=True)


if __name__=='__main__': main()
