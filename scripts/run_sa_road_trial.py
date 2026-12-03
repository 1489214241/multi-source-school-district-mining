"""Three-seed full SA-SetTree with road exemplars and its matched ablation."""
from datetime import datetime,timezone
import argparse
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import time
sys.dont_write_bytecode=True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(key,'8')
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from multisource_zoning.audit_guard import _GUARD_STATE,install_blind_audit_hook,load_registry,read_json,set_guard_stage,sha256_file


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'outputs/sa_road_20261201/stage1')
    args=ap.parse_args(); out=args.out.resolve()
    if (out/'seal.json').exists(): raise ValueError('Already sealed')
    out.mkdir(parents=True,exist_ok=True); install_blind_audit_hook(write_root=out)
    import numpy as np
    import torch
    from multisource_zoning.v13_data import load_compiled_city_view,load_three_source_supervision
    from multisource_zoning.sa_road_adapter import fit_full_sa_with_roads
    from multisource_zoning.decoder_posterior import decode_target_unified
    registry=load_registry(); view=next(v for v in registry['views'] if v['city_key']=='hangzhou')
    cache=ROOT/'outputs/scoped_policy_study/base_cache'
    metric_path=ROOT/'outputs/road_evidence_20261201/stage1/metrics.pkl'
    road_path=ROOT/'outputs/verified_information_20261201/road_stage1/road_inputs.pkl'
    chain_path=ROOT/'outputs/road_chain_20261201/stage1/evidence.pkl'
    metrics=pickle.loads(metric_path.read_bytes())['metrics']; road=pickle.loads(road_path.read_bytes()); chain=pickle.loads(chain_path.read_bytes())['real']
    arms=['Baseline','SARoad','SANoRoad','SARoadChain4','SANoRoadChain4']
    files=[Path(__file__),*sorted((ROOT/'src/multisource_zoning').glob('*.py')),metric_path,road_path,chain_path,
           *sorted((ROOT/view['compiled_dir']).glob('*')),*sorted(cache.glob('*/*.pkl')),*sorted(cache.glob('*/baseline.json'))]
    contract={'schema':'full_sa_road_v1','view':view,'arms':arms,'seeds':registry['seeds'],'status':'development_source_only_fit',
              'mechanism':'original full SA-SetTree three-seed objective, augmentation and arena stage; append 32D road/exemplar metrics and activate existing road blk_neg',
              'ablation':'same extra feature width, original SA learner, seeds and decoder; road distances replaced with no-road distances and original zero blk_neg',
              'decoder':'original source-calibrated decoder held fixed','input_hashes':{p.relative_to(ROOT).as_posix():sha256_file(p) for p in files}}
    write(out/'contract.json',contract)
    compiled=load_compiled_city_view(view,registry); packs=compiled['u_hard_g1']; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    roadpacks={d:{**packs[d],'blk_neg':road[d]['real']} for d in view['districts']}
    for d in view['districts']:
        assert list(road[d]['school_ids'])==list(packs[d]['school_ids'])
        assert list(road[d]['site_ids'])==list(packs[d]['site_ids'])
    rows,folds=[],{}; started=time.monotonic()
    for target in view['districts']:
        sources=[d for d in view['districts'] if d!=target]
        sup=load_three_source_supervision(compiled,{**view,'view_id':f'hangzhou/{target}'},sources,target)
        scores=pickle.loads((cache/target/'scores.pkl').read_bytes()); cal=pickle.loads((cache/target/'decoder.pkl').read_bytes()); old=read_json(cache/target/'baseline.json')
        source_hashes={d:sha256_file(compiled['sup_dir']/f'{d}.npz') for d in sources}; assert source_hashes==old['source_supervision_hashes']
        q=np.asarray(scores['target_queries']); np.testing.assert_array_equal(q,packs[target]['target_candidate_queries'])
        result={}
        for a in ('plain','road'):
            print('FIT FULL SA',target,a,flush=True)
            fp=out/f'scores_{target}_{a}.pkl'
            if fp.exists():
                result[a]=pickle.loads(fp.read_bytes())
            else:
                result[a]=fit_full_sa_with_roads(registry,sources,roadpacks if a=='road' else packs,sup,compiled['neural_u'],target,q,metrics,device,a=='road')
                fp.write_bytes(pickle.dumps(result[a],protocol=5))
            print('FIT COMPLETE',target,a,'elapsed',round(time.monotonic()-started,1),flush=True)
            gc.collect()
        set_guard_stage('infer_target',target,None,allow_supervision=False,active_view=f'hangzhou/{target}')
        pk=compiled['g2_grid_packs'][tuple(cal['selected_pubref_weights'])][{'soft':0,'hard':1}[cal['chosen_policy_channel']]][target]
        logits={'Baseline':scores['tgt_lg'],'SARoad':result['road']['tgt_lg'],'SANoRoad':result['plain']['tgt_lg'],
                'SARoadChain4':result['road']['tgt_lg']+4*chain[target][q],'SANoRoadChain4':result['plain']['tgt_lg']+4*chain[target][q]}
        pred,audit={},{}
        for a in arms: pred[a],audit[a]=decode_target_unified(pk,cal,q,logits[a],scores['tgt_at'],arm_label=a)
        assert pred['Baseline']==[r['prediction'] for r in old['rows']]
        fr=[{'district':target,'site_id':packs[target]['site_ids'][int(qi)],'group':str(packs[target]['groups'][int(qi)]),'q':int(qi),'predictions':{a:pred[a][ri] for a in arms}} for ri,qi in enumerate(q)]
        folds[target]={'sources':sources,'source_hashes':source_hashes,'baseline_replayed':True,'selected':{a:{k:result[a][k] for k in ('selected_alpha_nc','selected_s2_iters')} for a in result},'arms':audit}
        rows.extend(fr); write(out/f'fold_{target}.json',{'rows':fr,'audit':folds[target]})
        del result,sup; gc.collect()
        print('FOLD COMPLETE',target,round(time.monotonic()-started,1),flush=True)
    write(out/'predictions/predictions_hangzhou_pure_policy.json',{'arms':arms,'rows':rows,'fold_audits':folds})
    for p,h in contract['input_hashes'].items(): assert sha256_file(ROOT/p)==h,p
    write(out/'access.json',{'opened_files':sorted(_GUARD_STATE['opened_files']),'by_fold':{k:sorted(v) for k,v in _GUARD_STATE['opened_by_view'].items()}})
    files=[p for p in out.rglob('*') if p.is_file()]
    write(out/'seal.json',{'sealed_utc':datetime.now(timezone.utc).isoformat(),'seconds':time.monotonic()-started,'files':{p.relative_to(out).as_posix():sha256_file(p) for p in files}})
    print('SEALED',len(rows),flush=True)


if __name__=='__main__': main()
