"""Recalibrate learned-road scores and test complementary policy-road chains."""
from datetime import datetime,timezone
import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import time
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key,'8')
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from multisource_zoning.audit_guard import _GUARD_STATE,install_blind_audit_hook,load_registry,read_json,set_guard_stage,sha256_file


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'outputs/road_calibrated_20261201/stage1')
    args=ap.parse_args(); out=args.out.resolve()
    if (out/'seal.json').exists(): raise ValueError('Already sealed')
    out.mkdir(parents=True,exist_ok=True); install_blind_audit_hook(write_root=out)
    import numpy as np
    from multisource_zoning.v13_data import load_compiled_city_view,load_three_source_supervision,attach_source_val_preds,serialize_cal_slim
    from multisource_zoning.decoder import calibrate_auto_only_standalone
    from multisource_zoning.decoder_posterior import decode_target_unified
    registry=load_registry(); view=next(v for v in registry['views'] if v['city_key']=='hangzhou')
    cache=ROOT/'outputs/scoped_policy_study/base_cache'; learned=ROOT/'outputs/road_feature_20261201/stage1'
    chain_file=ROOT/'outputs/road_chain_20261201/stage1/evidence.pkl'
    chain=pickle.loads(chain_file.read_bytes())
    doc=read_json(learned/'contract.json')
    for p,h in doc['input_hashes'].items(): assert sha256_file(ROOT/p)==h,p
    seal=read_json(learned/'seal.json')
    for p,h in seal['files'].items(): assert sha256_file(learned/p)==h,p
    arms=['Baseline','RoadCalibrated','NoRoadCalibrated','RoadChain1','RoadChain2','RoadChain4','RoadChain8','RoadChain2Shuffled','NoRoadChain2']
    files=[Path(__file__),*sorted((ROOT/'src/multisource_zoning').glob('*.py')),chain_file,learned/'seal.json',
           *sorted(learned.glob('scores_*.pkl')),*sorted((ROOT/view['compiled_dir']).glob('*')),*sorted(cache.glob('*/*.pkl')),*sorted(cache.glob('*/baseline.json'))]
    contract={'schema':'road_feature_calibration_v1','view':view,'arms':arms,'status':'development_source_only_recalibration',
              'mechanism':'same 3-seed trained scores with newly source-calibrated AutoRegime; predeclared ordered-road evidence weights 1,2,4,8',
              'input_hashes':{p.relative_to(ROOT).as_posix():sha256_file(p) for p in files}}
    write(out/'contract.json',contract)
    compiled=load_compiled_city_view(view,registry); packs=compiled['u_hard_g1']
    rows,folds=[],{}; started=time.monotonic()
    for target in view['districts']:
        sources=[d for d in view['districts'] if d!=target]
        sup=load_three_source_supervision(compiled,{**view,'view_id':f'hangzhou/{target}'},sources,target)
        scores=pickle.loads((cache/target/'scores.pkl').read_bytes()); oldcal=pickle.loads((cache/target/'decoder.pkl').read_bytes()); old=read_json(cache/target/'baseline.json')
        fit=pickle.loads((learned/f'scores_{target}.pkl').read_bytes()); q=np.asarray(scores['target_queries'])
        source_hashes={d:sha256_file(compiled['sup_dir']/f'{d}.npz') for d in sources}; assert source_hashes==old['source_supervision_hashes']
        for d in sources: np.testing.assert_array_equal(sup[d]['va_idx'],scores['source_validation_indices'][d])
        pred,audit,cals,calpk={},{},{},{}
        for a in ('plain','road'):
            src=attach_source_val_preds(sup,sources,fit[a]['va'],scores['va_at'])
            print('CALIBRATE',target,a,flush=True)
            calpk[a],cals[a]=calibrate_auto_only_standalone(compiled['g2_grid_packs'],src,sources,target)
            (out/f'cal_{target}_{a}.pkl').write_bytes(pickle.dumps(cals[a],protocol=5))
        set_guard_stage('infer_target',target,None,allow_supervision=False,active_view=f'hangzhou/{target}')
        oldpk=compiled['g2_grid_packs'][tuple(oldcal['selected_pubref_weights'])][{'soft':0,'hard':1}[oldcal['chosen_policy_channel']]][target]
        pred['Baseline'],audit['Baseline']=decode_target_unified(oldpk,oldcal,q,scores['tgt_lg'],scores['tgt_at'],arm_label='Baseline')
        assert pred['Baseline']==[r['prediction'] for r in old['rows']]
        for arm,a,w,shuffled in [('RoadCalibrated','road',0.,False),('NoRoadCalibrated','plain',0.,False),('RoadChain1','road',1.,False),('RoadChain2','road',2.,False),('RoadChain4','road',4.,False),('RoadChain8','road',8.,False),('RoadChain2Shuffled','road',2.,True),('NoRoadChain2','plain',2.,False)]:
            evidence=chain['shuffled' if shuffled else 'real'][target]
            lg=fit[a]['tgt']+w*evidence[q]
            pred[arm],audit[arm]=decode_target_unified(calpk[a],cals[a],q,lg,scores['tgt_at'],arm_label=arm)
        fr=[{'district':target,'site_id':packs[target]['site_ids'][int(qi)],'group':str(packs[target]['groups'][int(qi)]),'q':int(qi),'predictions':{a:pred[a][ri] for a in arms}} for ri,qi in enumerate(q)]
        folds[target]={'sources':sources,'source_hashes':source_hashes,'baseline_replayed':True,'selected':{a:serialize_cal_slim(cals[a]) for a in cals},'arms':audit}
        rows.extend(fr); write(out/f'fold_{target}.json',{'rows':fr,'audit':folds[target]})
        print('FOLD COMPLETE',target,'elapsed',round(time.monotonic()-started,1),flush=True)
    write(out/'predictions/predictions_hangzhou_pure_policy.json',{'arms':arms,'rows':rows,'fold_audits':folds})
    for p,h in contract['input_hashes'].items(): assert sha256_file(ROOT/p)==h,p
    write(out/'access.json',{'opened_files':sorted(_GUARD_STATE['opened_files']),'by_fold':{k:sorted(v) for k,v in _GUARD_STATE['opened_by_view'].items()}})
    files=[p for p in out.rglob('*') if p.is_file()]
    write(out/'seal.json',{'sealed_utc':datetime.now(timezone.utc).isoformat(),'seconds':time.monotonic()-started,'files':{p.relative_to(out).as_posix():sha256_file(p) for p in files}})
    print('SEALED',len(rows),flush=True)


if __name__=='__main__': main()
