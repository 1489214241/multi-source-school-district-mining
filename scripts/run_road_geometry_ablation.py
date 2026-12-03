"""Separate spatial boundary evidence from a blanket school-specific penalty."""
from datetime import datetime,timezone
from pathlib import Path
import pickle
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'scripts'))
from run_road_chain_trial import write
from multisource_zoning.audit_guard import _GUARD_STATE,install_blind_audit_hook,load_registry,read_json,set_guard_stage,sha256_file


def main():
    out=ROOT/'outputs/road_geometry_ablation_20261201/stage1'
    if (out/'seal.json').exists(): raise ValueError('Already sealed')
    out.mkdir(parents=True,exist_ok=True); install_blind_audit_hook(write_root=out)
    import numpy as np
    from multisource_zoning.v13_data import load_compiled_city_view,load_three_source_supervision
    from multisource_zoning.decoder_posterior import decode_target_unified
    registry=load_registry(); view=next(v for v in registry['views'] if v['city_key']=='hangzhou')
    cache=ROOT/'outputs/scoped_policy_study/base_cache'; prior=ROOT/'outputs/road_chain_20261201/stage1'
    for p,h in read_json(prior/'seal.json')['files'].items(): assert sha256_file(prior/p)==h,p
    evidence=pickle.loads((prior/'evidence.pkl').read_bytes())['real']
    arms=['Baseline','Chain4','NegativeOnly4','PositiveOnly4','BlanketSchoolPenalty4']
    files=[Path(__file__),ROOT/'scripts/run_road_chain_trial.py',prior/'evidence.pkl',*sorted((ROOT/'src/multisource_zoning').glob('*.py')),
           *sorted((ROOT/view['compiled_dir']).glob('*')),*sorted(cache.glob('*/*.pkl')),*sorted(cache.glob('*/baseline.json'))]
    contract={'schema':'road_geometry_ablation_v1','view':view,'arms':arms,'status':'development_diagnostic_not_a_candidate',
              'purpose':'test whether improvements depend on actual point-boundary relation beyond school identity',
              'input_hashes':{p.relative_to(ROOT).as_posix():sha256_file(p) for p in files}}
    write(out/'contract.json',contract)
    compiled=load_compiled_city_view(view,registry); packs=compiled['u_hard_g1']; rows,folds=[],{}
    for target in view['districts']:
        sources=[d for d in view['districts'] if d!=target]
        load_three_source_supervision(compiled,{**view,'view_id':f'hangzhou/{target}'},sources,target)
        source_hashes={d:sha256_file(compiled['sup_dir']/f'{d}.npz') for d in sources}
        scores=pickle.loads((cache/target/'scores.pkl').read_bytes()); cal=pickle.loads((cache/target/'decoder.pkl').read_bytes()); old=read_json(cache/target/'baseline.json')
        assert source_hashes==old['source_supervision_hashes']; q=np.asarray(scores['target_queries'])
        pk=compiled['g2_grid_packs'][tuple(cal['selected_pubref_weights'])][{'soft':0,'hard':1}[cal['chosen_policy_channel']]][target]
        mat=evidence[target][q]; negative_columns=(mat<0).any(0)
        transforms={'Baseline':np.zeros_like(mat),'Chain4':mat,'NegativeOnly4':np.minimum(mat,0),'PositiveOnly4':np.maximum(mat,0),
                    'BlanketSchoolPenalty4':-np.broadcast_to(negative_columns,mat.shape).astype(np.float32)}
        set_guard_stage('infer_target',target,None,allow_supervision=False,active_view=f'hangzhou/{target}')
        pred,audit={},{}
        for arm,m in transforms.items(): pred[arm],audit[arm]=decode_target_unified(pk,cal,q,scores['tgt_lg']+4*m,scores['tgt_at'],arm_label=arm)
        assert pred['Baseline']==[r['prediction'] for r in old['rows']]
        fr=[{'district':target,'site_id':packs[target]['site_ids'][int(qi)],'group':str(packs[target]['groups'][int(qi)]),'q':int(qi),'predictions':{a:pred[a][ri] for a in arms}} for ri,qi in enumerate(q)]
        folds[target]={'sources':sources,'source_hashes':source_hashes,'baseline_replayed':True,'selected':4,'arms':audit}
        rows.extend(fr); write(out/f'fold_{target}.json',{'rows':fr,'audit':folds[target]})
        print('FOLD',target,flush=True)
    write(out/'predictions/predictions_hangzhou_pure_policy.json',{'arms':arms,'rows':rows,'fold_audits':folds})
    for p,h in contract['input_hashes'].items(): assert sha256_file(ROOT/p)==h,p
    write(out/'access.json',{'opened_files':sorted(_GUARD_STATE['opened_files']),'by_fold':{k:sorted(v) for k,v in _GUARD_STATE['opened_by_view'].items()}})
    files=[p for p in out.rglob('*') if p.is_file()]
    write(out/'seal.json',{'sealed_utc':datetime.now(timezone.utc).isoformat(),'files':{p.relative_to(out).as_posix():sha256_file(p) for p in files}})
    print('SEALED',len(rows),flush=True)


if __name__=='__main__': main()
