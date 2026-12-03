"""Matched three-seed learned road features; source-only selection and sealed predictions."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import time
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key,"8")
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from multisource_zoning.audit_guard import _GUARD_STATE,install_blind_audit_hook,load_registry,read_json,set_guard_stage,sha256_file


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=ROOT/"outputs/road_feature_20261201/stage1")
    args=ap.parse_args(); out=args.out.resolve()
    if (out/"seal.json").exists():
        raise ValueError("Output already sealed")
    out.mkdir(parents=True,exist_ok=True)
    install_blind_audit_hook(write_root=out)
    import numpy as np
    import torch
    import lightgbm as lgb
    from multisource_zoning.v13_data import load_compiled_city_view,load_three_source_supervision
    from multisource_zoning.custom_set_tree import _prepare_fold_tree_data,DUAL6_GEO_COLS
    from multisource_zoning.set_tabm import quick_val_jaccard
    from multisource_zoning.road_feature_tree import road_features,replay_reference_dropout
    from multisource_zoning.decoder_posterior import _decode_site_indices_internal,_score_pred_map_on_sources,decode_target_unified
    registry=load_registry(); view=next(v for v in registry["views"] if v["city_key"]=="hangzhou")
    cache=ROOT/"outputs/scoped_policy_study/base_cache"
    metric_path=ROOT/"outputs/road_evidence_20261201/stage1/metrics.pkl"
    bundle=pickle.loads(metric_path.read_bytes())
    for p,h in bundle["input_hashes"].items():
        assert sha256_file(ROOT/p)==h,p
    metrics=bundle["metrics"]
    arms=["Baseline","RoadTree","NoRoadTree","RoadSelected","NoRoadMatched","NoRoadSelected"]
    files=[Path(__file__),*sorted((ROOT/"src/multisource_zoning").glob("*.py")),ROOT/"src/multisource_zoning/registry.json",metric_path,
           *sorted((ROOT/view["compiled_dir"]).glob("*")),*sorted(cache.glob("*/*.pkl")),*sorted(cache.glob("*/baseline.json"))]
    contract={"schema":"learned_road_features_v1","view":view,"arms":arms,"seeds":registry["seeds"],
              "status":"development_source_only_model_selection","changed_model":"three-seed LightGBM using original base+Dual6 and 32D public road/reference metrics",
              "matched_ablation":"same geometry, graph, features, seeds, augmentation and learner; replace road distances with no-road distances",
              "candidate_weights":[0.,.25,.5,.75,1.],"tree_iterations":[180,300,450],
              "input_hashes":{p.relative_to(ROOT).as_posix():sha256_file(p) for p in files}}
    write(out/"contract.json",contract)
    compiled=load_compiled_city_view(view,registry); packs=compiled["u_hard_g1"]
    ext={(d,a):road_features(metrics[d],use_roads=(a=="road")) for d in view["districts"] for a in ("road","plain")}
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows,folds=[],{}; started=time.monotonic()
    for target in view["districts"]:
        sources=[d for d in view["districts"] if d!=target]
        sup=load_three_source_supervision(compiled,{**view,"view_id":f"hangzhou/{target}"},sources,target)
        source_hashes={d:sha256_file(compiled["sup_dir"]/f"{d}.npz") for d in sources}
        scores=pickle.loads((cache/target/"scores.pkl").read_bytes()); cal=pickle.loads((cache/target/"decoder.pkl").read_bytes())
        old=read_json(cache/target/"baseline.json")
        assert source_hashes==old["source_supervision_hashes"]
        assert sha256_file(cache/target/"scores.pkl")==old["scores_sha256"]
        assert sha256_file(cache/target/"decoder.pkl")==old["decoder_sha256"]
        q=np.asarray(scores["target_queries"])
        for d in sources:
            np.testing.assert_array_equal(sup[d]["va_idx"],scores["source_validation_indices"][d])
        np.testing.assert_array_equal(q,packs[target]["target_candidate_queries"])
        print(f"FEATURES {target}",flush=True)
        fd=_prepare_fold_tree_data(registry["seeds"],sources,compiled["neural_u"],packs,sup,compiled["neural_u"][target],packs[target],q,device,include_full_district=False)
        drops=replay_reference_dropout(registry["seeds"],sources,packs,sup)
        fitted={}
        for arm in ("plain","road"):
            all_va={d:[] for d in sources}; all_t=[]; iterations=[]
            def cat(base,d,idx,extra=None):
                xb,xg=base[:2]
                return np.concatenate([xb,xg[:,:,DUAL6_GEO_COLS],(ext[d,arm] if extra is None else extra)[idx]],axis=-1)
            xv={d:cat(fd["va_clean"][d],d,sup[d]["va_idx"]) for d in sources}
            xt=cat(fd["tgt_clean_q"],target,q)
            for seed in registry["seeds"]:
                xx,yy,ww=[],[],[]
                for pass_i in (0,1):
                    for d in sources:
                        idx=sup[d]["tr_idx"]; sm=sup[d]["scope_mask"]
                        xb=fd["tr_clean"][d] if pass_i==0 else fd["tr_censored"][seed][d]
                        extra=None if pass_i==0 else road_features(metrics[d],use_roads=(arm=="road"),dropped_schools=drops[seed,d])
                        x=cat(xb,d,idx,extra)[:,sm]
                        y=sup[d]["labels"][idx][:,sm]
                        xx.append(x.reshape(-1,x.shape[-1])); yy.append(y.ravel()); ww.append(np.where(y.ravel()>.5,4.5,1.)*(1. if pass_i==0 else .65))
                xtr=np.concatenate(xx); ytr=np.concatenate(yy); wtr=np.concatenate(ww)
                params={"objective":"binary","learning_rate":.04,"num_leaves":31,"min_data_in_leaf":25,
                        "feature_fraction":.9,"bagging_fraction":.85,"bagging_freq":1,"lambda_l2":5.,
                        "verbosity":-1,"seed":int(seed),"num_threads":8,"deterministic":True,"force_col_wise":True}
                bst=lgb.train(params,lgb.Dataset(xtr,label=ytr,weight=wtr),num_boost_round=450)
                def predict(x,it):
                    return (bst.predict(x.reshape(-1,x.shape[-1]),raw_score=True,num_iteration=it).reshape(x.shape[:2])-np.log(4.5)).astype(np.float32)
                best_it,best_key=450,None
                for it in contract["tree_iterations"]:
                    va={d:predict(xv[d],it) for d in sources}
                    j,pr=quick_val_jaccard(sources,packs,sup,va)
                    key=(round(j,8),round(pr,8),-it)
                    if best_key is None or key>best_key:
                        best_key,best_it=key,it
                for d in sources:
                    all_va[d].append(predict(xv[d],best_it))
                all_t.append(predict(xt,best_it)); iterations.append(best_it)
                model_dir=out/"models"/target
                model_dir.mkdir(parents=True,exist_ok=True)
                (model_dir/f"{arm}_{seed}.txt").write_text(bst.model_to_string(num_iteration=best_it),encoding="utf8")
                print(f"FIT {target} {arm} seed={seed} trees={best_it} source_quick_J={best_key[0]:.6f}",flush=True)
            fitted[arm]={"va":{d:np.mean(all_va[d],axis=0) for d in sources},"tgt":np.mean(all_t,axis=0),"iterations":iterations,
                         "seed_va":all_va,"seed_tgt":all_t}
        (out/f"scores_{target}.pkl").write_bytes(pickle.dumps(fitted,protocol=5))
        dpk=compiled["g2_grid_packs"][tuple(cal["selected_pubref_weights"])][{"soft":0,"hard":1}[cal["chosen_policy_channel"]]]
        kwargs={k:cal[k] for k in ("alpha_sp","base_cfg","disc_cfg","theta","tau_rc","cozoning_prop_cfg","comm_prior_weight","ref_k")}
        searches,selected={},{}
        for arm in ("plain","road"):
            best,bm=0.,None; search=[]
            for beta in contract["candidate_weights"]:
                pred={}
                for d in sources:
                    lg=(1-beta)*scores["va_lg"][d]+beta*fitted[arm]["va"][d]
                    for ri,qi in enumerate(sup[d]["va_idx"]):
                        pp,_,_=_decode_site_indices_internal(dpk[d],lg[ri],scores["va_at"][d][ri],None,int(qi),cal["source_dist_priors"][d],**kwargs)
                        pred[d,ri]=set(pp)
                met=_score_pred_map_on_sources(dpk,sup,sources,pred); search.append({"weight":beta,"metrics":met})
                if bm is None or (round(met["jaccard"],8),round(met["exact"],8),-beta)>(round(bm["jaccard"],8),round(bm["exact"],8),-best):
                    best,bm=beta,met
            selected[arm]=best; searches[arm]=search
            print(f"SELECT {target} {arm} beta={best} J={bm['jaccard']:.6f}",flush=True)
        set_guard_stage("infer_target",target,None,allow_supervision=False,active_view=f"hangzhou/{target}")
        predictions,audits={},{}
        for arm,model,beta in (("Baseline","road",0.),("RoadTree","road",1.),("NoRoadTree","plain",1.),("RoadSelected","road",selected["road"]),("NoRoadMatched","plain",selected["road"]),("NoRoadSelected","plain",selected["plain"])):
            lg=(1-beta)*scores["tgt_lg"]+beta*fitted[model]["tgt"]
            predictions[arm],audits[arm]=decode_target_unified(dpk[target],cal,q,lg,scores["tgt_at"],arm_label=arm)
        assert predictions["Baseline"]==[r["prediction"] for r in old["rows"]]
        fr=[{"district":target,"site_id":packs[target]["site_ids"][int(qi)],"group":str(packs[target]["groups"][int(qi)]),"q":int(qi),"predictions":{a:predictions[a][ri] for a in arms}} for ri,qi in enumerate(q)]
        folds[target]={"sources":sources,"source_hashes":source_hashes,"baseline_replayed":True,"selected":selected,"source_search":searches,
                       "iterations":{a:fitted[a]["iterations"] for a in fitted},"arms":audits}
        rows.extend(fr); write(out/f"fold_{target}.json",{"rows":fr,"audit":folds[target]})
        del fd,fitted,sup; gc.collect()
        print(f"FOLD COMPLETE {target}; elapsed={time.monotonic()-started:.1f}s",flush=True)
    write(out/"predictions/predictions_hangzhou_pure_policy.json",{"arms":arms,"rows":rows,"fold_audits":folds})
    for p,h in contract["input_hashes"].items():
        assert sha256_file(ROOT/p)==h,p
    write(out/"access.json",{"opened_files":sorted(_GUARD_STATE["opened_files"]),"by_fold":{k:sorted(v) for k,v in _GUARD_STATE["opened_by_view"].items()}})
    files=[p for p in out.rglob("*") if p.is_file()]
    write(out/"seal.json",{"sealed_utc":datetime.now(timezone.utc).isoformat(),"seconds":time.monotonic()-started,"files":{p.relative_to(out).as_posix():sha256_file(p) for p in files}})
    print("SEALED",len(rows),out,flush=True)


if __name__=="__main__":
    main()
