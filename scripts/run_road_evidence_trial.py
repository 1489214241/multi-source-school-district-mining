"""Source-selected road graph and exemplar residuals on the frozen Hangzhou model."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import pickle
import sys
import time

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from multisource_zoning.audit_guard import _GUARD_STATE, install_blind_audit_hook, load_registry, read_json, set_guard_stage, sha256_file


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/road_evidence_20261201/stage1")
    args = ap.parse_args()
    out = args.out.resolve()
    if (out / "seal.json").exists():
        raise ValueError("Output is already sealed")
    out.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=out)
    import numpy as np
    from multisource_zoning.v13_data import load_compiled_city_view, load_three_source_supervision
    from multisource_zoning.road_evidence import build_metrics, exemplar_prior, adjust_logits
    from multisource_zoning.spatial_barrier import extract_policy_salient_dividers
    from multisource_zoning.decoder_posterior import _decode_site_indices_internal, _score_pred_map_on_sources, decode_target_unified
    registry = load_registry()
    view = next(v for v in registry["views"] if v["city_key"] == "hangzhou")
    cache = ROOT / "outputs/scoped_policy_study/base_cache"
    arms = ["Baseline", "DirectRoad", "DirectNoRoadMatched", "GraphRoad", "GraphNoRoadMatched", "DirectResidual", "GraphResidual", "NoRoadSelected"]
    configs = [(scale, campus, weight) for scale, campus, weight in itertools.product((300., 800., 1500.), (0., 0.25), (0.15, 0.35, 0.65))]
    residual_configs = [(scale, campus, weight) for scale, campus, weight in itertools.product((300., 800., 1500.), (0., 0.25), (0.5, 1., 2.))]
    files = [Path(__file__), *sorted((ROOT / "src/multisource_zoning").glob("*.py")), ROOT / "src/multisource_zoning/registry.json",
             *sorted((ROOT / view["compiled_dir"]).glob("*")), ROOT / "data/hangzhou/raw/map/osm_lines.pkl",
             *sorted((ROOT / "data/hangzhou/raw").glob("*/policy_text.txt")), *sorted(cache.glob("*/*.pkl")), *sorted(cache.glob("*/baseline.json"))]
    contract = {"schema":"road_evidence_v1", "view":view, "arms":arms,
                "status":"development_comparison_source_only_selection", "configs":configs, "residual_configs":residual_configs,
                "metric":"12-neighbor undirected public-site graph; distinct-road crossing cost major600 secondary300 tertiary150 local60 plus policy600 metres",
                "prior":"nearest supporting exemplar per school, exact same-group exclusion, optional campus weight .25, confidence exp(-nearest/(2*scale))",
                "selection":"maximum original decoded source-validation group Jaccard, ties prefer smaller weight; includes zero-weight baseline",
                "seeds":registry["seeds"], "base_scorer":"frozen three-seed SA-SetTree",
                "input_hashes":{p.relative_to(ROOT).as_posix():sha256_file(p) for p in files}}
    write(out / "contract.json", contract)
    compiled = load_compiled_city_view(view, registry)
    packs = compiled["u_hard_g1"]
    ways = pickle.loads((ROOT / "data/hangzhou/raw/map/osm_lines.pkl").read_bytes())
    priors, audits = {}, {}
    metric_path = out / "metrics.pkl"
    if metric_path.exists():
        bundle = pickle.loads(metric_path.read_bytes())
        assert bundle["input_hashes"] == contract["input_hashes"]
        metrics, audits = bundle["metrics"], bundle["audits"]
    else:
        metrics = {}
        for d in view["districts"]:
            text = (ROOT / f"data/hangzhou/raw/{d}/policy_text.txt").read_text(encoding="utf8")
            names = extract_policy_salient_dividers(text.splitlines(), {str(w.get("name") or "") for w in ways})
            metrics[d], audits[d] = build_metrics(packs[d], ways, names)
            print(f"METRIC {d}: {json.dumps(audits[d], ensure_ascii=False)}", flush=True)
        metric_path.write_bytes(pickle.dumps({"metrics":metrics,"audits":audits,"input_hashes":contract["input_hashes"]}, protocol=5))
    write(out / "geometry_audit.json", audits)
    for d, m in metrics.items():
        for name, scale, campus in itertools.product(("direct_plain","direct_road","graph_plain","graph_road"),(300.,800.,1500.),(0.,.25)):
            priors[d,name,scale,campus] = exemplar_prior(m,name,scale,campus)
    rows, folds = [], {}
    started = time.monotonic()
    for target in view["districts"]:
        saved_path = out / f"fold_{target}.json"
        if saved_path.exists():
            saved = read_json(saved_path)
            assert saved["contract_hash"] == sha256_file(out / "contract.json")
            rows.extend(saved["rows"]); folds[target] = saved["audit"]
            continue
        sources = [d for d in view["districts"] if d != target]
        sup = load_three_source_supervision(compiled, {**view,"view_id":f"hangzhou/{target}"}, sources, target)
        scores = pickle.loads((cache / target / "scores.pkl").read_bytes())
        cal = pickle.loads((cache / target / "decoder.pkl").read_bytes())
        old = read_json(cache / target / "baseline.json")
        assert sha256_file(cache / target / "scores.pkl") == old["scores_sha256"]
        assert sha256_file(cache / target / "decoder.pkl") == old["decoder_sha256"]
        source_hashes = {d:sha256_file(compiled["sup_dir"] / f"{d}.npz") for d in sources}
        assert source_hashes == old["source_supervision_hashes"]
        dpk = compiled["g2_grid_packs"][tuple(cal["selected_pubref_weights"])][{"soft":0,"hard":1}[cal["chosen_policy_channel"]]]
        for d in sources:
            np.testing.assert_array_equal(sup[d]["va_idx"], scores["source_validation_indices"][d])
        q = np.asarray(scores["target_queries"])
        np.testing.assert_array_equal(q,packs[target]["target_candidate_queries"])
        kwargs = {k:cal[k] for k in ("alpha_sp","base_cfg","disc_cfg","theta","tau_rc","cozoning_prop_cfg","comm_prior_weight","ref_k")}

        def transform(d, lg, idx, family, config):
            scale, campus, weight = config
            name = {"direct":"direct_road","graph":"graph_road","direct_res":"direct_road","graph_res":"graph_road","plain":"direct_plain","direct_plain":"direct_plain","graph_plain":"graph_plain"}[family]
            p,c = priors[d,name,scale,campus]
            p0 = priors[d,name.replace("road","plain"),scale,campus][0] if family.endswith("_res") else None
            return adjust_logits(lg,p[idx],c[idx],weight,plain_prior=p0[idx] if p0 is not None else None)

        def evaluate(family, config):
            pred = {}
            for d in sources:
                idx = sup[d]["va_idx"]
                lg = transform(d,scores["va_lg"][d],idx,family,config)
                for ri, qi in enumerate(idx):
                    pp,_,_ = _decode_site_indices_internal(dpk[d],lg[ri],scores["va_at"][d][ri],None,int(qi),cal["source_dist_priors"][d],**kwargs)
                    pred[d,ri] = set(pp)
            return _score_pred_map_on_sources(dpk,sup,sources,pred)

        baseline_metric = evaluate("plain",(800.,0.,0.))
        chosen, searches = {}, {}
        for family in ("direct","graph","direct_res","graph_res","plain"):
            best = (800.,0.,0.)
            bm = baseline_metric
            search = [{"config":best,"metrics":bm}]
            for conf in (residual_configs if family.endswith("_res") else configs):
                met = evaluate(family,conf)
                search.append({"config":conf,"metrics":met})
                rank = (round(met["jaccard"],8),round(met["exact"],8),-conf[2])
                if rank > (round(bm["jaccard"],8),round(bm["exact"],8),-best[2]):
                    best,bm = conf,met
            chosen[family] = best
            searches[family] = search
            print(f"SELECT {target} {family} {best}: source J={bm['jaccard']:.6f}, base={baseline_metric['jaccard']:.6f}",flush=True)
        set_guard_stage("infer_target",target,None,allow_supervision=False,active_view=f"hangzhou/{target}")
        pred, arm_audit = {}, {}
        pred["Baseline"],arm_audit["Baseline"] = decode_target_unified(dpk[target],cal,q,scores["tgt_lg"],scores["tgt_at"],arm_label="Baseline")
        assert pred["Baseline"] == [r["prediction"] for r in old["rows"]]
        for arm,family,selected in (("DirectRoad","direct","direct"),("DirectNoRoadMatched","direct_plain","direct"),("GraphRoad","graph","graph"),("GraphNoRoadMatched","graph_plain","graph"),("DirectResidual","direct_res","direct_res"),("GraphResidual","graph_res","graph_res"),("NoRoadSelected","plain","plain")):
            lg = transform(target,scores["tgt_lg"],q,family,chosen[selected])
            pred[arm],arm_audit[arm] = decode_target_unified(dpk[target],cal,q,lg,scores["tgt_at"],arm_label=arm)
        fold_rows = [{"district":target,"site_id":packs[target]["site_ids"][int(qi)],"group":str(packs[target]["groups"][int(qi)]),"q":int(qi),"predictions":{a:pred[a][ri] for a in arms}} for ri,qi in enumerate(q)]
        folds[target] = {"sources":sources,"source_hashes":source_hashes,"baseline_replayed":True,"selected":chosen,"source_search":searches,"arms":arm_audit}
        write(saved_path,{"contract_hash":sha256_file(out / "contract.json"),"rows":fold_rows,"audit":folds[target]})
        rows.extend(fold_rows)
        print(f"FOLD COMPLETE {target}; elapsed={time.monotonic()-started:.1f}s",flush=True)
    write(out / "predictions/predictions_hangzhou_pure_policy.json",{"arms":arms,"rows":rows,"fold_audits":folds})
    for rel,h in contract["input_hashes"].items():
        assert sha256_file(ROOT / rel) == h, rel
    write(out / "access.json",{"opened_files":sorted(_GUARD_STATE["opened_files"]),"by_fold":{k:sorted(v) for k,v in _GUARD_STATE["opened_by_view"].items()}})
    files = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".pkl")]
    write(out / "seal.json",{"sealed_utc":datetime.now(timezone.utc).isoformat(),"seconds":time.monotonic()-started,"files":{p.relative_to(out).as_posix():sha256_file(p) for p in files}})
    print("SEALED",len(rows),out,flush=True)


if __name__ == "__main__":
    main()
