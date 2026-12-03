"""Verify the complete blind run before opening scoring labels; compare fixed systems."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from prepare_mgeo_inputs import ASSETS, CITIES, ROOT, STAGE, STUDY, packs_for, save_json
from multisource_zoning.audit_guard import set_guard_stage, sha256_file
from multisource_zoning.baselines import calibrate_marginal_on_sources, decode_pure_threshold_site, predict_b0_policy_only
from multisource_zoning.decoder_core import _decode_marginal_single_site
from multisource_zoning.evaluator import (_load_cs_scored_rows, _load_hz_scored_rows, _load_sz_scored_rows, aggregate_groups_v13,
                                         paired_spatial_bootstrap_10000)
from multisource_zoning.mgeo_inputs import rows as catalog
from multisource_zoning.mgeo_sampling import MGEO_THRESHOLDS, catalog_prior, corrected_logits, fit_sampling_prior, sigmoid
from multisource_zoning.policy_cnf import PolicyCNF
from multisource_zoning.v13_data import load_three_source_supervision
from run_module1_ablation_stage2 import _count_policy_violations_public, paired_spatial_bootstrap_exact_10000

PURE, RULE = "MGeo_End2End", "MGeo_RuleFiltered"
PACE = "PACEZone_XGB"
B0 = "B0_PolicyOnly"
ARMS = [PURE, RULE, B0, PACE]
LABELS = {PURE: "独立 MGeo", RULE: "MGeo 加硬规则", B0: "B0 政策与最近邻", PACE: "PACE-Zone"}
CITY_NAMES = {"changsha": "长沙", "shenzhen": "深圳", "hangzhou": "杭州"}
PAIRS = [(RULE,B0), (PACE,RULE), (PACE,PURE), (RULE,PURE), (PACE,B0)]
PACE_DIR = STUDY / "pace_reference/stage1_blind"
OUT = STUDY / "verification"


def read(path):
    return json.loads(path.read_bytes())


def verify(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Seal mismatch at {path}")


def index(records):
    result = {(r["district"], r["site_id"]): r for r in records}
    if len(result) != len(records):
        raise ValueError("Repeated district/site_id")
    return result


def pace_predictions(seal, city):
    view = next(v for v in seal["views"] if v["view_id"] == city + "_pure_policy")
    path = PACE_DIR / view["pred_file"]
    verify(path, view["pred_sha256"])
    doc = read(path)
    return index(doc["rows"]), doc["fold_audits"]


def check_access(access, city, target, sources):
    fold = city + "/" + target
    supervised = set()
    for phase, paths in access.items():
        for path in paths:
            parts = Path(path).parts
            if "verification" in parts or "gold" in parts or Path(path).name in ("labels.csv", "label_status.csv"):
                raise ValueError(f"Forbidden Stage 1 access: {path}")
            if "source_supervision" in parts:
                district = Path(path).stem
                if phase != fold or district not in sources or city not in parts:
                    raise ValueError(f"Wrong-fold supervision: {phase} {path}")
                supervised.add(district)
    if supervised != set(sources):
        raise ValueError(f"Incomplete source-read audit for {fold}")


def verified_public():
    seal = read(STAGE / "seal_stage1.json")
    if seal["folds"] != 12 or seal["public_rows"] != 9637 or {v["city"] for v in seal["views"]} != set(CITIES):
        raise ValueError("Incomplete three-city prediction seal")
    verify(STAGE / "contract.json", seal["contract_sha256"])
    verify(STAGE / "access.json", seal["access_sha256"])
    contract = read(STAGE / "contract.json")
    if contract["maximum_epochs"] != 4 or contract["threshold_grid"] != list(MGEO_THRESHOLDS):
        raise ValueError("Unexpected corrected MGeo configuration")
    for name, digest in contract["code_hashes"].items():
        verify(ROOT / name, digest)
    pace_seal = read(PACE_DIR / "seal_stage1.json")
    verify(ROOT / "scripts/run_pace_zone_stage1.py", pace_seal["script_sha256"])
    verify(PACE_DIR / "opened_files_audit.json", pace_seal["opened_files_audit_sha256"])
    pace_access = set(read(PACE_DIR / "opened_files_audit.json")["opened_files"])
    if any({"gold","verification"} & set(Path(p).parts) for p in pace_access):
        raise ValueError("Forbidden PACE training input")
    public_file = STAGE / "public_inputs/manifest.json"
    verify(public_file, contract["public_manifest_sha256"])
    public_manifest = read(public_file)
    for access in (public_manifest["access"], read(STAGE / "access.json")):
        for phase, paths in access.items():
            for path in paths:
                parts = Path(path).parts
                if {"verification","gold"} & set(parts) or Path(path).name in ("labels.csv","label_status.csv"):
                    raise ValueError(f"Forbidden Stage 1 input in {phase}: {path}")
                if "source_supervision" in parts:
                    owner = Path(path).stem
                    parts_phase = phase.split("/")
                    if (len(parts_phase) != 2 or parts_phase[0] not in contract["order"]
                            or parts_phase[0] not in parts or parts_phase[1] not in contract["order"][parts_phase[0]]
                            or owner not in contract["order"][parts_phase[0]] or owner == parts_phase[1]):
                        raise ValueError(f"Unregistered supervision read in {phase}: {path}")
    for p, h in public_manifest["input_hashes"].items():
        verify(ROOT / p, h)
    combined, packs_all, audits, speed = {}, {}, {}, {}
    for v in seal["views"]:
        city = v["city"]
        verify(STAGE / v["pred_file"], v["sha256"])
        mgeo = index(read(STAGE / v["pred_file"])["rows"])
        pace, pace_folds = pace_predictions(pace_seal, city)
        packs = packs_for(city)
        verify(STAGE / "public_inputs" / (city + ".pkl"), public_manifest[city]["cache_sha256"])
        if city == "shenzhen":
            cnf = read(ROOT / "data/shenzhen/compiled_v13/policy_cnf_schools.json")
            for district, pk in packs.items():
                pk["dom"] = PolicyCNF(cnf[district])
        if set(v["folds"]) != set(packs) or set(pace_folds) != set(packs):
            raise ValueError("Unexpected district list")
        current = {}
        for d, pk in packs.items():
            loc = STAGE / "folds" / city / d
            verify(loc / "complete.json", v["folds"][d])
            info = read(loc / "complete.json")
            if info["contract_sha256"] != seal["contract_sha256"]:
                raise ValueError("Mixed fold contract")
            for name, digest in info["files"].items():
                verify(loc / name, digest)
            check_access(read(loc / "access.json"), city, d, info["sources"])
            sources = info["sources"]
            pf = pace_folds[d]
            if (set(sources) != set(packs)-{d} or pf["sources"] != sources
                    or info["source_supervision_sha256"] != pf["source_supervision_sha256"]):
                raise ValueError(f"PACE/MGeo source supervision mismatch at {city}/{d}")
            srcdir = ROOT / "data" / city / "source_supervision"
            src = load_three_source_supervision({"sup_dir":srcdir}, {"view_id":city+"/"+d}, sources, d, fingerprint=True)
            for sd in sources:
                if ((srcdir / (sd + ".npz")).relative_to(ROOT).as_posix() not in pace_access
                        or src[sd]["source_sha256"] != info["source_supervision_sha256"][sd]):
                    raise ValueError(f"Current source bytes mismatch at {city}/{d}/{sd}")
            prior = fit_sampling_prior(src, sources)
            if (info["sampling_prior"] != prior or info["directory_priors"] !=
                    {sd:catalog_prior(len(packs[sd]["school_ids"]), prior) for sd in packs}):
                raise ValueError(f"Prior does not match source training data at {city}/{d}")
            training = read(loc / "training.json")
            history = training["history"]
            if [h["epoch"] for h in history] != [1,2,3,4] or training["selected_epoch"] != max(history, key=lambda h:h["source_validation_J"])["epoch"]:
                raise ValueError(f"Unexpected epoch selection at {city}/{d}")
            with np.load(loc / "source_validation.npz") as f:
                val = {sd:sigmoid(corrected_logits(f[sd], prior)) for sd in sources}
            for arm in (PURE,RULE):
                cfg = calibrate_marginal_on_sources(packs,src,sources,val,threshold_grid=MGEO_THRESHOLDS,policy_rules=arm==RULE)
                if list(cfg) != info["calibration"][arm]:
                    raise ValueError(f"Source calibration replay failed: {city}/{d}/{arm}")
            set_guard_stage("infer_target", d, None, active_view=city+"/"+d+"/replay")
            qs = np.asarray(pk["target_candidate_queries"], dtype=int)
            with np.load(loc / "scores.npz") as f:
                raw, logits = f["logits"], f["calibrated_logits"]
                if (not np.array_equal(qs, f["q"]) or list(f["site_ids"]) != [pk["site_ids"][q] for q in qs]
                        or list(f["school_ids"]) != list(pk["school_ids"])
                        or raw.shape != (len(qs), len(pk["school_ids"])) or not np.isfinite(raw).all()
                        or not np.array_equal(corrected_logits(raw, prior), logits) or not np.isfinite(logits).all()):
                    raise ValueError(f"Invalid or incomplete score matrix in {city}/{d}")
            fold_pred = index(read(loc / "predictions.json"))
            independent_multi, pure_tau, _ = info["calibration"][PURE]
            rule_multi, rule_tau, _ = info["calibration"][RULE]
            b0, _ = predict_b0_policy_only(pk, qs, orig_manifest=pk.get("decision_manifest"))
            for q, probs, baseline in zip(qs, sigmoid(logits), b0):
                key = (d, pk["site_ids"][q])
                if mgeo.get(key) != fold_pred.get(key) or key not in fold_pred:
                    raise ValueError("Fold/city predictions disagree")
                independent = [pk["school_ids"][i] for i in decode_pure_threshold_site(probs,pure_tau,independent_multi)]
                ruled = [pk["school_ids"][i] for i in _decode_marginal_single_site(pk,int(q),probs,rule_tau,rule_multi)]
                if mgeo[key]["predictions"] != {PURE:independent,RULE:ruled,B0:baseline}:
                    raise ValueError(f"Prediction replay failed for {key}")
                current[key] = (int(q), str(pk["groups"][q]))
            speed[city+"/"+d] = {**info["target_scoring"], "rows":len(qs), "selected_epoch":training["selected_epoch"],
                                 "source_sha256":info["source_supervision_sha256"], "source_prior":prior,
                                 "target_prior":info["directory_priors"][d], "calibration":info["calibration"]}
            packs_all[city,d] = pk
        if set(current) != set(mgeo) or set(pace) != set(current):
            raise ValueError(f"Missing or unexpected public site IDs in {city}")
        audits[city] = {"public_rows":len(current), "reproduced_lists_from_same_logits":2*len(current),
                        "reproduced_B0":len(current), "matched_source_hashes":sum(len(x["sources"]) for x in pace_folds.values())}
        combined[city] = []
        for key,(q, group) in current.items():
            d, sid = key
            pk = packs[d]
            if (pace[key]["q"], pace[key]["group"]) != (q, group):
                raise ValueError(f"PACE public row metadata mismatch at {city}/{key}")
            pred = {**mgeo[key]["predictions"], PACE: pace[key]["predictions"][PACE]}
            if any(len(set(p)) != len(p) or not set(p) <= set(pk["school_ids"]) for p in pred.values()):
                raise ValueError("Invalid school IDs")
            combined[city].append({"district": d, "site_id": sid, "q": q, "group": group, "predictions": pred})
    return combined, packs_all, audits, speed


def groups(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["city_tag"],r["district"],r["group"]].append(r)
    return out


def fully_correct(items, arm):
    return all(set(r["predictions"][arm]) == set(r["gold"]) for r in items)


def first_fold_trained_map_check():
    """Replay the first selected checkpoint on public source pairs, before opening Gold."""
    import torch
    from transformers import BertTokenizerFast
    from multisource_zoning.mgeo_model import PairBatches, ZoningMGeo

    torch.set_num_threads(3)
    first = STAGE / "folds/changsha/天心区"
    src = read(first / "complete.json")["sources"][0]
    with (STAGE / "public_inputs/changsha.pkl").open("rb") as f:
        district = pickle.load(f)[src]
    model = ZoningMGeo(ASSETS).eval()
    initial = torch.load(ASSETS / "mgeo_pretrain_mm.pth", weights_only=True, mmap=True, map_location="cpu")["model"]
    with np.load(ASSETS / "bert_pooler.npz") as p:
        model.load_paper(initial,{k:torch.from_numpy(p[k].copy()) for k in p.files})
    selected = torch.load(first / "best.pt", weights_only=True, mmap=True, map_location="cpu")
    if set(selected) != {n for n,p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Incomplete selected checkpoint for source-map replay")
    model.load_state_dict(selected,strict=False)
    tok = BertTokenizerFast(vocab_file=str(ASSETS / "vocab.txt"))
    batch = PairBatches(district,"cpu",tok.cls_token_id,tok.sep_token_id)
    q = np.repeat(np.linspace(0,len(district.site_ids)-1,16,dtype=int),2)
    s = np.argsort(district.ranks[q],axis=1)[np.arange(len(q)),np.tile([0,2],16)]
    with torch.inference_mode():
        batch.cache_maps(model)
        logits = batch.logits(model,q,s)
        masked = batch.logits(model,q,s,perturb=True)
        dif = (masked-logits).abs()
    return {"source_district":src, "pairs":len(q), "selected_epoch":read(first/"training.json")["selected_epoch"],
            "max_abs_logit_change":float(dif.max()), "median_abs_logit_change":float(dif.median()),
            "changed_above_1e-5":int((dif>1e-5).sum()), "device":"CPU float32 with frozen GIS cache"}


def comparison(rows, a, b):
    events = Counter()
    for group in groups(rows).values():
        new, old = fully_correct(group, a), fully_correct(group, b)
        events["newly_exact"] += int(new and not old)
        events["lost_exact"] += int(old and not new)
    return {**paired_spatial_bootstrap_10000(rows, a, b), **paired_spatial_bootstrap_exact_10000(rows, a, b),
            **events, "net_exact_groups": events["newly_exact"]-events["lost_exact"]}


def examples(rows, a, b, school_names, site_names):
    out = {"gain": [], "loss": []}
    for (city,d,g), items in sorted(groups(rows).items()):
        new, old = fully_correct(items,a), fully_correct(items,b)
        if new == old:
            continue
        side = "gain" if new else "loss"
        if len(out[side]) >= 2:
            continue
        r = next(r for r in items if set(r["predictions"][a]) != set(r["predictions"][b]))
        out[side].append({"city": city, "district": d, "group": g, "site_id": r["site_id"],
                          "site": site_names[d,r.get("gid",r["site_id"])], "rule_known": r["rule_known"],
                          **{k: [school_names[s] for s in p] for k,p in
                             [(a,r["predictions"][a]), (b,r["predictions"][b]), ("official",r["gold"])]}})
    return out


def plot_main(metrics, deltas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig, (bars, ci) = plt.subplots(1, 2, figsize=(10,4.3), layout="constrained", gridspec_kw={"width_ratios":[1.35,1]})
    cities = list(CITY_NAMES.values())
    x = np.arange(len(cities))
    for j,(arm,color) in enumerate(zip(ARMS, ("#657589","#408786","#bf803e","#173e62"))):
        values = [metrics[c+"全量"][arm]["jaccard_pct"] for c in cities]
        b = bars.bar(x+(j-1.5)*0.23,values,0.22,color=color,label=LABELS[arm])
        bars.bar_label(b,fmt="%.1f",fontsize=8,padding=2)
    bars.set(xticks=x,xticklabels=cities,ylim=(0,108),ylabel="小区组 Jaccard（%）",title="同城留一区 · 全量小区")
    bars.legend(loc="lower center",bbox_to_anchor=(0.5,-0.30),frameon=False,ncol=2,fontsize=8)
    ci.axvline(0,color="#737878",ls="--",lw=1)
    for y,city in enumerate(cities):
        z = deltas[city+"政策未决"][RULE+" vs "+B0]
        ci.plot(z["ci95_pp"], [y,y],color="#408786",lw=2)
        ci.scatter(z["delta_jaccard_pp"],y,color="#173e62",zorder=3)
    ci.set(yticks=x,yticklabels=cities,ylim=(2.65,-0.65),xlabel="Jaccard 差值及 95% 区间（百分点）",
           title="政策未决小区 · MGeo 加规则减 B0")
    for ax in (bars,ci):
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(OUT/"MGeo三城主结果.png",dpi=220,facecolor="white")
    plt.close(fig)


def get_scoring_rows(combined):
    scored = {}
    for city, reader in (("changsha", _load_cs_scored_rows), ("shenzhen", _load_sz_scored_rows)):
        public = index(combined[city])
        scored[city] = reader(STAGE, include_confidences=False)
        for row in scored[city]:
            pred = public[row["district"],row["site_id"]]
            if pred["group"] != row["group"]:
                raise ValueError(f"Scoring group mismatch: {city}/{row['site_id']}")
            row["predictions"] = dict(pred["predictions"])
    scored["hangzhou"], hz_full = _load_hz_scored_rows(STAGE, include_confidences=False, prediction_rows=combined["hangzhou"])
    if [len(groups(scored[c])) for c in CITIES] != [3762,2045,2665]:
        raise ValueError("Wrong current municipal scoring cohorts")
    return scored, hz_full


def scoring_slices(scored, hz_full):
    both = scored["changsha"] + scored["shenzhen"]
    all_sites = both + scored["hangzhou"]
    base = {"三城": all_sites, "长沙深圳": both, **{CITY_NAMES[c]:scored[c] for c in CITIES}}
    scopes = {}
    for label,rr in base.items():
        scopes[label+"全量"] = rr
        scopes[label+"政策未决"] = [r for r in rr if not r["rule_known"]]
    scopes["深圳多校"] = [r for r in scored["shenzhen"] if r["is_multi_gold"]]
    scopes["杭州完整目录"] = hz_full
    return scopes


def original_mgeo_comparison(scored):
    original = ROOT / "outputs/mgeo_baseline_20261203/stage1_blind"
    seal = read(original/"seal_stage1.json")
    old_rows = []
    for view in seal["views"]:
        city = view["city"]
        verify(original/view["pred_file"],view["sha256"])
        public = index(read(original/view["pred_file"])["rows"])
        if set(public) != set(index(read(STAGE/"predictions"/("predictions_"+city+"_pure_policy.json"))["rows"])):
            raise ValueError("Original MGeo and current public cohorts differ")
        for row in scored[city]:
            old = public[row["district"],row["site_id"]]["predictions"]
            p = {**row["predictions"], **{"original_"+a:old[a] for a in (PURE,RULE)}}
            old_rows.append({**row, "predictions":p})
    pooled = {"长沙深圳":old_rows, "长沙":[r for r in old_rows if r["city_tag"]=="Changsha"],
              "深圳":[r for r in old_rows if r["city_tag"]=="Shenzhen"]}
    results = {}
    for city, rr in pooled.items():
        for suffix, subset in (("全量",rr),("政策未决",[r for r in rr if not r["rule_known"]])):
            results[city+suffix] = {arm:{"original":aggregate_groups_v13(subset,"original_"+arm),
                                         "change":comparison(subset,arm,"original_"+arm)} for arm in (PURE,RULE)}
    return results


def previous_pace_agreement(combined):
    directory = ROOT / "outputs/pace_zone_final_20261203/stage1_blind"
    summary = {}
    for view in read(directory / "seal_stage1.json")["views"]:
        city = view["view_id"].removesuffix("_pure_policy")
        path = directory / view["pred_file"]
        verify(path,view["pred_sha256"])
        past = index(read(path)["rows"])
        now = index(combined[city])
        if past.keys() != now.keys():
            raise ValueError("Previous PACE public cohort differs")
        summary[city] = {"public_rows":len(now), "changed_lists":sum(
            set(now[k]["predictions"][PACE]) != set(past[k]["predictions"][PACE]) for k in now)}
    return summary


def longgang_diagnostic(scored):
    district = "龙岗区"
    rr = [r for r in scored["shenzhen"] if r["district"] == district]
    gold = {r["site_id"]:set(r["gold"]) for r in rr}
    output = {}
    versions = [("原版", ROOT/"outputs/mgeo_baseline_20261203/stage1_blind", "logits"),
                ("修正版", STAGE, "calibrated_logits")]
    for label, directory, matrix_key in versions:
        folder = directory/"folds"/"shenzhen"/district
        seal = read(directory/"seal_stage1.json")
        view = next(v for v in seal["views"] if v["city"]=="shenzhen")
        verify(folder/"complete.json",view["folds"][district])
        comp = read(folder/"complete.json")
        for key in ("scores.npz","predictions.json"):
            verify(folder/key,comp["files"][key])
        multi, tau, _ = comp["calibration"][RULE]
        with np.load(folder/"scores.npz") as data:
            ids, schools = list(data["site_ids"]), list(data["school_ids"])
            match = sigmoid(data[matrix_key]).astype(np.float64) >= tau
            raw_match = sigmoid(data["logits"]).astype(np.float64) >= tau
        predictions = index(read(folder/"predictions.json"))
        cutoff_sets = {s:{schools[i] for i in np.flatnonzero(m)} for s,m in zip(ids,match)}
        lists = {"threshold_before_rules":cutoff_sets}
        for arm in (PURE,RULE):
            lists[arm] = {s:set(predictions[district,s]["predictions"][arm]) for s in ids}
        details = {}
        for arm,p in lists.items():
            details[arm] = {"public_mean_size":float(np.mean([len(x) for x in p.values()])),
                            "matched_mean_size":float(np.mean([len(p[s]) for s in gold])),
                            "mean_false_positives":float(np.mean([len(p[s]-g) for s,g in gold.items()])),
                            "mean_false_negatives":float(np.mean([len(g-p[s]) for s,g in gold.items()]))}
        output[label] = {"public_rows":len(ids),"scored_rows":len(gold),"mean_gold_size":float(np.mean([len(g) for g in gold.values()])),
                         "rule_allow_multi":multi, "rule_threshold":tau, "raw_mean_count_at_same_threshold":float(raw_match.sum(1).mean()),
                         "choices":details}
    return output


def write_report(metrics, deltas, audit, folds, violations, changes, diagnosis, cases, pace_agreement):
    pooled = metrics["三城全量"]
    report = ["# MGeo 修正版与 PACE-Zone 的三城同城留一区实验","",
        f"长沙、深圳、杭州共 12 折。三城 {pooled[RULE]['groups']:,} 个有真值的小区组等权计分。"
        f"独立 MGeo、加硬规则 MGeo、B0 和 PACE-Zone 的 Jaccard 分别为 {pooled[PURE]['jaccard_pct']:.2f}%、"
        f"{pooled[RULE]['jaccard_pct']:.2f}%、{pooled[B0]['jaccard_pct']:.2f}% 和 {pooled[PACE]['jaccard_pct']:.2f}%。","",
        "![各城市全量结果和未决小区相对 B0 的成对差异](MGeo三城主结果.png)","",
        "## 同一批小区上的系统成绩","",
        "| 范围 | 小区组 | 方法 | Jaccard % | Exact % | Precision % | Recall % |",
        "|---|---:|---|---:|---:|---:|---:|"]
    for scope, methods in metrics.items():
        for a,m in methods.items():
            report.append(f"| {scope} | {m['groups']:,} | {LABELS[a]} | {m['jaccard_pct']:.2f} | {m['exact_pct']:.2f} | "
                          f"{m['precision_pct']:.2f} | {m['recall_pct']:.2f} |")
    report.extend(["","杭州主表沿用 PACE-Zone 正式口径，在相同的官方可计分学校范围内计算四种方法的指标。"
                   "“杭州完整目录”保留所有预测学校。每种方法在盲态推理时均遍历每折完整目录。","",
                   "## 成对差异","",
                   "按行政区分层，在 1 公里空间块上做 10,000 次配对重采样。差值单位为百分点。全对得失按组内所有记录均全对计数。","",
                   "| 范围 | 前一方法减后一方法 | Jaccard 差值 [95% 区间] | 从错到全对 | 从全对到错 | 净变化 |",
                   "|---|---|---:|---:|---:|---:|"])
    for scope, pairs in deltas.items():
        for pair,z in pairs.items():
            a,b = pair.split(" vs ")
            lo,hi = z["ci95_pp"]
            report.append(f"| {scope} | {LABELS[a]} 减 {LABELS[b]} | {z['delta_jaccard_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                          f"{z['newly_exact']} | {z['lost_exact']} | {z['net_exact_groups']:+d} |")
    report.extend(["","## 与原版 MGeo 的同小区配对比较","",
                   "| 范围 | 方法 | 原版 Jaccard % | 修正版 Jaccard % | 差值 [95% 区间] |",
                   "|---|---|---:|---:|---:|"])
    for scope, methods in changes.items():
        for a,record in methods.items():
            delta = record["change"]
            lo,hi = delta["ci95_pp"]
            report.append(f"| {scope} | {LABELS[a]} | {record['original']['jaccard_pct']:.2f} | "
                          f"{metrics[scope][a]['jaccard_pct']:.2f} | {delta['delta_jaccard_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    report.extend(["","## 龙岗学校数与实际误报","",
                   "门槛以上学校数在全体公开小区计算。误报是预测学校与官方名单做集合差后，在有真值的小区上取均值。","",
                   "| 版本 | 加规则版源区取校方式 | 过线学校/小区 | 过线误报/计分小区 | 规则后选校/计分小区 | 规则后误报/计分小区 | 规则后漏报/计分小区 |",
                   "|---|---|---:|---:|---:|---:|---:|"])
    for version,z in diagnosis.items():
        cut = z["choices"]["threshold_before_rules"]
        rule = z["choices"][RULE]
        choice = f"多选门槛 {z['rule_threshold']:.2f}" if z["rule_allow_multi"] else "最高分（0.50 仅作过线计数）"
        report.append(f"| {version} | {choice} | {cut['public_mean_size']:.2f} | {cut['mean_false_positives']:.2f} | "
                      f"{rule['matched_mean_size']:.2f} | {rule['mean_false_positives']:.2f} | {rule['mean_false_negatives']:.2f} |")
    report.extend(["","## 实验配置与核验","",
                   "修订实验的独立 MGeo 和加规则 MGeo 共用论文权重、单种子、最佳轮次和逐校分数。每折保留源区训练小区的全部正例，"
                   "取最多 8 个最近有效负例及另外 8 个随机有效负例，随机部分优先同行政区。四轮均用源区验证，按独立版 Jaccard 选一个共同轮次，两个解码器分别校准门槛。"
                   "B0 使用公开政策与最近有效学校。PACE-Zone 使用定型的三种子配置重新拟合。","",
                   "验证和测试均先作 logit − log(N_neg_eval / N_neg_train_sampled) 再转为概率。"
                   "每折从三个源区训练样本估计平均正校数和实际抽中的平均负校数。N_neg_eval 取当前目录学校数减源区平均正校数，至少为 1。"
                   "该修正近似校正负采样和目录规模引起的先验变化。最近负例按距离抽样，同一目录内的学校排序保持原样。"
                   "多校门槛覆盖 0.01 至 0.92，单校候选取最高分。","",
                   "各折的标签、有效学校范围与训练/验证索引来自相同 NPZ 字节。先核验两套训练的逐折 SHA-256、源区选轮和门槛，"
                   "再回放目标分数、两个 MGeo 名单及 B0。旧两城结果用于提出本次修订，两城前后变化按同一评测集上的修订实验解释。","",
                   "| 城市 | 公开行 | 从同一分数重现的 MGeo 名单 | B0 回放 | 两系统逐折匹配的源文件数 |",
                   "|---|---:|---:|---:|---:|"])
    for c,z in audit.items():
        report.append(f"| {CITY_NAMES[c]} | {z['public_rows']:,} | {z['reproduced_lists_from_same_logits']:,} | "
                      f"{z['reproduced_B0']:,} | {z['matched_source_hashes']} |")
    changed = "、".join(f"{CITY_NAMES[c]} {pace_agreement[c]['changed_lists']} 行" for c in CITIES)
    report.extend(["", f"按学校集合对照上午已归档的 PACE-Zone，本轮复训在{changed}的公开预测上出现差异。"
                   "主表统一使用本轮逐折核对监督字节的复训预测。"])
    report.extend(["","| 目标区 | 候选校 | 全量配对 | 平均训练负例 | N_neg_eval | 减去的 log 比值 | 选中轮次 | 独立版门槛 | 加规则版门槛 |",
                   "|---|---:|---:|---:|---:|---:|---:|---|---|"])
    for key,z in folds.items():
        p = z["target_prior"]
        choices = [f"{tau:.2f}" if multi else "最高分" for multi,tau,_ in [z["calibration"][a] for a in (PURE,RULE)]]
        report.append(f"| {key} | {p['catalog_size']} | {z['pairs']:,} | {p['n_neg_train_sampled']:.2f} | {p['n_neg_eval']:.2f} | "
                      f"{p['log_ratio']:.4f} | {z['selected_epoch']} | {choices[0]} | {choices[1]} |")
    report.extend(["","| 方法 | 公开行 | 空名单 | 至少一项政策违规 | 选入必排 | 漏掉必入 | 共片未闭合 | 已确定名单不符 |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for a in ARMS:
        z = violations[a]
        report.append(f"| {LABELS[a]} | {z['total_rows']} | {z['empty_rows']} | {z['any_issue_rows']} | "
                      f"{z['excluded_school_predicted']} | {z['missing_mandatory_include']} | {z['broken_cozoning_closure']} | {z['rule_known_mismatch']} |")
    report.extend(["","## 未决小区中的得失实例",""])
    for city,by_side in cases.items():
        for side,data in by_side.items():
            if data:
                r = data[0]
                report.append(f"- {city}{r['district']}的{r['site']}，官方名单为{'、'.join(r['official'])}。"
                              f"MGeo 加规则选择{'、'.join(r[RULE]) or '空集'}，B0 选择{'、'.join(r[B0]) or '空集'}。")
    (OUT/"MGeo三城校正对比报告.md").write_text("\n".join(report)+"\n",encoding="utf-8")


def main():
    combined, packs, audit, folds = verified_public()
    trained_map = first_fold_trained_map_check()
    print("Verified both seals, current supervision, source calibration and target lists. Opening scoring labels.",flush=True)
    scored,hz_full = get_scoring_rows(combined)
    scopes = scoring_slices(scored,hz_full)
    metrics = {scope:{a:aggregate_groups_v13(rr,a) for a in ARMS} for scope,rr in scopes.items()}
    deltas = {scope:{a+" vs "+b:comparison(rr,a,b) for a,b in PAIRS} for scope,rr in scopes.items()}
    changes = original_mgeo_comparison(scored)
    pace_agreement = previous_pace_agreement(combined)
    diagnosis = longgang_diagnostic(scored)
    names = {r["school_id"]:r["name"] for r in catalog("schools")}
    sites = {(r["district"],r["site_id"]):r["name"] for r in catalog("sites")}
    cases = {city:examples(scopes[city+"政策未决"],RULE,B0,names,sites) for city in CITY_NAMES.values()}
    violations = _count_policy_violations_public(STAGE,packs,arms=ARMS,records_by_city=combined)
    for arm in ARMS:
        violations[arm]["empty_rows"] = sum(not row["predictions"][arm] for rr in combined.values() for row in rr)
    if violations[RULE]["any_issue_rows"] or violations[RULE]["empty_rows"]:
        raise ValueError("Rule-filtered arm violated an applied constraint")
    OUT.mkdir(parents=True,exist_ok=True)
    plot_main(metrics,deltas)
    write_report(metrics,deltas,audit,folds,violations,changes,diagnosis,cases,pace_agreement)
    save_json(OUT/"ledger.json", {"stage1_sha256":sha256_file(STAGE/"seal_stage1.json"),
              "pace_stage1_sha256":sha256_file(PACE_DIR/"seal_stage1.json"),"metrics":metrics,"comparisons":deltas,
              "original_mgeo_comparison":changes,"previous_pace_agreement":pace_agreement,"longgang_cardinality":diagnosis,"cases":cases,
              "public_violations":violations,"id_alignment":audit,"folds":folds,"first_fold_trained_map_check":trained_map})
    print("Verified and scored",metrics["三城全量"][RULE]["groups"],"groups in",OUT,flush=True)


if __name__ == "__main__":
    main()
