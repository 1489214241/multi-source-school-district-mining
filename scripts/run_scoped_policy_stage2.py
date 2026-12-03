"""Verify a sealed scoped-policy trial, then score the original Hangzhou cohort."""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import html
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from multisource_zoning.audit_guard import read_json, sha256_file
from multisource_zoning.evaluator import (
    _load_hz_scored_rows, aggregate_groups_v13, paired_spatial_bootstrap_10000, record_metrics_frac,
)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def verify(stage1):
    seal = read_json(stage1 / "seal_stage1.json")
    for rel, digest in seal["files"].items():
        if sha256_file(stage1 / rel) != digest:
            raise ValueError(f"Stage-1 artifact hash mismatch: {rel}")
    contract = read_json(stage1 / "study_contract.json")
    for key in ("code_sha256", "input_sha256"):
        for rel, digest in contract[key].items():
            if sha256_file(ROOT / rel) != digest:
                raise ValueError(f"Stage-1 {key} mismatch: {rel}")
    access = read_json(stage1 / "opened_files_audit.json")
    for p in access["opened_files"]:
        low = p.lower()
        if ({"gold", "verification", "评价数据", "实验结果"} & set(Path(low).parts) or
            low.endswith(".geojson") or any(x in low for x in (
                "source_labels", "labels.csv", "label_status.csv", "official_scope", "官方学区范围", "小区_学校gold"))):
            raise ValueError(f"Forbidden file in Stage-1 access log: {p}")
    doc = read_json(stage1 / "predictions/predictions_hangzhou_pure_policy.json")
    view = contract["view"]
    if doc["arms"] != contract["arms"] or len(doc["rows"]) != view["expected_stage1_rows"]:
        raise ValueError("Arms/cohort mismatch")
    for d, audit in doc["fold_audits"].items():
        expected = {f"{view['source_supervision_dir']}/{s}.npz" for s in view["districts"] if s != d}
        opened = {p for p in access["by_stage_view"][f"{view['view_id']}/{d}"] if "/source_supervision/" in p}
        if expected != opened or expected != set(audit["opened_supervision"]):
            raise ValueError(f"Source supervision isolation mismatch: {d}")
        if not audit["baseline_cached_exact_replay"]:
            raise ValueError("Baseline cache replay failed")
        if any(a["policy_violations"] != 0 or a["empty_predictions"] != 0 for a in audit["arm_audits"].values()):
            raise ValueError(f"Policy or empty prediction violation: {d}")
    return contract, doc, {"passed": True, "seal_sha256": sha256_file(stage1 / "seal_stage1.json"),
        "sealed_utc": seal["sealed_utc"], "stage1_seconds": seal["elapsed_sec"],
        "opened_files_count": len(access["opened_files"]), "gold_opens": 0,
        "historical_changed_sites": {d: len(a["historical_changed_sites"]) for d, a in doc["fold_audits"].items()}}


def group_changes(rows, cand, ctrl):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["district"], r["group"]].append(r)
    changed, w2f, f2w, improved, harmed, tied_changed = [], 0, 0, 0, 0, 0
    for (d, g), rs in grouped.items():
        if all(set(r["predictions"][cand]) == set(r["predictions"][ctrl]) for r in rs):
            continue
        mc = [record_metrics_frac(r["predictions"][cand], r["gold"]) for r in rs]
        mb = [record_metrics_frac(r["predictions"][ctrl], r["gold"]) for r in rs]
        jc = sum(m[0] for m in mc) / len(mc)
        jb = sum(m[0] for m in mb) / len(mb)
        all_c, all_b = all(m[3] == 1 for m in mc), all(m[3] == 1 for m in mb)
        w2f += int(all_c and not all_b)
        f2w += int(all_b and not all_c)
        improved += int(jc > jb)
        harmed += int(jc < jb)
        tied_changed += int(jc == jb)
        changed.append({"district": d, "group": g, "site_ids": sorted({r["gid"] for r in rs}),
            "jaccard_before": float(jb), "jaccard_after": float(jc),
            "before_full_correct": all_b, "after_full_correct": all_c})
    return {"changed_groups": len(changed), "improved_groups": improved, "harmed_groups": harmed,
        "tied_changed_groups": tied_changed, "wrong_to_full": w2f, "full_to_wrong": f2w, "cases": changed}


def candidate_recall(rows, docs, bundles, scopes):
    values = {"native": defaultdict(list), "common": defaultdict(list)}
    for r in rows:
        if r["rule_known"]:
            continue
        d, sid = r["district"], r["gid"]
        q = docs[d, sid]["q"]
        b = bundles[d]
        axis = b["school_axes"][d]
        for mode in values:
            menu = b[mode][d].get(q)
            if menu is None:
                raise AssertionError(f"Unknown query lacks a frozen menu: {d}/{sid}")
            flags = menu["in_new"] if b["decoder"]["disc_cfg"][8] else menu["in_base"]
            candidates = [{axis[i] for i in c} & scopes[d] for c, flag in zip(menu["cand_list"], flags) if flag]
            union = set().union(*candidates)
            gold = set(r["gold"])
            rec = Fraction(len(union & gold), len(gold))
            contains = Fraction(int(any(c == gold for c in candidates)))
            best_j = max(Fraction(len(c & gold), len(c | gold)) for c in candidates)
            values[mode][d, r["group"]].append((rec, contains, best_j))
    result = {}
    for mode, groups in values.items():
        means = [tuple(sum(v[i] for v in vs) / len(vs) for i in range(3)) for vs in groups.values()]
        result[mode] = {"original_unknown_groups": len(groups),
            **{name: round(100 * float(sum(v[i] for v in means) / len(means)), 4)
               for i, name in enumerate(("school_union_recall_pct", "exact_set_available_pct", "oracle_menu_jaccard_pct"))}}
    return result


def run(stage1, out):
    if stage1.is_relative_to(out) or out.is_relative_to(stage1):
        raise ValueError("Stage-1 and Stage-2 outputs must be separate")
    contract, doc, audit = verify(stage1)
    print("Stage-1 SHA seals and per-fold source isolation passed; now opening Stage-2 Gold.", flush=True)
    rows, full_rows = _load_hz_scored_rows(stage1, include_confidences=False)
    arms = doc["arms"]
    metrics = {a: aggregate_groups_v13(rows, a) for a in arms}
    view = contract["view"]
    if metrics["Baseline"]["records"] != view["expected_scored_rows"] or metrics["Baseline"]["groups"] != view["expected_scored_groups"]:
        raise AssertionError("Original Hangzhou scoring denominator changed")
    raw = {(r["district"], r["site_id"]): r for r in doc["rows"]}
    scored_keys = {(r["district"], r["gid"]) for r in rows}
    for r in rows:
        if r["rule_known"] != raw[r["district"], r["gid"]]["original_rule_known"]:
            raise AssertionError("Original known/unknown stratum drift")
    unknown = [r for r in rows if not r["rule_known"]]
    evidence_dir = ROOT / "outputs/scoped_policy_study/evidence"
    # Evidence paths are recovered from the sealed contract, including non-default study paths.
    ev_rel = next(p for p in contract["input_sha256"] if p.endswith("/evaluated_evidence.json"))
    evidence_dir = (ROOT / ev_rel).parent
    evidence = {(r["district"], r["site_id"]): r for r in read_json(ROOT / ev_rel)}
    joined_keys = {(r["district"], r["site_id"]) for r in read_json(evidence_dir / "joined_facts.json")}
    names, schools, bundles, scopes = {}, {}, {}, {}
    for d in view["districts"]:
        for r in read_json(ROOT / f"data/hangzhou/raw/{d}/sites.json"):
            names[d, r["coordinate_group_id"]] = r["name"]
        schools.update({r["school_id"]: r["school_name"] for r in read_json(ROOT / f"data/hangzhou/raw/{d}/schools.json")})
        with (stage1 / f"menus_{d}.pkl").open("rb") as f:
            bundles[d] = pickle.load(f)
        scopes[d] = {f["properties"]["school_id"] for f in read_json(ROOT / f"data/gold/hangzhou/{d}/官方学区范围.json")["features"]}

    coverage = {**contract["coverage"], "scored_records": len(rows), "scored_groups": metrics["Baseline"]["groups"],
        "scored_public_query_sites": len(scored_keys), "joined_sites_with_Gold": len(joined_keys & scored_keys),
        "original_unknown_groups": aggregate_groups_v13(unknown, "Baseline")["groups"], "by_arm": {}}
    for arm in arms[3:]:
        hits = {k for k, r in raw.items() if any(r["effective_evidence"][arm][f] for f in ("support", "exclude"))}
        hit_rows = [r for r in rows if (r["district"], r["gid"]) in hits]
        coverage["by_arm"][arm] = {"effective_public_sites": len(hits), "effective_sites_with_Gold": len(hits & scored_keys),
            "effective_scored_groups": len({(r["district"], r["group"]) for r in hit_rows}),
            "effective_without_Gold": len(hits - scored_keys)}
    expanded = {k for k, r in raw.items() if r["menu_expanded"]}
    coverage["expanded_public_sites"] = len(expanded)
    coverage["expanded_sites_with_Gold"] = len(expanded & scored_keys)
    by_district = {d: {a: aggregate_groups_v13([r for r in rows if r["district"] == d], a) for a in arms} for d in view["districts"]}
    comparisons = [(a, "Baseline") for a in arms[1:]] + [(a, "MenuOnly") for a in arms[3:]]
    comparisons += [("Scoped", "CommunityOnly"), ("Scoped", "GeometryOnly"), ("Scoped", "RuleOnly")]
    paired = {}
    for cand, ctrl in comparisons:
        key = f"{cand}_vs_{ctrl}"
        changed = group_changes(rows, cand, ctrl)
        paired[key] = {"all": {**paired_spatial_bootstrap_10000(rows, cand, ctrl), **changed},
            "original_unknown": paired_spatial_bootstrap_10000(unknown, cand, ctrl),
            "raw_public_changed_sites": sum(set(r["predictions"][cand]) != set(r["predictions"][ctrl]) for r in doc["rows"]),
            "districts": {d: group_changes([r for r in rows if r["district"] == d], cand, ctrl) for d in view["districts"]}}
    cases, covered_cases = [], []
    by_sid = defaultdict(list)
    for r in rows:
        by_sid[r["district"], r["gid"]].append(r)
    for key, r in raw.items():
        changed_arms = [a for a in arms[1:] if set(r["predictions"][a]) != set(r["predictions"]["Baseline"])]
        if not changed_arms and key not in joined_keys:
            continue
        scored = by_sid.get(key, [])
        case = {**r, "name": names[key], "has_Gold": bool(scored), "changed_arms": changed_arms,
            "prediction_names": {a: [schools.get(s, s) for s in v] for a, v in r["predictions"].items()},
            "gold": sorted({s for rr in scored for s in rr["gold"]}),
            "gold_names": sorted({schools.get(s, s) for rr in scored for s in rr["gold"]}),
            "scored_record_details": [{"building_id": rr["site_id"], "gold": rr["gold"],
                "scoped_predictions": rr["predictions"],
                "jaccard": {a: float(record_metrics_frac(rr["predictions"][a], rr["gold"])[0]) for a in arms}} for rr in scored],
            "evidence": evidence[key]}
        if changed_arms: cases.append(case)
        if key in joined_keys: covered_cases.append(case)
    ledger = {"audit": audit, "arms": arms, "coverage": coverage, "metrics": metrics,
        "original_unknown_metrics": {a: aggregate_groups_v13(unknown, a) for a in arms},
        "districts": by_district, "paired": paired,
        "candidate_recall_original_unknown": candidate_recall(rows, raw, bundles, scopes),
        "fold_calibration": {d: {"fits": x["fits"], "effective_evidence": x["effective_evidence"],
            "source_MenuOnly_metrics": x["source_MenuOnly_metrics"]} for d, x in doc["fold_audits"].items()},
        "shuffle_maps": read_json(stage1 / "shuffle_maps.json"),
        "stage2_code_sha256": sha256_file(Path(__file__))}
    ledger["source_trigger_locations"] = {}
    q_to_row = {(r["district"], r["q"]): r for r in doc["rows"]}
    for target, b in bundles.items():
        locations = []
        for sd, indices in b["source_validation_indices"].items():
            for q in indices:
                r = q_to_row.get((sd, int(q)))
                if r and any(r["effective_evidence"]["Scoped"][f] for f in ("support", "exclude")):
                    locations.append({"district": sd, "site_id": r["site_id"], "name": names[sd, r["site_id"]]})
        if len(locations) != doc["fold_audits"][target]["effective_evidence"]["Scoped"]["source_validation_trigger_queries"]:
            raise AssertionError("Source effective mask differs from the source fold audit")
        ledger["source_trigger_locations"][target] = locations
    out.mkdir(parents=True, exist_ok=True)
    write(out / "ledger.json", ledger)
    write(out / "changed_cases.json", cases)
    write(out / "covered_cases.json", covered_cases)
    report(out, contract, ledger, cases, covered_cases)
    for a in arms:
        m = metrics[a]
        print(f"{a}: J={m['jaccard_pct']:.4f} P={m['precision_pct']:.4f} R={m['recall_pct']:.4f} Exact={m['exact_pct']:.4f}", flush=True)
    print(json.dumps({"coverage": coverage, "Scoped_vs_Baseline": paired["Scoped_vs_Baseline"]["all"]}, ensure_ascii=False), flush=True)


def report(out, contract, ledger, cases, covered_cases):
    arms, metrics, coverage = ledger["arms"], ledger["metrics"], ledger["coverage"]
    p = ledger["paired"]["Scoped_vs_Baseline"]["all"]
    main = ["# 杭州有适用范围的政策证据：首轮开发实验", "",
        f"实际运行 4 个同城留区折、{len(arms)} 个实验臂；原模型为 SA_SetTree_AutoRegime。预测封存后在原有 {coverage['scored_records']} 条记录 / {coverage['scored_groups']} 组上评分。",
        f"Scoped 相对 Baseline 的 Jaccard 差值为 {p['delta_jaccard_pp']:+.4f} 个百分点，1 km 空间分块 Bootstrap（10,000 次）95% 区间为 {p['ci95_pp']}。改善 {p['improved_groups']} 组、下降 {p['harmed_groups']} 组；完全修好 {p['wrong_to_full']} 组、原本全对变错 {p['full_to_wrong']} 组。", "",
        "## 比较结果", "", "| 实验臂 | Jaccard % | Precision % | Recall % | Exact % |", "|---|---:|---:|---:|---:|"]
    for a in arms:
        m = metrics[a]
        main.append(f"| {a} | {m['jaccard_pct']:.4f} | {m['precision_pct']:.4f} | {m['recall_pct']:.4f} | {m['exact_pct']:.4f} |")
    main += ["", "RuleOnly 只增加可证明的硬约束。MenuOnly 固定原分数，将真实线索和打乱对照产生的候选取并集；它与所有软修正臂共用候选集、有效候选标记和原解码参数。打乱产生的候选是实验控制，不能当成真实地理事实。CommunityOnly/GeometryOnly/Scoped 分别使用社区、几何、完整组合的软线索。三个 Shuffled 臂打乱学校绑定并各自在源区校准。", "",
        "## 覆盖与校准", "",
        f"归档 {coverage['sources']} 份公开来源，抽取 {coverage['extracted_geographic_facts']} 条地理关系；{coverage['joined_facts']} 条关系对齐 {coverage['joined_sites']} 个小区，其中 {coverage['joined_sites_with_Gold']} 个有评分 Gold。另 {coverage['unmatched_facts']} 条关系未能精确对齐。",
        f"保守编译 {coverage['compiled_fragments']} 个政策片段。原始 Scoped 软支持覆盖 {coverage['raw_support_sites']['scoped']} 个小区，几何软支持覆盖 {coverage['raw_support_sites']['geometry']} 个。硬包含/排除覆盖均为 0：地理来源年代早于 2026 政策，延续性与坐标误差范围未获证明。",
        "", "| 软线索臂 | 去除原规则已知/强约束后的公开小区 | 其中有 Gold 的评分组 | 无 Gold 小区 |", "|---|---:|---:|---:|"]
    for a, c in coverage["by_arm"].items():
        main.append(f"| {a} | {c['effective_public_sites']} | {c['effective_scored_groups']} | {c['effective_without_Gold']} |")
    main += ["", f"候选菜单扩充影响 {coverage['expanded_public_sites']} 个公开小区，其中 {coverage['expanded_sites_with_Gold']} 个有 Gold。没有软线索或修正权重为 0 的小区，已逐条验证软修正输出与 MenuOnly 一致。", "",
        "| 目标区 | 源区验证触发数（Scoped） | Scoped β支持 / β排除 | 基线 J % | Scoped J % |", "|---|---:|---:|---:|---:|"]
    for d, f in ledger["fold_calibration"].items():
        fit = f["fits"]["Scoped"]
        main.append(f"| {d} | {f['effective_evidence']['Scoped']['source_validation_trigger_queries']} | {fit['beta_support']} / {fit['beta_exclude']} | {ledger['districts'][d]['Baseline']['jaccard_pct']:.4f} | {ledger['districts'][d]['Scoped']['jaccard_pct']:.4f} |")
    main += ["", "每折只用另外三个区的验证记录选共享参数，网格为 [0, 0.5, 1, 2, 4]；先最大化组均 Jaccard，再按较少的原全对伤害、较小范数、字典序破平局。源区未触发的符号权重固定为 0。源区成绩是调参成绩，不能作为独立迁移证据。", "",
        "## 固定菜单的可达上限", "", "| 菜单 | 原规则未知组 | 学校候选并集召回 % | 完整真值集合进入菜单 % | 菜单最优可达 J % |", "|---|---:|---:|---:|---:|"]
    for mode, c in ledger["candidate_recall_original_unknown"].items():
        main.append(f"| {mode} | {c['original_unknown_groups']} | {c['school_union_recall_pct']:.4f} | {c['exact_set_available_pct']:.4f} | {c['oracle_menu_jaccard_pct']:.4f} |")
    main += ["", "上述候选统计只在原规则未知组计算，按原官方学校范围裁剪，先组内平均再组间平均；它是 Stage-2 诊断，没有反馈到 Stage-1。", "",
        "## 改动案例与结论边界", ""]
    if cases:
        main += ["| 区 | 小区 | 有 Gold | 基线 | Scoped |", "|---|---|---|---|---|"]
        for c in cases:
            main.append(f"| {c['district']} | {c['name']} | {c['has_Gold']} | {'、'.join(c['prediction_names']['Baseline'])} | {'、'.join(c['prediction_names']['Scoped'])} |")
    else:
        main.append("所有公开小区的各臂最终预测均与基线相同，没有可列出的改对或改错案例。")
    zero_weights = all(f["fits"]["Scoped"]["beta_support"] == f["fits"]["Scoped"]["beta_exclude"] == 0 for f in ledger["fold_calibration"].values())
    if zero_weights:
        main.append("本轮所有外层折的 Scoped 修正权重均选为 0，源区网格中较大的权重也没有改变验证预测；平局按预定规则选择零权重。统一候选扩充同样没有改变最终输出。")
    useful = [c for c in covered_cases if c["has_Gold"] and c["effective_evidence"]["Scoped"]["support"]]
    useful_j = [sum(r["jaccard"]["Baseline"] for r in c["scored_record_details"]) / len(c["scored_record_details"]) for c in useful]
    geo_useful = [c for c in covered_cases if c["effective_evidence"]["GeometryOnly"]["support"]]
    main += ["", "### 有线索但尚未修正的评分案例", "",
        "| 区 | 小区 | 原预测 | Gold | 原 J |", "|---|---|---|---|---:|"]
    for c in useful:
        cj = sum(r["jaccard"]["Baseline"] for r in c["scored_record_details"]) / len(c["scored_record_details"])
        main.append(f"| {c['district']} | {c['name']} | {'、'.join(c['prediction_names']['Baseline'])} | {'、'.join(c['gold_names'])} | {cj:.2f} |")
    main += ["", "这张表仅用于封存后的错误诊断，不据此选择参数或更新来源映射。某条新线索含正确学校，不等于它排除了错误学校，也不等于完整招生名单已经被证明。", "",
        f"有效新线索覆盖的 {len(useful)} 个可评分小区来自 {'、'.join(sorted({c['district'] for c in useful}))}，其中原本 {sum(j == 1 for j in useful_j)} 个全对、{sum(0 < j < 1 for j in useful_j)} 个只命中部分学校、{sum(j == 0 for j in useful_j)} 个完全错误。各折源区触发地点见 ledger.json 的 source_trigger_locations；源区没有触发记录的折按预定规则使用零权重。",
        f"有效道路线索共 {len(geo_useful)} 个小区：{'、'.join(c['name'] for c in geo_useful)}，其中 {sum(c['has_Gold'] for c in geo_useful)} 个有 Gold。没有可评分道路线索时，GeometryOnly 的零提升不是道路无效的证据。CommunityOnly 与 Scoped 的条件组合差异也必须在可评分的有效样本上另行判断。",
        "配对区间 [0, 0] 仅表示当前固定预测逐条相同，不是对未来方法增益的等效性证明。",
        "", "### 后续投入建议", "",
        "先停止增加模型复杂度和扩大权重网格。下一轮应以公开政策中无法落地的地理条件为采集清单，在至少两个地区取得可对齐小区的社区/地址归属和道路侧别；核实年份延续、别名及局部范围。覆盖量和条件可评估率先独立验收，再封存参数与预测。正式独立确认使用未参与本轮诊断的地区或新年度。",
        "不按本轮 Gold 的错误名单反向挑选地理来源，也不把此次暴露的错误案例作为独立验证集。对已暴露的开发案例可继续研究，但必须单列为开发结果。"]
    main += ["", "这是固定旧模型分数的局部证据试验，没有重训空间表征。样本已参与此前的方案开发，结论属于开发比较。没有净增益时停止扩大这一模型分支；本结果不能推出道路或社区信息本身无用，也不能推出硬规则机制已获得实证提升。",
        "打乱对照按同区、同束大小、含几何与否、条款正负类型、公开覆盖区间分层；不可置换的小桶原样保留，见 shuffle_maps。只有极少触发样本或校准为零时，该负对照无法有力验证学校绑定机制。",
        "", "## 复现与审计", "",
        f"封存时间：{ledger['audit']['sealed_utc']}；封存 SHA-256：`{ledger['audit']['seal_sha256']}`。四折缓存基线逐条复现，历史封存结果差异：{ledger['audit']['historical_changed_sites']}。Stage-1 禁止 Gold/verification 读取，每折只准读取另外三个源区监督；各臂原政策违规和空预测均为 0。",
        "", "```powershell", "python -B -X utf8 scripts/cache_scoped_policy_baseline.py --city hangzhou --out outputs/scoped_policy_study/base_cache_reproduction",
        "python -B -X utf8 scripts/run_scoped_policy_stage1.py --city hangzhou --cache outputs/scoped_policy_study/base_cache_reproduction --evidence outputs/scoped_policy_study/evidence --out outputs/scoped_policy_study/stage1_reproduction",
        "python -B -X utf8 scripts/run_scoped_policy_stage2.py --stage1 outputs/scoped_policy_study/stage1_reproduction --out outputs/scoped_policy_study/verification_reproduction",
        "```", "", "首次缓存的旧解码器与新增可选菜单接口存在两份源码差异，已记录哈希，并由默认入口逐条重放检查行为一致。上面命令复用封存的 evidence；新复现必须使用新输出目录，已封存证据和结果不可覆盖。原始来源文件已归档，准备脚本不依赖实时网页；如需重新编译证据，应复制来源文件到新 evidence 目录后运行 prepare_scoped_policy_evidence.py。", "",
        "详情：`ledger.json` 保存指标、配对区间、逐区校准和覆盖；`changed_cases.json` 保存所有改动案例及 Gold/原始与评分名单；`covered_cases.json` 保存所有对齐小区的来源和条件轨迹。"]
    (out / "杭州空间政策证据首轮实验报告.md").write_text("\n".join(main) + "\n", encoding="utf8")
    names = {"Baseline": "原模型", "RuleOnly": "新增硬规则", "MenuOnly": "补候选", "CommunityOnly": "社区软线索", "GeometryOnly": "道路软线索", "Scoped": "完整条件组合"}
    bars = "".join(f'<div class="row"><span>{names[a]}</span><div class="track"><div class="bar" style="width:{metrics[a]["jaccard_pct"]:.5f}%"></div></div><b>{metrics[a]["jaccard_pct"]:.4f}%</b></div>' for a in names)
    text = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><style>
    body{{color:var(--foreground);font-family:var(--font-sans);margin:0}}h3{{font-size:16px;margin:4px 0 12px}}p{{font-size:13px;line-height:1.6;color:var(--muted-foreground)}}
    .row{{display:grid;grid-template-columns:100px minmax(50px,1fr) 86px;gap:8px;align-items:center;margin:11px 0;font-size:13px}}.track{{background:var(--secondary);height:15px;border-radius:3px}}.bar{{height:15px;background:var(--chart-1);border-radius:3px}}b{{font-variant-numeric:tabular-nums;text-align:right}}
    .stats{{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;margin-top:16px}}.stats span{{padding:8px 10px;background:var(--card);border-radius:var(--radius)}}
    </style></head><body><h3>杭州首轮试验 · Jaccard（{coverage['scored_groups']} 组）</h3>{bars}
    <p>完整条件组合相对原模型：{p['delta_jaccard_pp']:+.4f} 个百分点；95% 配对区间 [{p['ci95_pp'][0]:+.4f}, {p['ci95_pp'][1]:+.4f}]。</p>
    <div class="stats"><span>对齐地理资料：{coverage['joined_sites']} 个小区</span><span>有效软线索：{coverage['by_arm']['Scoped']['effective_public_sites']} 个</span><span>其中可评分：{coverage['by_arm']['Scoped']['effective_scored_groups']} 组</span></div>
    <p>同城留区；基线分数固定，源区校准，预测封存后评分。此图为开发比较。</p></body></html>'''
    (out / "result.html").write_text(text, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, default=ROOT / "outputs/scoped_policy_study/stage1_blind")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/scoped_policy_study/verification")
    a = parser.parse_args()
    run(a.stage1.resolve(), a.out.resolve())
