"""Verify the stage-1 seal, then score both arms on identical official records."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from fractions import Fraction
import gzip
from pathlib import Path
import pickle
import sys

import numpy as np
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multisource_zoning.audit_guard import load_registry, read_json, sha256_file
from multisource_zoning.evaluator import (
    _load_cs_scored_rows, _load_hz_scored_rows, _load_sz_scored_rows, aggregate_groups_v13,
    paired_spatial_bootstrap_10000, record_metrics_frac, write_json_checked,
)
from multisource_zoning.reference_distance import (
    BARRIER, CLASS_GROUPS, PENALTIES_M, RADIUS_M, STRAIGHT, build_line_indexes,
)

CITIES = {"Shenzhen": "深圳", "Changsha": "长沙", "Hangzhou": "杭州"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(stage1, registry):
    seal = read_json(stage1 / "seal_stage1.json")
    contract_path = stage1 / "study_contract.json"
    audit_path = stage1 / "opened_files_audit.json"
    require(sha256_file(contract_path) == seal["contract_sha256"], "Contract checksum mismatch")
    require(sha256_file(audit_path) == seal["audit_sha256"], "Access audit checksum mismatch")
    contract, access = read_json(contract_path), read_json(audit_path)
    for path, digest in contract["code_sha256"].items():
        require(sha256_file(ROOT / path) == digest, f"Stage-1 code or configuration changed: {path}")
    for path in access["opened_files"]:
        parts = Path(path.lower()).parts
        forbidden = ("gold" in parts or "verification" in parts or Path(path).suffix.lower() == ".geojson"
                     or any(s in path.lower() for s in ("source_labels", "官方学区范围", "小区_学校gold")))
        require(not forbidden, f"Scoring artifact opened in stage 1: {path}")
        if "outputs" in parts:
            require((ROOT / path).resolve().is_relative_to(stage1), f"Other experiment output opened: {path}")
    require([v["view_id"] for v in seal["views"]] == [c["view_id"] for c in registry["views"]], "View mismatch")
    raw, total_units = {}, 0
    for entry, cfg in zip(seal["views"], registry["views"], strict=True):
        view = cfg["view_id"]
        path = stage1 / "predictions" / f"predictions_{view}.json"
        require(stage1 / entry["pred_file"] == path and sha256_file(path) == entry["pred_sha256"], f"Prediction seal: {view}")
        for rel, digest in entry["public_inputs_sha256"].items():
            require(sha256_file(ROOT / rel) == digest, f"Public input changed: {rel}")
        doc = read_json(path)
        require(doc["arms"] == [STRAIGHT, BARRIER] and set(doc["fold_audits"]) == set(cfg["districts"]), f"Arms/folds: {view}")
        require(len(doc["rows"]) == entry["rows_count"] == cfg["expected_stage1_rows"], f"Target count: {view}")
        for d, audit in doc["fold_audits"].items():
            sources = set(cfg["districts"]) - {d}
            rels = {f"{cfg['source_supervision_dir']}/{s}.npz" for s in sources}
            observed = set(access["by_stage_view"][f"{view}/{d}"])
            require(audit["target"] == d and set(audit["sources"]) == sources, f"Training split: {d}")
            require(set(audit["opened_supervision"]) == {p for p in observed if "/source_supervision/" in p} == rels,
                    f"Observed source supervision: {d}")
            for s in sources:
                require(sha256_file(ROOT / cfg["source_supervision_dir"] / (s + ".npz")) == audit["source_supervision_sha256"][s],
                        f"Source supervision changed: {s}")
            require(all(a["policy_violations"] == a["empty_predictions"] == 0 for a in audit["arm_audits"].values()),
                    f"Invalid policy predictions: {d}")
            require(audit["queries"] == sum(r["district"] == d for r in doc["rows"]), f"District count: {d}")
            total_units += audit["g1_units"]
        for r in doc["rows"]:
            k = (cfg["city_name_zh"], r["district"], r["site_id"])
            require(k not in raw and set(r["predictions"]) == {STRAIGHT, BARRIER}, f"Unpaired site: {k}")
            raw[k] = r
    return raw, {"passed": True, "stage1_seal_sha256": sha256_file(stage1 / "seal_stage1.json"),
                 "raw_target_sites": len(raw), "districts": sum(len(c["districts"]) for c in registry["views"]),
                 "g1_units": total_units, "opened_files": len(access["opened_files"]), "sealed_utc": seal["sealed_utc"]}


def group_rows(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["city_tag"], r["district"], r["group"])].append(r)
    return groups


def exact_switch(recs):
    return tuple(all(set(r["predictions"][arm]) == set(r["gold"]) for r in recs) for arm in (STRAIGHT, BARRIER))


def nearest_moves_beyond_radius(row):
    nearest = row["retrieval"]["nearest"]
    return bool(nearest and nearest[0]["penalty_m"] > 0 and nearest[1]["straight_m"] > RADIUS_M)


def summarize(rows):
    if not rows:
        return None
    groups = group_rows(rows)
    switches = [exact_switch(recs) for recs in groups.values()]
    fits = {arm: aggregate_groups_v13(rows, arm) for arm in (STRAIGHT, BARRIER)}
    fixed = switches.count((False, True))
    broken = switches.count((True, False))
    radius_switches = [exact_switch(recs) for recs in groups.values() if any(nearest_moves_beyond_radius(r) for r in recs)]
    require(fixed - broken == fits[BARRIER]["exact_full_groups"] - fits[STRAIGHT]["exact_full_groups"], "Switch count mismatch")
    return {
        **fits, "paired": paired_spatial_bootstrap_10000(rows, BARRIER, STRAIGHT),
        "wrong_to_full": fixed, "full_to_wrong": broken,
        "changed_groups": sum(any(set(r["predictions"][STRAIGHT]) != set(r["predictions"][BARRIER]) for r in recs)
                              for recs in groups.values()),
        "top16_members_changed_groups": sum(any(r["retrieval"]["top16_changed"] for r in recs) for recs in groups.values()),
        "school_vote_changed_groups": sum(any(r["retrieval"]["vote_changed"] for r in recs) for recs in groups.values()),
        "nearest_moves_beyond_2km": {"groups": len(radius_switches), "wrong_to_full": radius_switches.count((False, True)),
                                     "full_to_wrong": radius_switches.count((True, False))},
    }


def load_names():
    with (ROOT / "data/tabular_catalog/sites.csv").open(encoding="utf-8-sig", newline="") as f:
        sites, groups = {}, defaultdict(list)
        for r in csv.DictReader(f):
            city_d = (r["city"], r["district"])
            sites[(*city_d, r["site_id"])] = r["name"]
            g = groups[(*city_d, r["group_id"])]
            if r["name"] not in g:
                g.append(r["name"])
    with (ROOT / "data/tabular_catalog/schools.csv").open(encoding="utf-8-sig", newline="") as f:
        schools = {(r["city"], r["district"], r["school_id"]): r["name"] for r in csv.DictReader(f)}
    city_school_names = defaultdict(set)
    for (city, _, school_id), name in schools.items():
        city_school_names[(city, school_id)].add(name)
    schools.update({(city, None, sid): next(iter(names)) for (city, sid), names in city_school_names.items() if len(names) == 1})
    return sites, groups, schools


def csv_rows(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def crossing_descriptions(keys, raw):
    """Replay each published nearest-reference link against the same public OSM lines."""
    descriptions = {}
    for en, cn in CITIES.items():
        city_keys = sorted(k for k in keys if k[0] == cn)
        if not city_keys:
            continue
        city_dir = ROOT / "data" / en.lower()
        with (city_dir / "raw/map/osm_lines.pkl").open("rb") as f:
            ways = pickle.load(f)
        trees = build_line_indexes(ways)
        desc = {"major": "主干路", "secondary": "次干路", "tertiary": "三级路", "rail": "铁路", "river": "水系"}
        way_labels = [[desc[cls] + "·" + str(w.get("name") or "未具名") for cls in classes for w in ways if w["cls"] == cls]
                      for classes in CLASS_GROUPS]
        for d in sorted({k[1] for k in city_keys}):
            with gzip.open(city_dir / "compiled_v13" / (d + "_pack.pkl.gz"), "rb") as f:
                pk = pickle.load(f)["u_hard_g1"]
            ref_xy = np.asarray(pk["unit_xy"], dtype=np.float64)
            for k in (k for k in city_keys if k[1] == d):
                query = np.asarray(pk["coords"][raw[k]["q"]], dtype=np.float64)
                for ref in raw[k]["retrieval"]["nearest"]:
                    key = (*k, ref["group"])
                    if key in descriptions:
                        continue
                    idx = np.flatnonzero(pk["unit_grp"] == ref["group"])
                    matches = [i for i in idx if abs(np.linalg.norm(ref_xy[i] - query) - ref["straight_m"]) < .00501]
                    require(len(matches) > 0, f"Unresolved reference position for {key}")
                    pos = ref_xy[matches[0]]
                    distance = np.linalg.norm(pos - query)
                    names, penalty = [], 0.
                    if 1e-6 < distance <= RADIUS_M:
                        segment = shapely.linestrings([query, pos])
                        for tree, labels, cost in zip(trees, way_labels, PENALTIES_M, strict=True):
                            hits = tree.query(segment, predicate="crosses")
                            if len(hits):
                                names.extend(sorted({labels[i] for i in hits}))
                                penalty += cost
                    require(penalty == ref["penalty_m"], f"Map crossing replay mismatch for {key}")
                    descriptions[key] = "、".join(names) or ("超过2公里计费范围" if distance > RADIUS_M else "无计费穿越")
    return descriptions


def write_changes(rows, out, raw):
    sites, group_names, schools = load_names()
    details = []
    changed = {g: recs for g, recs in group_rows(rows).items()
               if any(set(r["predictions"][STRAIGHT]) != set(r["predictions"][BARRIER]) for r in recs)}
    keys = {(CITIES[r["city_tag"]], r["district"], r.get("gid", r["site_id"])) for recs in changed.values() for r in recs}
    crossings = crossing_descriptions(keys, raw)
    for (city, d, group), recs in sorted(changed.items()):
        correct = exact_switch(recs)
        outcome = {(False, True): "改为全对", (True, False): "从全对改错"}.get(correct, "两边均未全对")
        city_d = CITIES[city], d
        j_delta = sum((record_metrics_frac(r["predictions"][BARRIER], r["gold"])[0]
                       - record_metrics_frac(r["predictions"][STRAIGHT], r["gold"])[0] for r in recs), Fraction()) / len(recs)

        def names(ids):
            return "、".join(schools.get((*city_d, sid), schools.get((city_d[0], None, sid), sid))
                            for sid in sorted(ids)) or "（空集）"

        for r in recs:
            k = (*city_d, r.get("gid", r["site_id"]))
            nearest = r["retrieval"]["nearest"]
            def ref_name(i):
                return "、".join(group_names.get((*city_d, nearest[i]["group"]), [nearest[i]["group"]])) if nearest else ""
            details.append({
                "城市": city_d[0], "区": d, "小区组ID": group, "小区名": sites[k], "评分记录ID": r["site_id"],
                "预测地点ID": k[-1], "政策直接可判": int(r["rule_known"]), "组结果": outcome,
                "组Jaccard变化_百分点": round(float(j_delta * 100), 4), "直线预测": names(r["predictions"][STRAIGHT]),
                "带阻隔预测": names(r["predictions"][BARRIER]), "官方学校": names(r["gold"]),
                "直线最近参照": ref_name(0), "带阻隔最近参照": ref_name(1),
                "直线最近参照_直线米": nearest[0]["straight_m"] if nearest else "",
                "直线最近参照_惩罚米": nearest[0]["penalty_m"] if nearest else "",
                "直线最近参照_穿越": crossings[(*k, nearest[0]["group"])] if nearest else "",
                "带阻隔最近参照_直线米": nearest[1]["straight_m"] if nearest else "",
                "带阻隔最近参照_惩罚米": nearest[1]["penalty_m"] if nearest else "",
                "带阻隔最近参照_穿越": crossings[(*k, nearest[1]["group"])] if nearest else "",
                "前16个参照成员改变": int(r["retrieval"]["top16_changed"]),
                "参照学校投票改变": int(r["retrieval"]["vote_changed"]),
                "直线原始学校ID": "|".join(sorted(raw[k]["predictions"][STRAIGHT])),
                "带阻隔原始学校ID": "|".join(sorted(raw[k]["predictions"][BARRIER])),
                "官方学校ID": "|".join(sorted(r["gold"])),
            })
    columns = list(details[0]) if details else ["城市", "区", "小区组ID", "小区名", "组结果", "直线预测", "带阻隔预测", "官方学校"]
    csv_rows(out / "小区变动明细.csv", columns, details)
    return details


def run(stage1, out):
    require(not out.is_relative_to(stage1) and not stage1.is_relative_to(out), "Scoring requires a separate output directory")
    registry = load_registry()
    raw, audit = verify(stage1, registry)
    print("Stage-1 SHA-256 and source reads verified. Opening scoring data.", flush=True)
    hz, hz_full = _load_hz_scored_rows(stage1, include_confidences=False)
    rows = [*_load_sz_scored_rows(stage1, include_confidences=False),
            *_load_cs_scored_rows(stage1, include_confidences=False), *hz]
    for r in [*rows, *hz_full]:
        k = CITIES[r["city_tag"]], r["district"], r.get("gid", r["site_id"])
        require(raw[k]["group"] == r["group"], f"Estate group mismatch: {k}")
        r["retrieval"] = raw[k]["retrieval"]
    for cfg in registry["views"]:
        sub = [r for r in rows if CITIES[r["city_tag"]] == cfg["city_name_zh"]]
        require(len(sub) == cfg["expected_scored_rows"] and len(group_rows(sub)) == cfg["expected_scored_groups"],
                f"Scored cohort mismatch: {cfg['city_key']}")
    require(len(group_rows([r for r in rows if not r["rule_known"]])) == 4542, "Unknown-policy cohort mismatch")
    scopes = {"全体": rows, **{cn: [r for r in rows if r["city_tag"] == en] for en, cn in CITIES.items()}}
    for cfg in registry["views"]:
        for d in cfg["districts"]:
            scopes[d] = [r for r in scopes[cfg["city_name_zh"]] if r["district"] == d]
    metrics = {k: {"all": summarize(rs), "unresolved": summarize([r for r in rs if not r["rule_known"]])}
               for k, rs in scopes.items()}
    ledger = {"audit": audit, "scopes": metrics,
              "true_multischool": summarize([r for r in rows if r["is_multi_gold"]]),
              "hangzhou_unfiltered_predictions": {a: aggregate_groups_v13(hz_full, a) for a in (STRAIGHT, BARRIER)}}
    out.mkdir(parents=True, exist_ok=True)
    write_json_checked(out / "paired_metrics.json", ledger, out)
    details = write_changes(rows, out, raw)
    require(len({(r["城市"], r["区"], r["小区组ID"]) for r in details}) == metrics["全体"]["all"]["changed_groups"],
            "Case list does not cover every changed group")
    write_report(out, metrics, audit, details)
    print(out / "参照距离对照报告.md", flush=True)


def write_report(out, metrics, audit, details):
    all_m = metrics["全体"]["all"]
    left, right, paired = all_m[STRAIGHT], all_m[BARRIER], all_m["paired"]
    low, high = paired["ci95_pp"]
    takeaway = ("区间包含零，现有数据不足以认定这种距离替换能稳定提高准确度。"
                if low <= 0 <= high else ("区间支持这套设置下的正向收益。" if low > 0 else "区间显示这套设置下的净退步。"))
    lines = [
        "# 直线距离和跨障碍距离选参照的对照实验",
        "",
        f"三城 {left['groups']:,} 个小区组的 Jaccard 从 {left['jaccard_pct']:.4f}% 变为 {right['jaccard_pct']:.4f}%，差 {paired['delta_jaccard_pp']:+.4f} 个百分点，95% 区间为 [{low:+.4f}, {high:+.4f}]。"
        f"{all_m['wrong_to_full']} 组由错变为全对，{all_m['full_to_wrong']} 组由全对变错。{takeaway}",
        "",
        "深圳、长沙、杭州各用三个区训练，轮流预测第四个区。每折只拟合一组三种子 XGBoost。两组共用逐小区逐学校分数、学校目录、政策约束和集合选校规则。解码器参数只用三个训练区的直线参照校准一次。",
        "",
        f"两组使用同一批由公开政策确定学校的小区，在 12 区共 {audit['g1_units']:,} 个分组参照单元。检索排除待预测小区自己的组。同一指数核为前 16 个参照加权投票，衰减尺度为 450 米，局部投票为 180 米。直线组按平面米制距离排序。阻隔组沿用项目的地图规则，仅对 2 公里内实际穿越的连线计费，主干路加 260 米、次干路加 120 米、三级路加 40 米、铁路或河流加 380 米。各类最多计一次，铁路和河流合为一类。",
        "",
        "实验单独测目标区解码时的参照检索。两组均采用硬政策 G1 参照和上述统一投票核，并关闭解码时的第二条参照注意力通道。XGBoost 的已编译地理特征和其他政策、空间证据在两组相同。参照票数可改变解码器实际考虑的学校组合。正式完整版采用其各自的参照与校准配置，分数在对应版本内比较。",
        "",
        f"共封存 {audit['raw_target_sites']:,} 个地点的两套预测，官方评分覆盖 {left['records']:,} 条记录。独立评分进程先校验输入、代码和预测的 SHA-256 以及每折的三个监督文件，再打开真值。两组各折均为零政策违规、零原始空预测。杭州主评测按官方地图覆盖的学校求交，再按楼栋记录聚合到小区组。",
        "",
        "## 配对结果",
        "",
        "J、P、R、Ex 分别为小区组等权的 Jaccard、精确率、召回率和完全匹配率，均以百分数计。组内先取记录平均。改对和改错按整组所有评分记录是否全部正确计数。区间为区内 1 公里空间分块、10,000 次配对重采样的 Jaccard 差值，单位为百分点。分区与子集结果用于描述差异。",
        "",
    ]
    for subset, heading in (("all", "全部有官方答案的小区"), ("unresolved", "政策无法直接确定学校的小区")):
        lines.extend([f"### {heading}", "", "| 范围 | 小区组 | 直线 J / P / R / Ex | 阻隔 J / P / R / Ex | ΔJ [95% 区间] | 改为全对 | 从全对改错 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for label, data in metrics.items():
            m = data[subset]
            if not m:
                continue
            L, R, b = m[STRAIGHT], m[BARRIER], m["paired"]
            vals = lambda x: " / ".join(f"{x[key]:.2f}" for key in ("jaccard_pct", "precision_pct", "recall_pct", "exact_pct"))
            low, high = b["ci95_pp"]
            lines.append(f"| {label} | {L['groups']:,} | {vals(L)} | {vals(R)} | {b['delta_jaccard_pp']:+.4f} [{low:+.4f}, {high:+.4f}] | {m['wrong_to_full']} | {m['full_to_wrong']} |")
        lines.append("")
    b = all_m["paired"]
    radius = all_m["nearest_moves_beyond_2km"]
    lines.extend(["## 哪些小区受影响", "",
                  f"全量评分中，{all_m['top16_members_changed_groups']:,} 个小区组的前 16 个参照成员发生变化，{all_m['school_vote_changed_groups']:,} 组的参照学校票数有变化，最终学校名单变化 {all_m['changed_groups']:,} 组。按 Jaccard，{b['improved_groups']} 组提高、{b['harmed_groups']} 组降低、{b['tied_groups']:,} 组持平。投票变化的判断容差为 0.000001。",
                  "",
                  f"由于只在 2 公里内加罚，较远的参照有时会排到穿越障碍的近参照之前。共有 {radius['groups']} 组的最近参照由受罚近点变为直线距离超过 2 公里的点，其中 {radius['wrong_to_full']} 组改为全对、{radius['full_to_wrong']} 组从全对改错。该计数按封存到厘米的距离复核。",
                  "",
                  "以下每类列出一条实际改变的记录，优先展示最近参照也改变的小区，其他按城市、区和组标识排序。明细含全部名单有变化的小区组及组内所有评分记录。",
                  "", "| 城市与区 | 小区 | 直线预测 | 阻隔预测 | 官方学校 | 组结果 |",
                  "|---|---|---|---|---|---|"])
    selected = []
    for status in ("改为全对", "从全对改错"):
        examples = [r for r in details if r["组结果"] == status and r["直线预测"] != r["带阻隔预测"]]
        if examples:
            x = min(examples, key=lambda r: r["直线最近参照"] == r["带阻隔最近参照"])
            selected.append(x)
            lines.append(f"| {x['城市']}{x['区']} | {x['小区名']} | {x['直线预测']} | {x['带阻隔预测']} | {x['官方学校']} | {status} |")
    for x in selected:
        if x["直线最近参照"] != x["带阻隔最近参照"]:
            lines.extend(["", f"**{x['小区名']}**按直线最近的参照为{x['直线最近参照']}，相距 {x['直线最近参照_直线米']:.0f} 米。"
                          f"地图连线的记录为「{x['直线最近参照_穿越']}」，合计加 {x['直线最近参照_惩罚米']:.0f} 米。"
                          f"改用阻隔距离后，排第一的参照为{x['带阻隔最近参照']}，直线 {x['带阻隔最近参照_直线米']:.0f} 米、加 {x['带阻隔最近参照_惩罚米']:.0f} 米。最终选校同时使用前 16 个参照的投票。"])
    lines.extend(["", "本实验使用已用于比较模型的十二区，属于同批数据上的受控消融。其他道路特征的总贡献以及在新地区的效果仍需单独验证。",
                  "", "[全部小区变动明细](小区变动明细.csv) · [完整指标、置信区间与计数](paired_metrics.json) · [盲态封存记录](../stage1_blind/seal_stage1.json)", ""])
    (out / "参照距离对照报告.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = ROOT / "outputs" / "reference_distance_xgb"
    parser.add_argument("--stage1", type=Path, default=default / "stage1_blind")
    parser.add_argument("--output", type=Path, default=default / "verification")
    args = parser.parse_args()
    run(args.stage1.resolve(), args.output.resolve())
