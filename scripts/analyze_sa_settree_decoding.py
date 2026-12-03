"""Paired, evaluation-only comparison of the sealed SA-SetTree decoders."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from multisource_zoning.evaluator import (  # noqa: E402
    _load_cs_scored_rows, _load_hz_scored_rows, _load_sz_scored_rows,
    aggregate_groups_v13, record_metrics_frac,
)

STUDY = ROOT / "outputs/custom_tree_study_20261130"
STAGE = STUDY / "stage1_blind"
OUT = STUDY / "verification"
BASE, FULL = "SA_SetTree_Marginal", "SA_SetTree_AutoRegime"
CITIES = {"Shenzhen": "深圳", "Changsha": "长沙", "Hangzhou": "杭州"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def catalog(filename, key):
    with (ROOT / "data/tabular_catalog" / filename).open(encoding="utf-8-sig", newline="") as f:
        return {(r["district"], r[key]): r["name"] for r in csv.DictReader(f)}


def tabulate(headers, items):
    head = "".join(f"<th>{escape(str(k))}</th>" for k in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in items)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def analyze():
    for view in load_json(STAGE / "seal_stage1.json")["views"]:
        assert hashlib.sha256((STAGE / view["pred_file"]).read_bytes()).hexdigest() == view["pred_sha256"]
    hz, hz_raw = _load_hz_scored_rows(STAGE, include_confidences=False)
    raw_hz = {(r["district"], r["site_id"]): r["predictions"] for r in hz_raw}
    rows = [*_load_sz_scored_rows(STAGE, include_confidences=False),
            *_load_cs_scored_rows(STAGE, include_confidences=False), *hz]
    ledger = load_json(OUT / "custom_tree_7559g_ledger.json")
    sites = catalog("sites.csv", "site_id")
    schools = catalog("schools.csv", "school_id")
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["city_tag"], r["district"], r["group"]].append(r)
    assert (len(rows), len(grouped)) == (7675, 7559)
    scope_lines, district_lines, group_lines, cases = [], [], [], []
    counts = defaultdict(Counter)
    examples = defaultdict(list)
    transitions = Counter()
    for (city, district, group), members in sorted(grouped.items()):
        delta = Fraction()
        before_whole = after_whole = True
        changed = changed_raw = False
        records = []
        for r in members:
            a, b = (set(r["predictions"][arm]) for arm in (BASE, FULL))
            truth = set(r["gold"])
            raw = raw_hz[district, r["site_id"]] if city == "Hangzhou" else r["predictions"]
            ra, rb = (set(raw[key]) for key in (BASE, FULL))
            before_whole &= a == truth
            after_whole &= b == truth
            changed |= a != b
            changed_raw |= ra != rb
            ja, jb = (record_metrics_frac(p, truth)[0] for p in (a,b))
            delta += jb-ja
            missing = len(truth-a)-len(truth-b)
            extra = len(a-truth)-len(b-truth)
            for s in ("全体", city, district, "规则已知" if r["rule_known"] else "规则未知"):
                c = counts[s]
                c["漏选_阈值"] += len(truth-a)
                c["漏选_完整"] += len(truth-b)
                c["多选_阈值"] += len(a-truth)
                c["多选_完整"] += len(b-truth)
                c["记录减少漏选"] += missing > 0
                c["记录增加漏选"] += missing < 0
                c["记录减少多选"] += extra > 0
                c["记录增加多选"] += extra < 0
                c["记录变化"] += a != b
            site = r.get("gid", r["site_id"])
            name = sites[district, site]
            def names(ids):
                return "、".join(schools[district,i] for i in sorted(ids)) or "∅"
            tags = [label for yes,label in [(missing>0,"少漏选"),(missing<0,"多漏选"),(extra>0,"少多选"),(extra<0,"多选增加")] if yes]
            if a!=b and not tags:
                tags.append("换校但错数相同")
            if a!=b:
                transitions[len(truth)==1,a==truth,b==truth] += 1
            if ra!=rb or a!=b:
                records.append([CITIES[city],district,name,group,site,r["site_id"],"已知" if r["rule_known"] else "未知",
                    "改善" if jb>ja else "退步" if jb<ja else "持平","、".join(tags) or "仅范围外变化",
                    names(a),names(b),names(truth),names(ra),names(rb),str(ja),str(jb),
                    names((b-a)&truth),names((a-b)-truth),names((a-b)&truth),names((b-a)-truth)])
            if a!=b and len(members)==1 and max(len(a),len(b),len(truth))<=4 and ra==a and rb==b:
                kind = ("补对" if b==truth and a<b else "删对" if b==truth and b<a else
                        "换对" if b==truth else "漏掉" if a==truth and b<a else
                        "多报" if a==truth and a<b else "换错" if a==truth else "")
                if kind:
                    examples[city,kind].append((len(name),name,names(a),names(b),names(truth),district))
        direction = "改善" if delta>0 else "退步" if delta<0 else "持平"
        for s in ("全体",city,district):
            c=counts[s]
            c[direction]+=1
            c["变化组"]+=changed
            c["仅范围外变化组"]+=changed_raw and not changed
            c["转为全对"]+=after_whole and not before_whole
            c["失去全对"]+=before_whole and not after_whole
        for rec in records:
            cases.append([*rec,direction])
    for s in ["全体",*CITIES,"规则已知","规则未知",*sorted({r["district"] for r in rows})]:
        if s=="全体": sub=rows
        elif s in CITIES: sub=[r for r in rows if r["city_tag"]==s]
        elif s in ("规则未知","规则已知"): sub=[r for r in rows if r["rule_known"]==(s=="规则已知")]
        else: sub=[r for r in rows if r["district"]==s]
        left,right=(aggregate_groups_v13(sub,k) for k in (BASE,FULL))
        if s=="全体" or s in CITIES:
            sk="Pooled_7559g" if s=="全体" else s
            assert all(ledger["metrics_by_scope"][sk][arm]==m for arm,m in [(BASE,left),(FULL,right)])
            ci=ledger["paired_bootstrap_10000"][sk]["SASetTree_vs_Marginal"]
            assert [counts[s][key] for key in ("改善","退步","持平")]==[ci[key] for key in ("improved_groups","harmed_groups","tied_groups")]
        diffs=[right[k]-left[k] for k in ("jaccard_pct","exact_pct","precision_pct","recall_pct")]
        name=CITIES.get(s,s)
        line=[name,left["groups"],*[f"{left[k]:.2f} → {right[k]:.2f}" for k in ("jaccard_pct","exact_pct","precision_pct","recall_pct")],f"{diffs[0]:+.2f}"]
        if s in {"全体",*CITIES,"规则已知","规则未知"}: scope_lines.append(line)
        else: district_lines.append(line)
        if s not in ("规则未知","规则已知"):
            c=counts[s]
            group_lines.append([name,*[c[k] for k in ("变化组","改善","退步","持平","转为全对","失去全对","漏选_阈值","漏选_完整","多选_阈值","多选_完整")]])
    print("SCOPES",scope_lines)
    print("GROUPS",group_lines)
    print("COUNTS",{s:dict(counts[s]) for s in ["全体","规则已知","规则未知",*CITIES]})
    print("EXAMPLES",{str(k):min(v) for k,v in examples.items()})
    print("CHANGED RECORDS BY SINGLE / BEFORE EXACT / AFTER EXACT",transitions)
    return scope_lines,district_lines,group_lines,cases


def main():
    scopes,districts,groups,cases=analyze()
    headers=["范围","小区组","Jaccard %","名单全对率 %","Precision %","Recall %","ΔJ 百分点"]
    case_headers=["城市","区","小区名称","小区组","代表点","评分记录","政策","记录 J","错误变化","阈值名单（评分范围）","完整名单（评分范围）","官方名单","阈值原始输出","完整原始输出","阈值 J","完整 J","补对学校","删掉错选","误删正确学校","新增错选","组均 J 变化"]
    dest=OUT/"阈值与完整选校逐小区对照.html"
    doc="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SA-SetTree 阈值与完整集合选校对照</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#192f38;margin:auto;padding:24px;max-width:1350px}h1{font-size:25px}h2{font-size:20px}table{border-collapse:collapse;font-size:14px}th,td{padding:6px 10px;border:1px solid #d4dee2;text-align:left}th{background:#ecf3f6}section{overflow:auto;margin-bottom:20px}#cases{max-height:70vh}#cases th{position:sticky;top:0}#cases td{min-width:68px}input,select{font:inherit;padding:4px;margin:4px}label{display:inline-block}small{color:#465b65}</style>
<h1>SA-SetTree 同分数对照 · 阈值与完整集合选校</h1><p>所有箭头均为阈值 → 完整。两边共用封存的骨干分数与政策硬约束。完整流程另使用政策参照和集合选校，差值衡量整个后续流程。在深圳、长沙、杭州轮流留出一个区，按原评测程序对齐 7,675 条记录、7,559 个组；同组内先求均值，再按组等权。</p>"""
    doc+="<h2>整体、各城与政策分组</h2><section>"+tabulate(headers,scopes)+"</section>"
    doc+="<p>整体 Jaccard 配对差的 1 公里空间分块 95% 区间为 −0.28 至 +0.71 个百分点（原台账，10,000 次重采样）。政策分组先按记录筛选，再在各子集内按组平均。同一小区组可能包含两类记录。</p>"
    doc+="<details><summary>展开 12 个区的指标</summary><section>"+tabulate(headers,districts)+"</section></details>"
    doc+="<h2>哪些地方得益，哪些地方退步</h2><p>变化组只统计评分范围内有名单变化的组。改善、退步、持平按组均 Jaccard 判断，持平含名单未变的组。转为／失去全对指组内所有评分记录均正确的状态发生变化。漏选、多选列累计的是逐记录的学校项数。</p><section>"+tabulate(["范围","变化组","改善组","退步组","持平组","转为全对组","失去全对组","阈值漏选","完整漏选","阈值多选","完整多选"],groups)+"</section>"
    doc+="<h2>逐小区变动清单</h2><p>可搜索学校、小区名或错误类型。杭州仅在官方图已覆盖的学校范围内评分；∅ 表示评分范围内没有学校。原始名单列保留完整输出。多代表点或多楼栋可对应同一小区组。按真值看，新增的正确学校是补对，删除的错误学校是删对。表中显示的是变动结果，不能单凭名单确定某条政策或某个参数导致了变动。</p>"
    doc+='<label>搜索 <input id="query" type="search"></label><label>组均 J <select id="direction"><option>全部</option><option>改善</option><option>退步</option><option>持平</option></select></label> <output id="num"></output>'
    doc+='<section id="cases">'+tabulate(case_headers,cases)+'</section>'
    doc+="""<script>const rows=[...document.querySelectorAll('#cases tbody tr')],q=document.querySelector('#query'),d=document.querySelector('#direction');function filter(){let n=0;for(const row of rows){const show=row.textContent.includes(q.value.trim())&&(d.value==='全部'||row.lastElementChild.textContent===d.value);row.hidden=!show;if(show)n++;}document.querySelector('#num').textContent=n+' 条变动记录';}q.oninput=d.onchange=filter;filter();</script></html>"""
    dest.write_text(doc,encoding="utf-8")
    print(dest)


if __name__=="__main__":
    main()
