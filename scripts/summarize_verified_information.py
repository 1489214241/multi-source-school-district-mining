"""Assemble the completed road trial and source-access audit for review."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/verified_information_20261201"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = OUT / "source_audit"
    coverage = read(source / "source_coverage.json")
    ledger = read(OUT / "road_verification/ledger.json")
    contract = read(OUT / "road_stage1/contract.json")
    overlap = read(source / "prior_relation_overlap.json")
    for files in (read(OUT / "road_stage1/seal.json")["files"],):
        for rel,digest in files.items():
            assert sha(OUT / "road_stage1" / rel) == digest
    access = [*read(source / "bulk_source_fetch.json"), *read(source / "repeat_and_followup_fetch.json"), *read(source / "extra_sources_fetch.json")]
    unavailable = [x for x in access if x.get("status") != 200]
    new_facts = [r for name in ("gongshu_property_joined.json", "jinbei_explicit_membership_joined.json", "fuyang_membership_joined.json") for r in read(source / name)]
    followup = read(source / "wuliu_2025_followup.json")
    assert followup["status"]==200 and sha(source / "wuliu_2025_hzzx.html")==followup["sha256"]
    assert "临安区五柳社区筑境花园小区" in (source / "wuliu_2025_hzzx.txt").read_text(encoding="utf8")
    summary = {"schema":"verified_information_delivery_v1", "created_utc":datetime.now(timezone.utc).isoformat(),
        "road_trial": {"metrics":ledger["metrics"], "paired":{k:v["all"] for k,v in ledger["paired"].items()},
            "audit":ledger["audit"], "scope":contract["changed_inputs"], "map_records":contract["map_records"],
            "map_class_counts":contract["map_class_counts"], "missing_map_attributes":contract["map_attribute_present"],
            "status":"completed_development_comparison_only"},
        "public_sources":coverage,
        "matched_geographic_facts":len(new_facts), "matched_unique_sites":len({(r["district"],r["site_id"]) for r in new_facts}),
        "community_relations_already_in_prior_scoped_trial":sum(r["seen_in_prior_scoped_trial"] for r in overlap),
        "fuyang_repeat":read(source / "fuyang_repeat.json"),
        "membership_date_followup":{"site":"筑境花园", "community":"五柳社区", "newer_source_date":"2025-05-27",
            "url":followup["url"],"sha256":followup["sha256"],"limitation":"Corroborates 2025 relation, not continuity through 2026"},
        "failed_direct_acquisition_attempts":unavailable,
        "not_claimed":["New public-source geographic facts improved prediction: they were audited, not used in this road trial", "Future endpoint availability", "Community or street membership alone proves school enrollment", "Independent replication or stable cross-city gain"],
        "reproduction_commands":["python -B -X utf8 scripts/audit_verified_public_information.py",
            "python -B -X utf8 scripts/run_road_channel_trial.py --out outputs/verified_information_20261201/road_reproduction",
            "python -B -X utf8 scripts/run_road_channel_stage2.py --stage1 outputs/verified_information_20261201/road_reproduction --out outputs/verified_information_20261201/road_reproduction_verification"],
        "script_hashes":{p:sha(ROOT/p) for p in ["scripts/audit_verified_public_information.py","scripts/run_road_channel_trial.py","scripts/run_road_channel_stage2.py","scripts/summarize_verified_information.py","tests/test_road_channel_trial.py"]}}
    write(OUT / "verified_summary.json", summary)
    metrics = ledger["metrics"]
    labels={"Baseline":"原模型","RoadChannel":"真实道路通道","ShuffledRoadChannel":"打乱道路对应关系"}
    comparison=[(a,ledger["paired"][f"{a}_vs_Baseline"]["all"]) for a in list(labels)[1:]]
    extent=max(.5,math.ceil(max(abs(v) for _,p in comparison for v in [p["delta_jaccard_pp"],*p["ci95_pp"]])*2)/2)
    # Plot starts after the row labels; the range spans both confidence limits.
    def pos2(v):return 410+float(v)/extent*170
    items=[]
    for i,(arm,p) in enumerate(comparison):
        y=34+i*49;lo,hi=p["ci95_pp"]
        items.append(f'<g><title>{html.escape(labels[arm])}：{p["delta_jaccard_pp"]:+.4f}；95% 区间 [{lo:+.4f}, {hi:+.4f}]</title><text x="4" y="{y+5}" font-size="14">{html.escape(labels[arm])}</text><line x1="{pos2(lo):.2f}" x2="{pos2(hi):.2f}" y1="{y}" y2="{y}" stroke="var(--chart-{i+1})" stroke-width="4"/><circle cx="{pos2(p["delta_jaccard_pp"]):.2f}" cy="{y}" r="6" fill="var(--chart-{i+1})"/></g>')
    table=''.join(f'<tr><td>{labels[a]}</td><td>{m["jaccard_pct"]:.4f}%</td><td>{m["exact_pct"]:.4f}%</td></tr>' for a,m in metrics.items())
    actual=ledger["paired"]["RoadChannel_vs_Baseline"]["all"]
    text=f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><style>
    body{{margin:0;color:var(--foreground);font-family:var(--font-sans);font-size:14px;line-height:1.6}}h3{{font-size:16px;margin:3px 0 8px}}p{{margin:8px 0;color:var(--muted-foreground)}}svg{{width:100%;height:150px;fill:var(--foreground)}}table{{width:100%;border-collapse:collapse;font-size:13px}}td,th{{border-bottom:1px solid var(--border);padding:7px 5px;text-align:right;font-variant-numeric:tabular-nums}}td:first-child,th:first-child{{text-align:left}}.stats{{display:flex;flex-wrap:wrap;gap:12px;margin:10px 0}}.stats span{{background:var(--card);border-radius:var(--radius);padding:8px 12px}}@media(max-width:450px){{svg{{height:135px}}td,th{{font-size:12px}}}}
    </style></head><body><h3>补入道路通道后的实测结果</h3><p>杭州 4 区留一区 · {metrics['Baseline']['groups']} 组 / {metrics['Baseline']['records']} 条记录 · 开发对照</p>
    <table><thead><tr><th>同一主模型</th><th>Jaccard</th><th>完全匹配</th></tr></thead><tbody>{table}</tbody></table>
    <p>相对原模型的 Jaccard 差值（百分点）；横线为 95% 空间分块区间。</p>
    <svg viewBox="0 0 640 140" role="img" aria-label="真实道路和打乱道路相对基线的准确率变化及置信区间"><line x1="410" x2="410" y1="12" y2="105" stroke="var(--border)" stroke-dasharray="4 3"/>{''.join(items)}<text x="240" y="130" text-anchor="middle" font-size="12">−{extent:g}</text><text x="410" y="130" text-anchor="middle" font-size="12">0</text><text x="580" y="130" text-anchor="middle" font-size="12">+{extent:g}</text></svg>
    <div class="stats"><span>真实道路改善：{actual['improved_groups']} 组</span><span>真实道路下降：{actual['harmed_groups']} 组</span></div>
    <p>仅补入小区到学校的道路跨线特征；参照输入、原解码参数固定。道路几何缺少桥隧层级属性，本结果不代表完整通行阻隔模型。新增公开归属资料尚未参与此次预测。</p></body></html>'''
    (OUT / "verified_result.html").write_text(text,encoding="utf8")
    write(source / "audit_seal.json",{"sealed_utc":datetime.now(timezone.utc).isoformat(),
        "files":{p.relative_to(source).as_posix():sha(p) for p in sorted(source.rglob('*')) if p.is_file() and p.name!='audit_seal.json'}})
    print(json.dumps({"summary":str(OUT/'verified_summary.json'),"chart":str(OUT/'verified_result.html'),"matched_sites":summary['matched_unique_sites'],"road_comparison":actual},ensure_ascii=False))


if __name__ == "__main__":
    main()
