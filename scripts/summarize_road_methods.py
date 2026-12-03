"""Consolidate every road development round, including unsuccessful controls."""
from pathlib import Path
from datetime import datetime,timezone
import html
import json
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from multisource_zoning.audit_guard import read_json,sha256_file
from multisource_zoning.evaluator import _load_hz_scored_rows,paired_spatial_bootstrap_10000


def main():
    out=ROOT/'outputs/road_method_summary_20261201'; out.mkdir(exist_ok=True)
    folders={'graph':'road_evidence_20261201','features':'road_feature_20261201','chain':'road_chain_20261201',
             'calibrated':'road_calibrated_20261201','controls':'road_final_controls_20261201','geometry':'road_geometry_ablation_20261201','sa':'sa_road_20261201'}
    ledgers={k:read_json(ROOT/'outputs'/v/'verification/ledger.json') for k,v in folders.items()}
    selected=[('原 SA-SetTree','features','Baseline'),('仅道路图修正','graph','GraphResidual'),
              ('道路参照特征 + 树模型','features','RoadTree'),('同模型去掉道路','features','NoRoadTree'),
              ('道路模型重新校准','calibrated','RoadCalibrated'),('同模型、同校准，去掉道路','calibrated','NoRoadCalibrated'),('政策道路链，权重4','chain','Chain4'),
              ('道路模型 + 政策道路链4','calibrated','RoadChain4'),('道路模型 + 政策道路链8','calibrated','RoadChain8'),('完整 SA + 道路特征','sa','SARoad'),
              ('完整 SA，无道路对照','sa','SANoRoad'),('完整 SA + 道路 + 政策道路链4','sa','SARoadChain4')]
    results=[]
    for label,source,arm in selected:
        l=ledgers[source]; base=l['metrics']['Baseline']; met=l['metrics'][arm]
        cmp=l['paired'].get(f'{arm}_vs_Baseline',{}).get('all')
        results.append({'label':label,'source':source,'arm':arm,'metrics':met,'comparison':cmp,
                        'districts':{d:m[arm] for d,m in l['districts'].items()},'full_scope':l['full_scope_metrics'][arm]})
    scoring={k:_load_hz_scored_rows(ROOT/'outputs'/folders[k]/'stage1',include_confidences=False)[0] for k in ('features','calibrated','controls','geometry','sa')}
    matched={}
    pairs={'features':[('RoadTree','NoRoadTree')],
           'calibrated':[('RoadCalibrated','NoRoadCalibrated'),('RoadChain4','RoadCalibrated'),('RoadChain8','RoadCalibrated')],
           'controls':[('Chain4',f'Chain4Shuffle{i}') for i in (1,2,3)]+[(f'RoadTreeSeed{i}',f'NoRoadTreeSeed{i}') for i in (1,2,3)],
           'geometry':[('Chain4','BlanketSchoolPenalty4'),('Chain4','NegativeOnly4')],
           'sa':[('SARoad','SANoRoad'),('SARoadChain4','SANoRoadChain4'),('SARoadChain4','SARoad')]}
    for src,ps in pairs.items():
        for a,b in ps: matched[f'{src}/{a}_vs_{b}']=paired_spatial_bootstrap_10000(scoring[src],a,b)
    # Keep full raw school names in examples: scoped scoring can display [] for
    # a real prediction of a school outside the official evaluation school set.
    chain_raw=read_json(ROOT/'outputs'/folders['chain']/'stage1/predictions/predictions_hangzhou_pure_policy.json')['rows']
    raw={(r['district'],r['site_id']):r for r in chain_raw}
    names={r['school_id']:r['school_name'] for d in (ROOT/'data/hangzhou/raw').iterdir() if (d/'schools.json').exists() for r in read_json(d/'schools.json')}
    cases=[]
    for r in read_json(ROOT/'outputs'/folders['chain']/'verification/changed_cases.json'):
        if r['jaccard']['Chain4']>r['jaccard']['Baseline']:
            p=raw[r['district'],r['gid']]
            cases.append({'district':r['district'],'site_id':r['gid'],'name':r['name'],
                          'before':[names.get(s,s) for s in p['predictions']['Baseline']],
                          'after':[names.get(s,s) for s in p['predictions']['Chain4']], 'gold':r['gold_names']})
    road_cases=read_json(out/'road_case_evidence.json')
    summary={'generated_utc':datetime.now(timezone.utc).isoformat(),'cohort':{'city':'Hangzhou','groups':1762,'records':1776,'public_predictions':3765},
             'protocol':'same-city leave-one-district-out; source-only fitting; development comparison on already inspected target districts',
             'results':results,'matched_comparisons':matched,'cases':cases,'learned_road_cases':road_cases,
             'recommended_development_candidate':{'source':'calibrated','arm':'RoadChain8','chain_weight':8,
                 'selection':'Chosen after inspecting development results of the fixed1/2/4/8 grid; shared setting for all districts, not independent confirmation or a change to the formal benchmark protocol'},
             'all_experiments':{k:ledgers[k]['metrics'] for k in folders},
             'source_selection_failures':{'graph_and_feature_mix':'source-selected mixes did not preserve raw learned-model gains',
                                         'policy_chain':'all source-selected weights were zero; fixed weights1/2/4/8 are separately reported development arms'},
             'geometry_confound':'All Chain4 gains come from negative evidence. Blanket penalties for the same schools reach 79.7389%, with19 improved and2 harmed groups. The official cohort lacks positive zones for the two reconstructed Linan schools; current metrics cannot isolate detailed boundary geometry from a school-identity penalty. Do not claim the chain as an independently validated geometry contribution.',
             'scope_note':'Primary metrics retain the original official school scope; full-school predictions and scores are also preserved',
             'artifacts':{k:{'ledger':str(ROOT/'outputs'/v/'verification/ledger.json'),'sha256':sha256_file(ROOT/'outputs'/v/'verification/ledger.json')} for k,v in folders.items()}}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    esc=html.escape
    def row(r):
        m=r['metrics']; c=r['comparison']; delta=m['jaccard_pct']-ledgers['chain']['metrics']['Baseline']['jaccard_pct']
        return f"<tr><td>{esc(r['label'])}</td><td>{m['jaccard_pct']:.2f}</td><td>{delta:+.2f}</td><td>{m['precision_pct']:.2f}</td><td>{m['recall_pct']:.2f}</td><td>{m['exact_pct']:.2f}</td><td>{str(c['improved_groups'])+' / '+str(c['harmed_groups']) if c else '—'}</td></tr>"
    rows=''.join(row(r) for r in results)
    chart=[]
    chart_max=max(83,1+int(max(r['metrics']['jaccard_pct'] for r in results)))
    chart_arms={'Baseline','NoRoadCalibrated','RoadCalibrated','Chain4','RoadChain8','SARoad','SARoadChain4'}
    for i,r in enumerate(r for r in results if r['arm'] in chart_arms):
        value=r['metrics']['jaccard_pct']; y=10+i*33; width=max(0,(value-70)/(chart_max-70)*330)
        chart.append(f'<text x="0" y="{y+15}" font-size="12">{esc(r["label"])}</text><rect x="290" y="{y}" width="{width:.1f}" height="22" rx="3" fill="var(--chart-{1+i%5})"/><text x="{min(660,295+width):.1f}" y="{y+16}" font-size="13">{value:.2f}%</text>')
    controls=ledgers['controls']['metrics']
    checks=''.join(f'<tr><td>{label}</td><td>{controls[arm]["jaccard_pct"]:.2f}%</td></tr>' for label,arm in [('原方法','Baseline'),('真实道路链','Chain4'),('边界内缩30米','Chain4Inset30'),('边界外扩30米','Chain4Outset30'),('随机学校绑定1','Chain4Shuffle1'),('随机学校绑定2','Chain4Shuffle2'),('随机学校绑定3','Chain4Shuffle3')])
    example=''.join(f'<tr><td>{esc(c["name"])}</td><td>{esc("、".join(c["before"]))}</td><td>{esc("、".join(c["after"]))}</td></tr>' for c in cases if c['name'] in ['小西门','钱王财富中心','御城熙园'])
    learned_example=''.join(f'<tr><td>{esc(c["name"])}</td><td>{esc("、".join(c["predictions"]["Baseline"]))}</td><td>{esc("、".join(c["predictions"]["RoadTree"]))}</td></tr>' for c in road_cases)
    details=''.join(f'<details><summary>{esc(k)}：全部实验臂</summary><pre>{esc(json.dumps(v["metrics"],ensure_ascii=False,indent=2))}</pre></details>' for k,v in ledgers.items())
    district_rows=''.join(f'<tr><td>{esc(d)}（{m["Baseline"]["groups"]}组）</td><td>{m["Baseline"]["jaccard_pct"]:.2f}</td><td>{m["NoRoadCalibrated"]["jaccard_pct"]:.2f}</td><td>{m["RoadCalibrated"]["jaccard_pct"]:.2f}</td><td>{m["RoadChain8"]["jaccard_pct"]:.2f}</td></tr>' for d,m in ledgers['calibrated']['districts'].items())
    content=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>道路方法实测结果</title>
<style>:root{{font-family:var(--font-sans),"Microsoft YaHei",sans-serif;color:var(--foreground)}}body{{margin:0}}h3{{font-size:16px;margin:18px 0 10px}}p{{line-height:1.65}}.muted{{color:var(--muted-foreground)}}svg{{width:100%;height:265px;fill:var(--foreground)}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{padding:8px 6px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}pre{{white-space:pre-wrap;font-size:11px}}details{{margin:10px 0}}.note{{padding:14px;background:var(--secondary);border-radius:var(--radius)}}code{{font-family:var(--font-mono);font-size:11px}}@media(max-width:500px){{svg{{height:220px}}}}</style>
<p class="muted">杭州 · 1,762 个小区组 / 1,776 条记录 · 同城留一区开发对照</p>
<svg viewBox="0 0 720 265" role="img" aria-label="各道路方法的Jaccard比较，柱形从70%起">{''.join(chart)}<text x="290" y="257" font-size="11">柱形起点70%，共同横轴范围70%–{chart_max}%</text></svg>
<div class="scroll"><table><thead><tr><th>方法</th><th>Jaccard%</th><th>Δ百分点</th><th>Precision%</th><th>Recall%</th><th>Exact%</th><th>改善/下降组</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="muted">推荐开发候选的总体ΔJ为+1.5891个百分点；10,000次、1公里空间分块Bootstrap的95%区间为[-1.5330,+4.2815]，包含零。当前四区平均都提高，尚未完成独立确认。</p>
<h3>两种道路用法</h3><p>道路参照特征：计算小区到政策已知小区、校址的逐路跨越代价和图上距离，再让模型学习候选学校之间的相对优势。政策道路链：按政策中道路出现的顺序连接真实道路，保留阶梯状边界，并对界外候选学校降分。</p>
<h3>当前开发候选的逐区对照</h3><div class="scroll"><table><thead><tr><th>地区与分母</th><th>原基线J%</th><th>新树无道路</th><th>道路特征树</th><th>道路特征树+道路链8</th></tr></thead><tbody>{district_rows}</tbody></table></div>
<h3>道路链的边界扰动与打乱对照</h3><table><thead><tr><th>同一批样本、相同权重4</th><th>Jaccard</th></tr></thead><tbody>{checks}</tbody></table>
<h3>道路参照训练的真实改正案例，三个种子一致</h3><div class="scroll"><table><thead><tr><th>小区</th><th>原预测与无道路模型</th><th>道路模型，与Gold一致</th></tr></thead><tbody>{learned_example}</tbody></table></div>
<details><summary>政策道路链的改正案例</summary><div class="scroll"><table><thead><tr><th>小区</th><th>原预测</th><th>道路链后，与Gold一致</th></tr></thead><tbody>{example}</tbody></table></div></details>
<p class="note">这是反复探索后的开发结果。各折训练和校准均不读取目标区标签；在查看预先设置的权重1、2、4、8的开发结果后，推荐统一权重8的候选，不能当作新的独立盲测。完整源区选权重版本与失败结果均已保存。主要分数沿用原官方学校范围，完整学校范围结果保存在summary.json。</p>
<details><summary>道路链归因的补充检查</summary><p>本轮道路链增益全部来自界外排除。对同一批学校不看空间位置统一降权，分数为79.74%，改善19组、下降2组；真实道路链为79.51%，改善13组、下降0组。当前临安Gold没有衣锦、石镜两校范围内的正例，因而不能用这一批成绩单独证明精细道路边界优于学校级降权。道路链暂作为实用候选，学习型道路特征的匹配消融单独报告。</p></details>
<details><summary>运行与证据位置</summary><pre>python -B -X utf8 scripts/run_road_feature_trial.py --out outputs/road_feature_reproduction/stage1
python -B -X utf8 scripts/run_road_chain_trial.py --out outputs/road_chain_reproduction/stage1
python -B -X utf8 scripts/run_sa_road_trial.py --out outputs/sa_road_reproduction/stage1
python -B -X utf8 scripts/evaluate_road_evidence.py --stage1 outputs/sa_road_reproduction/stage1 --out outputs/sa_road_reproduction/verification

以上命令复用仓库中冻结的公共道路几何与原模型缓存。重新采集道路或政策后必须重新构建几何与输入，不能直接复用旧缓存。</pre></details>{details}</html>'''
    (out/'road_method_report.html').write_text(content,encoding='utf8')
    card_rows=[]
    for i,(label,arm) in enumerate([('原 SA-SetTree','Baseline'),('新树模型：无道路对照','NoRoadCalibrated'),('新树模型：道路特征','RoadCalibrated'),('道路特征＋政策道路链','RoadChain8')]):
        value=ledgers['calibrated']['metrics'][arm]['jaccard_pct']
        card_rows.append(f'<div class="barrow"><span>{label}</span><div class="track"><div style="width:{(value-70)/13*100:.2f}%;background:var(--chart-{i+1})"></div></div><b>{value:.2f}%</b></div>')
    card_districts=''.join(f'<tr><td>{esc(d)}</td><td>{m["Baseline"]["groups"]}</td><td>{m["Baseline"]["jaccard_pct"]:.2f}%</td><td>{m["RoadChain8"]["jaccard_pct"]:.2f}%</td><td>+{m["RoadChain8"]["jaccard_pct"]-m["Baseline"]["jaccard_pct"]:.2f}</td></tr>' for d,m in ledgers['calibrated']['districts'].items())
    card=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>:root{{font-family:var(--font-sans),"Microsoft YaHei",sans-serif;color:var(--foreground)}}body{{margin:0}}p{{font-size:13px;line-height:1.65}}.muted{{color:var(--muted-foreground)}}.barrow{{display:grid;grid-template-columns:minmax(130px,1.2fr) 2fr 66px;gap:10px;align-items:center;min-height:34px;font-size:12px}}.track{{height:17px;background:var(--secondary);border-radius:3px}}.track div{{height:17px;border-radius:3px}}b{{text-align:right}}table{{width:100%;border-collapse:collapse;font-size:12px;margin-top:15px}}td,th{{padding:8px 5px;text-align:right;border-bottom:1px solid var(--border)}}td:first-child,th:first-child{{text-align:left}}small{{font-size:11px}}@media(max-width:450px){{.barrow{{grid-template-columns:130px 1fr 58px;gap:7px}}}}</style><p><b>杭州1,762组：Jaccard从78.77%提高到80.36%</b></p>{''.join(card_rows)}<small class="muted">柱形共同范围70%–83%；道路特征消融采用相同的新模型和校准流程。</small><table><thead><tr><th>区</th><th>组数</th><th>原基线</th><th>组合候选</th><th>Δ百分点</th></tr></thead><tbody>{card_districts}</tbody></table><p>同模型去掉道路后为78.04%；道路特征版为79.97%。三个种子分别比各自无道路版本高1.84、1.79、2.01个百分点。</p><p class="muted">开发结果：组合候选在预设的1/2/4/8权重中选8。总体ΔJ的95%空间分块区间为[-1.53,+4.28]，尚未独立确认。政策道路链的学校降权混杂检查见完整报告。</p></html>'''
    (out/'road_result_card.html').write_text(card,encoding='utf8')
    print(json.dumps({'summary':str(out/'summary.json'),'report':str(out/'road_method_report.html'),'matched':matched},ensure_ascii=False),flush=True)


if __name__=='__main__': main()
