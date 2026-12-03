"""Stage-2 Independent Auditor & Full-Cohort (`7,559g`) Evaluator for Custom Set-Tree (`SA-SetTree`).

Audits Gate-A zero-leakage & zero-violation guarantees on `outputs/custom_tree_study_20261130/stage1_blind/`,
then computes exact `fractions.Fraction` metrics across all 14 arms on:
  - Full `7,559` residential groups (`7,675` records): SZ (`2,035g`), CS (`3,762g`), HZ (`1,762g`), Macro-3C, Pooled
  - Hard `4,542` `Rule-Unknown` subset (pooled + per-city SZ/CS/HZ breakdown!)
  - `10,000`-draw `1 km` spatial-block paired bootstrap 95% CIs
  - Selective Risk-Coverage (`AURC`) of `SA_SetTree_AutoRegime`, `SetTabM_AutoRegime`, and `Hybrid`.
"""
from __future__ import annotations

import datetime
from pathlib import Path
import sys
import time
from typing import Any

_SCRIPT_REPO = Path(__file__).resolve().parents[1]
_SRC_DIR = _SCRIPT_REPO / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.audit_guard import REPO_ROOT, read_json, sha256_file  # noqa: E402
from multisource_zoning.evaluator import (  # noqa: E402
    CS_DS,
    HZ_DS,
    SZ_DS,
    _load_cs_scored_rows,
    _load_hz_scored_rows,
    _load_sz_scored_rows,
    aggregate_groups_v13,
    compute_aurc,
    paired_spatial_bootstrap_10000,
    write_json_checked,
)

STUDY_ARMS = [
    "Hybrid_SetTabM_SASetTree_AutoRegime",
    "SA_SetTree_AutoRegime",
    "SA_SetTree_KnownRegime",
    "SetTabM_AutoRegime",
    "SetTabM_KnownRegime",
    "SetTree_S1_DualMonoODT",
    "SetTree_S1_CoupledNCSet",
    "SA_SetTree_Marginal",
    "Fair_CatBoost_AutoRegime",
    "Fair_XGBoost_AutoRegime",
    "Fair_LGBM_AutoRegime",
    "Fair_LambdaMART_AutoRegime",
    "B3_HistGBDT",
    "B0_PolicyOnly",
]


def audit_custom_tree_stage1(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
    seal_path = stage1_dir / "seal_stage1.json"
    audit_path = stage1_dir / "opened_files_audit.json"
    seal = read_json(seal_path)
    opened = read_json(audit_path)

    issues: list[str] = []
    if sha256_file(audit_path) != seal["opened_files_audit_sha256"]:
        issues.append("opened_files_audit.json SHA-256 mismatch")

    forbidden_tokens = ("/gold/", "\\gold\\", "polygons.json", "官方学区范围", "小区_学校gold", "complete_gold", ".geojson")
    for fp in opened["opened_files"]:
        low = fp.lower()
        if any(tok in low for tok in forbidden_tokens):
            issues.append(f"Forbidden path opened in Stage-1: {fp}")

    ckpts_verified = 0
    max_reload_err = 0.0
    for v in seal["views"]:
        pf = stage1_dir / v["pred_file"]
        if sha256_file(pf) != v["pred_sha256"]:
            issues.append(f"Prediction SHA-256 mismatch: {pf}")
        pdoc = read_json(pf)
        max_reload_err = max(max_reload_err, float(pdoc["max_reload_err"]))
        for d, fa in pdoc["fold_audits"].items():
            if not fa.get("zero_violations_all_14_arms", False):
                issues.append(f"Policy/empty violation in {v['view_id']}/{d}")
            ckpts_verified += len(fa["set_tabm_ckpt_sha256"])
        for row in pdoc["rows"]:
            for arm_k, p_set in row["predictions"].items():
                if not p_set:
                    issues.append(f"Empty prediction at {v['view_id']} {row['district']}/{row['site_id']} ({arm_k})")

    if ckpts_verified != 36:
        issues.append(f"Expected 36 verified Set-TabM checkpoints, got {ckpts_verified}")
    if max_reload_err > 0.0:
        issues.append(f"Non-zero Set-TabM reload error: {max_reload_err}")

    rep = {
        "schema": "custom_set_tree_gate_a_audit_v1",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(issues) == 0,
        "issues": issues,
        "stage1_seal_sha256": sha256_file(seal_path),
        "opened_files_checked": len(opened["opened_files"]),
        "checkpoints_verified": ckpts_verified,
        "max_reload_err": max_reload_err,
        "zero_policy_and_empty_violations": len(issues) == 0,
        "stage1_elapsed_sec": seal["elapsed_sec"],
    }
    write_json_checked(verif_dir / "gate_a_custom_tree_audit.json", rep, verif_dir)
    assert rep["passed"], f"Gate-A FAILED: {issues}"
    return rep


def _load_all_scored_rows(stage1_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    sz_rows = _load_sz_scored_rows(stage1_dir)
    cs_rows = _load_cs_scored_rows(stage1_dir)
    hz_rows, _ = _load_hz_scored_rows(stage1_dir)

    sz_map = {(str(r["district"]), str(r["site_id"])): r for r in read_json(stage1_dir / "predictions" / "predictions_shenzhen_pure_policy.json")["rows"]}
    cs_map = {(str(r["district"]), str(r["site_id"])): r for r in read_json(stage1_dir / "predictions" / "predictions_changsha_pure_policy.json")["rows"]}
    hz_map = {(str(r["district"]), str(r["site_id"])): r for r in read_json(stage1_dir / "predictions" / "predictions_hangzhou_pure_policy.json")["rows"]}

    for r in sz_rows:
        pr = sz_map[(r["district"], r["site_id"])]
        r["ej_conf_sa_tree"] = float(pr["ej_conf_sa_tree"])
        r["ej_conf_settabm"] = float(pr["ej_conf_settabm"])
        r["ej_conf_hybrid"] = float(pr["ej_conf_hybrid"])
    for r in cs_rows:
        pr = cs_map[(r["district"], r["site_id"])]
        r["ej_conf_sa_tree"] = float(pr["ej_conf_sa_tree"])
        r["ej_conf_settabm"] = float(pr["ej_conf_settabm"])
        r["ej_conf_hybrid"] = float(pr["ej_conf_hybrid"])
    for r in hz_rows:
        pr = hz_map[(r["district"], r["gid"])]
        r["ej_conf_sa_tree"] = float(pr["ej_conf_sa_tree"])
        r["ej_conf_settabm"] = float(pr["ej_conf_settabm"])
        r["ej_conf_hybrid"] = float(pr["ej_conf_hybrid"])

    return sz_rows, cs_rows, hz_rows


def main() -> None:
    t0 = time.monotonic()
    study_dir = REPO_ROOT / "outputs" / "custom_tree_study_20261130"
    stage1_dir = study_dir / "stage1_blind"
    verif_dir = study_dir / "verification"

    gate_a = audit_custom_tree_stage1(stage1_dir, verif_dir)
    sz_rows, cs_rows, hz_rows = _load_all_scored_rows(stage1_dir)
    pooled_rows = [*sz_rows, *cs_rows, *hz_rows]

    scopes = {"Shenzhen": sz_rows, "Changsha": cs_rows, "Hangzhou": hz_rows, "Pooled_7559g": pooled_rows}
    metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in scopes.items()}
    unk_scopes = {sk: [r for r in rl if not r["rule_known"]] for sk, rl in scopes.items()}
    unk_metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in unk_scopes.items()}

    macro_3c = {
        a: {
            "macro_jaccard_pct": round(sum(metrics[c][a]["jaccard_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
            "macro_exact_pct": round(sum(metrics[c][a]["exact_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
        }
        for a in STUDY_ARMS
    }

    by_district = {}
    for cname, ds_list, rlist in (("Shenzhen", SZ_DS, sz_rows), ("Changsha", CS_DS, cs_rows), ("Hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            sub = [r for r in rlist if r["district"] == d]
            by_district[f"{cname}::{d}"] = {a: aggregate_groups_v13(sub, a) for a in STUDY_ARMS}

    paired_boot: dict[str, Any] = {}
    for sk, rlist in scopes.items():
        paired_boot[sk] = {
            "SASetTree_vs_SetTabM": paired_spatial_bootstrap_10000(rlist, "SA_SetTree_AutoRegime", "SetTabM_AutoRegime"),
            "SASetTree_vs_FairCatBoost": paired_spatial_bootstrap_10000(rlist, "SA_SetTree_AutoRegime", "Fair_CatBoost_AutoRegime"),
            "SASetTree_vs_FairXGBoost": paired_spatial_bootstrap_10000(rlist, "SA_SetTree_AutoRegime", "Fair_XGBoost_AutoRegime"),
            "SASetTree_vs_FairLGBM": paired_spatial_bootstrap_10000(rlist, "SA_SetTree_AutoRegime", "Fair_LGBM_AutoRegime"),
            "SASetTree_vs_FairLambdaMART": paired_spatial_bootstrap_10000(rlist, "SA_SetTree_AutoRegime", "Fair_LambdaMART_AutoRegime"),
            "SASetTree_vs_S1_DualMonoODT": paired_spatial_bootstrap_10000(rlist, "SA_SetTree_AutoRegime", "SetTree_S1_DualMonoODT"),
            "SASetTree_vs_S1_CoupledNCSet": paired_spatial_bootstrap_10000(rlist, "SA_SetTree_AutoRegime", "SetTree_S1_CoupledNCSet"),
            "SASetTree_vs_Marginal": paired_spatial_bootstrap_10000(rlist, "SA_SetTree_AutoRegime", "SA_SetTree_Marginal"),
            "SASetTree_vs_B3_HistGBDT": paired_spatial_bootstrap_10000(rlist, "SA_SetTree_AutoRegime", "B3_HistGBDT"),
            "Hybrid_vs_SetTabM": paired_spatial_bootstrap_10000(rlist, "Hybrid_SetTabM_SASetTree_AutoRegime", "SetTabM_AutoRegime"),
            "Hybrid_vs_SASetTree": paired_spatial_bootstrap_10000(rlist, "Hybrid_SetTabM_SASetTree_AutoRegime", "SA_SetTree_AutoRegime"),
        }

    aurc = {
        "SA_SetTree_AutoRegime": compute_aurc(pooled_rows, "SA_SetTree_AutoRegime", "ej_conf_sa_tree"),
        "SetTabM_AutoRegime": compute_aurc(pooled_rows, "SetTabM_AutoRegime", "ej_conf_settabm"),
        "Hybrid_SetTabM_SASetTree_AutoRegime": compute_aurc(pooled_rows, "Hybrid_SetTabM_SASetTree_AutoRegime", "ej_conf_hybrid"),
    }

    ledger = {
        "schema": "custom_set_tree_7559g_master_ledger_v1",
        "scored_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_a": gate_a,
        "metrics_by_scope": metrics,
        "rule_unknown_subset": unk_metrics,
        "macro_3city": macro_3c,
        "by_district": by_district,
        "paired_bootstrap_10000": paired_boot,
        "selective_aurc_7559g": aurc,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json_checked(verif_dir / "custom_tree_7559g_ledger.json", ledger, verif_dir)

    unk_n = unk_metrics["Pooled_7559g"]["SA_SetTree_AutoRegime"]["groups"]
    md = [
        "# 自研魔改集合树（`SA-SetTree`）与满配名牌树 / `Set-TabM` 全量同口径盲测对比报告（`7,559` 组）",
        "",
        f"- **Gate-A 零泄漏审计**：`passed = {gate_a['passed']}`；Stage-1 读取 `{gate_a['opened_files_checked']}` 个文件（`0` 次访问 `data/gold/` 与外部目录）；全部 `14` 组模型在 `12` 个区实现 **`0` 政策违规、`0` 空集预测**。",
        f"- **评测规模**：全量 `7,559` 个小区组（深圳 `2,035g`、长沙 `3,762g`、杭州 `1,762g`），含 **`{unk_n:,}` 个政策未直接锁定的未知难例小区组**。",
        "",
        "## 一、全量 `7,559` 组与 `{0}` 组未知难例总榜".format(f"{unk_n:,}"),
        "",
        f"| 模型 / 消融 | 深圳 (2,035g) J% / Ex% | 长沙 (3,762g) J% / Ex% | 杭州 (1,762g) J% / Ex% | 三城宏平均 J% | 7,559g 全量 J% / Ex% | {unk_n:,}g 未知难例 J% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in STUDY_ARMS:
        sz, cs, hz = metrics["Shenzhen"][a], metrics["Changsha"][a], metrics["Hangzhou"][a]
        mc, pl, uk = macro_3c[a], metrics["Pooled_7559g"][a], unk_metrics["Pooled_7559g"][a]
        md.append(
            f"| `{a}` | {sz['jaccard_pct']:.2f} / {sz['exact_pct']:.2f} | "
            f"{cs['jaccard_pct']:.2f} / {cs['exact_pct']:.2f} | "
            f"{hz['jaccard_pct']:.2f} / {hz['exact_pct']:.2f} | "
            f"{mc['macro_jaccard_pct']:.2f} | **{pl['jaccard_pct']:.2f} / {pl['exact_pct']:.2f}** | **{uk['jaccard_pct']:.2f}%** |"
        )

    md.extend([
        "",
        "## 二、配对空间分块 Bootstrap 检验（10,000 次 1 km 分块重采样）",
        "",
        "| 对比项 | 7,559g ΔJ (pp) [95% CI] | 显著 | 深圳 ΔJ [95% CI] | 长沙 ΔJ [95% CI] | 杭州 ΔJ [95% CI] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for k_b in paired_boot["Pooled_7559g"]:
        bp = paired_boot["Pooled_7559g"][k_b]
        bsz = paired_boot["Shenzhen"][k_b]
        bcs = paired_boot["Changsha"][k_b]
        bhz = paired_boot["Hangzhou"][k_b]
        sig = "是" if bp["statistically_significant_95"] else "否"
        md.append(
            f"| `{k_b}` | `{bp['delta_jaccard_pp']:+.2f}` `[{bp['ci95_pp'][0]:+.2f}, {bp['ci95_pp'][1]:+.2f}]` | {sig} | "
            f"`{bsz['delta_jaccard_pp']:+.2f}` `[{bsz['ci95_pp'][0]:+.2f}, {bsz['ci95_pp'][1]:+.2f}]` | "
            f"`{bcs['delta_jaccard_pp']:+.2f}` `[{bcs['ci95_pp'][0]:+.2f}, {bcs['ci95_pp'][1]:+.2f}]` | "
            f"`{bhz['delta_jaccard_pp']:+.2f}` `[{bhz['ci95_pp'][0]:+.2f}, {bhz['ci95_pp'][1]:+.2f}]` |"
        )

    md.extend([
        "",
        f"- **选择性风险覆盖率 (`AURC` Jaccard Risk)**：`SA_SetTree_AutoRegime = {aurc['SA_SetTree_AutoRegime']['aurc_jaccard_risk_pct']:.2f}%`，"
        f"`SetTabM_AutoRegime = {aurc['SetTabM_AutoRegime']['aurc_jaccard_risk_pct']:.2f}%`，"
        f"`Hybrid = {aurc['Hybrid_SetTabM_SASetTree_AutoRegime']['aurc_jaccard_risk_pct']:.2f}%`。",
        "",
        "## 三、12 个行政区逐区 Jaccard% 明细",
        "",
        "| 城市::行政区 | 组数 | `Hybrid` | `SA_SetTree_Auto` | `SetTabM_Auto` | `Fair_CatBoost` | `Fair_XGBoost` | `Fair_LGBM` | `B3_HistGBDT` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dk, dv in by_district.items():
        md.append(
            f"| `{dk}` | {dv['SA_SetTree_AutoRegime']['groups']} | "
            f"{dv['Hybrid_SetTabM_SASetTree_AutoRegime']['jaccard_pct']:.2f} | "
            f"**{dv['SA_SetTree_AutoRegime']['jaccard_pct']:.2f}** | "
            f"{dv['SetTabM_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['Fair_CatBoost_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['Fair_XGBoost_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['Fair_LGBM_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['B3_HistGBDT']['jaccard_pct']:.2f} |"
        )

    (verif_dir / "魔改集合树实验报告.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n=== [Stage-2 CUSTOM SET-TREE 7,559g EVALUATION PASS] ===", flush=True)
    for a in STUDY_ARMS:
        pl = metrics["Pooled_7559g"][a]
        mc = macro_3c[a]
        sz = metrics["Shenzhen"][a]
        cs = metrics["Changsha"][a]
        hz = metrics["Hangzhou"][a]
        uk = unk_metrics["Pooled_7559g"][a]
        print(
            f"  {a:36s}: SZ={sz['jaccard_pct']:.2f}%/{sz['exact_pct']:.2f}% | "
            f"CS={cs['jaccard_pct']:.2f}%/{cs['exact_pct']:.2f}% | "
            f"HZ={hz['jaccard_pct']:.2f}%/{hz['exact_pct']:.2f}% | "
            f"Macro={mc['macro_jaccard_pct']:.2f}% | Pooled={pl['jaccard_pct']:.2f}%/{pl['exact_pct']:.2f}% | "
            f"Unk={uk['jaccard_pct']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
