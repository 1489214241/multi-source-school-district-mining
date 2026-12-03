"""Score the project's spatial ensemble and fixed-aggregation LightGBM on 7,559 groups.

1. Checks sealed prediction integrity, policy assertions and available access logs on both:
   - `outputs/degbest_study_20261130/stage1_blind/` (11 `DE-GBeST` & `GBeST_ICML21` arms)
   - `outputs/custom_tree_study_20261130/stage1_blind/` (verified off-the-shelf strong trees & `SA-SetTree`)
   and asserts bit-for-bit agreement on `SetTabM_AutoRegime` across both Stage-1 blind runs.
2. Evaluates exact `fractions.Fraction` metrics across all 18 arms on:
   - Full `7,559` residential groups (`7,675` records): SZ (`2,035g`), CS (`3,762g`), HZ (`1,762g`), Macro-3C, Pooled
   - Hard `4,542` `Rule-Unknown` subset (pooled + per-city SZ/CS/HZ breakdown)
   - `10,000`-draw `1 km` spatial-block paired bootstrap 95% CIs
   - Selective Risk-Coverage (`AURC`) of `DE_GBeST_AutoRegime`, `GBeST_ICML21_AutoRegime`, `SA_SetTree_AutoRegime`,
     `SetTabM_AutoRegime`, and `Hybrid_SetTabM_DEGBeST_AutoRegime`.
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

MASTER_ARMS = [
    "Hybrid_SetTabM_DEGBeST_AutoRegime",
    "DE_GBeST_AutoRegime",
    "DE_GBeST_KnownRegime",
    "DEGBeST_S1_DualSetAttn",
    "DEGBeST_S1_ObliviousOnly",
    "DEGBeST_S1_SketchOnly",
    "DEGBeST_S1_BaseDualGeom",
    "DE_GBeST_Marginal",
    "GBeST_ICML21_AutoRegime",
    "GBeST_ICML21_Marginal",
    "SA_SetTree_AutoRegime",
    "Fair_XGBoost_AutoRegime",
    "Fair_LambdaMART_AutoRegime",
    "Fair_LGBM_AutoRegime",
    "Fair_CatBoost_AutoRegime",
    "SetTabM_AutoRegime",
    "B3_HistGBDT",
    "B0_PolicyOnly",
]

MERGED_REF_ARMS = (
    "SA_SetTree_AutoRegime",
    "Fair_XGBoost_AutoRegime",
    "Fair_LambdaMART_AutoRegime",
    "Fair_LGBM_AutoRegime",
    "Fair_CatBoost_AutoRegime",
    "B3_HistGBDT",
    "B0_PolicyOnly",
)


def _audit_stage1_dir(stage1_dir: Path, flag_key: str) -> dict[str, Any]:
    seal_path = stage1_dir / "seal_stage1.json"
    audit_path = stage1_dir / "opened_files_audit.json"
    seal = read_json(seal_path)
    opened = read_json(audit_path)

    issues: list[str] = []
    if sha256_file(audit_path) != seal["opened_files_audit_sha256"]:
        issues.append(f"[{stage1_dir.name}] opened_files_audit.json SHA-256 mismatch")

    forbidden_tokens = (
        "/gold/",
        "\\gold\\",
        "polygons.json",
        "官方学区范围",
        "小区_学校gold",
        "complete_gold",
        ".geojson",
    )
    for fp in opened["opened_files"]:
        low = str(fp).lower()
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
            if not fa.get(flag_key, False):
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

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "seal_sha256": sha256_file(seal_path),
        "opened_files_checked": len(opened["opened_files"]),
        "checkpoints_verified": ckpts_verified,
        "max_reload_err": max_reload_err,
        "elapsed_sec": seal["elapsed_sec"],
    }


def audit_degbest_and_ref_stage1(deg_s1_dir: Path, ref_s1_dir: Path, verif_dir: Path) -> dict[str, Any]:
    deg_aud = _audit_stage1_dir(deg_s1_dir, "zero_violations_all_arms")
    ref_aud = _audit_stage1_dir(ref_s1_dir, "zero_violations_all_14_arms")
    issues = [*deg_aud["issues"], *ref_aud["issues"]]

    # Verify exact row-by-row SetTabM_AutoRegime identity between both Stage-1 blind runs
    for vid in ("shenzhen_pure_policy", "changsha_pure_policy", "hangzhou_pure_policy"):
        d_rows = read_json(deg_s1_dir / "predictions" / f"predictions_{vid}.json")["rows"]
        r_rows = read_json(ref_s1_dir / "predictions" / f"predictions_{vid}.json")["rows"]
        if len(d_rows) != len(r_rows):
            issues.append(f"Row count mismatch on {vid}: {len(d_rows)} vs {len(r_rows)}")
            continue
        for dr, rr in zip(d_rows, r_rows):
            if (dr["district"], dr["site_id"]) != (rr["district"], rr["site_id"]):
                issues.append(f"Row key mismatch on {vid}: {dr['district']}/{dr['site_id']}")
                break
            if dr["predictions"]["SetTabM_AutoRegime"] != rr["predictions"]["SetTabM_AutoRegime"]:
                issues.append(f"SetTabM_AutoRegime mismatch on {vid} {dr['district']}/{dr['site_id']}")
                break

    rep = {
        "schema": "degbest_gate_a_audit_v1",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(issues) == 0,
        "issues": issues,
        "degbest_stage1": deg_aud,
        "reference_stage1": ref_aud,
        "settabm_exact_identity_verified": len(issues) == 0,
        "zero_policy_and_empty_violations": len(issues) == 0,
    }
    write_json_checked(verif_dir / "gate_a_degbest_audit.json", rep, verif_dir)
    assert rep["passed"], f"Gate-A FAILED: {issues}"
    return rep


def _load_and_merge_scored_rows(deg_s1_dir: Path, ref_s1_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    sz_rows = _load_sz_scored_rows(deg_s1_dir)
    cs_rows = _load_cs_scored_rows(deg_s1_dir)
    hz_rows, _ = _load_hz_scored_rows(deg_s1_dir)

    ref_sz_scored = {(str(r["district"]), str(r["site_id"])): r for r in _load_sz_scored_rows(ref_s1_dir)}
    ref_cs_scored = {(str(r["district"]), str(r["site_id"])): r for r in _load_cs_scored_rows(ref_s1_dir)}
    ref_hz_scored = {(str(r["district"]), str(r["site_id"])): r for r in _load_hz_scored_rows(ref_s1_dir)[0]}

    def _idx_rows(s1_dir: Path, vid: str) -> dict[tuple[str, str], dict[str, Any]]:
        rows = read_json(s1_dir / "predictions" / f"predictions_{vid}.json")["rows"]
        return {(str(r["district"]), str(r["site_id"])): r for r in rows}

    deg_sz = _idx_rows(deg_s1_dir, "shenzhen_pure_policy")
    deg_cs = _idx_rows(deg_s1_dir, "changsha_pure_policy")
    deg_hz = _idx_rows(deg_s1_dir, "hangzhou_pure_policy")

    ref_sz_raw = _idx_rows(ref_s1_dir, "shenzhen_pure_policy")
    ref_cs_raw = _idx_rows(ref_s1_dir, "changsha_pure_policy")
    ref_hz_raw = _idx_rows(ref_s1_dir, "hangzhou_pure_policy")

    for rlist, d_map, r_scored_map, r_raw_map, d_key in (
        (sz_rows, deg_sz, ref_sz_scored, ref_sz_raw, "site_id"),
        (cs_rows, deg_cs, ref_cs_scored, ref_cs_raw, "site_id"),
        (hz_rows, deg_hz, ref_hz_scored, ref_hz_raw, "gid"),
    ):
        for r in rlist:
            k_raw = (str(r["district"]), str(r[d_key]))
            k_sc = (str(r["district"]), str(r["site_id"]))
            dr = d_map[k_raw]
            rr_sc = r_scored_map[k_sc]
            rr_raw = r_raw_map[k_raw]
            for arm_k in MERGED_REF_ARMS:
                r["predictions"][arm_k] = rr_sc["predictions"][arm_k]
            r["ej_conf_degbest"] = float(dr["ej_conf_degbest"])
            r["ej_conf_gbest_icml21"] = float(dr["ej_conf_gbest_icml21"])
            r["ej_conf_settabm"] = float(dr["ej_conf_settabm"])
            r["ej_conf_hybrid"] = float(dr["ej_conf_hybrid"])
            r["ej_conf_sa_tree"] = float(rr_raw["ej_conf_sa_tree"])

    return sz_rows, cs_rows, hz_rows


def main() -> None:
    t0 = time.monotonic()
    study_dir = REPO_ROOT / "outputs" / "degbest_study_20261130"
    deg_s1_dir = study_dir / "stage1_blind"
    ref_s1_dir = REPO_ROOT / "outputs" / "custom_tree_study_20261130" / "stage1_blind"
    verif_dir = study_dir / "verification"

    gate_a = audit_degbest_and_ref_stage1(deg_s1_dir, ref_s1_dir, verif_dir)
    sz_rows, cs_rows, hz_rows = _load_and_merge_scored_rows(deg_s1_dir, ref_s1_dir)
    pooled_rows = [*sz_rows, *cs_rows, *hz_rows]

    scopes = {"Shenzhen": sz_rows, "Changsha": cs_rows, "Hangzhou": hz_rows, "Pooled_7559g": pooled_rows}
    metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in MASTER_ARMS} for sk, rl in scopes.items()}
    unk_scopes = {sk: [r for r in rl if not r["rule_known"]] for sk, rl in scopes.items()}
    unk_metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in MASTER_ARMS} for sk, rl in unk_scopes.items()}

    macro_3c = {
        a: {
            "macro_jaccard_pct": round(sum(metrics[c][a]["jaccard_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
            "macro_exact_pct": round(sum(metrics[c][a]["exact_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
        }
        for a in MASTER_ARMS
    }

    by_district = {}
    for cname, ds_list, rlist in (("Shenzhen", SZ_DS, sz_rows), ("Changsha", CS_DS, cs_rows), ("Hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            sub = [r for r in rlist if r["district"] == d]
            by_district[f"{cname}::{d}"] = {a: aggregate_groups_v13(sub, a) for a in MASTER_ARMS}

    paired_boot: dict[str, Any] = {}
    for sk, rlist in scopes.items():
        paired_boot[sk] = {
            "DEGBeST_vs_GBeST_ICML21_Auto": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "GBeST_ICML21_AutoRegime"),
            "DEGBeST_vs_GBeST_ICML21_Marg": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "GBeST_ICML21_Marginal"),
            "DEGBeST_vs_SetTabM": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "SetTabM_AutoRegime"),
            "DEGBeST_vs_FairCatBoost": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "Fair_CatBoost_AutoRegime"),
            "DEGBeST_vs_FairLGBM": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "Fair_LGBM_AutoRegime"),
            "DEGBeST_vs_FairLambdaMART": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "Fair_LambdaMART_AutoRegime"),
            "DEGBeST_vs_FairXGBoost": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "Fair_XGBoost_AutoRegime"),
            "DEGBeST_vs_SASetTree": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "SA_SetTree_AutoRegime"),
            "DEGBeST_vs_Abl_NoDualSetAttn": paired_spatial_bootstrap_10000(rlist, "DEGBeST_S1_DualSetAttn", "DEGBeST_S1_BaseDualGeom"),
            "DEGBeST_vs_Abl_NoStage2Arena": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "DEGBeST_S1_DualSetAttn"),
            "DEGBeST_vs_Abl_ObliviousOnly": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "DEGBeST_S1_ObliviousOnly"),
            "DEGBeST_vs_Abl_SketchOnly": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "DEGBeST_S1_SketchOnly"),
            "DEGBeST_vs_Abl_Marginal": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "DE_GBeST_Marginal"),
            "DEGBeST_vs_B3_HistGBDT": paired_spatial_bootstrap_10000(rlist, "DE_GBeST_AutoRegime", "B3_HistGBDT"),
            "Hybrid_vs_SetTabM": paired_spatial_bootstrap_10000(rlist, "Hybrid_SetTabM_DEGBeST_AutoRegime", "SetTabM_AutoRegime"),
            "Hybrid_vs_DEGBeST": paired_spatial_bootstrap_10000(rlist, "Hybrid_SetTabM_DEGBeST_AutoRegime", "DE_GBeST_AutoRegime"),
        }

    aurc = {
        "DE_GBeST_AutoRegime": compute_aurc(pooled_rows, "DE_GBeST_AutoRegime", "ej_conf_degbest"),
        "GBeST_ICML21_AutoRegime": compute_aurc(pooled_rows, "GBeST_ICML21_AutoRegime", "ej_conf_gbest_icml21"),
        "SA_SetTree_AutoRegime": compute_aurc(pooled_rows, "SA_SetTree_AutoRegime", "ej_conf_sa_tree"),
        "SetTabM_AutoRegime": compute_aurc(pooled_rows, "SetTabM_AutoRegime", "ej_conf_settabm"),
        "Hybrid_SetTabM_DEGBeST_AutoRegime": compute_aurc(pooled_rows, "Hybrid_SetTabM_DEGBeST_AutoRegime", "ej_conf_hybrid"),
    }

    ledger = {
        "schema": "degbest_7559g_master_ledger_v1",
        "scored_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "related_ccfa_paper": "Hirsch & Gilad-Bachrach, Trees with Attention for Set Prediction Tasks, ICML 2021, PMLR 139:4250-4261",
        "baseline_identity": "GBeST_ICML21 is a legacy ID for fixed aggregation + LightGBM. DE uses conventional boosters and spatial features.",
        "access_log_scope": "Access logs cover the sealing process. Prior Shenzhen reads from the resumed run are not reconstructed.",
        "gate_a": gate_a,
        "metrics_by_scope": metrics,
        "rule_unknown_subset": unk_metrics,
        "macro_3city": macro_3c,
        "by_district": by_district,
        "paired_bootstrap_10000": paired_boot,
        "selective_aurc_7559g": aurc,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json_checked(verif_dir / "degbest_7559g_ledger.json", ledger, verif_dir)

    unk_n = unk_metrics["Pooled_7559g"]["DE_GBeST_AutoRegime"]["groups"]
    md = [
        "# 空间特征树集成与固定集合统计基线的同城留一区对照（7,559 组）",
        "",
        "表内沿用封存模型标识。GBeST_ICML21 对应先计算固定集合统计量再训练 LightGBM 的本地基线，DE_GBeST 对应项目的空间特征树集成。两者的差值衡量这两套实现。ICML 作者代码会在树节点使用依赖前序分裂的子集。[原论文](https://proceedings.mlr.press/v139/hirsch21a.html)",
        "",
        f"本轮核查通过，校验 36 份 Set-TabM 权重，十二个区的已记录预测均通过政策和非空检查。封存进程访问日志记载 {gate_a['degbest_stage1']['opened_files_checked']} 个文件。深圳复用中断前的预测，因此此日志只覆盖续跑进程。十二区已经用于多轮开发比较。",
        f"- **评测规模**：深圳、长沙、杭州 `12` 个行政区全量 **`7,559` 个小区组**（`7,675` 条记录），含 **`{unk_n:,}` 个政策未直接点名的疑难未知小区组**。",
        "",
        f"## 一、全量 `7,559` 组与 `{unk_n:,}` 组未知难例总榜",
        "",
        f"| 模型 / 消融 | 深圳 (2,035g) J% / Ex% | 长沙 (3,762g) J% / Ex% | 杭州 (1,762g) J% / Ex% | 三城宏平均 J% | 7,559g 全量 J% / Ex% | {unk_n:,}g 未知难例 J% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in MASTER_ARMS:
        sz, cs, hz = metrics["Shenzhen"][a], metrics["Changsha"][a], metrics["Hangzhou"][a]
        mc, pl, uk = macro_3c[a], metrics["Pooled_7559g"][a], unk_metrics["Pooled_7559g"][a]
        md.append(
            f"| `{a}` | {sz['jaccard_pct']:.2f} / {sz['exact_pct']:.2f} | "
            f"{cs['jaccard_pct']:.2f} / {cs['exact_pct']:.2f} | "
            f"{hz['jaccard_pct']:.2f} / {hz['exact_pct']:.2f} | "
            f"{mc['macro_jaccard_pct']:.2f} | **{pl['jaccard_pct']:.2f} / {pl['exact_pct']:.2f}** | **{uk['jaccard_pct']:.2f}%** |"
        )

    md.extend(
        [
            "",
            "## 二、配对空间分块 Bootstrap 显著性检验（10,000 次 1 km 空间分块重采样）",
            "",
            "旧标识 DEGBeST_vs_Abl_NoDualSetAttn 实际比较第一阶段的 DualSetAttn 与 BaseDualGeom 两个版本。",
            "",
            "| 对比项 | 7,559g ΔJ (pp) [95% CI] | 95% 显著 | 深圳 ΔJ [95% CI] | 长沙 ΔJ [95% CI] | 杭州 ΔJ [95% CI] |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k_b, bp in paired_boot["Pooled_7559g"].items():
        bsz = paired_boot["Shenzhen"][k_b]
        bcs = paired_boot["Changsha"][k_b]
        bhz = paired_boot["Hangzhou"][k_b]
        sig = "是" if bp["statistically_significant_95"] else "否"
        md.append(
            f"| `{k_b}` | `{bp['delta_jaccard_pp']:+.2f}` `[{bp['ci95_pp'][0]:+.2f}, {bp['ci95_pp'][1]:+.2f}]` | **{sig}** | "
            f"`{bsz['delta_jaccard_pp']:+.2f}` `[{bsz['ci95_pp'][0]:+.2f}, {bsz['ci95_pp'][1]:+.2f}]` | "
            f"`{bcs['delta_jaccard_pp']:+.2f}` `[{bcs['ci95_pp'][0]:+.2f}, {bcs['ci95_pp'][1]:+.2f}]` | "
            f"`{bhz['delta_jaccard_pp']:+.2f}` `[{bhz['ci95_pp'][0]:+.2f}, {bhz['ci95_pp'][1]:+.2f}]` |"
        )

    md.extend(
        [
            "",
            "## 三、选择性风险覆盖率（`AURC` Jaccard Risk，越低越稳）",
            "",
            f"- `DE_GBeST_AutoRegime`：**`{aurc['DE_GBeST_AutoRegime']['aurc_jaccard_risk_pct']:.2f}%`**",
            f"- `Hybrid_SetTabM_DEGBeST_AutoRegime`：`{aurc['Hybrid_SetTabM_DEGBeST_AutoRegime']['aurc_jaccard_risk_pct']:.2f}%`",
            f"- `SA_SetTree_AutoRegime`：`{aurc['SA_SetTree_AutoRegime']['aurc_jaccard_risk_pct']:.2f}%`",
            f"- `SetTabM_AutoRegime`：`{aurc['SetTabM_AutoRegime']['aurc_jaccard_risk_pct']:.2f}%`",
            f"- `GBeST_ICML21_AutoRegime`：`{aurc['GBeST_ICML21_AutoRegime']['aurc_jaccard_risk_pct']:.2f}%`",
            "",
            "## 四、12 个行政区逐区 Jaccard% 明细",
            "",
            "| 城市::行政区 | 组数 | `DE_GBeST_Auto` | `GBeST_ICML21_Auto` | `SA_SetTree` | `Fair_XGBoost` | `Fair_CatBoost` | `SetTabM_Auto` | `Hybrid_DEGBeST` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for dk, dv in by_district.items():
        md.append(
            f"| `{dk}` | {dv['DE_GBeST_AutoRegime']['groups']} | "
            f"**{dv['DE_GBeST_AutoRegime']['jaccard_pct']:.2f}** | "
            f"{dv['GBeST_ICML21_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['SA_SetTree_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['Fair_XGBoost_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['Fair_CatBoost_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['SetTabM_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['Hybrid_SetTabM_DEGBeST_AutoRegime']['jaccard_pct']:.2f} |"
        )

    (verif_dir / "CCF_A集合树DE_GBeST实验报告.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n=== [Stage-2 DE-GBeST 7,559g MASTER EVALUATION PASS] ===", flush=True)
    for a in MASTER_ARMS:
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
