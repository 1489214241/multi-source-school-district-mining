"""Stage-2 Independent Auditor & Full-Cohort (`7,559g`) Evaluator for `geo_network_zoning`.

Verifies Gate-A anti-leakage, per-fold source supervision isolation, cryptographic SHA-256 seals,
and zero policy/empty violations on `outputs/geo_network_study_20261201/stage1_blind/`, then evaluates:
  1. Full `7,559` residential groups (`7,675` records): Shenzhen (`2,035g`), Changsha (`3,762g`),
     Hangzhou (`1,762g`), 3-City Macro Average, and Pooled `7,559g`.
  2. Policy-unlocked `4,542` `Rule-Unknown` residential groups (Pooled + Shenzhen/Changsha/Hangzhou).
  3. All 12 individual districts.
  4. `10,000`-draw `1 km` spatial-block paired bootstrap 95% CIs against BOTH matched No-Road (`Plain`)
     controls AND sealed historical baselines (`SA_SetTree_AutoRegime`, `Fair_XGBoost_AutoRegime`,
     `Hybrid_SetTabM_SASetTree_AutoRegime`, `SetTabM_AutoRegime`, `Committee3_Base`).
  5. Selective Risk-Coverage (`AURC` Jaccard Risk).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multisource_zoning.audit_guard import load_registry, read_json, sha256_file  # noqa: E402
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

DEFAULT_STUDY_DIR = ROOT / "outputs" / "geo_network_study_20261201"

STUDY_ARMS = [
    "Hybrid_SetTabM_GeoTopo_AutoRegime",
    "Hybrid_SetTabM_GeoTopo_FixedDec",
    "Hybrid_SetTabM_Plain_AutoRegime",
    "Hybrid_SetTabM_SASetTree_AutoRegime",
    "Committee3_GeoTopo",
    "Committee3_Plain",
    "Committee3_Base",
    "SASetTree_GeoTopo_AutoRegime",
    "SASetTree_GeoTopo_FixedDec",
    "SASetTree_Plain_AutoRegime",
    "SA_SetTree_AutoRegime",
    "SASetTree_S1_GeoTopo_FixedDec",
    "SASetTree_S1_Plain_FixedDec",
    "XGB_GeoTopo_AutoRegime",
    "XGB_GeoTopo_FixedDec",
    "XGB_Plain_AutoRegime",
    "Fair_XGBoost_AutoRegime",
    "SetTabM_AutoRegime",
    "B0_PolicyOnly",
]

BOOTSTRAP_PAIRS = [
    # 1. Primary Road vs Matched Equal-Width No-Road Controls (Pure Geographic Input Effect!)
    ("SASetTree_GeoTopo_vs_Plain", "SASetTree_GeoTopo_AutoRegime", "SASetTree_Plain_AutoRegime"),
    ("SASetTree_GeoTopo_FixedDec_vs_Plain", "SASetTree_GeoTopo_FixedDec", "SASetTree_Plain_AutoRegime"),
    ("SASetTree_S1_GeoTopo_vs_S1_Plain", "SASetTree_S1_GeoTopo_FixedDec", "SASetTree_S1_Plain_FixedDec"),
    ("Hybrid_GeoTopo_vs_Hybrid_Plain", "Hybrid_SetTabM_GeoTopo_AutoRegime", "Hybrid_SetTabM_Plain_AutoRegime"),
    ("Hybrid_GeoTopo_FixedDec_vs_Plain", "Hybrid_SetTabM_GeoTopo_FixedDec", "Hybrid_SetTabM_Plain_AutoRegime"),
    ("XGB_GeoTopo_vs_XGB_Plain", "XGB_GeoTopo_AutoRegime", "XGB_Plain_AutoRegime"),
    ("XGB_GeoTopo_FixedDec_vs_Plain", "XGB_GeoTopo_FixedDec", "XGB_Plain_AutoRegime"),
    ("Committee3_GeoTopo_vs_Plain", "Committee3_GeoTopo", "Committee3_Plain"),
    # 2. End-to-End Gains vs Original Sealed Baselines
    ("SASetTree_GeoTopo_vs_OrigSASetTree", "SASetTree_GeoTopo_AutoRegime", "SA_SetTree_AutoRegime"),
    ("Hybrid_GeoTopo_vs_OrigHybrid", "Hybrid_SetTabM_GeoTopo_AutoRegime", "Hybrid_SetTabM_SASetTree_AutoRegime"),
    ("Hybrid_GeoTopo_vs_OrigSASetTree", "Hybrid_SetTabM_GeoTopo_AutoRegime", "SA_SetTree_AutoRegime"),
    ("Hybrid_GeoTopo_vs_SetTabM", "Hybrid_SetTabM_GeoTopo_AutoRegime", "SetTabM_AutoRegime"),
    ("XGB_GeoTopo_vs_OrigFairXGB", "XGB_GeoTopo_AutoRegime", "Fair_XGBoost_AutoRegime"),
    ("Committee3_GeoTopo_vs_OrigCommittee3", "Committee3_GeoTopo", "Committee3_Base"),
    ("Committee3_GeoTopo_vs_OrigSASetTree", "Committee3_GeoTopo", "SA_SetTree_AutoRegime"),
    # 3. Stage-2 Neighbor Consensus Effect (`qu_sep_csr` + Arena14)
    ("SASetTree_S2_vs_S1_GeoTopo", "SASetTree_GeoTopo_FixedDec", "SASetTree_S1_GeoTopo_FixedDec"),
]


def audit_geo_network_stage1(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
    seal_path = stage1_dir / "seal_stage1.json"
    contract_path = stage1_dir / "contract.json"
    audit_path = stage1_dir / "opened_files_audit.json"

    seal = read_json(seal_path)
    contract = read_json(contract_path)
    opened = read_json(audit_path)
    registry = load_registry()

    issues: list[str] = []
    if sha256_file(contract_path) != seal["contract_sha256"]:
        issues.append("contract.json SHA-256 mismatch")
    if sha256_file(audit_path) != seal["opened_files_audit_sha256"]:
        issues.append("opened_files_audit.json SHA-256 mismatch")

    forbidden_tokens = (
        "/gold/", "\\gold\\", "/verification/", "\\verification\\",
        "polygons.json", "官方学区范围", "小区_学校gold", "complete_gold", ".geojson", "labels.csv",
    )
    for fp in opened["opened_files"]:
        low = fp.lower()
        if any(tok in low for tok in forbidden_tokens):
            issues.append(f"Forbidden path opened in Stage-1: {fp}")

    ckpts_verified = 0
    max_reload_err = 0.0
    reg_views = {v["view_id"]: v for v in registry["views"]}

    for v in seal["views"]:
        vid = v["view_id"]
        pf = stage1_dir / v["pred_file"]
        if sha256_file(pf) != v["pred_sha256"]:
            issues.append(f"Prediction SHA-256 mismatch: {pf}")
        pdoc = read_json(pf)
        max_reload_err = max(max_reload_err, float(pdoc["max_reload_err"]))
        expected_ds = set(reg_views[vid]["districts"])
        if set(pdoc["fold_audits"].keys()) != expected_ds:
            issues.append(f"Missing districts in {vid}")

        for target, fa in pdoc["fold_audits"].items():
            if not fa.get("zero_violations_all_arms", False):
                issues.append(f"Policy/empty violation flag false in {vid}/{target}")
            if not fa.get("set_tabm_exact_replay", False):
                issues.append(f"Set-TabM exact replay flag false in {vid}/{target}")
            # Verify per-fold source supervision isolation: target supervision NEVER opened!
            sup_stems = {Path(p).stem for p in fa.get("supervision_reads", [])}
            if target in sup_stems or sup_stems != (expected_ds - {target}):
                issues.append(f"Source supervision isolation failure in {vid}/{target}: {sup_stems}")
            ckpts_verified += len(fa["set_tabm_ckpt_sha256"])

        for row in pdoc["rows"]:
            for arm_k in STUDY_ARMS:
                if not row["predictions"].get(arm_k):
                    issues.append(f"Empty/missing prediction at {vid} {row['district']}/{row['site_id']} ({arm_k})")

    if ckpts_verified != 36:
        issues.append(f"Expected 36 verified Set-TabM checkpoints, got {ckpts_verified}")
    if max_reload_err > 0.0:
        issues.append(f"Non-zero Set-TabM reload error: {max_reload_err}")

    rep = {
        "schema": "geo_network_zoning_gate_a_audit_v1",
        "audited_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(issues) == 0,
        "issues": issues,
        "stage1_seal_sha256": sha256_file(seal_path),
        "contract_sha256": seal["contract_sha256"],
        "opened_files_checked": len(opened["opened_files"]),
        "checkpoints_verified": ckpts_verified,
        "max_reload_err": max_reload_err,
        "per_fold_source_supervision_isolation": len(issues) == 0,
        "zero_policy_and_empty_violations": len(issues) == 0,
        "stage1_elapsed_sec": seal["elapsed_sec"],
    }
    verif_dir.mkdir(parents=True, exist_ok=True)
    write_json_checked(verif_dir / "gate_a_geo_network_audit.json", rep, verif_dir)
    if not rep["passed"]:
        raise AssertionError(f"Gate-A FAILED: {issues}")
    return rep


def load_all_scored_rows(stage1_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    sz_rows = _load_sz_scored_rows(stage1_dir, include_confidences=False)
    cs_rows = _load_cs_scored_rows(stage1_dir, include_confidences=False)
    hz_rows, _ = _load_hz_scored_rows(stage1_dir, include_confidences=False)

    sz_map = {(str(r["district"]), str(r["site_id"])): r for r in read_json(stage1_dir / "predictions/predictions_shenzhen_pure_policy.json")["rows"]}
    cs_map = {(str(r["district"]), str(r["site_id"])): r for r in read_json(stage1_dir / "predictions/predictions_changsha_pure_policy.json")["rows"]}
    hz_map = {(str(r["district"]), str(r["site_id"])): r for r in read_json(stage1_dir / "predictions/predictions_hangzhou_pure_policy.json")["rows"]}

    conf_keys = ("ej_conf_sa_geo", "ej_conf_sa_plain", "ej_conf_hyb_geo", "ej_conf_hyb_plain", "ej_conf_sa_base", "ej_conf_settabm", "ej_conf_hyb_base")
    for r in sz_rows:
        pr = sz_map[(r["district"], r["site_id"])]
        for ck in conf_keys:
            r[ck] = float(pr[ck])
    for r in cs_rows:
        pr = cs_map[(r["district"], r["site_id"])]
        for ck in conf_keys:
            r[ck] = float(pr[ck])
    for r in hz_rows:
        pr = hz_map[(r["district"], r["gid"])]
        for ck in conf_keys:
            r[ck] = float(pr[ck])
    return sz_rows, cs_rows, hz_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    args = ap.parse_args()

    t0 = time.monotonic()
    study_dir = args.study_dir.resolve()
    stage1_dir = study_dir / "stage1_blind"
    verif_dir = study_dir / "verification"

    gate_a = audit_geo_network_stage1(stage1_dir, verif_dir)
    sz_rows, cs_rows, hz_rows = load_all_scored_rows(stage1_dir)
    pooled_rows = [*sz_rows, *cs_rows, *hz_rows]

    scopes = {"Shenzhen": sz_rows, "Changsha": cs_rows, "Hangzhou": hz_rows, "Pooled_7559g": pooled_rows}
    metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in scopes.items()}
    unk_scopes = {sk: [r for r in rl if not r["rule_known"]] for sk, rl in scopes.items()}
    unk_metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in STUDY_ARMS} for sk, rl in unk_scopes.items()}

    macro_3c = {
        a: {
            "macro_jaccard_pct": round(sum(metrics[c][a]["jaccard_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
            "macro_exact_pct": round(sum(metrics[c][a]["exact_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
            "unk_macro_jaccard_pct": round(sum(unk_metrics[c][a]["jaccard_pct"] for c in ("Shenzhen", "Changsha", "Hangzhou")) / 3.0, 4),
        }
        for a in STUDY_ARMS
    }

    by_district: dict[str, Any] = {}
    for cname, ds_list, rlist in (("Shenzhen", SZ_DS, sz_rows), ("Changsha", CS_DS, cs_rows), ("Hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            sub = [r for r in rlist if r["district"] == d]
            by_district[f"{cname}::{d}"] = {a: aggregate_groups_v13(sub, a) for a in STUDY_ARMS}

    paired_boot: dict[str, Any] = {}
    paired_boot_unk: dict[str, Any] = {}
    for sk, rlist in scopes.items():
        paired_boot[sk] = {}
        paired_boot_unk[sk] = {}
        u_list = unk_scopes[sk]
        for label_b, cand_a, ctrl_a in BOOTSTRAP_PAIRS:
            paired_boot[sk][label_b] = paired_spatial_bootstrap_10000(rlist, cand_a, ctrl_a)
            paired_boot_unk[sk][label_b] = paired_spatial_bootstrap_10000(u_list, cand_a, ctrl_a)

    aurc = {
        "SASetTree_GeoTopo_AutoRegime": compute_aurc(pooled_rows, "SASetTree_GeoTopo_AutoRegime", "ej_conf_sa_geo"),
        "SASetTree_Plain_AutoRegime": compute_aurc(pooled_rows, "SASetTree_Plain_AutoRegime", "ej_conf_sa_plain"),
        "SA_SetTree_AutoRegime": compute_aurc(pooled_rows, "SA_SetTree_AutoRegime", "ej_conf_sa_base"),
        "Hybrid_SetTabM_GeoTopo_AutoRegime": compute_aurc(pooled_rows, "Hybrid_SetTabM_GeoTopo_AutoRegime", "ej_conf_hyb_geo"),
        "Hybrid_SetTabM_Plain_AutoRegime": compute_aurc(pooled_rows, "Hybrid_SetTabM_Plain_AutoRegime", "ej_conf_hyb_plain"),
        "Hybrid_SetTabM_SASetTree_AutoRegime": compute_aurc(pooled_rows, "Hybrid_SetTabM_SASetTree_AutoRegime", "ej_conf_hyb_base"),
        "SetTabM_AutoRegime": compute_aurc(pooled_rows, "SetTabM_AutoRegime", "ej_conf_settabm"),
    }

    ledger = {
        "schema": "geo_network_zoning_7559g_master_ledger_v1",
        "scored_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_a": gate_a,
        "metrics_by_scope": metrics,
        "rule_unknown_subset": unk_metrics,
        "macro_3city": macro_3c,
        "by_district": by_district,
        "paired_bootstrap_10000_all": paired_boot,
        "paired_bootstrap_10000_unknown": paired_boot_unk,
        "selective_aurc_7559g": aurc,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json_checked(verif_dir / "geo_network_7559g_ledger.json", ledger, verif_dir)

    unk_n = unk_metrics["Pooled_7559g"]["SASetTree_GeoTopo_AutoRegime"]["groups"]
    md = [
        "# 净化多尺度走廊与平面围合测地集合树（`GeoTopo-SetTree`）全量三城十二折盲测验证报告（`7,559` 组）",
        "",
        f"- **Gate-A 零泄漏与源监督隔离审计**：`passed = {gate_a['passed']}`；Stage-1 访问 `{gate_a['opened_files_checked']}` 个公开与源监督文件（`0` 次访问 `data/gold/` 与外部验证目录；每折严格仅读取同城 3 个源区监督文件）；全部 `{len(STUDY_ARMS)}` 个实验臂在 12 个行政区实现 **`0` 政策违规、`0` 空集预测**。",
        f"- **评测规模**：全量 `7,559` 个小区组（深圳 `2,035g`、长沙 `3,762g`、杭州 `1,762g`），含 **`{unk_n:,}` 个政策未锁定的未知难例小区组**。",
        "",
        f"## 一、全量 `7,559` 组与 `{unk_n:,}` 组未知难例同口径成绩单",
        "",
        f"| 模型 / 对照臂 | 深圳 (2,035g) J% / Ex% | 长沙 (3,762g) J% / Ex% | 杭州 (1,762g) J% / Ex% | 三城宏平均 J% | 7,559g 全量 J% / Ex% | {unk_n:,}g 未知难例 J% | 整组全对 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in STUDY_ARMS:
        sz, cs, hz = metrics["Shenzhen"][a], metrics["Changsha"][a], metrics["Hangzhou"][a]
        mc, pl, uk = macro_3c[a], metrics["Pooled_7559g"][a], unk_metrics["Pooled_7559g"][a]
        md.append(
            f"| `{a}` | {sz['jaccard_pct']:.2f} / {sz['exact_pct']:.2f} | "
            f"{cs['jaccard_pct']:.2f} / {cs['exact_pct']:.2f} | "
            f"{hz['jaccard_pct']:.2f} / {hz['exact_pct']:.2f} | "
            f"{mc['macro_jaccard_pct']:.2f} | **{pl['jaccard_pct']:.2f} / {pl['exact_pct']:.2f}** | "
            f"**{uk['jaccard_pct']:.2f}%** | {pl['exact_full_groups']} |"
        )

    md.extend([
        "",
        "## 二、配对空间分块 Bootstrap 显著性检验（10,000 次 1 km 分块重采样）",
        "",
        "| 对比项 | 7,559g ΔJ (pp) [95% CI] | 显著 | 4,542g 未知 ΔJ [95% CI] | 深圳 ΔJ [95% CI] | 长沙 ΔJ [95% CI] | 杭州 ΔJ [95% CI] | 改善/退步组 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for label_b, _, _ in BOOTSTRAP_PAIRS:
        bp = paired_boot["Pooled_7559g"][label_b]
        bu = paired_boot_unk["Pooled_7559g"][label_b]
        bsz = paired_boot["Shenzhen"][label_b]
        bcs = paired_boot["Changsha"][label_b]
        bhz = paired_boot["Hangzhou"][label_b]
        sig = "**是**" if bp["statistically_significant_95"] else "否"
        md.append(
            f"| `{label_b}` | `{bp['delta_jaccard_pp']:+.2f}` `[{bp['ci95_pp'][0]:+.2f}, {bp['ci95_pp'][1]:+.2f}]` | {sig} | "
            f"`{bu['delta_jaccard_pp']:+.2f}` `[{bu['ci95_pp'][0]:+.2f}, {bu['ci95_pp'][1]:+.2f}]` | "
            f"`{bsz['delta_jaccard_pp']:+.2f}` `[{bsz['ci95_pp'][0]:+.2f}, {bsz['ci95_pp'][1]:+.2f}]` | "
            f"`{bcs['delta_jaccard_pp']:+.2f}` `[{bcs['ci95_pp'][0]:+.2f}, {bcs['ci95_pp'][1]:+.2f}]` | "
            f"`{bhz['delta_jaccard_pp']:+.2f}` `[{bhz['ci95_pp'][0]:+.2f}, {bhz['ci95_pp'][1]:+.2f}]` | "
            f"`+{bp['improved_groups']} / -{bp['harmed_groups']}` |"
        )

    md.extend([
        "",
        "## 三、12 个行政区逐区 Jaccard% 对照",
        "",
        "| 城市::行政区 | 组数 | `Hybrid_GeoTopo` | `Hybrid_Plain` | `Orig_Hybrid` | `SASetTree_GeoTopo` | `SASetTree_Plain` | `Orig_SASetTree` | `XGB_GeoTopo` | `XGB_Plain` | `Orig_FairXGB` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dk, dv in by_district.items():
        md.append(
            f"| `{dk}` | {dv['SA_SetTree_AutoRegime']['groups']} | "
            f"**{dv['Hybrid_SetTabM_GeoTopo_AutoRegime']['jaccard_pct']:.2f}** | "
            f"{dv['Hybrid_SetTabM_Plain_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['Hybrid_SetTabM_SASetTree_AutoRegime']['jaccard_pct']:.2f} | "
            f"**{dv['SASetTree_GeoTopo_AutoRegime']['jaccard_pct']:.2f}** | "
            f"{dv['SASetTree_Plain_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['SA_SetTree_AutoRegime']['jaccard_pct']:.2f} | "
            f"**{dv['XGB_GeoTopo_AutoRegime']['jaccard_pct']:.2f}** | "
            f"{dv['XGB_Plain_AutoRegime']['jaccard_pct']:.2f} | "
            f"{dv['Fair_XGBoost_AutoRegime']['jaccard_pct']:.2f} |"
        )

    (verif_dir / "道路阻隔与围合测地实验报告.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n=== [Stage-2 GEOTOPO 7,559g EVALUATION PASS] ===", flush=True)
    for a in STUDY_ARMS:
        pl = metrics["Pooled_7559g"][a]
        mc = macro_3c[a]
        sz, cs, hz = metrics["Shenzhen"][a], metrics["Changsha"][a], metrics["Hangzhou"][a]
        uk = unk_metrics["Pooled_7559g"][a]
        print(
            f"  {a:36s}: SZ={sz['jaccard_pct']:.2f}% | CS={cs['jaccard_pct']:.2f}% | HZ={hz['jaccard_pct']:.2f}% | "
            f"Macro={mc['macro_jaccard_pct']:.2f}% | Pooled={pl['jaccard_pct']:.2f}%/{pl['exact_pct']:.2f}% ({pl['exact_full_groups']}) | "
            f"Unk={uk['jaccard_pct']:.2f}%",
            flush=True,
        )
    print("\n--- Key Paired Spatial Bootstrap 95% CIs (Pooled 7,559g) ---", flush=True)
    for label_b, _, _ in BOOTSTRAP_PAIRS:
        bp = paired_boot["Pooled_7559g"][label_b]
        bhz = paired_boot["Hangzhou"][label_b]
        print(
            f"  {label_b:36s}: Pooled={bp['delta_jaccard_pp']:+.4f} pp [{bp['ci95_pp'][0]:+.4f}, {bp['ci95_pp'][1]:+.4f}] "
            f"sig={bp['statistically_significant_95']} (+{bp['improved_groups']}/-{bp['harmed_groups']}) | "
            f"HZ={bhz['delta_jaccard_pp']:+.4f} pp [{bhz['ci95_pp'][0]:+.4f}, {bhz['ci95_pp'][1]:+.4f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
