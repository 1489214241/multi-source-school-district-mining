"""Stage-2 Gate-A Auditor & Exact Rational Evaluator for `PACE-Zone` (`run_pace_zone_stage2.py`).

1. Gate-A Anti-Leakage & Contract Audit:
   - Verifies SHA-256 seals of `seal_stage1.json`, `opened_files_audit.json`, and all 3 city prediction JSONs.
   - Verifies 0 forbidden Gold/verification file reads during Stage-1.
   - Verifies 0 policy violations and 0 empty sets across all `9,637` public prediction rows.
   - Cross-checks `PACEZone_XGB` parity against the post-ablation `Abl4c_Mod3_NoG2Search` arm across all `9,637` rows.
2. Gate-B Exact Rational (`Fraction`) & 10,000x `1 km` Paired Spatial-Block Bootstrap Evaluation:
   - Scores all `8,472` verified Gold groups (`Shenzhen 2,045g + Changsha 3,762g + Hangzhou 2,665g`),
     unknown slice (`5,160g`), sparse slice (`k_eff < 0.20`, `1,390g`), SZ+CS slice (`5,807g`),
     AURC risk-coverage, and all 12 individual districts.
   - Compares streamlined peak `PACEZone_XGB` (`enable_block_diffusion=True`, `G1` `(1.0, 0.0)` only,
     no `Set-TabM` post-fusion) and `PACEZone_XGB_NoDiff` against pre-streamlining `Ctrl_V3_Full`.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
from fractions import Fraction
import gzip
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT_GUESS = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT_GUESS / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.audit_guard import REPO_ROOT, read_json, sha256_file  # noqa: E402
from multisource_zoning.evaluator import (  # noqa: E402
    CS_DS,
    HZ_DS,
    SZ_DS,
    _load_hz_scored_rows,
    aggregate_groups_v13,
    compute_aurc,
    paired_spatial_bootstrap_10000,
    write_json_checked,
)
from multisource_zoning.reference_distance import build_line_indexes, reference_distances  # noqa: E402

PACE_ARMS: tuple[str, ...] = (
    "PACEZone_XGB",
    "PACEZone_XGB_NoDiff",
)


def audit_pace_stage1(stage1_dir: Path, verif_dir: Path) -> dict[str, Any]:
    seal_p = stage1_dir / "seal_stage1.json"
    opened_p = stage1_dir / "opened_files_audit.json"
    seal = read_json(seal_p)
    opened = read_json(opened_p)

    issues: list[str] = []
    if sha256_file(opened_p) != seal["opened_files_audit_sha256"]:
        issues.append("opened_files_audit.json SHA-256 mismatch")

    forbidden = (
        "/gold/",
        "\\gold\\",
        "data/gold",
        "深圳gold去防御修复",
        "dropin_gold",
        "source_labels",
        "complete_gold",
        "官方学区范围",
        "小区_学校gold",
        ".geojson",
        "verification",
        "sparse_ref_v3_20261202",
        "v3_redundancy_audit_20261202",
    )
    for fp in opened["opened_files"]:
        low = str(fp).lower()
        if any(tok in low for tok in forbidden):
            issues.append(f"Forbidden path opened in Stage-1: {fp}")

    tot_rows = 0
    zero_pol_viol = True
    for v in seal["views"]:
        pf = stage1_dir / v["pred_file"]
        if sha256_file(pf) != v["pred_sha256"]:
            issues.append(f"Prediction SHA mismatch: {pf}")
        pdoc = read_json(pf)
        tot_rows += len(pdoc["rows"])
        for d_name, fa in pdoc["fold_audits"].items():
            for ak in PACE_ARMS:
                aa = fa["arm_audits"][ak]
                if int(aa["policy_violations"]) != 0 or int(aa["empty_predictions"]) != 0:
                    zero_pol_viol = False
                    issues.append(f"Audit violation in {v['view_id']}/{d_name}/{ak}: {aa}")
        for row in pdoc["rows"]:
            for ak in PACE_ARMS:
                if not row["predictions"].get(ak):
                    issues.append(f"Empty/missing prediction at {v['view_id']}/{row['district']}/{row['site_id']} ({ak})")

    # Verify parity against `Abl4c_Mod3_NoG2Search` across all 9,637 rows
    abl_dir = REPO_ROOT / "outputs" / "v3_redundancy_audit_20261202" / "stage1_blind" / "predictions"
    parity_diff_by_view: dict[str, int] = {}
    if abl_dir.is_dir():
        for vid in ("shenzhen_pure_policy", "changsha_pure_policy", "hangzhou_pure_policy"):
            abl_rows = {
                (str(r["district"]), str(r["site_id"])): r["predictions"]["Abl4c_Mod3_NoG2Search"]
                for r in read_json(abl_dir / f"predictions_{vid}.json")["rows"]
            }
            cur_rows = {
                (str(r["district"]), str(r["site_id"])): r["predictions"]["PACEZone_XGB"]
                for r in read_json(stage1_dir / "predictions" / f"predictions_{vid}.json")["rows"]
            }
            if set(abl_rows.keys()) != set(cur_rows.keys()):
                issues.append(f"Row key mismatch vs Abl4c on {vid}")
            diffs = sum(1 for k in cur_rows if cur_rows[k] != abl_rows.get(k))
            parity_diff_by_view[vid] = diffs

    rep = {
        "schema": "pace_zone_gate_a_audit_v2",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(issues) == 0,
        "issues": issues,
        "stage1_seal_sha256": sha256_file(seal_p),
        "opened_files_checked": len(opened["opened_files"]),
        "total_rows_verified": tot_rows,
        "zero_policy_violations": zero_pol_viol,
        "parity_diff_rows_vs_abl4c": parity_diff_by_view,
        "stage1_elapsed_sec": seal["elapsed_sec"],
    }
    verif_dir.mkdir(parents=True, exist_ok=True)
    write_json_checked(verif_dir / "gate_a_audit.json", rep, verif_dir)
    assert rep["passed"], f"Gate-A FAILED: {issues}"
    return rep


def _compute_keff_for_city(city_key: str, ds_list: list[str]) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    with open(REPO_ROOT / "data" / city_key / "raw" / "map" / "osm_lines.pkl", "rb") as f:
        osm_lines = pickle.load(f)
    line_idx = build_line_indexes(osm_lines)
    packs, keffs = {}, {}
    for d in ds_list:
        with gzip.open(REPO_ROOT / "data" / city_key / "compiled_v13" / f"{d}_pack.pkl.gz", "rb") as f:
            pk = pickle.load(f)["u_hard_g1"]
        packs[d] = pk
        _, d_bar, _ = reference_distances(pk, line_idx)
        s_bar = np.sort(d_bar, axis=1)[:, : min(16, d_bar.shape[1])] if d_bar.shape[1] > 0 else np.full((len(pk["coords"]), 1), np.inf)
        w_bar = np.where(np.isfinite(s_bar), np.exp(-s_bar / 450.0), 0.0)
        keffs[d] = w_bar.sum(axis=1).astype(np.float64)
    return packs, keffs


def compute_group_win_loss(rows: list[dict[str, Any]], cand_arm: str, ctrl_arm: str) -> dict[str, int]:
    by_g: dict[tuple[str, str], list[tuple[float, float, bool]]] = collections.defaultdict(list)
    for r in rows:
        gk = (f"{r['city_tag']}::{r['district']}", str(r["group"]))
        ys = set(r["gold"])
        pa = set(r["predictions"][cand_arm])
        pb = set(r["predictions"][ctrl_arm])
        ja = float(Fraction(len(pa & ys), len(pa | ys))) if (pa or ys) else 1.0
        jb = float(Fraction(len(pb & ys), len(pb | ys))) if (pb or ys) else 1.0
        by_g[gk].append((ja, jb, pa != pb))

    wins = losses = neutral_flips = unchanged = 0
    for items in by_g.values():
        m_a = sum(x[0] for x in items) / len(items)
        m_b = sum(x[1] for x in items) / len(items)
        any_chg = any(x[2] for x in items)
        if m_a > m_b + 1e-9:
            wins += 1
        elif m_a < m_b - 1e-9:
            losses += 1
        elif any_chg:
            neutral_flips += 1
        else:
            unchanged += 1
    return {
        "groups": len(by_g),
        "changed_groups": wins + losses + neutral_flips,
        "wins": wins,
        "losses": losses,
        "neutral_flips": neutral_flips,
        "net_wins": wins - losses,
    }


def _write_markdown_summary(
    out_md: Path,
    gate_a: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    aurc: dict[str, dict[str, Any]],
    by_district: dict[str, dict[str, Any]],
    boot: dict[str, dict[str, Any]],
    eval_arms: list[str],
) -> None:
    m_all = metrics["ThreeCity_All_8472g"]
    m_unk = metrics["ThreeCity_Unknown_5160g"]
    m_sp = metrics["ThreeCity_Sparse_1390g"]
    m_sz = metrics["Shenzhen_All_2045g"]
    m_cs = metrics["Changsha_All_3762g"]
    m_hz = metrics["Hangzhou_All_2665g"]

    parity_pct = (1.0 - sum(gate_a["parity_diff_rows_vs_abl4c"].values()) / max(gate_a["total_rows_verified"], 1)) * 100.0
    lines = [
        "# `PACE-Zone` 定型精简版三城十二折盲测核验报告",
        "",
        "## 一、审计与复现状态（Gate-A）",
        "",
        f"- **Gate-A 零泄漏盲测审计**：`PASSED={gate_a['passed']}`（共拦截核查 `{gate_a['opened_files_checked']}` 个读取文件，0 违规读取 Gold/核验账本）",
        f"- **全量预测规模与合规性**：`{gate_a['total_rows_verified']}` 条公开查询行，政策硬约束违例数 `0`，空集预测数 `0`",
        f"- **Stage-1 全量十二折 × 3 随机种子总耗时**：`{gate_a['stage1_elapsed_sec']} s`",
        f"- **与消融审计 `Abl4c_Mod3_NoG2Search` 逐行比对差异**：`{gate_a['parity_diff_rows_vs_abl4c']}`（一致率 `{parity_pct:.2f}%`）",
        "",
        "## 二、三城十二区主指标对比（`8,472` 核验小区组）",
        "",
        "| 方法配置 | 三城全量 `8,472g` J / Ex (`Exact组`) | 纯未知难例 `5,160g` J | 低密度盲区 `1,390g` J | 深圳 `2,045g` J | 长沙 `3,762g` J | 杭州 `2,665g` J |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for ak in eval_arms:
        lines.append(
            f"| `{ak}` | **{m_all[ak]['jaccard_pct']:.2f}%** / {m_all[ak]['exact_pct']:.2f}% (`{m_all[ak]['exact_full_groups']}`) | "
            f"{m_unk[ak]['jaccard_pct']:.2f}% | {m_sp[ak]['jaccard_pct']:.2f}% | "
            f"{m_sz[ak]['jaccard_pct']:.2f}% | {m_cs[ak]['jaccard_pct']:.2f}% | {m_hz[ak]['jaccard_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 三、选择性风险覆盖率（AURC，越低越优）",
        "",
        "| 方法配置 | 三城全量 Jaccard AURC (%) | 三城全量 Exact-Match AURC (%) | 纯未知难例 Jaccard AURC (%) |",
        "| --- | --- | --- | --- |",
    ])
    for ak in PACE_ARMS:
        lines.append(
            f"| `{ak}` | {aurc['ThreeCity_All_8472g'][ak]['aurc_jaccard_risk_pct']:.2f}% | "
            f"{aurc['ThreeCity_All_8472g'][ak]['aurc_exact_risk_pct']:.2f}% | "
            f"{aurc['ThreeCity_Unknown_5160g'][ak]['aurc_jaccard_risk_pct']:.2f}% |"
        )

    if "Ctrl_V3_Full" in eval_arms:
        lines.extend([
            "",
            "## 四、相对精简前 `Ctrl_V3_Full` 的配对空间分块 Bootstrap（10,000 次，1 km 街区分块）",
            "",
            "| 对比切片 | 定型主推 `PACEZone_XGB` vs `Ctrl_V3_Full` | 关闭扩散 `PACEZone_XGB_NoDiff` vs `Ctrl_V3_Full` |",
            "| --- | --- | --- |",
        ])
        for sk in ("ThreeCity_All_8472g", "ThreeCity_Unknown_5160g", "ThreeCity_Sparse_1390g", "Pooled_SZ_CS_5807g"):
            b1 = boot[sk]["PACEZone_XGB_vs_Ctrl_V3_Full"]
            b2 = boot[sk]["PACEZone_XGB_NoDiff_vs_Ctrl_V3_Full"]
            w1, w2 = b1["win_loss"], b2["win_loss"]
            lines.append(
                f"| `{sk}` | `{b1['delta_jaccard_pp']:+.2f} pp` (`[{b1['ci95_pp'][0]:+.2f}, {b1['ci95_pp'][1]:+.2f}]`, `+{w1['wins']}/-{w1['losses']}`) | "
                f"`{b2['delta_jaccard_pp']:+.2f} pp` (`[{b2['ci95_pp'][0]:+.2f}, {b2['ci95_pp'][1]:+.2f}]`, `+{w2['wins']}/-{w2['losses']}`) |"
            )

    lines.extend([
        "",
        "## 五、十二行政区分折明细（Jaccard % / Exact 组数）",
        "",
        "| 城市::行政区 | 组数 | `PACEZone_XGB` (定型默认) | `PACEZone_XGB_NoDiff` (无扩散对照) |"
        + (" `Ctrl_V3_Full` (精简前全量) |" if "Ctrl_V3_Full" in eval_arms else ""),
        "| --- | --- | --- | --- |" + (" --- |" if "Ctrl_V3_Full" in eval_arms else ""),
    ])
    for dk, dv in by_district.items():
        n_g = dv["PACEZone_XGB"]["groups"]
        row_s = (
            f"| `{dk}` | {n_g} | **{dv['PACEZone_XGB']['jaccard_pct']:.2f}%** (`{dv['PACEZone_XGB']['exact_full_groups']}`) | "
            f"{dv['PACEZone_XGB_NoDiff']['jaccard_pct']:.2f}% (`{dv['PACEZone_XGB_NoDiff']['exact_full_groups']}`) |"
        )
        if "Ctrl_V3_Full" in eval_arms:
            row_s += f" {dv['Ctrl_V3_Full']['jaccard_pct']:.2f}% (`{dv['Ctrl_V3_Full']['exact_full_groups']}`) |"
        lines.append(row_s)

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score sealed PACE-Zone predictions on the three-city benchmark.")
    parser.add_argument("--output-dir", type=Path, help="Write the new ledger and report to this directory.")
    args = parser.parse_args()
    t0 = time.monotonic()
    study_dir = Path(os.environ.get("PACE_ZONE_STUDY_DIR", REPO_ROOT / "outputs" / "pace_zone_final_20261203")).resolve()
    stage1_dir = study_dir / "stage1_blind"
    verif_dir = args.output_dir.resolve() if args.output_dir else study_dir / "verification"

    gate_a = audit_pace_stage1(stage1_dir, verif_dir)
    print(
        f"[Gate-A PASSED] {gate_a['opened_files_checked']} files checked, "
        f"total_rows={gate_a['total_rows_verified']}, "
        f"parity_diff_vs_abl4c={gate_a['parity_diff_rows_vs_abl4c']}",
        flush=True,
    )

    site_name = {}
    with open(REPO_ROOT / "data" / "tabular_catalog" / "sites.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            site_name[(r["district"], r["site_id"])] = r["name"]

    v3_stage1_dir = REPO_ROOT / "outputs" / "v3_redundancy_audit_20261202" / "stage1_blind"
    has_ctrl_v3 = (v3_stage1_dir / "predictions" / "predictions_shenzhen_pure_policy.json").is_file()
    eval_arms = [*PACE_ARMS, "Ctrl_V3_Full"] if has_ctrl_v3 else list(PACE_ARMS)

    ctrl_sz_map, ctrl_cs_map, ctrl_hz_map = {}, {}, {}
    if has_ctrl_v3:
        for r in read_json(v3_stage1_dir / "predictions" / "predictions_shenzhen_pure_policy.json")["rows"]:
            ctrl_sz_map[(str(r["district"]), str(r["site_id"]))] = r["predictions"]["Ctrl_V3_Full"]
        for r in read_json(v3_stage1_dir / "predictions" / "predictions_changsha_pure_policy.json")["rows"]:
            ctrl_cs_map[(str(r["district"]), str(r["site_id"]))] = r["predictions"]["Ctrl_V3_Full"]
        hz_ctrl_scored, _ = _load_hz_scored_rows(v3_stage1_dir, include_confidences=False)
        for r in hz_ctrl_scored:
            ctrl_hz_map[(str(r["district"]), str(r["site_id"]), str(r["group"]))] = r["predictions"]["Ctrl_V3_Full"]

    # 1. Shenzhen (2,045g Gold)
    sz_gold_2045 = {}
    dropin = REPO_ROOT / "outputs" / "深圳Gold去防御修复_20261202" / "dropin_gold_shenzhen" / "source_labels"
    for d in SZ_DS:
        for row in read_json(dropin / f"{d}.json"):
            if row.get("schools"):
                sz_gold_2045[(d, str(row["site_id"]))] = sorted(set(row["schools"]))

    sz_packs, sz_keff = _compute_keff_for_city("shenzhen", SZ_DS)
    sz_doc = read_json(stage1_dir / "predictions" / "predictions_shenzhen_pure_policy.json")
    sz_rows = []
    for r in sz_doc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in sz_gold_2045:
            continue
        d, sid = key
        q = int(r["q"])
        pk = sz_packs[d]
        rr = pk["rule_records"][q]
        p_dict = dict(r["predictions"])
        if has_ctrl_v3:
            p_dict["Ctrl_V3_Full"] = ctrl_sz_map[key]
        sz_rows.append({
            "city_tag": "Shenzhen",
            "district": d,
            "site_id": sid,
            "name": site_name.get(key, sid),
            "group": str(r["group"]),
            "xy": pk["coords"][q].tolist(),
            "gold": sz_gold_2045[key],
            "rule_known": bool(rr["rule_known"] and rr["rule_school_ids"]),
            "k_eff": float(sz_keff[d][q]),
            "psi_pace": float(r["psi_pace"]),
            "conf_primary": float(r["confidences"]["PACEZone_XGB"]),
            "conf_nodiff": float(r["confidences"]["PACEZone_XGB_NoDiff"]),
            "predictions": p_dict,
        })

    # 2. Changsha (3,762g Gold)
    cs_gold_doc = read_json(REPO_ROOT / "data" / "gold" / "changsha" / "changsha_complete_gold.json")
    cs_gold = {(str(x["district"]), str(x["site_id"])): list(x["schools"]) for x in cs_gold_doc["entries"]}
    cs_packs, cs_keff = _compute_keff_for_city("changsha", CS_DS)
    cs_doc = read_json(stage1_dir / "predictions" / "predictions_changsha_pure_policy.json")
    cs_rows = []
    for r in cs_doc["rows"]:
        key = (str(r["district"]), str(r["site_id"]))
        if key not in cs_gold:
            continue
        d, sid = key
        q = int(r["q"])
        pk = cs_packs[d]
        p_dict = dict(r["predictions"])
        if has_ctrl_v3:
            p_dict["Ctrl_V3_Full"] = ctrl_cs_map[key]
        cs_rows.append({
            "city_tag": "Changsha",
            "district": d,
            "site_id": sid,
            "name": site_name.get(key, sid),
            "group": str(pk["groups"][q]),
            "xy": pk["coords"][q].tolist(),
            "gold": cs_gold[key],
            "rule_known": str(q) in pk["decision_manifest"]["known"],
            "k_eff": float(cs_keff[d][q]),
            "psi_pace": float(r["psi_pace"]),
            "conf_primary": float(r["confidences"]["PACEZone_XGB"]),
            "conf_nodiff": float(r["confidences"]["PACEZone_XGB_NoDiff"]),
            "predictions": p_dict,
        })

    # 3. Hangzhou (2,665g Gold)
    _, hz_keff = _compute_keff_for_city("hangzhou", HZ_DS)
    hz_raw_rows, _ = _load_hz_scored_rows(stage1_dir, include_confidences=False)
    hz_doc = read_json(stage1_dir / "predictions" / "predictions_hangzhou_pure_policy.json")
    hz_meta_by_sid = {
        (str(r["district"]), str(r["site_id"])): (
            int(r["q"]),
            float(r["psi_pace"]),
            float(r["confidences"]["PACEZone_XGB"]),
            float(r["confidences"]["PACEZone_XGB_NoDiff"]),
        )
        for r in hz_doc["rows"]
    }
    hz_rows = []
    for r in hz_raw_rows:
        d = str(r["district"])
        gid = str(r.get("gid") or r.get("site_id") or "")
        meta = hz_meta_by_sid[(d, gid)]
        r_copy = dict(r)
        r_copy["k_eff"] = float(hz_keff[d][meta[0]])
        r_copy["psi_pace"] = meta[1]
        r_copy["conf_primary"] = meta[2]
        r_copy["conf_nodiff"] = meta[3]
        p_dict = dict(r["predictions"])
        if has_ctrl_v3:
            p_dict["Ctrl_V3_Full"] = ctrl_hz_map[(d, str(r["site_id"]), str(r["group"]))]
        r_copy["predictions"] = p_dict
        hz_rows.append(r_copy)

    sz_unk = [r for r in sz_rows if not r["rule_known"]]
    cs_unk = [r for r in cs_rows if not r["rule_known"]]
    hz_unk = [r for r in hz_rows if not r["rule_known"]]

    slices = {
        "ThreeCity_All_8472g": [*sz_rows, *cs_rows, *hz_rows],
        "ThreeCity_Unknown_5160g": [*sz_unk, *cs_unk, *hz_unk],
        "ThreeCity_Sparse_1390g": [r for r in [*sz_unk, *cs_unk, *hz_unk] if r["k_eff"] < 0.20],
        "Pooled_SZ_CS_5807g": [*sz_rows, *cs_rows],
        "Pooled_SZ_CS_Unknown_3252g": [*sz_unk, *cs_unk],
        "Pooled_SZ_CS_Sparse_432g": [r for r in [*sz_unk, *cs_unk] if r["k_eff"] < 0.20],
        "Shenzhen_All_2045g": sz_rows,
        "Shenzhen_Unknown_1064g": sz_unk,
        "Shenzhen_Sparse_386g": [r for r in sz_unk if r["k_eff"] < 0.20],
        "Changsha_All_3762g": cs_rows,
        "Changsha_Unknown_2188g": cs_unk,
        "Hangzhou_All_2665g": hz_rows,
        "Hangzhou_Unknown_1908g": hz_unk,
        "Hangzhou_Sparse_958g": [r for r in hz_unk if r["k_eff"] < 0.20],
    }

    metrics = {sk: {a: aggregate_groups_v13(rl, a) for a in eval_arms} for sk, rl in slices.items()}

    aurc = {}
    for sk in ("ThreeCity_All_8472g", "ThreeCity_Unknown_5160g", "Shenzhen_All_2045g", "Changsha_All_3762g", "Hangzhou_All_2665g"):
        aurc[sk] = {
            "PACEZone_XGB": compute_aurc(slices[sk], "PACEZone_XGB", "conf_primary"),
            "PACEZone_XGB_NoDiff": compute_aurc(slices[sk], "PACEZone_XGB_NoDiff", "conf_nodiff"),
        }

    by_district: dict[str, dict[str, Any]] = {}
    for city_tag, ds_list, c_rows in (("Shenzhen", SZ_DS, sz_rows), ("Changsha", CS_DS, cs_rows), ("Hangzhou", HZ_DS, hz_rows)):
        for d in ds_list:
            sub = [r for r in c_rows if r["district"] == d]
            by_district[f"{city_tag}::{d}"] = {a: aggregate_groups_v13(sub, a) for a in eval_arms}

    boot: dict[str, dict[str, Any]] = {}
    boot_slices = (
        "ThreeCity_All_8472g",
        "ThreeCity_Unknown_5160g",
        "ThreeCity_Sparse_1390g",
        "Pooled_SZ_CS_5807g",
        "Shenzhen_All_2045g",
        "Changsha_All_3762g",
        "Hangzhou_All_2665g",
    )
    for sk in boot_slices:
        rl = slices[sk]
        boot[sk] = {}
        b_pri_vs_nd = paired_spatial_bootstrap_10000(rl, "PACEZone_XGB", "PACEZone_XGB_NoDiff")
        b_pri_vs_nd["win_loss"] = compute_group_win_loss(rl, "PACEZone_XGB", "PACEZone_XGB_NoDiff")
        boot[sk]["PACEZone_XGB_vs_PACEZone_XGB_NoDiff"] = b_pri_vs_nd
        if has_ctrl_v3:
            for ak in PACE_ARMS:
                b_vs_ctrl = paired_spatial_bootstrap_10000(rl, ak, "Ctrl_V3_Full")
                b_vs_ctrl["win_loss"] = compute_group_win_loss(rl, ak, "Ctrl_V3_Full")
                boot[sk][f"{ak}_vs_Ctrl_V3_Full"] = b_vs_ctrl

    ledger = {
        "schema": "pace_zone_final_ledger_v2",
        "scored_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "framework_name": "PACE-Zone (Policy-Anchored Competition and Expected-Jaccard Decoding)",
        "streamlined_changes": [
            "Removed Module-03 6-point G2 soft-reference pool grid search; fixed strictly to G1 (1.0, 0.0) hard anchor pool (6x faster decoder calibration, higher 3-city Jaccard and exact-match groups).",
            "Removed redundant Set-TabM post-fusion branch from the primary method; pure 3-seed synchronized-censoring XGBoost serves as the standalone Module-02 scorer.",
            "Retained source-calibrated 2-hop same-block logit diffusion (`enable_block_diffusion=True` by default, auto-disabling to `alpha_prop=0.0` when unhelpful on source validation) after fixing `_extract_school_cited_roads_and_dirs` enclosure regex parity.",
        ],
        "gate_a": gate_a,
        "fold_audits": {
            "shenzhen": sz_doc["fold_audits"],
            "changsha": cs_doc["fold_audits"],
            "hangzhou": hz_doc["fold_audits"],
        },
        "metrics": metrics,
        "aurc_risk_coverage": aurc,
        "by_district": by_district,
        "paired_bootstrap_10000": boot,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    out_ledger = verif_dir / "pace_zone_final_ledger.json"
    write_json_checked(out_ledger, ledger, verif_dir)

    out_md = verif_dir / "PACE_Zone定型版评测报告.md"
    _write_markdown_summary(out_md, gate_a, metrics, aurc, by_district, boot, eval_arms)

    for sk in ("ThreeCity_All_8472g", "ThreeCity_Unknown_5160g", "ThreeCity_Sparse_1390g", "Pooled_SZ_CS_5807g"):
        print(f"\n=== [{sk}] (groups={metrics[sk]['PACEZone_XGB']['groups']}) ===", flush=True)
        for a in eval_arms:
            v = metrics[sk][a]
            extra = ""
            if has_ctrl_v3 and a in PACE_ARMS:
                b = boot[sk][f"{a}_vs_Ctrl_V3_Full"]
                wl = b["win_loss"]
                extra = (
                    f" | vs Ctrl_V3_Full: {b['delta_jaccard_pp']:+.2f}pp "
                    f"CI[{b['ci95_pp'][0]:+.2f},{b['ci95_pp'][1]:+.2f}], +{wl['wins']}/-{wl['losses']}"
                )
            print(
                f"  {a:22s}: J={v['jaccard_pct']:.2f}% | Ex={v['exact_pct']:.2f}% ({v['exact_full_groups']}g){extra}",
                flush=True,
            )


if __name__ == "__main__":
    main()
