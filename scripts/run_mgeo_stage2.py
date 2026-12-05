"""Verify & evaluate sealed MGeo Stage-1 outputs on the two-city (`5,807g`, Shenzhen + Changsha) benchmark,
including the fair same-decoder control `MGeo_Plus_Mod3` (MGeo logits + Module-03 Expected-Jaccard Decoder)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "src"))

from multisource_zoning.audit_guard import REPO_ROOT, load_registry, read_json, set_audit_stage, sha256_file  # noqa: E402
from multisource_zoning.baselines import (  # noqa: E402
    decode_pure_threshold_site,
    predict_b0_policy_only,
)
from multisource_zoning.decoder import decode_target_unified  # noqa: E402
from multisource_zoning.decoder_core import _decode_marginal_single_site, verify_manifest_zero_violations  # noqa: E402
from multisource_zoning.evaluator import (  # noqa: E402
    _load_cs_scored_rows,
    _load_sz_scored_rows,
    aggregate_groups_v13,
    compute_aurc,
    compute_macro_2city,
    paired_spatial_bootstrap_10000,
    partition_rows_by_group_known,
    write_json_checked,
)
from multisource_zoning.mgeo_replay import calibrate_mgeo_mod3, load_mgeo_target_scores  # noqa: E402
from multisource_zoning.mgeo_sampling import MGEO_THRESHOLDS, sigmoid  # noqa: E402
from multisource_zoning.pace_zone import (  # noqa: E402
    attach_public_cozone_to_packs,
    compute_psi_from_reach,
    load_pace_city_bundles_cache,
)
from multisource_zoning.v13_data import load_compiled_city_view, load_three_source_supervision  # noqa: E402

STUDY = Path(os.environ.get("MGEO_STUDY_DIR", REPO_ROOT / "outputs/mgeo_calibrated_20261203")).resolve()
STAGE = STUDY / "stage1_blind"
ASSETS = REPO_ROOT / "checkpoints" / "mgeo_paper"
PACE_FINAL_STAGE = REPO_ROOT / "outputs" / "pace_zone_final_20261203" / "stage1_blind"
PACE_FALLBACK_STAGE = STUDY / "pace_reference" / "stage1_blind"
OUT = STUDY / "verification_sz_cs"

PURE = "MGeo_End2End"
RULE = "MGeo_RuleFiltered"
MOD3 = "MGeo_Plus_Mod3"
PACE = "PACEZone_XGB"
B0 = "B0_PolicyOnly"
ARMS = [PURE, RULE, MOD3, B0, PACE]
LABELS = {
    PURE: "独立 MGeo",
    RULE: "MGeo + 硬规则阈值",
    MOD3: "MGeo + Module-03 解码",
    B0: "B0 政策与最近邻",
    PACE: "PACE-Zone",
}
PAIRS = [
    (PACE, MOD3),
    (MOD3, RULE),
    (PACE, RULE),
    (RULE, B0),
    (MOD3, B0),
    (PACE, PURE),
    (PACE, B0),
]


def _verify_sha(path: Path, digest: str) -> None:
    if sha256_file(path) != digest:
        raise ValueError(f"SHA-256 seal mismatch at {path}")


def _index_rows(records: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    result = {(str(r["district"]), str(r["site_id"])): r for r in records}
    if len(result) != len(records):
        raise ValueError("Duplicate (district, site_id) rows detected")
    return result


def _check_fold_access(access: dict[str, list[str]], city: str, target: str, sources: list[str]) -> None:
    fold = f"{city}/{target}"
    supervised: set[str] = set()
    for phase, paths in access.items():
        for path in paths:
            parts = Path(path).parts
            if "verification" in parts or "gold" in parts or Path(path).name in ("labels.csv", "label_status.csv"):
                raise ValueError(f"Forbidden Stage-1 access: {path}")
            if "source_supervision" in parts:
                district = Path(path).stem
                if phase != fold or district not in sources or city not in parts:
                    raise ValueError(f"Wrong-fold supervision read: {phase} -> {path}")
                supervised.add(district)
    if supervised != set(sources):
        raise ValueError(f"Incomplete source supervision audit for {fold}")


def _resolve_pace_stage_dir() -> Path:
    return PACE_FINAL_STAGE if (PACE_FINAL_STAGE / "seal_stage1.json").is_file() else PACE_FALLBACK_STAGE


def verified_public_and_mod3(registry: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    seal = read_json(STAGE / "seal_stage1.json")
    _verify_sha(STAGE / "contract.json", seal["contract_sha256"])
    _verify_sha(STAGE / "access.json", seal["access_sha256"])
    contract = read_json(STAGE / "contract.json")
    if contract["maximum_epochs"] != 4 or contract["threshold_grid"] != list(MGEO_THRESHOLDS):
        raise ValueError("Unexpected corrected MGeo configuration")

    pace_dir = _resolve_pace_stage_dir()
    pace_seal = read_json(pace_dir / "seal_stage1.json")
    _verify_sha(pace_dir / "opened_files_audit.json", pace_seal["opened_files_audit_sha256"])

    views_by_city = {str(v["city_key"]): v for v in registry["views"]}
    seal_views_by_city = {str(v["city"]): v for v in seal["views"] if str(v["city"]) in views_by_city}
    if set(seal_views_by_city.keys()) != set(views_by_city.keys()):
        raise ValueError(f"Missing registered two-city views in MGeo seal: {set(seal_views_by_city.keys())}")

    pace_views_by_vid = {str(v["view_id"]): v for v in pace_seal["views"]}

    combined: dict[str, list[dict[str, Any]]] = {}
    audits: dict[str, Any] = {}
    fold_summaries: dict[str, Any] = {}

    for city, vcfg in views_by_city.items():
        sv = seal_views_by_city[city]
        _verify_sha(STAGE / sv["pred_file"], sv["sha256"])
        mgeo_rows = _index_rows(read_json(STAGE / sv["pred_file"])["rows"])

        vid = str(vcfg["view_id"])
        pv = pace_views_by_vid[vid]
        pace_pred_p = pace_dir / pv["pred_file"]
        _verify_sha(pace_pred_p, pv["pred_sha256"])
        pace_doc = read_json(pace_pred_p)
        pace_rows = _index_rows(pace_doc["rows"])

        compiled = load_compiled_city_view(vcfg, registry)
        raw_packs_h = dict(compiled["u_hard_g1"])
        packs_h = dict(compiled["u_hard_g1"])
        ph_10 = compiled["g2_grid_packs"][(1.0, 0.0)][1]
        districts = [str(d) for d in compiled["districts"]]
        view_ckpt = REPO_ROOT / "checkpoints" / "pace_zone" / vid
        bundles = load_pace_city_bundles_cache(districts, view_ckpt)
        attach_public_cozone_to_packs(packs_h, bundles)
        attach_public_cozone_to_packs(ph_10, bundles)
        cozone = {d: set(tuple(p) for p in bundles[d]["cozone_pairs"]) for d in districts}

        current_meta: dict[tuple[str, str], tuple[int, str]] = {}
        mod3_by_key: dict[tuple[str, str], tuple[list[str], float]] = {}

        for d in districts:
            pk = packs_h[d]
            pk_raw = raw_packs_h[d]
            loc = STAGE / "folds" / city / d
            _verify_sha(loc / "complete.json", sv["folds"][d])
            info = read_json(loc / "complete.json")
            # These are the original fold artifacts consumed by score replay.
            for name in ("access.json", "predictions.json"):
                _verify_sha(loc / name, info["files"][name])
            _check_fold_access(read_json(loc / "access.json"), city, d, info["sources"])

            sources = [str(s) for s in info["sources"]]
            set_audit_stage(
                "train_source",
                target=d,
                allowed_sup_dir=compiled["sup_dir"],
                allowed_sources=sources,
                active_view=vid,
            )
            src_sup = load_three_source_supervision(compiled, vcfg, sources, d, fingerprint=True)
            tau0 = read_json(view_ckpt / d / "fold_calibration.json")["scorer_calibration"]["tau0"]
            psi = {sd: compute_psi_from_reach(bundles[sd]["m_reach"], tau0) for sd in districts}
            tpk_mod3, cal_mod3, info = calibrate_mgeo_mod3(
                loc, sv["folds"][d], ph_10, src_sup, sources, d, psi, cozone,
            )

            set_audit_stage("infer_target", target=d, active_view=f"{city}/{d}/replay")
            qs = np.asarray(pk["target_candidate_queries"], dtype=int)
            cal_lg = load_mgeo_target_scores(loc, info, pk)

            pr_mod3, aud_mod3, conf_mod3 = decode_target_unified(
                tpk_mod3,
                cal_mod3,
                qs,
                cal_lg.astype(np.float32),
                None,
                arm_label=MOD3,
                orig_manifest=pk.get("decision_manifest"),
                return_confidences=True,
            )
            assert aud_mod3["policy_violations"] == 0 and aud_mod3["empty_predictions"] == 0

            fold_pred = _index_rows(read_json(loc / "predictions.json"))
            independent_multi, pure_tau, _ = info["calibration"][PURE]
            rule_multi, rule_tau, _ = info["calibration"][RULE]
            b0, aud_b0 = predict_b0_policy_only(pk_raw, qs, orig_manifest=pk_raw.get("decision_manifest"))
            assert aud_b0["policy_violations"] == 0 and aud_b0["empty_predictions"] == 0

            for ri, (q, probs, baseline) in enumerate(zip(qs, sigmoid(cal_lg), b0)):
                key = (d, str(pk_raw["site_ids"][q]))
                if mgeo_rows.get(key) != fold_pred.get(key) or key not in fold_pred:
                    raise ValueError(f"Fold/city predictions disagree at {key}")
                independent = [pk_raw["school_ids"][i] for i in decode_pure_threshold_site(probs, pure_tau, independent_multi)]
                ruled = [pk_raw["school_ids"][i] for i in _decode_marginal_single_site(pk_raw, int(q), probs, rule_tau, rule_multi)]
                if mgeo_rows[key]["predictions"] != {PURE: independent, RULE: ruled, B0: baseline}:
                    raise ValueError(f"Prediction replay failed for {key}")
                current_meta[key] = (int(q), str(pk_raw["groups"][q]))
                mod3_by_key[key] = (pr_mod3[ri], round(float(conf_mod3[ri]), 6))

            _ = verify_manifest_zero_violations(
                pk_raw, qs, [mgeo_rows[(d, str(pk_raw["site_ids"][q]))]["predictions"][RULE] for q in qs],
                f"{d}::{RULE}", orig_manifest=pk_raw.get("decision_manifest"),
            )
            fold_summaries[f"{city}/{d}"] = {
                **info["target_scoring"],
                "rows": len(qs),
                "source_prior": info["sampling_prior"],
                "target_prior": info["directory_priors"][d],
                "calibration": info["calibration"],
                "mod3_disc_cfg": list(cal_mod3["disc_cfg"]),
                "mod3_base_cfg": dict(cal_mod3["base_cfg"]),
            }

        if set(current_meta) != set(mgeo_rows) or set(pace_rows) != set(current_meta):
            raise ValueError(f"Public site ID mismatch in {city}")

        audits[city] = {
            "public_rows": len(current_meta),
            "reproduced_lists_from_same_logits": 3 * len(current_meta),
            "reproduced_B0": len(current_meta),
        }
        combined[city] = []
        for key, (q, group) in current_meta.items():
            d, sid = key
            pk = packs_h[d]
            if (pace_rows[key]["q"], pace_rows[key]["group"]) != (q, group):
                raise ValueError(f"PACE public row metadata mismatch at {city}/{key}")
            mod3_pred, mod3_conf = mod3_by_key[key]
            pace_conf = float(pace_rows[key].get("confidences", {}).get(PACE, 1.0))
            pred = {
                **mgeo_rows[key]["predictions"],
                MOD3: mod3_pred,
                PACE: pace_rows[key]["predictions"][PACE],
            }
            if any(len(set(p)) != len(p) or not set(p) <= set(pk["school_ids"]) for p in pred.values()):
                raise ValueError(f"Invalid school IDs in {city}/{key}")
            combined[city].append({
                "district": d,
                "site_id": sid,
                "q": q,
                "group": group,
                "conf_mod3": mod3_conf,
                "conf_pace": pace_conf,
                "predictions": pred,
            })
    return combined, audits, fold_summaries


def _groups(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[(str(r["city_tag"]), str(r["district"]), str(r["group"]))].append(r)
    return out


def _fully_correct(items: list[dict[str, Any]], arm: str) -> bool:
    return all(set(r["predictions"][arm]) == set(r["gold"]) for r in items)


def _comparison(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    events: Counter[str] = Counter()
    for grp in _groups(rows).values():
        new, old = _fully_correct(grp, a), _fully_correct(grp, b)
        events["newly_exact"] += int(new and not old)
        events["lost_exact"] += int(old and not new)
    return {
        **paired_spatial_bootstrap_10000(rows, a, b),
        **events,
        "net_exact_groups": events["newly_exact"] - events["lost_exact"],
    }


def _write_report(
    out_md: Path,
    metrics: dict[str, dict[str, Any]],
    macro_2c: dict[str, dict[str, float]],
    deltas: dict[str, dict[str, Any]],
    aurc: dict[str, dict[str, Any]],
    audits: dict[str, Any],
) -> None:
    pl = metrics["Pooled_SZ_CS_5807g"]
    unk = metrics["Unknown_3252g"]
    kno = metrics["Known_2555g"]
    sz = metrics["Shenzhen_2045g"]
    cs = metrics["Changsha_3762g"]
    lines = [
        "# MGeo 基线、同解码器公平对照（`MGeo_Plus_Mod3`）与 `PACE-Zone` 两城八区盲测对比报告",
        "",
        f"- **评测规模**：深圳 `2,045` 组 + 长沙 `3,762` 组 = **`5,807` 个官方真值小区组**（组级未知 `{unk[PACE]['groups']:,}` 组 + 组级已知 `{kno[PACE]['groups']:,}` 组 = `{pl[PACE]['groups']:,}` 组）。",
        f"- **关键发现（同解码器控制变量检验）**：将封存 `MGeo` 校准对数几率接入同一 Module-03 期望 Jaccard 解码器（`MGeo_Plus_Mod3`），两城全量 Jaccard 从 `{pl[RULE]['jaccard_pct']:.2f}%` 跃升至 **`{pl[MOD3]['jaccard_pct']:.2f}%`**（`Exact` `{pl[RULE]['exact_full_groups']} -> {pl[MOD3]['exact_full_groups']}` 组），而 `PACE-Zone` 在此公平同解码器基线上进一步提升至 **`{pl[PACE]['jaccard_pct']:.2f}%`**（`{pl[PACE]['exact_full_groups']}` 组）。",
        "",
        "## 一、两城八区系统指标总表（`5,807` 组）",
        "",
        "Ex 先算每组中学校名单完全正确的点位比例，再在组间等权平均。括号内为所有点位均正确的整组数量。",
        "",
        "| 方法 | `5,807g` J% / Ex% (`#g`) | Set-F1% / P% / R% | 两城宏平均 J% | 深圳 `2,045g` J% / Ex% | 长沙 `3,762g` J% / Ex% | 未知 `3,252g` J% / Ex% | 已知 `2,555g` J% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in ARMS:
        lines.append(
            f"| `{a}` ({LABELS[a]}) | **{pl[a]['jaccard_pct']:.2f} / {pl[a]['exact_pct']:.2f}** (`{pl[a]['exact_full_groups']}`) | "
            f"{pl[a]['f1_pct']:.2f} / {pl[a]['precision_pct']:.2f} / {pl[a]['recall_pct']:.2f} | "
            f"{macro_2c[a]['macro_jaccard_pct']:.2f} | {sz[a]['jaccard_pct']:.2f} / {sz[a]['exact_pct']:.2f} | "
            f"{cs[a]['jaccard_pct']:.2f} / {cs[a]['exact_pct']:.2f} | "
            f"{unk[a]['jaccard_pct']:.2f} / {unk[a]['exact_pct']:.2f} | {kno[a]['jaccard_pct']:.2f} |"
        )

    lines.extend([
        "",
        "## 二、配对空间分块 Bootstrap（10,000 次 1 km 街区块重采样，含双侧 `p` 值）",
        "",
        "| 评测切片 | 方法对比 | ΔJ (pp) [95% CI] | ΔEx (pp) [95% CI] | 双侧 `p` (ΔJ) | 全对净增组数 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for scope in ("Pooled_SZ_CS_5807g", "Unknown_3252g", "Shenzhen_2045g", "Changsha_3762g"):
        for pair_k, z in deltas[scope].items():
            lo_j, hi_j = z["ci95_pp"]
            lo_e, hi_e = z["exact_ci95_pp"]
            p = z["p_value_two_sided"]
            p_text = "<0.0001" if p < 0.0001 else f"{p:.4f}"
            lines.append(
                f"| `{scope}` | `{pair_k}` | `{z['delta_jaccard_pp']:+.2f}` `[{lo_j:+.2f}, {hi_j:+.2f}]` | "
                f"`{z['delta_exact_pp']:+.2f}` `[{lo_e:+.2f}, {hi_e:+.2f}]` | `{p_text}` | `{z['net_exact_groups']:+d}` |"
            )

    lines.extend([
        "",
        "## 三、无偏选择性风险覆盖率（Exact Tie-Averaged `AURC`，越低越优）",
        "",
        "| 方法 | `5,807g` J-AURC / Ex-AURC (%) | `Unknown 3,252g` J-AURC / Ex-AURC (%) |",
        "| :--- | :---: | :---: |",
        f"| `{PACE}` | {aurc['Pooled_SZ_CS_5807g'][PACE]['aurc_jaccard_risk_pct']:.2f} / {aurc['Pooled_SZ_CS_5807g'][PACE]['aurc_exact_risk_pct']:.2f} | "
        f"{aurc['Unknown_3252g'][PACE]['aurc_jaccard_risk_pct']:.2f} / {aurc['Unknown_3252g'][PACE]['aurc_exact_risk_pct']:.2f} |",
        f"| `{MOD3}` | {aurc['Pooled_SZ_CS_5807g'][MOD3]['aurc_jaccard_risk_pct']:.2f} / {aurc['Pooled_SZ_CS_5807g'][MOD3]['aurc_exact_risk_pct']:.2f} | "
        f"{aurc['Unknown_3252g'][MOD3]['aurc_jaccard_risk_pct']:.2f} / {aurc['Unknown_3252g'][MOD3]['aurc_exact_risk_pct']:.2f} |",
        "",
        f"- **公开行对齐核验**：深圳 `{audits['shenzhen']['public_rows']:,}` 行、长沙 `{audits['changsha']['public_rows']:,}` 行（合计 `{audits['shenzhen']['public_rows'] + audits['changsha']['public_rows']:,}` 行）全部通过从原始校准 logits 的确定性回放校验。",
    ])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    out = parser.parse_args().output_dir.resolve()
    registry = load_registry()
    combined, audits, folds = verified_public_and_mod3(registry)
    print("[MGeo Stage-2] Verified two-city seals, source calibration, and MGeo_Plus_Mod3 replay.", flush=True)

    scored_by_city: dict[str, list[dict[str, Any]]] = {}
    for city, reader in (("shenzhen", _load_sz_scored_rows), ("changsha", _load_cs_scored_rows)):
        pub_idx = _index_rows(combined[city])
        rows_c = reader(STAGE, include_confidences=False)
        for row in rows_c:
            pr_rec = pub_idx[(str(row["district"]), str(row["site_id"]))]
            if pr_rec["group"] != row["group"]:
                raise ValueError(f"Group mismatch at {city}/{row['site_id']}")
            row["predictions"] = dict(pr_rec["predictions"])
            row["conf_mod3"] = float(pr_rec["conf_mod3"])
            row["conf_pace"] = float(pr_rec["conf_pace"])
        scored_by_city[city] = rows_c

    sz_rows = scored_by_city["shenzhen"]
    cs_rows = scored_by_city["changsha"]
    pooled_rows = [*sz_rows, *cs_rows]
    assert len(_groups(sz_rows)) == 2045 and len(_groups(cs_rows)) == 3762 and len(_groups(pooled_rows)) == 5807

    unk_pooled, kno_pooled = partition_rows_by_group_known(pooled_rows)
    unk_sz, _ = partition_rows_by_group_known(sz_rows)
    unk_cs, _ = partition_rows_by_group_known(cs_rows)

    scopes: dict[str, list[dict[str, Any]]] = {
        "Pooled_SZ_CS_5807g": pooled_rows,
        "Unknown_3252g": unk_pooled,
        "Known_2555g": kno_pooled,
        "Shenzhen_2045g": sz_rows,
        "Shenzhen_Unknown_1064g": unk_sz,
        "Changsha_3762g": cs_rows,
        "Changsha_Unknown_2188g": unk_cs,
    }
    metrics = {sk: {a: aggregate_groups_v13(rr, a) for a in ARMS} for sk, rr in scopes.items()}
    macro_2c = {
        a: compute_macro_2city(metrics["Shenzhen_2045g"][a], metrics["Changsha_3762g"][a])
        for a in ARMS
    }
    deltas = {
        sk: {f"{a} vs {b}": _comparison(scopes[sk], a, b) for a, b in PAIRS}
        for sk in ("Pooled_SZ_CS_5807g", "Unknown_3252g", "Shenzhen_2045g", "Changsha_3762g")
    }
    aurc = {
        sk: {
            PACE: compute_aurc(scopes[sk], PACE, "conf_pace"),
            MOD3: compute_aurc(scopes[sk], MOD3, "conf_mod3"),
        }
        for sk in ("Pooled_SZ_CS_5807g", "Unknown_3252g", "Shenzhen_2045g", "Changsha_3762g")
    }

    out.mkdir(parents=True, exist_ok=True)
    _write_report(out / "MGeo两城校正对比报告.md", metrics, macro_2c, deltas, aurc, audits)
    write_json_checked(
        out / "ledger.json",
        {
            "schema": "mgeo_sz_cs_5807g_stage2_ledger_v3",
            "stage1_sha256": sha256_file(STAGE / "seal_stage1.json"),
            "scorer_sha256": sha256_file(Path(__file__)),
            "metrics": metrics,
            "macro_2city": macro_2c,
            "comparisons": deltas,
            "aurc_risk_coverage": aurc,
            "id_alignment": audits,
            "folds": folds,
        },
        out,
    )
    print(
        f"[DONE] MGeo Stage-2 scored {metrics['Pooled_SZ_CS_5807g'][MOD3]['groups']} groups: "
        f"MGeo_Rule={metrics['Pooled_SZ_CS_5807g'][RULE]['jaccard_pct']:.2f}%, "
        f"MGeo_Plus_Mod3={metrics['Pooled_SZ_CS_5807g'][MOD3]['jaccard_pct']:.2f}%, "
        f"PACEZone_XGB={metrics['Pooled_SZ_CS_5807g'][PACE]['jaccard_pct']:.2f}% -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
