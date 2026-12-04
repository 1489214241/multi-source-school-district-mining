"""Cross-Platform Console Entry Points (`cli.py`).

Exposes standard `pip install .` console scripts (`msz-inspect`, `msz-demo`, `msz-stage1`, `msz-stage2`)
defaulting to the finalized two-city (`5,807g`, Shenzhen + Changsha) `PACE-Zone` (`PACEZone_XGB`) pipeline
across Linux, macOS, and Windows, with `--legacy-set-tabm` available for the `Set-TabM` runner/evaluator.
"""
from __future__ import annotations

import argparse
import csv
from functools import cache, lru_cache
import gzip
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

from .audit_guard import load_registry, resolve_repo_root
from .compiler import PolicySpatialCompiler
from .evaluator import run_full_stage2_evaluation
from .pipeline import PACEZoneScorer, PolicySpatialPipeline
from .schemas import FeasibleSpace
from .set_tabm import SetTabMScorer

_CATALOG = Path("data/tabular_catalog")
_GOLD = Path("data/gold/tabular_labels")
_PACE_STAGE1_REL = Path("outputs/pace_zone_final_20261203/stage1_blind/predictions")
_LEGACY_STAGE1_REL = Path("outputs/stage1_blind/predictions")
_LEGACY_INSPECT_ARMS = ("B0_PolicyOnly", "SetTabM_AutoRegime")
_DEFAULT_SITE_IDS = ("bd09:a8fef3a62a03af6fae773137", "bd09:c1486861cd17467ee9af8392")


def _city_zh_to_key() -> dict[str, str]:
    return {str(v["city_name_zh"]): str(v["city_key"]) for v in load_registry()["views"]}


@cache
def _read_csv(root: Path, rel_path: Path) -> list[dict[str, str]]:
    with (root / rel_path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _read_json(root: Path, rel_path: Path) -> dict | list:
    with (root / rel_path).open(encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=2)
def _read_pack(root: Path, rel_path: Path) -> dict:
    with gzip.open(root / rel_path, "rb") as f:
        return pickle.load(f)["u_hard_g1"]


@lru_cache(maxsize=4)
def _read_predictions(root: Path, rel_path: Path) -> dict[tuple[str, str], dict]:
    doc = _read_json(root, rel_path)
    assert isinstance(doc, dict)
    return {(r["district"], r["site_id"]): r for r in doc["rows"]}


def _select_site(sites: list[dict[str, str]], *, district: str | None, site_id: str | None = None, name: str | None = None) -> dict[str, str]:
    pool = [r for r in sites if not district or r["district"] == district]
    if site_id is not None:
        matches = [r for r in pool if r["site_id"] == site_id]
    else:
        matches = [r for r in pool if r["name"] == name]
        if not matches and name:
            matches = [r for r in pool if name in r["name"]]
    if not matches:
        raise ValueError(f"未找到匹配小区（{district or '全部行政区'}，{site_id or name}）")
    if len(matches) > 1:
        menu = "\n".join(f"  {r['district']}  {r['name']}  {r['site_id']}" for r in matches[:12])
        raise ValueError(f"匹配到 {len(matches)} 个点位，请用 --district 和 --site-id 指定。\n候选示例\n{menu}")
    return matches[0]


def _inspect_one_site(root: Path, site: dict[str, str], *, legacy_set_tabm: bool = False) -> None:
    city, district, site_id = site["city"], site["district"], site["site_id"]
    cities_map = _city_zh_to_key()
    if city not in cities_map:
        raise ValueError(f"当前定稿仓库仅包含 {sorted(cities_map.keys())}，不支持城市：{city}")
    city_key = cities_map[city]
    q = int(site["row_index"])
    names = {
        r["school_id"]: r["name"] if r["district"] == district else f"{r['name']}（{r['district']}）"
        for r in _read_csv(root, _CATALOG / "schools.csv")
        if r["city"] == city and (city == "长沙" or r["district"] == district)
    }
    pack_path = Path("data") / city_key / "compiled_v13" / f"{district}_pack.pkl.gz"
    pack = _read_pack(root, pack_path)
    if (pack["site_ids"][q], pack["groups"][q]) != (site_id, site["group_id"]):
        raise ValueError(f"{district}/{site_id} 的编译行与 sites.csv 不一致")
    ids, rr = pack["school_ids"], pack["rule_records"][q]
    distances, votes = pack["dist_qs"][q], pack["ok_votes"][q]
    inc, exc = set(pack["inc_sets"][q]), set(pack["exc_sets"][q])
    nearest = sorted(
        (i for i, valid in enumerate(pack["valid_camp"]) if valid and i not in exc),
        key=lambda i: (distances[i], i),
    )[:5]
    print(f"\n{city} · {district} · {site['name']}  [{site_id}]")
    print(f"1. 公开档案与条款  {_CATALOG.as_posix()}/{{sites.csv,schools.csv,policy.csv}}")
    print(f"   row_index={q}  group_id={site['group_id']}  行政归属={site['administrative_district']}")
    print(f"   x={site['x']} m  y={site['y']} m  EPSG:{site['epsg']}")

    related_ids = {ids[i] for i in inc} | set(rr["rule_school_ids"]) | set(rr["comm_scope_compatible_school_ids"])
    nearest_ids = {ids[i] for i in nearest}
    name = site["name"]
    clauses = [r for r in _read_csv(root, _CATALOG / "policy.csv") if r["district"] == district]
    hits = [r for r in clauses if name and name in r["text"]]
    if hits:
        print(f"同区政策原文含完整小区名的条款（{len(hits)} 条）")
    else:
        print("同区政策原文中未找到完整小区名。")
        hits = [r for r in clauses if r["school_id"] in related_ids]
        relation = "编译规则关联学校"
        if not hits:
            hits = [r for r in clauses if r["school_id"] in nearest_ids]
            relation = "附近候选学校"
        if hits:
            print(f"{relation}的同区条款摘录（显示 {min(3, len(hits))}/{len(hits)} 条）")
            hits = hits[:3]
    for r in hits:
        content = " ".join(r["text"].split())
        width = max(100, len(name) + 48)
        start = max(0, min(content.find(name) - 24, len(content) - width))
        end = start + width
        excerpt = ("…" if start else "") + content[start:end] + ("…" if end < len(content) else "")
        print(f"  {names[r['school_id']]} [{r['school_id']}, entry={r['entry']}, {r['kind']}, {r['year']}] {excerpt}")

    print(f"2. 模块① 编译证据  {pack_path.as_posix()}  [u_hard_g1]")
    print(f"   rule_known={rr['rule_known']}  decision_reason={rr['decision_reason']}")
    for title, indices in (("必含 inc_sets", inc), ("必排 exc_sets", exc)):
        print(f"   {title}（{len(indices)} 所）{'、'.join(names[ids[i]] for i in sorted(indices)) or '无'}")
    print("   距离最近的至多 5 所候选（有校址坐标且未被排除），ok_votes 为基础政策参考池投票")
    for i in nearest:
        print(f"   dist_qs={distances[i]:8.1f} m  ok_votes={votes[i]:.4f}  {names[ids[i]]}")

    pred_fn = f"predictions_{city_key}_pure_policy.json"
    pace_pred_path = _PACE_STAGE1_REL / pred_fn
    legacy_pred_path = _LEGACY_STAGE1_REL / pred_fn
    use_pace = (not legacy_set_tabm) and (root / pace_pred_path).is_file()

    if use_pace:
        pred_path = pace_pred_path
        row = _read_predictions(root, pred_path)[district, site_id]
        if (row["q"], row["group"]) != (q, site["group_id"]):
            raise ValueError(f"{district}/{site_id} 的封存预测与 sites.csv 不一致")
        predictions: dict[str, list[str]] = {}
        if (root / legacy_pred_path).is_file():
            leg_map = _read_predictions(root, legacy_pred_path)
            if (district, site_id) in leg_map and "B0_PolicyOnly" in leg_map[district, site_id].get("predictions", {}):
                predictions["B0_PolicyOnly"] = leg_map[district, site_id]["predictions"]["B0_PolicyOnly"]
        if "PACEZone_XGB" in row["predictions"]:
            predictions["PACEZone_XGB"] = row["predictions"]["PACEZone_XGB"]
        for arm_k, arm_v in row["predictions"].items():
            if arm_k not in predictions:
                predictions[arm_k] = arm_v
        print(f"3. 模块②③ 封存盲态预测 (PACE-Zone)  {pred_path.as_posix()}")
        for arm, picked in predictions.items():
            print(f"   {arm}（{len(picked)} 所）{'、'.join(names.get(s, s) for s in picked) or '空集'}")
        conf_pace = row.get("confidences", {}).get("PACEZone_XGB")
        if conf_pace is not None:
            psi_str = f"  psi_pace={float(row['psi_pace']):.4f}" if "psi_pace" in row else ""
            print(f"   PACEZone_XGB 置信度 conf={float(conf_pace):.6f}{psi_str}")
    else:
        pred_path = legacy_pred_path
        row = _read_predictions(root, pred_path)[district, site_id]
        if (row["q"], row["group"]) != (q, site["group_id"]):
            raise ValueError(f"{district}/{site_id} 的封存预测与 sites.csv 不一致")
        predictions = {arm: row["predictions"][arm] for arm in _LEGACY_INSPECT_ARMS}
        print(f"3. 模块②③ 封存盲态预测  {pred_path.as_posix()}")
        for arm, picked in predictions.items():
            print(f"   {arm}（{len(picked)} 所）{'、'.join(names[s] for s in picked) or '空集'}")
        print(f"   SetTabM_AutoRegime 期望 Jaccard 置信度 ej_conf_auto={row['ej_conf_auto']:.6f}")

    print(f"4. Stage-2 官方真值与单点得分  {_GOLD.as_posix()}/{{label_status.csv,labels.csv}}")
    status = next(r["status"] for r in _read_csv(root, _GOLD / "label_status.csv") if (r["district"], r["site_id"]) == (district, site_id))
    truth = {r["school_id"] for r in _read_csv(root, _GOLD / "labels.csv") if (r["district"], r["site_id"]) == (district, site_id)}
    print(f"   status={status}  官方学校（{len(truth)} 所）{'、'.join(names[s] for s in sorted(truth)) or '无记录'}")
    if status != "mapped":
        print("   Jaccard / Exact 不计分（没有可用于主评测的完整真值）。")
        return
    if not truth:
        raise ValueError(f"{district}/{site_id} 标为 mapped，但 labels.csv 没有学校")
    eval_preds = {arm: set(s_ids) for arm, s_ids in predictions.items()}
    for arm, pred in eval_preds.items():
        inter, union = len(pred & truth), len(pred | truth)
        print(f"   {arm}  Jaccard={inter}/{union} ({inter / union:.2%})  Exact={int(pred == truth)}")


def inspect_main(argv: list[str] | None = None, *, root: Path | None = None) -> None:
    """Read-only walkthrough of real estate policy clauses, compiled IR, blind predictions, and Stage-2 Gold."""
    parser = argparse.ArgumentParser(description="只读回看一个代表点的公开条款、编译证据、封存预测与赛后真值。")
    parser.add_argument("--district", help="模型输入分区，如 龙华区")
    parser.add_argument(
        "--legacy-set-tabm",
        action="store_true",
        help="回看早期 Set-TabM (outputs/stage1_blind) 预测而非默认 PACE-Zone (outputs/pace_zone_final_20261203/stage1_blind)",
    )
    query = parser.add_mutually_exclusive_group()
    query.add_argument("--site-id", help="sites.csv 中的完整 site_id")
    query.add_argument("--name", help="小区名，优先精确匹配，其次按子串查找")
    args = parser.parse_args(argv)
    ws_root = (root or resolve_repo_root()).resolve()
    sites = _read_csv(ws_root, _CATALOG / "sites.csv")
    try:
        if args.site_id is not None or args.name is not None:
            cases = [_select_site(sites, district=args.district, site_id=args.site_id, name=args.name)]
        elif args.district:
            parser.error("指定 --district 后请同时指定 --site-id 或 --name")
        else:
            cases = [_select_site(sites, district="龙华区", site_id=sid) for sid in _DEFAULT_SITE_IDS]
    except ValueError as exc:
        parser.error(str(exc))
    for site in cases:
        _inspect_one_site(ws_root, site, legacy_set_tabm=bool(args.legacy_set_tabm))


def make_synthetic_district(compiler: PolicySpatialCompiler, district_id: str, seed: int, with_labels: bool):
    rng = np.random.default_rng(seed)
    n_sites, n_schools = 48, 6
    coords = rng.uniform(0.0, 2500.0, size=(n_sites, 2)).astype(np.float32)
    school_coords = rng.uniform(200.0, 2300.0, size=(n_schools, 2)).astype(np.float32)
    groups = np.array([f"{district_id}_G{i // 2}" for i in range(n_sites)])
    site_ids = [f"{district_id}_S{i}" for i in range(n_sites)]
    school_ids = [f"{district_id}_SCH{s}" for s in range(n_schools)]

    d_mat = np.linalg.norm(coords[:, None, :] - school_coords[None, :, :], axis=-1)
    true_y = np.zeros((n_sites, n_schools), dtype=np.float32)
    feasible_spaces = []
    for q in range(n_sites):
        order = np.argsort(d_mat[q])
        s0, s1 = int(order[0]), int(order[1])
        if q % 5 == 0:
            true_y[q, [s0, s1]] = 1.0
            feasible_spaces.append(FeasibleSpace(shared_edges=((s0, s1), (s1, s0))))
        elif q % 7 == 0:
            true_y[q, s0] = 1.0
            feasible_spaces.append(FeasibleSpace(rule_known=True, rule_schools=(s0,), closed_proved=True))
        else:
            true_y[q, s0] = 1.0
            feasible_spaces.append(FeasibleSpace(exclude=(int(order[-1]),)))

    ref_idx = np.arange(0, 12)
    return compiler.compile_district(
        district_id=district_id,
        site_ids=site_ids,
        school_ids=school_ids,
        groups=groups,
        coords=coords,
        school_coords=school_coords,
        feasible_spaces=feasible_spaces,
        frozen_ref_indices=ref_idx,
        frozen_ref_labels=true_y[ref_idx],
        labels=true_y if with_labels else None,
    )


def demo_main(argv: list[str] | None = None) -> None:
    """Run minimal self-contained synthetic 3-source -> 1-target pipeline contract check."""
    parser = argparse.ArgumentParser(description="Run synthetic 3-source -> 1-target PACE-Zone pipeline contract check.")
    parser.add_argument(
        "--legacy-set-tabm",
        action="store_true",
        help="Use SetTabMScorer instead of default PACEZoneScorer.",
    )
    args = parser.parse_args(argv)

    comp = PolicySpatialCompiler()
    sources = [make_synthetic_district(comp, f"SRC_{i}", 100 + i, with_labels=True) for i in range(3)]
    target = make_synthetic_district(comp, "TGT_HELD_OUT", 999, with_labels=False)

    scorer = SetTabMScorer(steps=60) if args.legacy_set_tabm else PACEZoneScorer(num_boost_round=60)
    pipe = PolicySpatialPipeline(compiler=comp, scorer=scorer)
    pipe.fit(sources)
    res = pipe.predict(target)

    assert res.policy_violations == 0 and res.empty_predictions == 0
    print(
        f"[Demo PASS] model={scorer.name}, district={res.district_id}, sites={len(res.site_ids)}, "
        f"violations={res.policy_violations}, empties={res.empty_predictions}, "
        f"mean_ej_conf={float(res.expected_jaccard_conf.mean()):.4f}"
    )


def _split_legacy_flag(argv: list[str] | None) -> tuple[bool, list[str]]:
    raw = list(sys.argv[1:] if argv is None else argv)
    legacy = "--legacy-set-tabm" in raw
    forwarded = [a for a in raw if a != "--legacy-set-tabm"]
    return legacy, forwarded


def _run_script_subprocess(script_path: Path, forwarded_args: list[str], ws_root: Path) -> None:
    if not script_path.is_file():
        raise FileNotFoundError(
            f"Runner requires workspace checkout with `{script_path.relative_to(ws_root).as_posix()}` (resolved root: {ws_root}). "
            "Set MULTISOURCE_ZONING_ROOT or cd into the repository root."
        )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    rc = subprocess.call([sys.executable, "-B", "-X", "utf8", "-u", str(script_path), *forwarded_args], env=env)
    if rc != 0:
        raise SystemExit(rc)


def stage2_main(argv: list[str] | None = None) -> None:
    """Run Stage-2 Gate-A blind seal audit and Gate-B 5,807-group PACE-Zone exact evaluation (or `--legacy-set-tabm`)."""
    ws_root = resolve_repo_root()
    legacy, forwarded = _split_legacy_flag(argv)
    if not legacy:
        _run_script_subprocess(ws_root / "scripts" / "run_pace_zone_stage2.py", forwarded, ws_root)
        return

    parser = argparse.ArgumentParser(description="Evaluate the sealed Set-TabM and classical baselines.")
    parser.add_argument("--stage1-dir", type=Path, default=ws_root / "outputs" / "stage1_blind")
    parser.add_argument("--output-dir", type=Path, default=ws_root / "outputs" / "verification")
    args = parser.parse_args(forwarded)
    ledger = run_full_stage2_evaluation(args.stage1_dir.resolve(), args.output_dir.resolve())

    print("=== [Stage-2 GATE-A & PURE-POLICY SZ+CS 5,807g EVALUATION PASS] ===")
    aurc_pool = ledger.get("selective_aurc_5807g", {}).get("Pooled_SZ_CS_5807g", {})
    for arm in ledger["metrics_by_scope"]["Pooled_SZ_CS_5807g"]:
        pl = ledger["metrics_by_scope"]["Pooled_SZ_CS_5807g"][arm]
        mc = ledger["macro_2city"][arm]
        sz = ledger["metrics_by_scope"]["Shenzhen_2045g"][arm]
        cs = ledger["metrics_by_scope"]["Changsha_3762g"][arm]
        unk = ledger["metrics_by_scope"]["Unknown_3252g"][arm]
        aurc_s = ""
        if arm in aurc_pool:
            aurc = aurc_pool[arm]["ExpectedJaccard_Conf"]["aurc_jaccard_risk_pct"]
            aurc_s = f" | J-AURC={aurc:.2f}%"
        print(
            f"  {arm:22s}: SZ={sz['jaccard_pct']:.2f}%/{sz['exact_pct']:.2f}% | "
            f"CS={cs['jaccard_pct']:.2f}%/{cs['exact_pct']:.2f}% | "
            f"2C-Macro={mc['macro_jaccard_pct']:.2f}% | Pooled={pl['jaccard_pct']:.2f}%/{pl['exact_pct']:.2f}% | "
            f"Unk={unk['jaccard_pct']:.2f}%{aurc_s}"
        )


def stage1_main(argv: list[str] | None = None) -> None:
    """Launch Stage-1 Gold-blind `PACE-Zone` runner in a clean `-B -X utf8` process (or `--legacy-set-tabm`)."""
    ws_root = resolve_repo_root()
    legacy, forwarded = _split_legacy_flag(argv)
    script_name = "run_stage1_blind.py" if legacy else "run_pace_zone_stage1.py"
    _run_script_subprocess(ws_root / "scripts" / script_name, forwarded, ws_root)
