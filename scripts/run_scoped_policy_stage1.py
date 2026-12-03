"""Gold-blind Hangzhou scoped-policy trial using cached SA-SetTree scores."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import pickle
import sys
import time

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from multisource_zoning.audit_guard import (
    _GUARD_STATE, install_blind_audit_hook, load_registry, read_json, set_guard_stage, sha256_file,
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", default="hangzhou", choices=["hangzhou"])
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs/scoped_policy_study/base_cache")
    ap.add_argument("--evidence", type=Path, default=ROOT / "outputs/scoped_policy_study/evidence")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/scoped_policy_study/stage1_blind")
    args = ap.parse_args()
    out, cache, evidence_dir = args.out.resolve(), args.cache.resolve(), args.evidence.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "seal_stage1.json").exists():
        raise ValueError("Refusing to overwrite a sealed study; choose a new output directory")
    install_blind_audit_hook(write_root=out)
    import numpy as np
    from multisource_zoning.scoped_policy import (
        attach_scoped_evidence, evidence_arrays, expand_frozen_menu, freeze_query_menu,
        object_hash, shuffled_school_evidence,
    )
    from multisource_zoning.decoder_posterior import (
        _decode_site_indices_internal, _masked_pred_and_truth, _score_pred_map_on_sources, decode_target_unified,
    )
    from multisource_zoning.v13_data import load_compiled_city_view, load_three_source_supervision

    started = time.monotonic()
    registry = load_registry()
    view = next(v for v in registry["views"] if v["city_key"] == args.city)
    manifest = read_json(cache / "cache_manifest.json")
    # Only the fixed-menu plumbing was added after the original cache was made.
    permitted_code_drift = {"src/multisource_zoning/decoder_candidates.py", "src/multisource_zoning/decoder_posterior.py"}
    code_drift = []
    for rel, digest in manifest["input_hashes"].items():
        actual = sha256_file(ROOT / rel)
        if actual != digest:
            if rel not in permitted_code_drift:
                raise ValueError(f"Unexpected baseline input/model drift: {rel}")
            code_drift.append({"file": rel, "cache_sha256": digest, "current_sha256": actual})
    compiled = load_compiled_city_view(view, registry)
    ev = read_json(evidence_dir / "evaluated_evidence.json")
    clauses = read_json(evidence_dir / "compiled_clauses.json")
    ev_lookup = {(e["district"], e["site_id"]): e for e in ev}
    arms = ["Baseline", "RuleOnly", "MenuOnly", "CommunityOnly", "GeometryOnly", "Scoped"]
    ev_by_arm = {"CommunityOnly": ev, "GeometryOnly": ev, "Scoped": ev}
    modes = {"CommunityOnly": "community", "GeometryOnly": "geometry", "Scoped": "scoped"}
    shuffle_audits = {}
    for seed in registry["seeds"]:
        arm = f"Shuffled_{seed}"
        arms.append(arm)
        ev_by_arm[arm], shuffle_audits[arm] = shuffled_school_evidence(ev, clauses, seed)
        modes[arm] = "scoped"
    write_json(out / "shuffle_maps.json", shuffle_audits)
    historical_path = ROOT / "outputs/custom_tree_study_20261130/stage1_blind/predictions/predictions_hangzhou_pure_policy.json"
    hist_rows = read_json(historical_path)["rows"]
    historical = {(r["district"], r["site_id"]): r["predictions"]["SA_SetTree_AutoRegime"] for r in hist_rows}
    code_paths = [ROOT / "src/multisource_zoning" / n for n in (
        "scoped_policy.py", "decoder_candidates.py", "decoder_posterior.py", "decoder_constraints.py",
        "custom_set_tree.py", "v13_data.py", "audit_guard.py", "schemas.py")]
    code_paths += [Path(__file__).resolve(), ROOT / "scripts/prepare_scoped_policy_evidence.py"]
    input_paths = [p for p in evidence_dir.rglob("*") if p.is_file() and p.suffix not in (".png", ".log")]
    input_paths += [cache / "cache_manifest.json", historical_path]
    input_paths += [ROOT / rel for rel in manifest["input_hashes"] if rel.startswith("data/")]
    input_paths += list(cache.glob("*/*.pkl")) + list(cache.glob("*/baseline.json"))
    contract = {"schema": "scoped_policy_study_v1", "city": args.city, "view": view, "arms": arms,
        "model": "SA_SetTree_AutoRegime", "status": "development_comparison",
        "calibration": {"grid": [0, .5, 1, 2, 4], "selection": "source validation group Jaccard, fewer full-correct harms, smaller squared norm, lexicographic",
            "unobserved_sign_weight": 0, "seeds": registry["seeds"], "source_scores_are_tuning_only": True},
        "menu_rule": "RuleOnly native menu union closures of all positive supported schools and co-zoned bundles across real and shuffled arms; admit in both pools; scores unchanged in MenuOnly",
        "hard_evidence": "all prerequisites proven; no complete formula inferred from a fragment",
        "code_drift_since_original_cache": code_drift,
        "input_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in input_paths},
        "code_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in code_paths},
        "coverage": read_json(evidence_dir / "coverage_summary.json")}
    write_json(out / "study_contract.json", contract)
    all_rows, fold_audits = [], {}

    for target in compiled["districts"]:
        fold_started = time.monotonic()
        sources = [d for d in compiled["districts"] if d != target]
        source_sup = load_three_source_supervision(compiled, view, sources, target)
        active_key = f"{view['view_id']}/{target}"
        # Separate per-fold access records, in addition to the process-wide guard.
        set_guard_stage("fit_source", target, compiled["sup_dir"], allowed_sources=sources,
                        allow_supervision=True, active_view=active_key)
        expected_sup = {f"{view['source_supervision_dir']}/{s}.npz" for s in sources}
        # The loader recorded these under view_id; reread hashes only while this fold permits them.
        sup_hashes = {d: sha256_file(compiled["sup_dir"] / f"{d}.npz") for d in sources}
        fold_cache = cache / target
        old = read_json(fold_cache / "baseline.json")
        if sup_hashes != old["source_supervision_hashes"]:
            raise ValueError("Source supervision differs from the cached baseline")
        for name, key in (("scores.pkl", "scores_sha256"), ("decoder.pkl", "decoder_sha256")):
            if sha256_file(fold_cache / name) != old[key]:
                raise ValueError(f"Cache artifact changed: {target}/{name}")
        with (fold_cache / "scores.pkl").open("rb") as f:
            scores = pickle.load(f)
        with (fold_cache / "decoder.pkl").open("rb") as f:
            cal = pickle.load(f)
        grid_key = tuple(cal["selected_pubref_weights"])
        channel_index = {"soft": 0, "hard": 1}[cal["chosen_policy_channel"]]
        orig_packs = compiled["g2_grid_packs"][grid_key][channel_index]
        packs, attachment_audits = {}, {}
        for d, pk in orig_packs.items():
            if list(scores["school_axes"][d]) != list(pk["school_ids"]):
                raise ValueError("School axis drift")
            packs[d], attachment_audits[d] = attach_scoped_evidence(pk, ev)
        for d in sources:
            np.testing.assert_array_equal(source_sup[d]["va_idx"], scores["source_validation_indices"][d])
        queries = np.asarray(scores["target_queries"], dtype=int)
        np.testing.assert_array_equal(queries, packs[target]["target_candidate_queries"])
        arrays = {a: {d: evidence_arrays(packs[d], es, modes[a]) for d in packs} for a, es in ev_by_arm.items()}
        kw = {k: cal[k] for k in ("alpha_sp", "base_cfg", "disc_cfg", "theta", "tau_rc", "cozoning_prop_cfg", "comm_prior_weight", "ref_k")}
        kw["ablation_regime"] = cal.get("ablation_regime")

        def decode_one(d, ri, q, logits, att, menu=None):
            return set(_decode_site_indices_internal(packs[d], logits, att, None, int(q),
                cal["source_dist_priors"][d], frozen_menu=menu, **kw)[0])

        native_menus, menus, menu_change = {}, {}, {}
        for d in packs:
            is_tgt = d == target
            qs = queries if is_tgt else source_sup[d]["va_idx"]
            lg = scores["tgt_lg"] if is_tgt else scores["va_lg"][d]
            att = scores["tgt_at"] if is_tgt else scores["va_at"][d]
            prior = cal["target_pool_regime"] if is_tgt else cal["source_dist_priors"][d]
            native_menus[d], menus[d], menu_change[d] = {}, {}, []
            bundles = [c["school_ids"] for c in clauses["clauses"] if c["district"] == d]
            for q0, ri in zip(qs, range(len(qs))):
                q = int(q0)
                menu = freeze_query_menu(packs[d], q, lg[ri], None if att is None else att[ri], cal, prior)
                if menu is None:
                    continue
                native_menus[d][q] = menu
                added_bundles = []
                for arm in ev_by_arm:
                    positive_ids = {packs[d]["school_ids"][s] for s in np.flatnonzero(arrays[arm][d][0][q])}
                    added_bundles.extend([[s] for s in sorted(positive_ids)])
                    if arm in shuffle_audits:
                        mp = shuffle_audits[arm]["districts"].get(d, {}).get("mapping", {})
                        arm_bundles = [[mp.get(s, s) for s in b] for b in bundles]
                    else:
                        arm_bundles = bundles
                    added_bundles.extend(b for b in arm_bundles if set(b) <= positive_ids)
                expanded = expand_frozen_menu(menu, packs[d], q, added_bundles)
                menus[d][q] = expanded
                if expanded != menu:
                    menu_change[d].append(q)
            print(f"{target}: {d} frozen={len(menus[d])} expanded={len(menu_change[d])}", flush=True)

        # Exact replay and fixed-menu zero-correction assertions use the normal target entrypoint.
        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=active_key)
        target_pk = packs[target]
        original_pk = orig_packs[target]
        base_preds, base_audit = decode_target_unified(original_pk, cal, queries, scores["tgt_lg"], scores["tgt_at"], arm_label="Baseline")
        cached_preds = [r["prediction"] for r in old["rows"]]
        if base_preds != cached_preds:
            raise AssertionError("Default decoder no longer reproduces the cached baseline")
        historical_diff = [target_pk["site_ids"][int(q)] for q, pr in zip(queries, base_preds)
            if set(pr) != set(historical[(target, target_pk["site_ids"][int(q)])])]
        rule_preds, rule_audit = decode_target_unified(target_pk, cal, queries, scores["tgt_lg"], scores["tgt_at"], arm_label="RuleOnly")
        native_zero, _ = decode_target_unified(target_pk, cal, queries, scores["tgt_lg"], scores["tgt_at"],
            arm_label="RuleOnlyFrozenZero", frozen_menu_by_query=native_menus[target])
        if native_zero != rule_preds:
            raise AssertionError("Frozen native menu changed zero-correction predictions")
        menu_preds, menu_audit = decode_target_unified(target_pk, cal, queries, scores["tgt_lg"], scores["tgt_at"],
            arm_label="MenuOnly", frozen_menu_by_query=menus[target])

        # No target labels or Stage-2 files are opened. Source validation is a tuning set.
        set_guard_stage("fit_source", target, compiled["sup_dir"], allowed_sources=sources,
                        allow_supervision=True, active_view=active_key)
        source_base = {}
        for d in sources:
            at = scores["va_at"][d]
            for ri, q0 in enumerate(source_sup[d]["va_idx"]):
                q = int(q0)
                source_base[d, ri] = decode_one(d, ri, q, scores["va_lg"][d][ri], None if at is None else at[ri], menus[d].get(q))
        source_metric = _score_pred_map_on_sources(packs, source_sup, sources, source_base)

        def full_correct(predmap):
            grouped = defaultdict(list)
            for d in sources:
                for ri, q in enumerate(source_sup[d]["va_idx"]):
                    p, y = _masked_pred_and_truth(packs[d], source_sup[d], int(q), predmap[d, ri])
                    if y:
                        grouped[d, str(packs[d]["groups"][int(q)])].append(p == y)
            return {k for k, vals in grouped.items() if all(vals)}

        source_full = full_correct(source_base)
        fits, curves = {}, {}
        effective = {}
        for arm in ev_by_arm:
            affected = [(d, ri, int(q)) for d in sources for ri, q in enumerate(source_sup[d]["va_idx"])
                if any(arr[q].any() for arr in arrays[arm][d])]
            has_pos = any(arrays[arm][d][0][q].any() for d, _, q in affected)
            has_neg = any(arrays[arm][d][1][q].any() for d, _, q in affected)
            trials = []
            for bp, bn in itertools.product([0, .5, 1, 2, 4] if has_pos else [0], [0, .5, 1, 2, 4] if has_neg else [0]):
                predmap = dict(source_base)
                if bp or bn:
                    for d, ri, q in affected:
                        pos, neg = arrays[arm][d]
                        lg = scores["va_lg"][d][ri] + bp * pos[q] - bn * neg[q]
                        at = scores["va_at"][d]
                        predmap[d, ri] = decode_one(d, ri, q, lg, None if at is None else at[ri], menus[d].get(q))
                metrics = _score_pred_map_on_sources(packs, source_sup, sources, predmap)
                trials.append({"beta_support": bp, "beta_exclude": bn, "metrics": metrics,
                    "full_correct_harms": len(source_full - full_correct(predmap)),
                    "changed_validation_queries": sum(predmap[k] != source_base[k] for k in source_base)})
            chosen = min(trials, key=lambda r: (-round(r["metrics"]["jaccard"], 12), r["full_correct_harms"],
                r["beta_support"]**2 + r["beta_exclude"]**2, r["beta_support"], r["beta_exclude"]))
            fits[arm], curves[arm] = chosen, trials
            effective[arm] = {"source_validation_trigger_queries": len(affected),
                "source_positive_observed": has_pos, "source_negative_observed": has_neg,
                "target_trigger_queries": sum(any(a[int(q)].any() for a in arrays[arm][target]) for q in queries),
                "raw_target_trigger_queries": sum(any(ev0["hints"][modes[arm]][f] for f in ("support", "exclude")) for ev0 in ev_by_arm[arm] if ev0["district"] == target)}
            print(f"{target}: {arm} source_hits={len(affected)} beta=({chosen['beta_support']},{chosen['beta_exclude']}) source_J={chosen['metrics']['jaccard']:.6f}", flush=True)

        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=active_key)
        predictions = {"Baseline": base_preds, "RuleOnly": rule_preds, "MenuOnly": menu_preds}
        audits = {"Baseline": base_audit, "RuleOnly": rule_audit, "MenuOnly": menu_audit}
        for arm, fit in fits.items():
            pos, neg = arrays[arm][target]
            lg = scores["tgt_lg"] + fit["beta_support"] * pos[queries] - fit["beta_exclude"] * neg[queries]
            predictions[arm], audits[arm] = decode_target_unified(target_pk, cal, queries, lg, scores["tgt_at"],
                arm_label=arm, frozen_menu_by_query=menus[target])
            for ri, q in enumerate(queries):
                correction = fit["beta_support"] * pos[q] - fit["beta_exclude"] * neg[q]
                if not correction.any() and predictions[arm][ri] != menu_preds[ri]:
                    raise AssertionError("Soft evidence changed a query with zero correction")
            if fit["beta_support"] == fit["beta_exclude"] == 0 and predictions[arm] != menu_preds:
                raise AssertionError("Zero-weight arm did not reproduce MenuOnly")
        for ri, q0 in enumerate(queries):
            q = int(q0)
            sid = target_pk["site_ids"][q]
            rr = original_pk["rule_records"][q]
            row = {"district": target, "q": q, "query_index": ri, "site_id": sid, "group": str(target_pk["groups"][q]),
                "original_rule_known": bool(rr["rule_known"] and rr["rule_school_ids"]),
                "predictions": {arm: predictions[arm][ri] for arm in arms},
                "effective_evidence": {arm: {"support": [target_pk["school_ids"][s] for s in np.flatnonzero(arrays[arm][target][0][q])],
                    "exclude": [target_pk["school_ids"][s] for s in np.flatnonzero(arrays[arm][target][1][q])]} for arm in ev_by_arm},
                "menu_expanded": q in menu_change[target],
                "evidence_trace_ref": {"path": (evidence_dir / "evaluated_evidence.json").relative_to(ROOT).as_posix(), "key": [target, sid]}}
            all_rows.append(row)
        with (out / f"menus_{target}.pkl").open("wb") as f:
            pickle.dump({"school_axes": scores["school_axes"], "native": native_menus, "common": menus,
                         "decoder": cal, "source_validation_indices": scores["source_validation_indices"], "target_queries": queries}, f, protocol=5)
        fold_audits[target] = {"sources": sources, "source_supervision_sha256": sup_hashes,
            "opened_supervision": sorted(expected_sup), "attachment_audits": attachment_audits,
            "baseline_cached_exact_replay": True, "historical_changed_sites": historical_diff,
            "source_MenuOnly_metrics": source_metric, "fits": fits, "calibration_curves": curves,
            "effective_evidence": effective, "expanded_query_indices": menu_change, "arm_audits": audits,
            "selected_decoder": {k: cal[k] for k in ("selected_pubref_weights", "chosen_policy_channel", "disc_cfg")},
            "seconds": time.monotonic() - fold_started}
        write_json(out / f"fold_{target}.json", fold_audits[target])
        print(f"{target}: complete in {time.monotonic()-fold_started:.1f}s; historical differences={len(historical_diff)}", flush=True)
        del source_sup, source_base, scores

    if len(all_rows) != view["expected_stage1_rows"]:
        raise AssertionError("Target cohort row count changed")
    write_json(out / "predictions/predictions_hangzhou_pure_policy.json", {
        "schema": "scoped_policy_predictions_v1", "view_id": view["view_id"], "arms": arms,
        "rows_count": len(all_rows), "fold_audits": fold_audits, "rows": all_rows})
    # Hashing opened inputs is included in access tracking before the access report is frozen.
    for rel, digest in contract["input_sha256"].items():
        if sha256_file(ROOT / rel) != digest:
            raise ValueError(f"Input changed during study: {rel}")
    for rel, digest in contract["code_sha256"].items():
        if sha256_file(ROOT / rel) != digest:
            raise ValueError(f"Code changed during study: {rel}")
    write_json(out / "opened_files_audit.json", {"opened_files": sorted(_GUARD_STATE["opened_files"]),
        "by_stage_view": {k: sorted(v) for k, v in _GUARD_STATE["opened_by_view"].items()}})
    artifact_paths = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".json", ".pkl")]
    seal = {"schema": "scoped_policy_stage1_seal_v1", "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": time.monotonic() - started,
        "files": {p.relative_to(out).as_posix(): sha256_file(p) for p in artifact_paths}}
    write_json(out / "seal_stage1.json", seal)
    print(f"SEALED {len(all_rows)} rows / {len(arms)} arms; {out}", flush=True)


if __name__ == "__main__":
    main()
