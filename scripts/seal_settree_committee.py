"""Merge sealed predictions by identity and select equal-weight Jaccard medoids."""
from fractions import Fraction
from pathlib import Path

from run_official_settree_blind import ROOT, ARMS, atomic
from multisource_zoning.audit_guard import (
    _GUARD_STATE, install_blind_audit_hook, load_registry, read_json, sha256_file,
)

STUDY = ROOT / "outputs/official_settree_20261201"
OUT = STUDY / "paired_predictions"
PRIOR = [ROOT / "outputs" / d / "stage1_blind" for d in
         ("degbest_study_20261130", "custom_tree_study_20261130")]
STRONG = ("DE_GBeST_AutoRegime", "SA_SetTree_AutoRegime", "Fair_XGBoost_AutoRegime")
COMMITTEES = {"Committee3": STRONG, **{"Committee4_" + a: (*STRONG, a) for a in ARMS}}


def medoid(lists):
    sets = [frozenset(p) for p in lists]
    if not all(sets):
        raise ValueError("Empty member prediction")
    totals = [sum(Fraction(len(a & b), len(a | b)) for b in sets) for a in sets]
    return lists[totals.index(max(totals))]


def verified(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Digest mismatch at {path}")
    return read_json(path)


def aligned(rows):
    result = {(r["district"], r["site_id"], r["q"], r["group"]): r["predictions"] for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate site identity")
    return result


def main():
    install_blind_audit_hook(write_root=OUT)
    if (OUT / "seal.json").exists():
        raise FileExistsError("Predictions already sealed")
    stage = STUDY / "stage1_blind"
    seal = read_json(stage / "seal.json")
    verified(stage / "contract.json", seal["contract"])
    accesses = verified(stage / "access.json", seal["access"])
    history = [read_json(d / "seal_stage1.json") for d in PRIOR]
    for d, hist in zip(PRIOR, history):
        verified(d / "opened_files_audit.json", hist["opened_files_audit_sha256"])
    files, folds = {}, {}
    for cfg in load_registry()["views"]:
        view, districts = cfg["view_id"], set(cfg["districts"])
        rel = f"predictions/predictions_{view}.json"
        new = verified(stage / rel, seal["files"][rel])
        tables = []
        for d, hist in zip(PRIOR, history):
            v, = [v for v in hist["views"] if v["view_id"] == view]
            old = verified(d / v["pred_file"], v["pred_sha256"])
            flag = "zero_violations_all_arms" if d == PRIOR[0] else "zero_violations_all_14_arms"
            if set(old["fold_audits"]) != districts or not all(a[flag] for a in old["fold_audits"].values()):
                raise ValueError(f"Historical policy audit failed: {view}")
            tables.append(aligned(old["rows"]))
        tables.append(aligned(new["rows"]))
        keys = tables[-1].keys()
        if len(keys) != cfg["expected_stage1_rows"] or any(t.keys() != keys for t in tables):
            raise ValueError(f"Unmatched cohort: {view}")
        if set(new["fold_audits"]) != districts:
            raise ValueError("Missing fold")
        for target, a in new["fold_audits"].items():
            logged = [p for p in accesses[view + "/" + target] if "/source_supervision/" in p]
            if (set(a["sources"]) != districts - {target} or set(a["supervision"]) != set(a["sources"])
                    or set(logged) != set(a["supervision_reads"])
                    or {Path(p).stem for p in logged} != set(a["sources"])
                    or len(a["checkpoint_hashes"]) != 3
                    or a["target_sites"] != sum(k[0] == target for k in keys)
                    or set(a["policy"]) != set(ARMS)
                    or any(v["empty_predictions"] or v["policy_violations"] for v in a["policy"].values())):
                raise ValueError(f"Fold audit failed: {view}/{target}")
            folds[view + "/" + target] = {k: a[k] for k in ("conditional_subset_nodes", "positive_negative_pairs", "target_sites")}
        rows = []
        for k in keys:
            preds = {}
            for table in tables:
                for arm, values in table[k].items():
                    if not values or (arm in preds and preds[arm] != values):
                        raise ValueError(f"Unmatched or empty prediction: {k}, {arm}")
                    preds[arm] = values
            for name, members in COMMITTEES.items():
                preds[name] = medoid([preds[m] for m in members])
            rows.append(dict(district=k[0], site_id=k[1], q=k[2], group=k[3], predictions=preds))
        atomic(OUT / rel, {"rows": rows})
        files[rel] = sha256_file(OUT / rel)
    atomic(OUT / "access.json", sorted(_GUARD_STATE["opened_files"]))
    atomic(OUT / "seal.json", {"committees": COMMITTEES, "tie": "first member", "files": files, "folds": folds,
           "code": sha256_file(Path(__file__)), "access": sha256_file(OUT / "access.json"),
           "source_seals": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in
                            [stage / "seal.json", *(d / "seal_stage1.json" for d in PRIOR)]}})


if __name__ == "__main__":
    main()
