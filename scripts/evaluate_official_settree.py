"""Score the sealed author-tree experiment under the project's V1.3 evaluator."""
from pathlib import Path

from seal_settree_committee import ARMS, COMMITTEES, OUT, ROOT, STRONG, STUDY, verified
from run_official_settree_blind import atomic
from multisource_zoning.audit_guard import load_registry, read_json, sha256_file
from multisource_zoning.evaluator import (
    _load_cs_scored_rows, _load_hz_scored_rows, _load_sz_scored_rows,
    aggregate_groups_v13, paired_spatial_bootstrap_10000,
)


def verify_inputs():
    seal = read_json(OUT / "seal.json")
    if seal["code"] != sha256_file(Path(__file__).with_name("seal_settree_committee.py")):
        raise ValueError("Committee code changed since sealing")
    verified(OUT / "access.json", seal["access"])
    for p, h in seal["files"].items():
        verified(OUT / p, h)
    for p, h in seal["source_seals"].items():
        verified(ROOT / p, h)
    stage = STUDY / "stage1_blind"
    original = read_json(stage / "seal.json")
    contract = verified(stage / "contract.json", original["contract"])
    for key, file in (("script", "run_official_settree_blind.py"), ("worker", "official_settree_worker.py")):
        if sha256_file(ROOT / "scripts" / file) != contract[key]:
            raise ValueError(f"Training code changed: {file}")
    if sha256_file(ROOT / "src/multisource_zoning/registry.json") != contract["registry"]:
        raise ValueError("Registry changed")
    checked = {}
    for rel, digest in original["files"].items():
        for audit in verified(stage / rel, digest)["fold_audits"].values():
            files = {**audit["inputs"], **{p: audit["supervision"][Path(p).stem] for p in audit["supervision_reads"]}}
            for p, h in files.items():
                if p not in checked:
                    checked[p] = sha256_file(ROOT / p)
                if checked[p] != h:
                    raise ValueError(f"Source or input changed: {p}")
    return seal


def main():
    seal = verify_inputs()
    cities = {"Shenzhen": _load_sz_scored_rows(OUT, include_confidences=False),
              "Changsha": _load_cs_scored_rows(OUT, include_confidences=False),
              "Hangzhou": _load_hz_scored_rows(OUT, include_confidences=False)[0]}
    pool = sum(cities.values(), [])
    unknown = [r for r in pool if not r["rule_known"]]
    arms = list(pool[0]["predictions"])
    scopes = {"Pooled": pool, "Unknown": unknown, **cities}
    metrics = {name: {a: aggregate_groups_v13(rows, a) for a in arms} for name, rows in scopes.items()}
    for cfg in load_registry()["views"]:
        m = metrics[cfg["city_key"].capitalize()][ARMS[0]]
        assert (m["groups"], m["records"]) == (cfg["expected_scored_groups"], cfg["expected_scored_rows"])
    assert len(arms) == 31 and metrics["Unknown"][ARMS[0]]["groups"] == 4542
    # Preserve the full set of legacy tree comparisons, including the regime-informed arm.
    for dirname, fname in (("custom_tree_study_20261130","custom_tree_7559g_ledger.json"),
                           ("degbest_study_20261130","degbest_7559g_ledger.json")):
        old = read_json(ROOT / "outputs" / dirname / "verification" / fname)
        for a, result in old["metrics_by_scope"]["Pooled_7559g"].items():
            if metrics["Pooled"][a] != result:
                raise ValueError(f"Old score failed replay: {a}")
    base, author, group = ARMS
    pairs = [(author,base),(group,base),(group,author), *((group,a) for a in STRONG),
             ("Committee3",STRONG[0]), *((c,"Committee3") for c in list(COMMITTEES)[1:]),
             ("Committee4_GroupGBeST","Committee4_AuthorGBeST"), ("Committee4_GroupGBeST","Committee4_BaseScore"),
             ("Committee4_GroupGBeST",STRONG[0]), ("Committee4_GroupGBeST","Hybrid_SetTabM_DEGBeST_AutoRegime"),
             ("Committee4_GroupGBeST","SA_SetTree_KnownRegime")]
    boot = [paired_spatial_bootstrap_10000(pool, a, b) for a,b in pairs]
    slices = {}
    multi = [r for r in pool if len(set(r["gold"])) >= 2]
    single = [r for r in pool if len(set(r["gold"])) == 1]
    for a in arms:
        slices[a] = {"true_multi_records": len(multi), "true_single_records": len(single),
                     "true_multi_record_macro_recall_pct": 100 * sum(
                          len(set(r["predictions"][a]) & set(r["gold"])) / len(set(r["gold"])) for r in multi) / len(multi),
                     "true_single_records_predicting_multiple": sum(len(set(r["predictions"][a])) > 1 for r in single)}
    districts = {}
    for city, rows in cities.items():
        for d in sorted({r["district"] for r in rows}):
            rr = [r for r in rows if r["district"] == d]
            districts[city + "/" + d] = {a: aggregate_groups_v13(rr, a) for a in (*ARMS, *STRONG, *COMMITTEES)}
    ledger = {"seal_sha256": sha256_file(OUT / "seal.json"), "folds": seal["folds"], "metrics": metrics,
              "paired": boot, "diagnostics": slices, "districts": districts}
    atomic(STUDY / "verification/ledger.json", ledger)
    print("Replayed historical metrics and scored", len(arms), "arms")


if __name__ == "__main__":
    main()
