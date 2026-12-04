"""Special tests for the final two-city evaluator: exact tie-bucket `AURC` invariance and
group-level Known/Unknown partition (no double counting of mixed `rule_known` estates)."""
from __future__ import annotations

import itertools
import random
from fractions import Fraction

import numpy as np

from multisource_zoning.evaluator import aggregate_groups_v13, compute_aurc, partition_rows_by_group_known


def test_mixed_site_group_separates_mean_exact_from_all_sites_correct() -> None:
    rows = [
        {"city_tag": "C", "district": "D", "group": group, "gold": ["a"], "predictions": {"m": [school]}}
        for group, school in [("phase", "a"), ("phase", "b"), ("single", "a")]
    ]
    metrics = aggregate_groups_v13(rows, "m")
    assert metrics["exact_pct"] == 75.0
    assert metrics["exact_full_groups"] == 1
    assert metrics["exact_full_group_pct"] == 50.0


def _synthetic_rows(seed: int = 7, n_groups: int = 240) -> list[dict]:
    rng = random.Random(seed)
    schools = [f"s{i}" for i in range(6)]
    conf_levels = [1.0, 0.875, 0.75, 0.5, 0.25]  # heavy ties, incl. many `1.0` hard-rule groups
    rows: list[dict] = []
    for g in range(n_groups):
        city = "Shenzhen" if g % 2 == 0 else "Changsha"
        dist = ["龙华区", "龙岗区", "光明区", "坪山区"][g % 4] if city == "Shenzhen" else ["天心区", "芙蓉区", "雨花区", "开福区"][g % 4]
        gold = rng.sample(schools, rng.choice([1, 1, 1, 2]))
        n_sites = rng.choice([1, 1, 2])
        conf = rng.choice(conf_levels)
        for k in range(n_sites):
            pred = gold if rng.random() < 0.7 else rng.sample(schools, rng.choice([1, 2]))
            rows.append({
                "city_tag": city,
                "district": dist,
                "group": f"g{g:04d}",
                "site_id": f"g{g:04d}_{k}",
                "gold": list(gold),
                "predictions": {"ARM": list(pred)},
                "conf": conf,
                "rule_known": bool(rng.random() < 0.45) if n_sites == 2 else bool(g % 3 == 0),
                "xy": [float(g * 37 % 5000), float(g * 91 % 5000)],
            })
    return rows


def test_compute_aurc_zero_drift_under_renaming_and_shuffling() -> None:
    """Special test (1): renaming cities/districts/groups and shuffling row order changes `AURC`
    by exactly `0.0` (no lexicographic tie-break bias)."""
    rows = _synthetic_rows()
    base = compute_aurc(rows, "ARM", "conf")
    assert base["groups"] == 240
    assert base["tied_buckets"] >= 1

    rename_city = {"Shenzhen": "Zeta_City", "Changsha": "Alpha_City"}
    rng = random.Random(20261203)
    for trial in range(5):
        dist_map: dict[str, str] = {}
        grp_map: dict[str, str] = {}
        renamed = []
        for r in rows:
            dist_map.setdefault(r["district"], f"D{rng.randrange(10**6):06d}")
            grp_map.setdefault(r["group"], f"G{rng.randrange(10**9):09d}")
            rr = dict(r)
            rr["city_tag"] = rename_city[r["city_tag"]] if trial % 2 == 0 else r["city_tag"][::-1]
            rr["district"] = dist_map[r["district"]]
            rr["group"] = grp_map[r["group"]]
            renamed.append(rr)
        rng.shuffle(renamed)
        out = compute_aurc(renamed, "ARM", "conf")
        assert out["groups"] == base["groups"]
        assert out["aurc_jaccard_risk_pct"] - base["aurc_jaccard_risk_pct"] == 0.0
        assert out["aurc_exact_risk_pct"] - base["aurc_exact_risk_pct"] == 0.0


def test_compute_aurc_matches_brute_force_tie_permutation_expectation() -> None:
    """The closed-form tie-bucket formula equals the exact mean over all within-tie permutations."""
    # 6 single-site groups; confidences with two tie buckets
    spec = [(1.0, ["a"], ["a"]), (1.0, ["a"], ["b"]), (1.0, ["a", "b"], ["a"]),
            (0.5, ["b"], ["b"]), (0.5, ["c"], ["a"]), (0.2, ["c"], ["c"])]
    rows = [{"city_tag": "Shenzhen", "district": "龙华区", "group": f"g{i}", "gold": g, "conf": c,
             "predictions": {"ARM": p}} for i, (c, g, p) in enumerate(spec)]

    def risk(gold, pred):
        gs, ps = set(gold), set(pred)
        return 1 - Fraction(len(gs & ps), len(gs | ps))

    risks = [risk(g, p) for _, g, p in spec]
    buckets = [[0, 1, 2], [3, 4], [5]]
    tot = Fraction(0)
    n_perm = 0
    for p0 in itertools.permutations(buckets[0]):
        for p1 in itertools.permutations(buckets[1]):
            order = list(p0) + list(p1) + buckets[2]
            cum = Fraction(0)
            s = Fraction(0)
            for k, idx in enumerate(order, start=1):
                cum += risks[idx]
                s += cum / k
            tot += s / len(order)
            n_perm += 1
    expected_pct = float(tot / n_perm) * 100.0
    out = compute_aurc(rows, "ARM", "conf")
    assert abs(out["aurc_jaccard_risk_pct"] - round(expected_pct, 4)) < 1e-9


def test_group_known_partition_is_disjoint_and_exhaustive() -> None:
    rows = _synthetic_rows(seed=11)
    unk, kno = partition_rows_by_group_known(rows)
    key = lambda r: (r["city_tag"], r["district"], r["group"])  # noqa: E731
    g_all = {key(r) for r in rows}
    g_unk = {key(r) for r in unk}
    g_kno = {key(r) for r in kno}
    assert g_unk.isdisjoint(g_kno)
    assert len(g_unk) + len(g_kno) == len(g_all)
    assert len(unk) + len(kno) == len(rows)
    # A group with ANY rule-unknown site is Unknown
    mixed = {key(r) for r in rows if not r["rule_known"]} & {key(r) for r in rows if r["rule_known"]}
    assert mixed and mixed <= g_unk
    assert np.isfinite(compute_aurc(unk, "ARM", "conf")["aurc_jaccard_risk_pct"])
