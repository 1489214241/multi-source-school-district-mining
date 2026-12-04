import numpy as np

from multisource_zoning.reference_distance import (
    BARRIER, STRAIGHT, build_line_indexes, query_diagnostics, reference_distances, retrieval_pack,
)


def test_paired_distances_and_eligibility():
    # A straight line to the nearest eligible reference crosses two major ways,
    # a rail and a river. Each class group contributes only once.
    ways = [{"cls": c, "xy": [(x, -5), (x, 5)]} for c, x in (
        ("major", 20), ("major", 30), ("river", 40), ("rail", 50), ("local", 60),
    )]
    ways.append({"cls": "secondary", "xy": [(70, 0), (70, 8)]})  # touching an endpoint
    pack = {
        "coords": np.array([[0., 0.]]), "groups": np.array(["self"]),
        "unit_xy": np.array([[0., 0.], [100., 0.], [-180., 0.], [2000., 0.], [2001., 0.], [1., 0.]]),
        "unit_grp": np.array(["self", "across", "same_side", "limit", "outside", "unlabelled"]),
        "unit_mat": np.array([[1, 0], [1, 0], [0, 1], [1, 0], [1, 0], [0, 0]], dtype=np.float32),
        "_nb_cache": {"stale": True},
    }
    straight, barrier, counts = reference_distances(pack, build_line_indexes(ways))
    assert counts["pairs_by_class"] == [2, 0, 0, 2]
    np.testing.assert_array_equal(barrier[0], [np.inf, 740., 180., 2640., 2001., np.inf])
    straight_pack, barrier_pack = (retrieval_pack(pack, x) for x in (straight, barrier))
    diag = query_diagnostics(pack, 0, straight, barrier, straight_pack, barrier_pack)
    assert [x["group"] for x in diag["nearest"]] == ["across", "same_side"]
    assert diag["vote_changed"] and not diag["top16_changed"]
    for p in (straight_pack, barrier_pack):
        assert "_nb_cache" not in p
        np.testing.assert_allclose(p["unit_weights_all"].sum(axis=1), 1.)
        np.testing.assert_array_equal(p["unit_weights_all"][0, [0, 5]], [0., 0.])
        np.testing.assert_allclose(p["ok_votes"], p["unit_weights_by_k"][16] @ pack["unit_mat"])


def test_no_barriers_ties_remote_sites_and_no_other_groups():
    pack = {"coords": np.array([[0., 0.], [0., 1.]]), "groups": np.array(["q", "only"]),
            "unit_xy": np.array([[0., 300000.], [0., -300000.]]), "unit_grp": np.array(["only", "only"]),
            "unit_mat": np.eye(2, dtype=np.float32)}
    left, right, _ = reference_distances(pack, build_line_indexes([]))
    a, b = retrieval_pack(pack, left), retrieval_pack(pack, right)
    np.testing.assert_array_equal(a["ok_votes"], b["ok_votes"])
    np.testing.assert_array_equal(a["ok_votes"], [[0.5, 0.5], [0., 0.]])
    assert query_diagnostics(pack, 1, left, right, a, b)["nearest"] == []
    assert query_diagnostics(pack, 0, left, right, a, b)["nearest"][0]["straight_m"] == 300000.


def test_partial_repair_in_a_two_record_estate_is_not_a_full_repair():
    from scripts.run_reference_distance_stage2 import summarize

    rows = []
    for group, before, after in (("a", "B", "A"), ("a", "C", "C"), ("b", "B", "A"), ("c", "A", "B")):
        rows.append({"city_tag": "Changsha", "district": "d", "group": group, "xy": [0., 0.], "gold": ["A"],
                     "predictions": {STRAIGHT: [before], BARRIER: [after]},
                     "retrieval": {"top16_changed": False, "vote_changed": True, "nearest": []}})
    m = summarize(rows)
    assert m["wrong_to_full"] == m["full_to_wrong"] == 1
    assert m["changed_groups"] == 3
    assert m["paired"]["improved_groups"] == 2
    assert m["paired"]["harmed_groups"] == 1
