from types import SimpleNamespace

import numpy as np
import pytest

from multisource_zoning.baselines import calibrate_marginal_on_sources
from multisource_zoning.mgeo_sampling import (
    MGEO_THRESHOLDS, catalog_prior, corrected_logits, fit_sampling_prior, sample_training, sigmoid,
)


def test_mgeo_target_score_replay_checks_the_site_and_school_axes(tmp_path):
    from multisource_zoning.audit_guard import sha256_file
    from multisource_zoning.mgeo_replay import load_mgeo_target_scores

    prior = {"sites": 2, "positive_pairs": 2, "sampled_negative_pairs": 4}
    raw = np.asarray([[2.0, 1.0]], dtype=np.float32)
    corrected = corrected_logits(raw, prior)
    path = tmp_path / "scores.npz"
    np.savez(path, q=[1], site_ids=["chosen"], school_ids=["a", "b"], logits=raw, calibrated_logits=corrected)
    info = {"sampling_prior": prior, "files": {"scores.npz": sha256_file(path)}}
    pack = {"target_candidate_queries": [1], "site_ids": ["other", "chosen"], "school_ids": ["a", "b"]}
    np.testing.assert_array_equal(load_mgeo_target_scores(tmp_path, info, pack), corrected)
    for change in ({"school_ids": ["b", "a"]}, {"site_ids": ["chosen", "other"]}):
        with pytest.raises(ValueError, match="score axes"):
            load_mgeo_target_scores(tmp_path, info, pack | change)


def test_nearest_random_and_prior_only_use_eligible_training_pairs():
    n = 32
    labels = np.zeros((3, n), np.float32)
    labels[0, [0, 3]] = 1
    labels[2, :] = 1  # This validation row must not contribute to either count.
    scope = np.ones(n, dtype=bool)
    scope[1] = False
    sup = {"labels": labels, "tr_idx": np.array([0, 1]), "scope_mask": scope}
    spatial = np.zeros((3, n, 1), dtype=np.float32)
    spatial[0, 20:30, 0] = 1
    item = SimpleNamespace(ranks=np.tile(np.arange(n), (3, 1)), spatial=spatial)
    q, s, y = sample_training(item, sup, np.random.default_rng(12))
    assert set(q) == {0}
    assert set(s[y > 0.5]) == {0, 3}
    assert list(s[2:10]) == [2, 4, 5, 6, 7, 8, 9, 10]
    assert len(set(s)) == 18 and set(s[10:]) <= set(range(20, 30))
    prior = fit_sampling_prior({"src": sup}, ["src"])
    assert prior["sites"] == 1 and prior["sampled_negative_pairs"] == 16
    raw = np.array([[0.0, 1.0, 2.0] * 6], np.float32)
    np.testing.assert_array_equal(corrected_logits(raw, prior), raw)  # 18 schools, 2 positives, 16 negatives.
    raw = np.zeros((1, 34), np.float32)
    np.testing.assert_allclose(sigmoid(corrected_logits(raw, prior)), 1 / 3)
    assert MGEO_THRESHOLDS[-1] == 0.92 and list(MGEO_THRESHOLDS) == sorted(set(MGEO_THRESHOLDS))


def test_short_directory_uses_actual_sample_count_and_small_local_pool_fills_without_duplicates():
    n = 15
    labels = np.eye(1, n, dtype=np.float32)
    scope = np.ones(n, dtype=bool)
    sup = {"labels": labels, "tr_idx": np.array([0]), "scope_mask": scope}
    spatial = np.zeros((1, n, 1), np.float32)
    spatial[0, 10, 0] = 1
    item = SimpleNamespace(ranks=np.arange(n)[None], spatial=spatial)
    _, s, _ = sample_training(item, sup, np.random.default_rng(13))
    assert sorted(s) == list(range(n))
    p = fit_sampling_prior({"src": sup}, ["src"])
    assert catalog_prior(n, p)["n_neg_train_sampled"] == 14
    assert catalog_prior(n, p)["log_ratio"] == 0


def test_both_decoders_can_select_source_threshold_above_previous_ceiling():
    pack = {"school_ids": ["A", "B", "C"], "groups": ["x", "y"],
            "rule_records": [{"rule_known": False}, {"rule_known": False}],
            "inc_sets": [[], []], "exc_sets": [[], []], "site_edges_list": [[], []]}
    sup = {"labels": np.array([[1, 1, 0], [1, 0, 0]]), "va_idx": [0, 1]}
    prob = np.array([[0.98, 0.90, 0.82], [0.98, 0.83, 0.80]])
    for rules in (False, True):
        multi, tau, j = calibrate_marginal_on_sources(
            {"d": pack}, {"d": sup}, ["d"], {"d": prob}, threshold_grid=MGEO_THRESHOLDS, policy_rules=rules)
        assert (multi, tau, j) == (True, 0.84, 1.0)
