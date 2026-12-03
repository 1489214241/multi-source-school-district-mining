"""Training design and source-only case-control prior for the MGeo comparison."""
import math

import numpy as np

from .decoder_constraints import MARGINAL_THRESH_GRID


NEAREST_NEGATIVES = 8
RANDOM_NEGATIVES = 8
# The correction can move a previously midrange probability below 0.22.
MGEO_THRESHOLDS = (0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.19, *MARGINAL_THRESH_GRID, 0.78, 0.84, 0.88, 0.92)


def sample_training(item, supervision, rng):
    qs, ss, ys = [], [], []
    eligible = supervision["scope_mask"]
    for q in supervision["tr_idx"]:
        row = supervision["labels"][q]
        positive = np.flatnonzero(row > 0.5)
        if not positive.size:
            continue
        negatives = np.flatnonzero(eligible & (row <= 0.5))
        ordered = negatives[np.argsort(item.ranks[q, negatives], kind="stable")]
        nearest = ordered[:NEAREST_NEGATIVES]
        remainder = ordered[NEAREST_NEGATIVES:]
        same_district = item.spatial[q, remainder, 0].astype(bool)
        local = remainder[same_district]
        take = min(RANDOM_NEGATIVES, local.size)
        random_local = rng.choice(local, take, replace=False)
        other = remainder[~same_district]
        extra = rng.choice(other, min(RANDOM_NEGATIVES - take, other.size), replace=False)
        selected = np.concatenate((positive, nearest, random_local, extra))
        qs.extend([q] * selected.size)
        ss.extend(selected)
        ys.extend(row[selected])
    return np.asarray(qs, dtype=int), np.asarray(ss, dtype=int), np.asarray(ys, dtype=np.float32)


def fit_sampling_prior(supervision, sources):
    """Count exactly the sites and positive/negative pairs used each training epoch."""
    by_source = {}
    for district in sources:
        sup = supervision[district]
        train = sup["labels"][sup["tr_idx"]]
        positive = (train > 0.5).sum(axis=1)
        used = positive > 0
        eligible = ((train <= 0.5) & sup["scope_mask"]).sum(axis=1)
        sampled = np.minimum(NEAREST_NEGATIVES + RANDOM_NEGATIVES, eligible[used])
        by_source[district] = {"sites": int(used.sum()), "positive_pairs": int(positive[used].sum()),
                               "sampled_negative_pairs": int(sampled.sum())}
    counts = {k: sum(d[k] for d in by_source.values()) for k in ("sites", "positive_pairs", "sampled_negative_pairs")}
    if not counts["sites"] or not counts["sampled_negative_pairs"]:
        raise ValueError("No usable source training sites or negatives")
    return {**counts, "by_source": by_source}


def catalog_prior(catalog_size, prior):
    # Target cardinality is unknown. Use the same source-training estimate of
    # positive schools per site for each validation and held-out directory.
    positives = prior["positive_pairs"] / prior["sites"]
    sampled = prior["sampled_negative_pairs"] / prior["sites"]
    eval_negatives = max(1.0, catalog_size - positives)
    return {"catalog_size": catalog_size, "source_positive_mean": positives, "n_neg_eval": eval_negatives,
            "n_neg_train_sampled": sampled, "log_ratio": math.log(eval_negatives / sampled)}


def corrected_logits(raw, prior):
    info = catalog_prior(raw.shape[1], prior)
    return raw - np.float32(info["log_ratio"])


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
