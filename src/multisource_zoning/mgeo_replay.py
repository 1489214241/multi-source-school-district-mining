"""Replay sealed MGeo scores with the public inputs and decoder used by PACE-Zone."""
from pathlib import Path

import numpy as np

from .audit_guard import read_json, sha256_file
from .mgeo_sampling import corrected_logits
from .pace_zone import calibrate_pace_g1_decoder


def verify_file(path: Path, expected_sha: str) -> None:
    if sha256_file(path) != expected_sha:
        raise ValueError(f"MGeo seal mismatch at {path}")


def calibrate_mgeo_mod3(fold, fold_sha, packs, supervision, sources, target, psi, cozone):
    verify_file(fold / "complete.json", fold_sha)
    info = read_json(fold / "complete.json")
    if info["target"] != target or set(info["sources"]) != set(sources) or target in sources:
        raise ValueError(f"Wrong source or target districts in {fold}")
    path = fold / "source_validation.npz"
    verify_file(path, info["files"][path.name])
    with np.load(path) as raw:
        logits = {d: corrected_logits(raw[d], info["sampling_prior"]) for d in sources}
    for d, values in logits.items():
        expected = (len(supervision[d]["va_idx"]), len(packs[d]["school_ids"]))
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"Invalid source validation scores in {fold} for {d}")
    # MGeo supplies school scores only. Both phases omit reference attention
    # and share PACE's spatial pruning and co-zoning pairs.
    target_pack, decoder = calibrate_pace_g1_decoder(
        packs, psi, supervision, sources, target, logits, dict.fromkeys(sources),
        extra_cozone_by_d=cozone,
    )
    return target_pack, decoder, info


def load_mgeo_target_scores(fold, info, pack):
    path = fold / "scores.npz"
    verify_file(path, info["files"][path.name])
    q = np.asarray(pack["target_candidate_queries"])
    with np.load(path) as scores:
        raw = scores["logits"]
        calibrated = scores["calibrated_logits"]
        if (not np.array_equal(scores["q"], q)
                or not np.array_equal(scores["site_ids"], np.asarray(pack["site_ids"])[q])
                or not np.array_equal(scores["school_ids"], pack["school_ids"])
                or raw.shape != (len(q), len(pack["school_ids"]))
                or not np.isfinite(calibrated).all()
                or not np.array_equal(corrected_logits(raw, info["sampling_prior"]), calibrated)):
            raise ValueError(f"Invalid target score axes or prior correction in {fold}")
    return calibrated
