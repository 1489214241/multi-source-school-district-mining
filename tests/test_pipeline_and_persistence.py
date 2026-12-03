"""End-to-end tests for unified `PolicySpatialPipeline`, `PolicyCNF` enforcement, and `.pt` reload parity."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from multisource_zoning import (
    ConstrainedExpectedJaccardDecoder,
    PolicyCNF,
    PolicySpatialCompiler,
    PolicySpatialPipeline,
    SetTabMScorer,
)
from multisource_zoning.cli import make_synthetic_district


def test_pipeline_cnf_constraints_and_zero_reload_error(tmp_path: Path) -> None:
    comp = PolicySpatialCompiler()
    sources = [make_synthetic_district(comp, f"SRC_{i}", 200 + i, with_labels=True) for i in range(2)]
    target = make_synthetic_district(comp, "TGT_CNF", 777, with_labels=False)

    # Attach an explicit PolicyCNF forbidding school 0 whenever site fact `forbid_s0 == 1`
    sch_ids = target.school_ids
    cnf_spec = {
        sch_ids[0]: {"base_geography": {"op": "not", "child": {"op": "atom", "key": "forbid_s0"}}},
        **{s: {"base_geography": {"op": "unknown"}} for s in sch_ids[1:]},
    }
    target.policy_cnf = PolicyCNF(cnf_spec)
    target.site_obs_facts = [{"forbid_s0": 1 if q % 2 == 0 else 0} for q in range(len(target.site_ids))]
    # Clear rule_known on even sites so they go through CNF-constrained Expected-Jaccard decoding
    for q in range(0, len(target.site_ids), 2):
        fs = target.feasible_spaces[q]
        if fs.rule_known and 0 in fs.rule_schools:
            target.feasible_spaces[q] = type(fs)(exclude=fs.exclude, shared_edges=fs.shared_edges)

    scorer = SetTabMScorer(seeds=(11, 22), steps=20, hidden=32, k=4, device="cpu")
    pipe = PolicySpatialPipeline(compiler=comp, scorer=scorer, decoder=ConstrainedExpectedJaccardDecoder())
    pipe.fit(sources)
    res1 = pipe.predict(target)

    assert res1.policy_violations == 0
    assert res1.empty_predictions == 0
    for q in range(0, len(target.site_ids), 2):
        assert sch_ids[0] not in res1.predicted_school_ids[q]

    # Target leakage guard: passing labeled district to predict() must fail
    with pytest.raises(AssertionError, match="must not expose ground-truth labels"):
        pipe.predict(sources[0])

    # Save & reload into a fresh pipeline instance and verify bit-exact 0.0 difference
    ckpt_dir = tmp_path / "saved_pipe"
    pipe.save(ckpt_dir)

    pipe2 = PolicySpatialPipeline(
        compiler=comp,
        scorer=SetTabMScorer(device="cpu"),
        decoder=ConstrainedExpectedJaccardDecoder(),
    )
    pipe2.load(ckpt_dir, verify_dual_reload=True, probe_district=target)

    s1 = pipe.scorer.predict(target)
    s2 = pipe2.scorer.predict(target)
    assert float(np.max(np.abs(s1.logits - s2.logits))) == 0.0

    res2 = pipe2.predict(target)
    assert res2.predicted_school_ids == res1.predicted_school_ids
    assert np.allclose(res2.expected_jaccard_conf, res1.expected_jaccard_conf, atol=0.0)
