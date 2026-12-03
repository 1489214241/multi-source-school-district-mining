"""Unified End-to-End Three-Module Pipeline (`pipeline.py`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .compiler import PolicySpatialCompiler
from .decoder import ConstrainedExpectedJaccardDecoder
from .schemas import DistrictEvidenceIR, SetDecisionResult
from .set_tabm import SetTabMScorer


class PolicySpatialPipeline:
    """Three-stage Policy-Spatial Compilation -> `Set-TabM` Scoring -> Expected-Jaccard Set Decoding pipeline."""

    def __init__(
        self,
        *,
        compiler: PolicySpatialCompiler | None = None,
        scorer: SetTabMScorer | None = None,
        decoder: ConstrainedExpectedJaccardDecoder | None = None,
    ) -> None:
        self.compiler = compiler or PolicySpatialCompiler()
        self.scorer = scorer or SetTabMScorer()
        self.decoder = decoder or ConstrainedExpectedJaccardDecoder()
        self._fitted = False

    def fit(self, source_districts: Sequence[DistrictEvidenceIR]) -> "PolicySpatialPipeline":
        assert len(source_districts) >= 1, "At least one source district is required!"
        self.scorer.fit(source_districts)
        src_outputs = [self.scorer.predict(d) for d in source_districts]
        self.decoder.calibrate(source_districts, src_outputs)
        self._fitted = True
        return self

    def predict(self, target_district: DistrictEvidenceIR) -> SetDecisionResult:
        assert self._fitted, "Call fit(source_districts) or load(ckpt_dir) before predict(target_district)!"
        assert target_district.labels is None, "Held-out target district must not expose ground-truth labels!"
        scores = self.scorer.predict(target_district)
        return self.decoder.decode(target_district, scores)

    def save(self, ckpt_dir: str | Path) -> dict[str, Any]:
        assert self._fitted, "Call fit(source_districts) before save(ckpt_dir)!"
        out_dir = Path(ckpt_dir)
        scorer_meta = self.scorer.save(out_dir)
        dec_meta = self.decoder.to_dict()
        (out_dir / "decoder_meta.json").write_text(json.dumps(dec_meta, indent=2) + "\n", encoding="utf-8")
        return {"scorer": scorer_meta, "decoder": dec_meta}

    def load(
        self,
        ckpt_dir: str | Path,
        *,
        verify_dual_reload: bool = True,
        probe_district: DistrictEvidenceIR | None = None,
    ) -> "PolicySpatialPipeline":
        in_dir = Path(ckpt_dir)
        self.scorer.load(in_dir, verify_dual_reload=verify_dual_reload, probe_district=probe_district)
        dec_cfg = json.loads((in_dir / "decoder_meta.json").read_text(encoding="utf-8"))
        self.decoder.load_dict(dec_cfg)
        self._fitted = True
        return self
