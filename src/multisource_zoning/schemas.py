"""Core data contracts & shared set-closure utilities (`schemas.py`)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable float32 logistic sigmoid for numpy logit arrays."""
    return (1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)))).astype(np.float32)


def close_set_indices(
    seed: Iterable[int],
    inc: set[int],
    exc: set[int],
    edges: Iterable[tuple[int, int]],
) -> tuple[int, ...]:
    """Compute transitive co-zoning closure `(seed U inc) \\ exc` along directed `edges`."""
    cur = (set(seed) | inc) - exc
    if not cur:
        return ()
    edge_list = list(edges)
    changed = True
    while changed:
        changed = False
        for a, b in edge_list:
            if a in cur and b not in exc and b not in cur:
                cur.add(b)
                changed = True
    return tuple(sorted(cur))


def discretionary_extra_schools(
    cand: Iterable[int],
    inc: set[int],
    exc: set[int],
    edges: Iterable[tuple[int, int]],
) -> int:
    """Count discretionary extra schools beyond the smallest mandatory single-seed closure."""
    c_set = set(cand)
    if len(c_set) <= 1:
        return 0
    edge_list = list(edges)
    min_seed_closure = min(len(close_set_indices({s}, inc, exc, edge_list)) for s in c_set)
    return max(0, len(c_set) - min_seed_closure)


@dataclass
class FeasibleSpace:
    """Specificity-ordered policy feasibility constraints F_q = (I_q, E_q, C_q) for one query estate."""

    include: tuple[int, ...] = ()
    exclude: tuple[int, ...] = ()
    shared_edges: tuple[tuple[int, int], ...] = ()
    rule_known: bool = False
    rule_schools: tuple[int, ...] = ()
    closed_proved: bool = False
    superset_open: bool = False

    def close(self, seed: Iterable[int]) -> tuple[int, ...]:
        return close_set_indices(seed, set(self.include), set(self.exclude), self.shared_edges)

    def discretionary_extra(self, cand: Iterable[int]) -> int:
        return discretionary_extra_schools(cand, set(self.include), set(self.exclude), self.shared_edges)


@dataclass
class DistrictEvidenceIR:
    """Standardized intermediate representation emitted by Module 01 (Policy-Spatial Evidence Compiler)."""

    district_id: str
    site_ids: list[str]
    school_ids: list[str]
    groups: np.ndarray
    coords: np.ndarray
    school_coords: np.ndarray
    pair_features: np.ndarray
    feasible_spaces: list[FeasibleSpace]
    adj_cozoning: np.ndarray
    ref_coords: np.ndarray
    ref_labels: np.ndarray
    ref_groups: np.ndarray
    ref_weights: np.ndarray
    ok_votes: np.ndarray
    local_ref_k: np.ndarray
    unit_weights: np.ndarray
    labels: np.ndarray | None = None
    policy_cnf: Any = None
    site_obs_facts: list[dict[str, int]] | None = None
    boundary_pairs: list[tuple[int, int]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScorerOutput:
    """Unified output emitted by Module 02 (`Set-TabM` Candidate-Set Scorer)."""

    logits: np.ndarray
    probs: np.ndarray
    ref_attn: np.ndarray | None = None
    scorer_name: str = "SetTabM"


@dataclass
class SetDecisionResult:
    """Output emitted by Module 03 (Source-Adaptive Constrained Expected-Jaccard Set Decoder)."""

    district_id: str
    site_ids: list[str]
    groups: list[str]
    predicted_school_ids: list[list[str]]
    expected_jaccard_conf: np.ndarray
    marginal_prob_conf: np.ndarray
    pi_dist_free_multi: float
    policy_violations: int
    empty_predictions: int
    diagnostics: dict[str, Any] = field(default_factory=dict)
