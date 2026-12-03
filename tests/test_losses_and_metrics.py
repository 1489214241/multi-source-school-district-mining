"""Unit tests for Set-TabM losses and Stage-2 exact rational (`fractions.Fraction`) metrics."""
from __future__ import annotations

from fractions import Fraction
import torch

from multisource_zoning.evaluator import (
    aggregate_groups_v13,
    compute_aurc,
    paired_spatial_bootstrap_10000,
    record_metrics_frac,
)
from multisource_zoning.set_tabm import boundary_margin_loss_masked, calibrated_non_cannibalizing_set_loss


def test_non_cannibalizing_and_boundary_losses() -> None:
    logits = torch.tensor(
        [[2.4, 2.1, -2.0, -2.5], [-1.8, 2.6, -2.2, -3.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    labels = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    scope_mask = torch.ones(4, dtype=torch.bool)

    loss = calibrated_non_cannibalizing_set_loss(logits, labels, scope_mask, w_soft_ce=0.22)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))

    # Verify cross-boundary margin loss penalizes inverted logits across neighboring sites
    lg_good_a = torch.tensor([[2.5, -2.0]], dtype=torch.float32)
    lg_good_b = torch.tensor([[-2.0, 2.5]], dtype=torch.float32)
    ya = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    yb = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
    sm2 = torch.ones(2, dtype=torch.bool)

    l_aligned = boundary_margin_loss_masked(lg_good_a, lg_good_b, ya, yb, sm2, margin=1.35)
    l_inverted = boundary_margin_loss_masked(lg_good_b, lg_good_a, ya, yb, sm2, margin=1.35)
    assert float(l_aligned) < float(l_inverted)


def test_exact_rational_metrics_and_bootstrap() -> None:
    j, p, r, ex = record_metrics_frac(["S1", "S2"], ["S2", "S3"])
    assert j == Fraction(1, 3)
    assert p == Fraction(1, 2)
    assert r == Fraction(1, 2)
    assert ex == Fraction(0, 1)

    rows = [
        {
            "city_tag": "Shenzhen",
            "district": "D1",
            "group": "G1",
            "xy": [100.0, 200.0],
            "gold": ["S1", "S2"],
            "conf": 0.95,
            "predictions": {"Cand": ["S1", "S2"], "Ctrl": ["S1"]},
        },
        {
            "city_tag": "Shenzhen",
            "district": "D1",
            "group": "G2",
            "xy": [2500.0, 300.0],
            "gold": ["S3"],
            "conf": 0.60,
            "predictions": {"Cand": ["S3", "S4"], "Ctrl": ["S4"]},
        },
    ]
    agg = aggregate_groups_v13(rows, "Cand")
    # Group G1 J=1, G2 J=1/2 -> mean = 3/4 = 75.0%
    assert agg["groups"] == 2
    assert agg["rational_jaccard"] == "3/4"
    assert agg["jaccard_pct"] == 75.0

    boot = paired_spatial_bootstrap_10000(rows, "Cand", "Ctrl", draws=500, seed=42)
    assert boot["delta_jaccard_pp"] == 50.0
    assert boot["improved_groups"] == 2
    assert boot["harmed_groups"] == 0

    aurc = compute_aurc(rows, "Cand", "conf")
    # Ranked by conf: first G1 (J=1 -> risk 0), then G1+G2 (mean J=0.75 -> risk 0.25); mean risk = 12.5%
    assert aurc["aurc_jaccard_risk_pct"] == 12.5
