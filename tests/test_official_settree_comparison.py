from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from seal_settree_committee import aligned, medoid


def test_committee_returns_a_complete_ballot_and_respects_ties():
    assert medoid([["b"], ["a"]]) == ["b"]
    assert medoid([["a"], ["a", "b"], ["b"]]) == ["a", "b"]
    assert medoid([["c"], ["b", "a"], ["a", "b"]]) == ["b", "a"]
    with pytest.raises(ValueError, match="Empty"):
        medoid([[], ["a"]])


def test_merge_rejects_duplicate_site_identity():
    row = {"district": "d", "site_id": "s", "q": 1, "group": "g", "predictions": {"m": ["a"]}}
    with pytest.raises(ValueError, match="Duplicate"):
        aligned([row, row])
