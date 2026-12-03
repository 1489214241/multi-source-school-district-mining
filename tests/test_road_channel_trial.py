"""Geometry semantics for the isolated road-channel experiment."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("road_channel_trial", ROOT / "scripts/run_road_channel_trial.py")
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def fixture_pack(monkeypatch):
    import multisource_zoning.spatial_barrier as spatial
    q = np.array([[0., 0.], [0., 3.], [0., 10.]])
    campuses = np.array([[4., 0.], [0., 0.], [8., 0.]])
    monkeypatch.setattr(spatial, "recover_exact_campus_xy_from_pack", lambda pack: campuses)
    pack = {"coords":q, "dist_qs":cdist(q,campuses), "valid_camp":np.array([1,1,0],bool),
        "blk_neg":np.zeros((3,3)), "target_candidate_queries":np.array([0,1,2])}
    return pack


def test_strict_crossing_ignores_endpoint_touch_parallel_and_invalid_campus(monkeypatch):
    pack = fixture_pack(monkeypatch)
    ways = [{"cls":"major", "xy":[[2.,-1.],[2.,1.]]},
            {"cls":"secondary", "xy":[[4.,-1.],[4.,1.]]},  # campus endpoint only
            {"cls":"tertiary", "xy":[[1.,1.],[3.,1.]]}]
    result, audit = trial.road_channels(pack,ways)
    assert result[0,0] == pytest.approx(np.tanh(260/600))
    assert result[0,1] == 0  # coincident query and campus
    assert not result[:,2].any()  # invalid campus stays zero
    assert audit["existing_blk_neg_nonzero"] == 0


def test_duplicate_roads_same_class_are_binary_and_rail_river_excluded(monkeypatch):
    pack = fixture_pack(monkeypatch)
    line = [[2.,-1.],[2.,1.]]
    ways = [{"cls":c,"xy":line} for c in ["major","major","secondary","tertiary","rail","river"]]
    values,_ = trial.road_channels(pack,ways)
    assert values[0,0] == pytest.approx(np.tanh((260+120+40)/600))
    excluded,_ = trial.road_channels(pack,[{"cls":c,"xy":line} for c in ["rail","river"]])
    assert not excluded.any()


def test_rejects_coordinate_axis_mismatch(monkeypatch):
    pack = fixture_pack(monkeypatch)
    pack["dist_qs"][0,0] += 2
    with pytest.raises(AssertionError,match="reconstruction error"):
        trial.road_channels(pack,[])
