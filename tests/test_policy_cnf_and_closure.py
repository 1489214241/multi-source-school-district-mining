"""Unit tests for symbolic set closure, discretionary multi-school counting, and `PolicyCNF` SAT solving."""
from __future__ import annotations

from multisource_zoning import FeasibleSpace, PolicyCNF
from multisource_zoning.schemas import close_set_indices, discretionary_extra_schools, sigmoid_np
import numpy as np


def test_transitive_closure_and_discretionary_extra() -> None:
    edges = ((0, 1), (1, 2))
    # Transitive closure pulls 0 -> 1 -> 2, unless excluded
    assert close_set_indices({0}, inc=set(), exc=set(), edges=edges) == (0, 1, 2)
    assert close_set_indices({0}, inc={3}, exc={2}, edges=edges) == (0, 1, 3)

    fs = FeasibleSpace(include=(), exclude=(), shared_edges=((0, 1), (1, 0)))
    assert fs.close({0}) == (0, 1)
    # {0, 1} is mandatory single-seed closure (0 extra); {2} alone has closure size 1 so {0, 1, 2} has 3 - 1 = 2 extra
    assert fs.discretionary_extra({0, 1}) == 0
    assert fs.discretionary_extra({0, 1, 2}) == 2
    fs_inc = FeasibleSpace(include=(0,), exclude=(), shared_edges=((0, 1), (1, 0)))
    assert fs_inc.discretionary_extra({0, 1, 2}) == 1
    assert discretionary_extra_schools({2, 3}, set(), set(), edges=()) == 1


def test_sigmoid_np_stability() -> None:
    arr = np.array([-1000.0, 0.0, 1000.0], dtype=np.float32)
    probs = sigmoid_np(arr)
    assert probs.dtype == np.float32
    assert np.isclose(probs[0], 0.0, atol=1e-6)
    assert np.isclose(probs[1], 0.5, atol=1e-6)
    assert np.isclose(probs[2], 1.0, atol=1e-6)


def test_policy_cnf_exact_satisfiability() -> None:
    schools_spec = {
        "SCH_A": {"base_geography": {"op": "atom", "key": "in_comm_alpha"}},
        "SCH_B": {
            "base_geography": {
                "op": "and",
                "children": [
                    {"op": "atom", "key": "in_comm_alpha"},
                    {"op": "not", "child": {"op": "atom", "key": "east_of_river"}},
                ],
            }
        },
        "SCH_C": {
            "base_geography": {
                "op": "or",
                "children": [
                    {"op": "school_scope", "school_id": "SCH_B"},
                    {"op": "unknown"},
                ],
            }
        },
    }
    cnf = PolicyCNF(schools_spec)

    # Empty assignment is always UNSAT due to universe clause
    obs_west = cnf.obs_tuple({"in_comm_alpha": 1, "east_of_river": -1})
    assert not cnf.feasible(obs_west, frozenset())
    # When in_comm_alpha=1 and east_of_river=-1, SCH_A and SCH_B must both be True; SCH_C is forced True via SCH_B!
    assert cnf.feasible(obs_west, frozenset({"SCH_A", "SCH_B", "SCH_C"}))
    assert not cnf.feasible(obs_west, frozenset({"SCH_A"}))

    # When east_of_river=+1, SCH_B is forced False, SCH_A is True, and SCH_C can be True or False via `unknown`
    obs_east = cnf.obs_tuple({"in_comm_alpha": 1, "east_of_river": 1})
    assert cnf.feasible(obs_east, frozenset({"SCH_A"}))
    assert cnf.feasible(obs_east, frozenset({"SCH_A", "SCH_C"}))
    assert not cnf.feasible(obs_east, frozenset({"SCH_A", "SCH_B"}))
