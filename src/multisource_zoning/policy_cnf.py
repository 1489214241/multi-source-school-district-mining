"""Exact Kleene/CNF Symbolic Feasibility Solver (`policy_cnf.py`).

Encodes compiled multi-clause school enrollment formulas into Conjunctive Normal Form
and checks exact satisfiability of candidate school sets via `pycosat`.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import pycosat


class PolicyCNF:
    def __init__(self, schools: dict[str, Any]) -> None:
        self.count = 0
        self.clauses: list[list[int]] = []
        self.atoms: dict[str, int] = {}
        self.schools = {s: self._var() for s in sorted(schools)}
        for key, row in schools.items():
            lit = self._encode(row["base_geography"])
            self.clauses.extend([[-self.schools[key], lit], [self.schools[key], -lit]])
        self.clauses.append(list(self.schools.values()))

    def _var(self) -> int:
        self.count += 1
        return self.count

    def _encode(self, node: dict[str, Any]) -> int:
        op = node["op"]
        if op == "atom":
            k = node["key"]
            if k not in self.atoms:
                self.atoms[k] = self._var()
            return self.atoms[k]
        if op == "school_scope":
            return self.schools[node["school_id"]]
        if op == "not":
            return -self._encode(node["child"])
        v = self._var()
        if op == "unknown":
            return v
        if op == "const":
            val = node["value"]
            if val in (0, 1):
                self.clauses.append([v if val else -v])
            return v
        ch = [self._encode(c) for c in node["children"]]
        if op == "and":
            self.clauses.extend([[-v, c] for c in ch])
            self.clauses.append([v, *(-c for c in ch)])
        elif op == "or":
            self.clauses.extend([[v, -c] for c in ch])
            self.clauses.append([-v, *ch])
        elif op == "consensus":
            self.clauses.extend([[v, *(-c for c in ch)], [-v, *ch]])
        else:
            raise ValueError(f"Unsupported formula op: {op}")
        return v

    def obs_tuple(self, facts: dict[str, Any]) -> tuple[tuple[str, int], ...]:
        return tuple(sorted((k, int(v)) for k, v in facts.items() if k in self.atoms and v in (-1, 1)))

    @lru_cache(maxsize=8192)
    def _ctx(self, obs_t: tuple[tuple[str, int], ...]) -> list[list[int]]:
        return self.clauses + [[self.atoms[k] * v] for k, v in obs_t]

    @lru_cache(maxsize=131072)
    def feasible(self, obs_t: tuple[tuple[str, int], ...], school_frozenset: frozenset[str]) -> bool:
        des = [[k if s in school_frozenset else -k] for s, k in self.schools.items()]
        return pycosat.solve(self._ctx(obs_t) + des, vars=self.count) != "UNSAT"
