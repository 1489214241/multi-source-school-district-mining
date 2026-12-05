"""Conservative, provenance-bearing scoped policy evidence.

This module accepts reviewed clause fragments. Unparsed policy text is never
converted into a negative school label. Geographic observations distinguish
unknown conditions from observed but temporally/positionally uncertain facts.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import json
from typing import Any

import numpy as np

from .schemas import close_set_indices

UNKNOWN, FALSE, TRUE = 0, -1, 1
MODALITIES = {"community", "geometry", "address", "exception"}


def object_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def atom_keys(expr: dict) -> set[str]:
    op = expr["op"]
    if op == "atom":
        return {expr["key"]}
    if op == "not":
        return atom_keys(expr["child"])
    if op in ("and", "or"):
        return set().union(*(atom_keys(c) for c in expr["children"]))
    return set()


def validate_expr(expr: dict) -> None:
    op = expr.get("op")
    if op == "atom":
        if not expr.get("key") or expr.get("modality") not in MODALITIES:
            raise ValueError("An atom needs a key and a supported modality")
    elif op == "not":
        validate_expr(expr["child"])
    elif op in ("and", "or"):
        if not expr.get("children"):
            raise ValueError("Empty logical operators are not admissible evidence")
        for child in expr["children"]:
            validate_expr(child)
    elif op != "unknown":
        raise ValueError(f"Unsupported policy operation: {op}")


def truth_value(expr: dict, atoms: dict, *, nominal: bool = False) -> int:
    """Strong Kleene logic, evaluated either as proved truth or nominal evidence."""
    op = expr["op"]
    if op == "unknown":
        return UNKNOWN
    if op == "atom":
        obs = atoms.get(expr["key"], {})
        value = int(obs.get("nominal" if nominal else "truth", UNKNOWN))
        if value not in (-1, 0, 1):
            raise ValueError("Truth values must be -1, 0, or 1")
        return value
    if op == "not":
        return -truth_value(expr["child"], atoms, nominal=nominal)
    vs = [truth_value(c, atoms, nominal=nominal) for c in expr["children"]]
    if op == "and":
        return FALSE if FALSE in vs else (TRUE if all(v == TRUE for v in vs) else UNKNOWN)
    return TRUE if TRUE in vs else (FALSE if all(v == FALSE for v in vs) else UNKNOWN)


def project_expr(expr: dict, modality: str) -> dict | None:
    """A marginal-feature ablation; its result must NEVER become a hard fact."""
    keep = {"community", "address", "exception"} if modality == "community" else {"geometry", "exception"}
    op = expr["op"]
    if op == "atom":
        return expr if expr["modality"] in keep else None
    if op == "unknown":
        return expr
    if op == "not":
        child = project_expr(expr["child"], modality)
        return None if child is None else {"op": "not", "child": child}
    children = [project_expr(c, modality) for c in expr["children"]]
    if op == "and":
        children = [c for c in children if c is not None]
    else:
        children = [c if c is not None else {"op": "unknown"} for c in children]
    return {"op": op, "children": children} if children else None


def compile_scoped_clauses(policy_rows: list[dict], geographic_entities: dict) -> dict:
    """Validate reviewed fragments against the exact public policy snapshot."""
    rows = {(r["district"], r["school_id"], str(r["entry"])): r for r in policy_rows}
    compiled = []
    seen = set()
    for spec in geographic_entities.get("reviewed_clauses", []):
        key = (spec["district"], spec["school_id"], str(spec.get("entry", "1")))
        row = rows[key]
        fragment = spec["fragment"]
        if not fragment or fragment not in row["text"]:
            raise ValueError(f"Clause fragment does not match source policy: {key}")
        validate_expr(spec["expr"])
        kind = spec.get("kind", "include")
        if kind not in ("include", "exclude"):
            raise ValueError("Unknown clause kind")
        start = row["text"].index(fragment)
        clause = {**copy.deepcopy(spec), "kind": kind,
            "entry": key[2], "policy_year": int(row["year"]),
            "source": row["source"], "source_text_sha256": object_hash(row["text"]),
            "char_start": start, "char_end": start + len(fragment),
            "school_ids": sorted(set([spec["school_id"], *spec.get("shared_school_ids", [])])),
        }
        clause["clause_id"] = spec.get("clause_id", object_hash(clause)[:20])
        if clause["clause_id"] in seen:
            raise ValueError("Duplicate clause ID")
        seen.add(clause["clause_id"])
        compiled.append(clause)
    return {"schema": "scoped_policy_clauses_v1", "clauses": compiled,
        "complete_school_ids": geographic_entities.get("complete_school_ids", []),
        "unreviewed_policy_rows": len(rows) - len({(c["district"], c["school_id"], c["entry"]) for c in compiled})}


def evaluate_scoped_clauses(site_facts: list[dict], compiled_clauses: dict) -> list[dict]:
    by_d = defaultdict(list)
    for clause in compiled_clauses["clauses"]:
        by_d[clause["district"]].append(clause)
    complete = set(compiled_clauses.get("complete_school_ids", []))
    results = []
    for site in site_facts:
        atoms = site.get("atoms", {})
        school_values = defaultdict(list)
        traces = []
        hints = {m: {"support": set(), "exclude": set()} for m in ("scoped", "community", "geometry")}
        hard_inc, hard_exc = set(), set()
        for clause in by_d[site["district"]]:
            expr = clause["expr"]
            tv = truth_value(expr, atoms)
            nv = truth_value(expr, atoms, nominal=True)
            keys = atom_keys(expr)
            observed = bool(keys) and all(int(atoms.get(k, {}).get("nominal", 0)) != 0 for k in keys)
            kind = clause["kind"]
            sids = clause["school_ids"]
            if kind == "include":
                for sid in sids:
                    school_values[sid].append((tv, nv, observed))
            if tv == TRUE:
                (hard_inc if kind == "include" else hard_exc).update(sids)
            if tv == UNKNOWN and observed:
                for mode in hints:
                    pe = expr if mode == "scoped" else project_expr(expr, mode)
                    wanted = {"community", "address"} if mode == "community" else {"geometry"}
                    def modalities(e):
                        if e["op"] == "atom": return {e["modality"]}
                        if e["op"] == "not": return modalities(e["child"])
                        return set().union(*(modalities(c) for c in e.get("children", [])))
                    if mode != "scoped" and not (modalities(expr) & wanted):
                        continue
                    if pe is not None and truth_value(pe, atoms, nominal=True) == TRUE:
                        hints[mode]["support" if kind == "include" else "exclude"].update(sids)
            # Keep observed traces only, plus all unknown reasons for relevant communities.
            if any(k in atoms for k in keys):
                traces.append({"clause_id": clause["clause_id"], "school_ids": sids,
                    "truth": tv, "nominal": nv, "all_conditions_observed": observed,
                    "atoms": {k: atoms.get(k, {"truth": 0, "nominal": 0, "reason": "missing"}) for k in sorted(keys)}})
        for sid, values in school_values.items():
            if sid in complete and values and all(t == FALSE for t, _, _ in values):
                hard_exc.add(sid)
            elif sid in complete and values and all(n == FALSE and o for _, n, o in values):
                hints["scoped"]["exclude"].add(sid)
        conflicts = sorted(hard_inc & hard_exc)
        hard_inc.difference_update(conflicts)
        hard_exc.difference_update(conflicts)
        for hh in hints.values():
            clash = hh["support"] & hh["exclude"]
            for k in hh:
                hh[k] = sorted(hh[k] - clash - hard_inc - hard_exc - set(conflicts))
        results.append({"district": site["district"], "site_id": site["site_id"],
            "include": sorted(hard_inc), "exclude": sorted(hard_exc),
            "hints": hints, "conflicts": conflicts, "traces": traces})
    return results


def attach_scoped_evidence(compiled_view: dict, evaluated_evidence: list[dict]) -> tuple[dict, list[dict]]:
    """Attach query-local proved constraints to one pack, without rebuilding pools."""
    pk = copy.copy(compiled_view)
    for key in ("inc_sets", "basic_inc_sets", "exc_sets", "site_edges_list", "rule_records"):
        if key in pk:
            pk[key] = copy.deepcopy(pk[key])
    by_id = {str(s): i for i, s in enumerate(pk["site_ids"])}
    by_school = {str(s): i for i, s in enumerate(pk["school_ids"])}
    audit = []
    for ev in evaluated_evidence:
        if ev["district"] != pk["district"]:
            continue
        if ev["site_id"] not in by_id:
            raise ValueError(f"Unknown site ID: {ev['site_id']}")
        q = by_id[ev["site_id"]]
        if any(s not in by_school for s in ev["include"] + ev["exclude"]):
            raise ValueError("Evidence contains an unknown school ID")
        new_inc = {by_school[s] for s in ev["include"]}
        new_exc = {by_school[s] for s in ev["exclude"]}
        old_inc, old_exc = set(pk["inc_sets"][q]), set(pk["exc_sets"][q])
        rr = pk["rule_records"][q]
        old_known = {by_school[s] for s in rr.get("rule_school_ids", [])}
        contradiction = bool(new_inc & old_exc or new_exc & (old_inc | old_known))
        if rr.get("complete_proved") or rr.get("strictly_closed_known"):
            contradiction |= bool(new_inc - old_known)
        proposed_inc, proposed_exc = old_inc | new_inc, old_exc | new_exc
        closure = set(close_set_indices(proposed_inc, proposed_inc, proposed_exc, pk["site_edges_list"][q]))
        # Excluded shared partners cannot silently remove a proved include.
        for a, b in pk["site_edges_list"][q]:
            if a in closure and b in proposed_exc:
                contradiction = True
        if len(proposed_exc) == len(by_school):
            contradiction = True
        if contradiction:
            audit.append({"site_id": ev["site_id"], "status": "conflict_abstain", "evidence": ev})
            continue
        pk["inc_sets"][q] = proposed_inc
        pk["exc_sets"][q] = proposed_exc
        if "basic_inc_sets" in pk:
            pk["basic_inc_sets"][q] = set(pk["basic_inc_sets"][q]) | new_inc
        changed = proposed_inc != old_inc or proposed_exc != old_exc
        # A partial positive fact must not set rule_known/complete_proved.
        audit.append({"site_id": ev["site_id"], "status": "changed" if changed else "unchanged",
            "added_include": sorted(new_inc - old_inc), "added_exclude": sorted(new_exc - old_exc)})
    for key in ("_feas_cache", "_obs_tuple_cache", "_complete_single_refs"):
        pk.pop(key, None)
    return pk, audit


def evidence_arrays(pack: dict, evaluated: list[dict], mode: str) -> tuple[np.ndarray, np.ndarray]:
    shape = (len(pack["site_ids"]), len(pack["school_ids"]))
    pos, neg = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    by_q = {s: i for i, s in enumerate(pack["site_ids"])}
    by_s = {s: i for i, s in enumerate(pack["school_ids"])}
    for ev in evaluated:
        if ev["district"] != pack["district"]:
            continue
        q = by_q[ev["site_id"]]
        if pack["rule_records"][q].get("rule_known"):
            continue
        for field, arr in (("support", pos), ("exclude", neg)):
            for s in ev["hints"][mode][field]:
                j = by_s[s]
                if j not in pack["exc_sets"][q] and j not in pack["inc_sets"][q]:
                    arr[q, j] = 1.0
    return pos, neg


def constraint_signature(pack: dict, q: int) -> str:
    return object_hash({"site_id": pack["site_ids"][q], "school_ids": list(pack["school_ids"]),
        "include": sorted(int(s) for s in pack["inc_sets"][q]),
        "exclude": sorted(int(s) for s in pack["exc_sets"][q]),
        "edges": sorted([int(a), int(b)] for a, b in pack["site_edges_list"][q]),
        "rule": pack["rule_records"][q], "policy_mode": pack["policy_mode"]})


def frozen_pools(menu: dict, pack: dict, q: int, route: str, inc: set,
                 exc: set, edges: list) -> tuple[set, set]:
    inc, exc = set(inc), set(exc)
    if menu["route"] != route or menu["constraint_signature"] != constraint_signature(pack, q):
        raise ValueError("Frozen menu route, axes, site ID, or constraints changed")
    cs = [tuple(int(x) for x in c) for c in menu["cand_list"]]
    if len(cs) != len(set(cs)) or len(cs) != len(menu["in_base"]) or len(cs) != len(menu["in_new"]):
        raise ValueError("Malformed frozen menu")
    for c in cs:
        if not c or any(s < 0 or s >= len(pack["school_ids"]) for s in c):
            raise ValueError("Invalid frozen candidate")
        if tuple(close_set_indices(set(c), inc, exc, edges)) != c:
            raise ValueError("Frozen candidate violates hard constraints")
    base = {c for c, flag in zip(cs, menu["in_base"]) if flag}
    new = {c for c, flag in zip(cs, menu["in_new"]) if flag}
    if not base or not new:
        raise ValueError("Frozen menu has an empty effective candidate pool")
    return base, new


def freeze_query_menu(pack: dict, q: int, logits, attention, cal: dict,
                      district_prior: dict | None = None) -> dict | None:
    prior = cal["target_pool_regime"] if district_prior is None else district_prior
    if (
        cal.get("decoder_version") in ("v9_learned_energy", "v8_clean_unified", "v7_pure_nomination")
        or cal.get("learned_weights") is not None
        or len(cal.get("disc_cfg", ())) == 4
    ):
        if pack["rule_records"][q].get("rule_known"):
            return None
        from .decoder import DEFAULT_BEAM_B, prepare_pace_clean_item
        it_c = prepare_pace_clean_item(
            pack,
            logits,
            q,
            prior,
            beam_b=int(cal.get("beam_b", DEFAULT_BEAM_B)),
            ref_k=int(cal.get("ref_k", 16)),
        )
        if it_c["known"]:
            return None
        n_c = len(it_c["cand_list"])
        return {
            "route": "clean",
            "constraint_signature": constraint_signature(pack, q),
            "cand_list": [list(c) for c in it_c["cand_list"]],
            "in_base": [True] * n_c,
            "in_new": [True] * n_c,
        }
    from .decoder_candidates import _prepare_item_core, check_zerosingle_comm_route, prepare_partner_comm_item
    kwargs = {"alpha_sp": cal["alpha_sp"], "ref_k": cal["ref_k"],
        "cozoning_prop_cfg": cal["cozoning_prop_cfg"], "ablation_regime": cal.get("ablation_regime")}
    routed = check_zerosingle_comm_route(pack, q, prior, cal.get("comm_prior_weight", 0.0),
        ablation_regime=cal.get("ablation_regime"))
    if routed:
        it = prepare_partner_comm_item(pack, logits, attention, q, prior,
            comm_prior_weight=cal.get("comm_prior_weight", 0.0), **kwargs)
        route = "partner"
    elif pack["rule_records"][q].get("rule_known"):
        return None  # No soft correction is admitted for existing known-rule queries.
    else:
        it = _prepare_item_core(pack, logits, attention, q, prior, **kwargs)
        route = "standard"
    if it["known"]:
        return None
    return {"route": route, "constraint_signature": constraint_signature(pack, q),
        "cand_list": [list(c) for c in it["cand_list"]],
        "in_base": it["in_base"].tolist(), "in_new": it["in_new"].tolist()}


def expand_frozen_menu(menu: dict | None, pack: dict, q: int,
                       school_bundles: list[list[str]]) -> dict | None:
    """Admit supported sets in both pools, independently of scores or labels."""
    if menu is None:
        return None
    base, new = frozen_pools(menu, pack, q, menu["route"], pack["inc_sets"][q],
                             pack["exc_sets"][q], pack["site_edges_list"][q])
    axis = {s: i for i, s in enumerate(pack["school_ids"])}
    for bundle in school_bundles:
        ids = {axis[s] for s in bundle}
        if ids & set(pack["exc_sets"][q]):
            continue
        candidate = close_set_indices(ids, set(pack["inc_sets"][q]), set(pack["exc_sets"][q]),
                                      pack["site_edges_list"][q])
        if candidate:
            base.add(tuple(candidate))
            new.add(tuple(candidate))
    cs = sorted(base | new, key=lambda c: (len(c), c))
    return {**menu, "cand_list": [list(c) for c in cs],
            "in_base": [c in base for c in cs], "in_new": [c in new for c in cs]}


def shuffled_school_evidence(evaluated: list[dict], clauses: dict, seed: int) -> tuple[list[dict], dict]:
    """Permute public school bundles within district/type/coverage strata.

    Co-zoned schools stay together. Sparse buckets without a peer are unchanged
    and explicitly reported, so the negative control cannot be overstated.
    """
    rng = np.random.default_rng(seed)
    all_mapping, audits = {}, {}
    for d in sorted({c["district"] for c in clauses["clauses"]}):
        cs = [c for c in clauses["clauses"] if c["district"] == d]
        parent = {s: s for c in cs for s in c["school_ids"]}
        def root(s):
            while parent[s] != s:
                s = parent[s]
            return s
        for c in cs:
            for s in c["school_ids"][1:]:
                parent[root(s)] = root(c["school_ids"][0])
        grouped = defaultdict(list)
        for s in sorted(parent):
            grouped[root(s)].append(s)
        buckets = defaultdict(list)
        bundle_audit = []
        for bundle in grouped.values():
            relevant = [c for c in cs if set(c["school_ids"]) & set(bundle)]
            def mods(e):
                if e["op"] == "atom": return {e["modality"]}
                if e["op"] == "not": return mods(e["child"])
                return set().union(*(mods(ch) for ch in e.get("children", [])))
            has_geo = any("geometry" in mods(c["expr"]) for c in relevant)
            coverage = sum(bool(set(e["hints"]["scoped"]["support"]) & set(bundle))
                for e in evaluated if e["district"] == d)
            bucket = (len(bundle), tuple(sorted({c["kind"] for c in relevant})),
                      has_geo, 0 if coverage <= 2 else (1 if coverage <= 8 else 2))
            buckets[bucket].append(bundle)
            bundle_audit.append({"schools": bundle, "coverage": coverage, "bucket": list(bucket)})
        mapping = {}
        for bundles in buckets.values():
            order = list(rng.permutation(len(bundles)))
            shift = int(rng.integers(1, len(order))) if len(order) > 1 else 0
            for i, a in enumerate(order):
                b = order[(i + shift) % len(order)]
                mapping.update(zip(bundles[a], bundles[b]))
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("School shuffle must be a bijection")
        all_mapping[d] = mapping
        audits[d] = {"mapping": mapping, "bundles": bundle_audit,
                     "moved_schools": sum(a != b for a, b in mapping.items()),
                     "fixed_schools": sum(a == b for a, b in mapping.items())}
    result = copy.deepcopy(evaluated)
    for ev in result:
        mp = all_mapping.get(ev["district"], {})
        for field in ("support", "exclude"):
            ev["hints"]["scoped"][field] = sorted(mp.get(s, s) for s in ev["hints"]["scoped"][field])
    return result, {"seed": seed, "districts": audits,
                    "stratification": "district, bundle size, include/exclude type, geometry present, public coverage (0-2/3-8/9+)"}
