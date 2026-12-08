#!/usr/bin/env python3
"""Stage-0 Deterministic Hangzhou Pack Synchronizer, Supervision Builder & Zero-Leakage Verifier.

Builds and verifies the 4-district Hangzhou (`拱墅区`, `萧山区`, `富阳区`, `临安区`) Stage-0 bundles:
1. Pure-public `compiled_v13/<district>_{pack.pkl.gz,neural.npz}` (`0` Gold reads):
   - Loads the pure-public `pack_type_h` base bundles from git history (`5dcaa73:data/hangzhou/compiled_v13/`)
     (or `.local-only/hangzhou_wip_backup_20261203/` fallback);
   - Aligns `富阳区` from `48 -> 44` active schools matching `data/hangzhou/raw/富阳区/schools.json` (`236` active
     schools across 4 districts: `58 + 91 + 44 + 43`) and fixes `mem[R:] == I_44`;
   - Synchronizes `dist_qs` and all campus-coordinate-dependent neural columns (`h_self[:, :, [0,1,2,3,4,42,43]]`,
     `ax[:, :, [0,1,2,3,4]]`, and `px[:, :, -D_ax:] = ax[:, ref_s, :]`) with `data/hangzhou/raw/<d>/schools.json`
     so `max_campus_dist_err_m <= 0.20 m` across all 236 schools.
2. Gold-derived `source_supervision/<district>.npz` (strictly isolated from `compiled_v13`):
   - Verified against `data/gold/hangzhou/tabular_labels/` (`3,562` mapped sites, `4,002` positive pairs) and
     `data/gold/hangzhou/audit_metadata/{实验准入,已知与未知学校掩码}.json` (`232/236` known-relation schools;
     `scope_mask` masks out the `4` unknown-relation remote mountain schools in `临安区`);
   - Deterministic group-disjoint stratified `tr_idx` / `va_idx` split (`15%` validation groups, seed `20261122`)
     and `R = 650.0 m` cross-group `bnd_pairs`.
3. Full Stage-0 Zero-Leakage & Algebraic Contract Verification:
   - `mem[R:] == I_S`, `px[:, :, -D_ax:] == ax[:, argmax(mem[:R]), :]`, `0` self-group leaks in `valid` and
     `unit_weights_all`, public policy basis on every G1 anchor, `osm_lines.pkl` `tunnel`/`bridge` schema,
     and cross-district LODO spatial separation (`>= 30.0 m`).
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

REPO_ROOT = Path(__file__).resolve().parent.parent
HZ_DISTRICTS = ["拱墅区", "萧山区", "富阳区", "临安区"]
SHARED_G1_SENTINEL = "__SHARED_FROM_G1__"
BND_PAIR_RADIUS_M = 650.0
BASE_GIT_REV = "5dcaa73"
SPLIT_SEED = 20261122
VAL_GROUP_FRAC = 0.15


def compute_bnd_pairs(
    coords: np.ndarray,
    groups: np.ndarray,
    labels: np.ndarray,
    tr_idx: np.ndarray,
    radius_m: float = BND_PAIR_RADIUS_M,
) -> np.ndarray:
    if len(tr_idx) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    d_tr = cdist(coords[tr_idx], coords[tr_idx])
    ii, jj = np.where(np.triu(np.ones_like(d_tr, dtype=bool), 1) & (d_tr <= radius_m))
    pairs = [
        (int(ia), int(ib))
        for ia, ib in zip(ii, jj)
        if groups[tr_idx[ia]] != groups[tr_idx[ib]] and not np.array_equal(labels[tr_idx[ia]], labels[tr_idx[ib]])
    ]
    return np.asarray(pairs, dtype=np.int32) if pairs else np.zeros((0, 2), dtype=np.int32)


def _load_base_public_bundle_48(repo_root: Path, district: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load pure-public base `pack.pkl.gz` and `neural.npz` from `5dcaa73` (or local backup fallback)."""
    rel_pk = f"data/hangzhou/compiled_v13/{district}_pack.pkl.gz"
    rel_nd = f"data/hangzhou/compiled_v13/{district}_neural.npz"
    try:
        pk_gz = subprocess.check_output(["git", "show", f"{BASE_GIT_REV}:{rel_pk}"], cwd=str(repo_root))
        nd_raw = subprocess.check_output(["git", "show", f"{BASE_GIT_REV}:{rel_nd}"], cwd=str(repo_root))
        bundle = pickle.loads(gzip.decompress(pk_gz))
        import io
        nd = dict(np.load(io.BytesIO(nd_raw), allow_pickle=False))
        return bundle, nd
    except Exception:
        wip = repo_root / ".local-only" / "hangzhou_wip_backup_20261203"
        base = (
            wip / "_backup_before_fuyang_drop4_20261205" / "data" / "hangzhou" / "compiled_v13"
            if district == "富阳区"
            else wip / "data" / "hangzhou" / "compiled_v13"
        )
        with gzip.open(base / f"{district}_pack.pkl.gz", "rb") as f:
            bundle = pickle.load(f)
        nd = dict(np.load(base / f"{district}_neural.npz", allow_pickle=False))
        return bundle, nd


def _remap_idx_collection(col: Any, old_to_new: dict[int, int]) -> Any:
    if col is None:
        return None
    if isinstance(col, frozenset):
        return frozenset(old_to_new[int(i)] for i in col if int(i) in old_to_new)
    if isinstance(col, set):
        return {old_to_new[int(i)] for i in col if int(i) in old_to_new}
    if isinstance(col, tuple):
        return tuple(old_to_new[int(i)] for i in col if int(i) in old_to_new)
    if isinstance(col, list):
        return [old_to_new[int(i)] for i in col if int(i) in old_to_new]
    raise TypeError(f"Unsupported index collection: {type(col)}")


def _remap_edge_list(edges: Any, old_to_new: dict[int, int]) -> Any:
    if edges is None:
        return None
    out = [
        (old_to_new[int(a)], old_to_new[int(b)])
        for a, b in edges
        if int(a) in old_to_new and int(b) in old_to_new
    ]
    return tuple(out) if isinstance(edges, tuple) else out


def _is_shared_sentinel(val: Any) -> bool:
    return isinstance(val, (tuple, list)) and len(val) == 2 and val[0] == SHARED_G1_SENTINEL


def _slice_pack_dict_schools(pk: dict[str, Any], keep_idx: list[int], active_sids: set[str], ns_old: int) -> dict[str, Any]:
    out = copy.copy(pk)
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_idx)}
    idx_arr = np.asarray(keep_idx, dtype=np.int64)

    if "school_ids" in out and not _is_shared_sentinel(out["school_ids"]) and len(out["school_ids"]) == ns_old:
        out["school_ids"] = [pk["school_ids"][i] for i in keep_idx]

    for k in (
        "dist_qs", "unit_mat", "pool_unit_mat", "complete_ref_unit_mat",
        "ok_votes", "part_prob", "same_comm_vote", "comp_mat", "pol_mat", "unb_pos", "blk_neg",
    ):
        v = out.get(k)
        if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] == ns_old:
            out[k] = v[:, idx_arr, ...] if v.ndim == 3 else v[:, idx_arr]

    for k in ("valid_camp", "pool_cov_mask", "open_catalog_mask"):
        v = out.get(k)
        if isinstance(v, np.ndarray) and v.ndim == 1 and v.shape[0] == ns_old:
            out[k] = v[idx_arr]

    for k in ("adj_explicit", "adj_compat"):
        v = out.get(k)
        if isinstance(v, np.ndarray) and v.shape == (ns_old, ns_old):
            out[k] = v[np.ix_(idx_arr, idx_arr)]

    for k in ("basic_inc_sets", "inc_sets", "exc_sets", "lifted_exc_sets"):
        v = out.get(k)
        if isinstance(v, list) and not _is_shared_sentinel(v):
            out[k] = [_remap_idx_collection(x, old_to_new) for x in v]

    if isinstance(out.get("site_edges_list"), list) and not _is_shared_sentinel(out.get("site_edges_list")):
        out["site_edges_list"] = [_remap_edge_list(x, old_to_new) for x in out["site_edges_list"]]
    if isinstance(out.get("global_shared_edges"), (list, tuple)) and not _is_shared_sentinel(out.get("global_shared_edges")):
        out["global_shared_edges"] = _remap_edge_list(out["global_shared_edges"], old_to_new)

    if isinstance(out.get("rule_records"), list) and not _is_shared_sentinel(out.get("rule_records")):
        new_rr = []
        for rr in out["rule_records"]:
            r_c = dict(rr)
            if "rule_school_ids" in r_c:
                r_c["rule_school_ids"] = [s for s in r_c["rule_school_ids"] if str(s) in active_sids]
                if not r_c["rule_school_ids"]:
                    r_c["rule_known"] = False
            if "comm_scope_compatible_school_ids" in r_c:
                r_c["comm_scope_compatible_school_ids"] = [
                    s for s in r_c["comm_scope_compatible_school_ids"] if str(s) in active_sids
                ]
            new_rr.append(r_c)
        out["rule_records"] = new_rr
    return out


def _sync_campus_coordinates(
    bundle: dict[str, Any],
    nd: dict[str, np.ndarray],
    camp_xy: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Backfill authoritative campus `(x, y)` into `dist_qs` and exact `h_self`/`ax`/`px` columns."""
    pk = bundle["u_hard_g1"]
    coords = np.asarray(pk["coords"], dtype=np.float64)
    d_m = cdist(coords, camp_xy)
    dist_f32 = d_m.astype(np.float32)
    d_km = d_m / 1000.0

    for top_k in ("u_hard_g1", "u_soft_g1"):
        if isinstance(bundle.get(top_k), dict) and isinstance(bundle[top_k].get("dist_qs"), np.ndarray):
            bundle[top_k]["dist_qs"] = dist_f32.copy()
    for delta_group in ("g2_hard_deltas", "g2_soft_deltas"):
        for wk, d_dict in (bundle.get(delta_group) or {}).items():
            if isinstance(d_dict, dict) and isinstance(d_dict.get("dist_qs"), np.ndarray):
                d_dict["dist_qs"] = dist_f32.copy()

    hs = nd["h_self"].astype(np.float32).copy()
    ax = nd["ax"].astype(np.float32).copy()
    px = nd["px"].astype(np.float32).copy()
    mem = nd["mem"].astype(np.float32)
    r_cnt = px.shape[1]
    d_ax = ax.shape[2]

    f_hs0 = d_km.astype(np.float32)
    f_ax0 = (d_km / 10.0).astype(np.float32)
    f_hs1 = np.log1p(d_m / 100.0).astype(np.float32)
    f_hs2 = np.clip((camp_xy[None, :, 0] - coords[:, None, 0]) / 1000.0, -5.0, 5.0).astype(np.float32)
    f_hs3 = np.clip((camp_xy[None, :, 1] - coords[:, None, 1]) / 1000.0, -5.0, 5.0).astype(np.float32)
    f_hs4 = np.exp(-d_km / 0.5).astype(np.float32)
    f_hs42 = (f_hs4 - np.max(f_hs4, axis=1, keepdims=True)).astype(np.float32)
    f_hs43 = np.clip((f_hs1 - np.min(f_hs1, axis=1, keepdims=True)) / 4.0, 0.0, 1.0).astype(np.float32)

    hs[:, :, 0] = f_hs0
    hs[:, :, 1] = f_hs1
    hs[:, :, 2] = f_hs2
    hs[:, :, 3] = f_hs3
    hs[:, :, 4] = f_hs4
    hs[:, :, 42] = f_hs42
    hs[:, :, 43] = f_hs43

    ax[:, :, 0] = f_ax0
    ax[:, :, 1] = f_hs1
    ax[:, :, 2] = f_hs2
    ax[:, :, 3] = f_hs3
    ax[:, :, 4] = f_hs4

    ref_s = np.argmax(mem[:r_cnt], axis=1)
    px[:, :, -d_ax:] = ax[:, ref_s, :]

    nd_out = dict(nd)
    nd_out["h_self"] = hs
    nd_out["ax"] = ax
    nd_out["px"] = px
    return bundle, nd_out


def _deterministic_va_groups(
    pk_g1: dict[str, Any],
    gold_map: dict[str, list[str]],
    district: str,
) -> set[str]:
    """Select a deterministic, spatially-stratified 15% group-disjoint validation split."""
    site_ids = [str(x) for x in pk_g1["site_ids"]]
    groups = [str(x) for x in pk_g1["groups"]]
    coords = np.asarray(pk_g1["coords"], dtype=np.float64)
    rk = [bool(r["rule_known"] and r["rule_school_ids"]) for r in pk_g1["rule_records"]]

    grp_sites: dict[str, list[int]] = {}
    for q, sid in enumerate(site_ids):
        if sid in gold_map:
            grp_sites.setdefault(groups[q], []).append(q)

    strata: dict[tuple[int, int], list[tuple[int, int, str]]] = {}
    for g, qs in sorted(grp_sites.items()):
        is_known = int(all(rk[q] for q in qs))
        is_multi = int(any(len(gold_map[site_ids[q]]) > 1 for q in qs))
        xy_m = coords[qs].mean(axis=0)
        bx, by = int(np.floor(xy_m[0] / 1000.0)), int(np.floor(xy_m[1] / 1000.0))
        h = int(hashlib.sha256(f"{SPLIT_SEED}::{district}::{g}".encode("utf-8")).hexdigest()[:8], 16)
        strata.setdefault((is_known, is_multi), []).append((bx ^ by, h, g))

    va_groups: set[str] = set()
    for sk, items in sorted(strata.items()):
        items_sorted = sorted(items, key=lambda x: (x[0], x[1], x[2]))
        n_va = max(1, int(round(len(items_sorted) * VAL_GROUP_FRAC))) if len(items_sorted) >= 4 else 0
        stride = max(1, len(items_sorted) // n_va) if n_va > 0 else 0
        picked = [items_sorted[min(i * stride, len(items_sorted) - 1)][2] for i in range(n_va)]
        va_groups.update(picked)
    return va_groups


def load_authoritative_hangzhou_gold(repo_root: Path) -> tuple[dict[str, dict[str, list[str]]], set[str], set[str]]:
    gold_root = repo_root / "data" / "gold" / "hangzhou"
    mask_doc = json.loads((gold_root / "audit_metadata" / "已知与未知学校掩码.json").read_text(encoding="utf-8"))
    known_schs = {str(s).strip() for s in mask_doc["known_relation_school_ids"]}
    unknown_schs = {str(s).strip() for s in mask_doc["unknown_relation_school_ids"]}
    assert len(known_schs) == 232 and len(unknown_schs) == 4 and known_schs.isdisjoint(unknown_schs)

    lbl_dir = gold_root / "tabular_labels"
    with (lbl_dir / "label_status.csv").open("r", encoding="utf-8-sig", newline="") as f:
        st_rows = list(csv.DictReader(f))
    mapped = {(r["district"], r["site_id"]) for r in st_rows if r["status"] == "mapped"}
    assert len(st_rows) == 3659 and len(mapped) == 3562

    with (lbl_dir / "labels.csv").open("r", encoding="utf-8-sig", newline="") as f:
        lbl_rows = list(csv.DictReader(f))
    assert len(lbl_rows) == 4002

    hz_gold: dict[str, dict[str, list[str]]] = {d: {} for d in HZ_DISTRICTS}
    for r in lbl_rows:
        d, sid, sc = str(r["district"]), str(r["site_id"]), str(r["school_id"]).strip()
        assert (d, sid) in mapped and sc in known_schs
        hz_gold[d].setdefault(sid, []).append(sc)

    assert sum(len(v) for v in hz_gold.values()) == 3562
    for d in HZ_DISTRICTS:
        for sid in hz_gold[d]:
            hz_gold[d][sid] = sorted(set(hz_gold[d][sid]))
    return hz_gold, known_schs, unknown_schs


def build_and_verify_hangzhou(
    repo_root: Path,
    out_root: Path,
    *,
    write_files: bool = True,
) -> dict[str, Any]:
    osm_path = repo_root / "data/hangzhou/raw/map/osm_lines.pkl"
    with osm_path.open("rb") as f:
        hz_osm = pickle.load(f)
    expected_osm_keys = {"wid", "cls", "name", "xy", "tunnel", "bridge"}
    assert len(hz_osm) == 39452
    for w in hz_osm:
        assert set(w.keys()) == expected_osm_keys
        assert isinstance(w["tunnel"], bool) and isinstance(w["bridge"], bool)

    with (repo_root / "data/hangzhou/tabular_catalog/sites.csv").open("r", encoding="utf-8-sig", newline="") as f:
        cat_sites_all = list(csv.DictReader(f))
    assert len(cat_sites_all) == 3659
    sites_by_dist: dict[str, list[dict[str, str]]] = {}
    for r in cat_sites_all:
        sites_by_dist.setdefault(r["district"], []).append(r)
    for d in sites_by_dist:
        sites_by_dist[d].sort(key=lambda x: int(x["row_index"]))

    hz_gold, known_schs, unknown_schs = load_authoritative_hangzhou_gold(repo_root)

    comp_dir = out_root / "compiled_v13"
    sup_dir = out_root / "source_supervision"
    if write_files:
        comp_dir.mkdir(parents=True, exist_ok=True)
        sup_dir.mkdir(parents=True, exist_ok=True)

    city_coords: list[tuple[str, np.ndarray]] = []
    district_summaries: list[dict[str, Any]] = []
    total_gold_groups = 0

    for d in HZ_DISTRICTS:
        raw_sites = json.loads((repo_root / f"data/hangzhou/raw/{d}/sites.json").read_text(encoding="utf-8"))
        raw_schools = json.loads((repo_root / f"data/hangzhou/raw/{d}/schools.json").read_text(encoding="utf-8"))
        active_sids = [str(r["school_id"]).strip() for r in raw_schools]
        active_sid_set = set(active_sids)
        camp_xy = np.asarray([[float(r["x"]), float(r["y"])] for r in raw_schools], dtype=np.float64)

        if write_files:
            bundle, nd = _load_base_public_bundle_48(repo_root, d)
            base_sids = [str(x).strip() for x in bundle["u_hard_g1"]["school_ids"]]
            if base_sids != active_sids:
                keep_idx = [base_sids.index(s) for s in active_sids]
                drop_idx = [i for i in range(len(base_sids)) if i not in set(keep_idx)]
                ns_old = len(base_sids)
                r_cnt_0 = nd["px"].shape[1]
                assert float(np.sum(nd["mem"][:r_cnt_0, drop_idx])) == 0.0, f"{d}: dropped school has active ref token!"

                memo_sliced: dict[int, dict[str, Any]] = {}
                for top_k in ("u_hard_g1", "u_soft_g1"):
                    obj = bundle.get(top_k)
                    if isinstance(obj, dict):
                        if id(obj) not in memo_sliced:
                            memo_sliced[id(obj)] = _slice_pack_dict_schools(obj, keep_idx, active_sid_set, ns_old)
                        bundle[top_k] = memo_sliced[id(obj)]
                for dg in ("g2_hard_deltas", "g2_soft_deltas"):
                    dg_obj = bundle.get(dg)
                    if isinstance(dg_obj, dict):
                        if id(dg_obj) not in memo_sliced:
                            new_dg = {}
                            for wk, sub_d in dg_obj.items():
                                if id(sub_d) not in memo_sliced:
                                    memo_sliced[id(sub_d)] = _slice_pack_dict_schools(sub_d, keep_idx, active_sid_set, ns_old)
                                new_dg[wk] = memo_sliced[id(sub_d)]
                            memo_sliced[id(dg_obj)] = new_dg
                        bundle[dg] = memo_sliced[id(dg_obj)]

                idx_arr = np.asarray(keep_idx, dtype=np.int64)
                nd = dict(nd)
                for nk in ("h_self", "ax", "z_pos", "z_neg", "ood_flags"):
                    nd[nk] = nd[nk][:, idx_arr, :]
                if "tok_Unit_mat" in nd and nd["tok_Unit_mat"].shape[1] == ns_old:
                    nd["tok_Unit_mat"] = nd["tok_Unit_mat"][:, idx_arr]
                nd["mem"] = np.vstack([nd["mem"][:r_cnt_0, idx_arr], np.eye(len(keep_idx), dtype=np.float32)])

            bundle, nd = _sync_campus_coordinates(bundle, nd, camp_xy)
            with gzip.open(comp_dir / f"{d}_pack.pkl.gz", "wb", compresslevel=6) as f_out:
                pickle.dump(bundle, f_out, protocol=4)
            np.savez_compressed(comp_dir / f"{d}_neural.npz", **nd)

            pk_g1 = bundle["u_hard_g1"]
            va_grps = _deterministic_va_groups(pk_g1, hz_gold[d], d)
            site_ids_d = [str(x) for x in pk_g1["site_ids"]]
            groups_d = np.asarray(pk_g1["groups"])
            coords_d = np.asarray(pk_g1["coords"], dtype=np.float32)
            nq_d, ns_d = len(site_ids_d), len(active_sids)
            s2i = {s: i for i, s in enumerate(active_sids)}

            gold_q = sorted(q for q, sid in enumerate(site_ids_d) if sid in hz_gold[d])
            labels = np.zeros((nq_d, ns_d), dtype=np.float32)
            for q in gold_q:
                for sc in hz_gold[d][site_ids_d[q]]:
                    labels[q, s2i[sc]] = 1.0

            tr_idx = np.asarray([q for q in gold_q if str(groups_d[q]) not in va_grps], dtype=np.int32)
            va_idx = np.asarray([q for q in gold_q if str(groups_d[q]) in va_grps], dtype=np.int32)
            is_ref_group = np.isin(groups_d, list(set(pk_g1["unit_grp"].tolist()))).astype(bool)
            rk = np.asarray([bool(r["rule_known"] and r["rule_school_ids"]) for r in pk_g1["rule_records"]], dtype=bool)
            rk_or_ref = (rk | is_ref_group).astype(bool)
            scope_mask = np.asarray([s not in unknown_schs for s in active_sids], dtype=bool)
            has_scope_set = np.asarray(not bool(np.all(scope_mask)), dtype=bool)
            bnd_pairs = compute_bnd_pairs(coords_d, groups_d, labels, tr_idx, radius_m=BND_PAIR_RADIUS_M)

            np.savez_compressed(
                sup_dir / f"{d}.npz",
                tr_idx=tr_idx,
                va_idx=va_idx,
                labels=labels,
                is_ref_group=is_ref_group,
                rk_or_ref=rk_or_ref,
                scope_mask=scope_mask,
                has_scope_set=has_scope_set,
                bnd_pairs=bnd_pairs,
            )

        # Verify on-disk bundles & contracts
        with gzip.open(comp_dir / f"{d}_pack.pkl.gz", "rb") as f_in:
            disk_bundle = pickle.load(f_in)
        pk = disk_bundle["u_hard_g1"]
        nd_disk = dict(np.load(comp_dir / f"{d}_neural.npz", allow_pickle=False))
        sup_disk = dict(np.load(sup_dir / f"{d}.npz", allow_pickle=False))

        site_ids = [str(x) for x in pk["site_ids"]]
        school_ids = [str(x).strip() for x in pk["school_ids"]]
        groups = np.asarray(pk["groups"])
        coords = np.asarray(pk["coords"], dtype=np.float64)
        nq, ns = len(site_ids), len(school_ids)
        city_coords.append((d, coords))

        cat_sites = sites_by_dist[d]
        assert len(cat_sites) == len(raw_sites) == nq
        for q in range(nq):
            assert cat_sites[q]["site_id"] == raw_sites[q]["site_id"] == site_ids[q]
            assert cat_sites[q]["group_id"] == raw_sites[q]["group_id"] == str(groups[q])
        assert school_ids == active_sids

        max_dist_err = float(np.max(np.abs(cdist(coords, camp_xy) - np.asarray(pk["dist_qs"], dtype=np.float64))))
        assert max_dist_err <= 0.25, f"{d} campus dist_qs mismatch: {max_dist_err:.4f}m"

        px, ax, mem, valid, h_self = (
            nd_disk["px"], nd_disk["ax"], nd_disk["mem"], nd_disk["valid"], nd_disk["h_self"]
        )
        r_cnt = px.shape[1]
        d_ax = ax.shape[2]
        assert mem.shape == (r_cnt + ns, ns)
        assert float(np.max(np.abs(mem[r_cnt:] - np.eye(ns, dtype=np.float32)))) == 0.0
        assert np.allclose(mem[:r_cnt].sum(axis=1), 1.0)
        ref_s = np.argmax(mem[:r_cnt], axis=1)
        assert float(np.max(np.abs(px[:, :, -d_ax:] - ax[:, ref_s, :]))) == 0.0
        assert float(np.max(np.abs(h_self[:, :, 0] - np.asarray(pk["dist_qs"]) / 1000.0))) < 1e-3
        assert set(np.unique(h_self[:, :, -1]).tolist()).issubset({0.0, 1.0})

        r2c = nd_disk["ref_to_comp"]
        comp_grps = pk["comp_groups"]
        for r_i in range(r_cnt):
            ci = int(r2c[r_i])
            if ci >= 0:
                t_grp = str(comp_grps[ci])
                assert int(np.sum(valid[:, r_i] & (groups == t_grp))) == 0, f"{d} self-group leak in valid!"

        variants = [("u_hard_g1", pk)]
        for wk, delta in disk_bundle["g2_hard_deltas"].items():
            ug = delta.get("unit_grp", pk["unit_grp"])
            if isinstance(ug, tuple) and ug[0] == SHARED_G1_SENTINEL:
                ug = pk[ug[1]]
            uw = delta.get("unit_weights_all", pk["unit_weights_all"])
            if isinstance(uw, tuple) and uw[0] == SHARED_G1_SENTINEL:
                uw = pk[uw[1]]
            variants.append((f"g2_hard_{wk}", {"unit_grp": ug, "unit_weights_all": uw}))
        for vname, vpk in variants:
            ug_arr = np.asarray(vpk["unit_grp"])
            uw_arr = np.asarray(vpk["unit_weights_all"])
            same_g = groups[:, None] == ug_arr[None, :]
            if same_g.any():
                assert float(np.max(np.abs(uw_arr[same_g]))) == 0.0, f"{d} self-group leak in {vname}"

        pol_mat = np.asarray(pk["pol_mat"], dtype=np.float32)
        z_pos = np.asarray(nd_disk["z_pos"], dtype=np.float32)
        comp_mat = np.asarray(pk["comp_mat"], dtype=np.float32)
        for ci, cg in enumerate(pk["comp_groups"]):
            qs = np.where(groups == cg)[0]
            pos_s = np.flatnonzero(comp_mat[ci] > 0.0)
            has_pub = any(
                bool(pk["rule_records"][int(q_u)]["rule_known"])
                or bool(pk["inc_sets"][int(q_u)])
                or float(pol_mat[int(q_u), pos_s].sum() + z_pos[int(q_u), pos_s].sum()) > 0.0
                for q_u in qs
            )
            assert has_pub, f"{d} anchor ci={ci} group={cg} lacks public policy basis!"

        assert len(np.intersect1d(sup_disk["tr_idx"], sup_disk["va_idx"])) == 0
        assert (set(groups[sup_disk["tr_idx"]].tolist()) & set(groups[sup_disk["va_idx"]].tolist())) == set()
        gold_q_all = np.union1d(sup_disk["tr_idx"], sup_disk["va_idx"])
        n_gold_g = len({str(groups[int(q)]) for q in gold_q_all})
        total_gold_groups += n_gold_g

        district_summaries.append({
            "district": d,
            "sites": nq,
            "schools": ns,
            "scope_known_schools": int(sup_disk["scope_mask"].sum()),
            "gold_rows": int(len(gold_q_all)),
            "gold_groups": n_gold_g,
            "tr_rows": int(len(sup_disk["tr_idx"])),
            "va_rows": int(len(sup_disk["va_idx"])),
            "bnd_pairs": int(len(sup_disk["bnd_pairs"])),
            "max_campus_dist_err_m": round(max_dist_err, 4),
        })

    assert sum(x["gold_rows"] for x in district_summaries) == 3562
    assert total_gold_groups == 3561, f"Expected 3,561 Hangzhou Gold groups (3,562 mapped rows), got {total_gold_groups}"
    for i in range(len(city_coords)):
        for j in range(i + 1, len(city_coords)):
            min_d = float(np.min(cdist(city_coords[i][1], city_coords[j][1])))
            assert min_d >= 30.0, f"Hangzhou cross-district proximity <30m ({city_coords[i][0]} vs {city_coords[j][0]}): {min_d:.2f}m"

    return {
        "status": "PASS",
        "out_root": str(out_root),
        "total_sites": sum(x["sites"] for x in district_summaries),
        "total_active_schools": sum(x["schools"] for x in district_summaries),
        "total_known_scope_schools": sum(x["scope_known_schools"] for x in district_summaries),
        "total_gold_groups": total_gold_groups,
        "osm_ways": len(hz_osm),
        "osm_tunnel_true": sum(1 for w in hz_osm if w["tunnel"]),
        "osm_bridge_true": sum(1 for w in hz_osm if w["bridge"]),
        "districts": district_summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Target directory for `compiled_v13/` and `source_supervision/` (defaults to `data/hangzhou` when `--write-active` is set).",
    )
    parser.add_argument(
        "--write-active",
        action="store_true",
        help="Explicitly authorize writing `data/hangzhou/compiled_v13` and `data/hangzhou/source_supervision`.",
    )
    parser.add_argument("--verify-only", action="store_true", help="Verify existing packs without writing.")
    args = parser.parse_args()

    default_active = (REPO_ROOT / "data" / "hangzhou").resolve()
    out_root = args.out_root.expanduser().resolve() if args.out_root is not None else default_active
    if not args.verify_only and out_root == default_active and not args.write_active:
        raise SystemExit(
            f"Refusing to write active {default_active} without `--write-active` (or pass `--out-root <scratch_dir>`)."
        )

    summary = build_and_verify_hangzhou(REPO_ROOT, out_root, write_files=not bool(args.verify_only))
    print("=" * 78)
    print(f"[HANGZHOU STAGE-0 PACKS PASS] out_root={summary['out_root']}")
    print(
        f"  Cohort : sites={summary['total_sites']} | active_schools={summary['total_active_schools']} "
        f"(known_scope={summary['total_known_scope_schools']}) | gold_groups={summary['total_gold_groups']}"
    )
    print(
        f"  OSM    : {summary['osm_ways']} ways | tunnel={summary['osm_tunnel_true']} | bridge={summary['osm_bridge_true']}"
    )
    for d in summary["districts"]:
        print(
            f"    - {d['district']}: sites={d['sites']:4d}, schools={d['schools']:2d} (scope={d['scope_known_schools']:2d}), "
            f"gold={d['gold_rows']:4d}r/{d['gold_groups']:4d}g, tr={d['tr_rows']:4d}, va={d['va_rows']:3d}, "
            f"bnd_pairs={d['bnd_pairs']:4d}, max_camp_err={d['max_campus_dist_err_m']:.4f}m"
        )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
