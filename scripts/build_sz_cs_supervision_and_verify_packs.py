#!/usr/bin/env python3
"""Stage-0 Reproducible Supervision/OSM Builder & Zero-Leakage Pack Contract Verifier.

Supports:
1. Deterministic Stage-0 reconstruction (`--rebuild`) of:
   - `data/shenzhen/raw/map/osm_lines.pkl` (`tunnel` & `bridge` boolean attributes from `roads_osm.json`)
   - `data/{shenzhen,changsha}/source_supervision/*.npz` (8 districts, 100% synced with the locked
     `5,807`-group Gold benchmark = Shenzhen `2,045g` + Changsha `3,762g`)
2. Full read-only contract & zero-leakage verification (default mode, exit code 0 on pass):
   - Locked `5,807`-group Gold SHA-256 & single-district JSON parity (`0` missing/extra/mismatched rows)
   - Purified two-city `data/tabular_catalog/` (`5978 / 532 / 882`) & `data/gold/tabular_labels/`
     (`5978 / 8881`) SHA-256, primary/foreign key, coordinate, and Changsha 251-school block-rotation parity
   - Shenzhen & Changsha `osm_lines.pkl` schema & Shenzhen `63` explicit road tunnels (`tunnel=True`)
   - Exact array-level parity between on-disk `source_supervision/*.npz` and clean Stage-0 rebuild,
     strict `tr_idx` / `va_idx` group disjointness, and `R = 650.0 m` `bnd_pairs` consistency
   - Algebraic & zero-leakage contracts on all 8 `compiled_v13/*_pack.pkl.gz` and `*_neural.npz` bundles:
     `mem[R:] == I_S`, `px[:, :, -D_ax:] == ax[:, argmax(mem[:R]), :]`, cross-group `valid` & `unit_weights`
     isolation (`0` self-group leaks), campus coordinate parity (`<= 5.0 m`), and cross-district LODO
     spatial separation (`0` cross-district pairs `< 30.0 m`).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

REPO_ROOT = Path(__file__).resolve().parent.parent

SZ_DISTRICTS = ["龙华区", "龙岗区", "光明区", "坪山区"]
CS_DISTRICTS = ["天心区", "芙蓉区", "雨花区", "开福区"]
SHARED_G1_SENTINEL = "__SHARED_FROM_G1__"
BND_PAIR_RADIUS_M = 650.0


def _is_truthy_osm_tag(val: Any) -> bool:
    if val is None or val is False:
        return False
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() not in {"", "no", "false", "0", "none"}


def build_shenzhen_osm_lines(repo_root: Path, *, write_disk: bool = False) -> list[dict[str, Any]]:
    """Rebuild Shenzhen `osm_lines.pkl` records with lossless `tunnel` and `bridge` boolean fields."""
    osm_pkl_path = repo_root / "data/shenzhen/raw/map/osm_lines.pkl"
    roads_osm_path = repo_root / "data/shenzhen/raw/map/roads_osm.json"
    assert osm_pkl_path.is_file(), f"Missing {osm_pkl_path}"
    assert roads_osm_path.is_file(), f"Missing {roads_osm_path}"

    with osm_pkl_path.open("rb") as f:
        orig_lines = pickle.load(f)
    roads_osm = json.loads(roads_osm_path.read_text(encoding="utf-8"))
    wid_to_props = {int(feat["properties"]["osm_id"]): feat["properties"] for feat in roads_osm["features"]}

    rebuilt: list[dict[str, Any]] = []
    for w in orig_lines:
        wid = int(w["wid"])
        nm = str(w.get("name") or "").strip()
        cls = str(w["cls"])
        if wid in wid_to_props:
            props = wid_to_props[wid]
            is_tunnel = _is_truthy_osm_tag(props.get("tunnel"))
            is_bridge = _is_truthy_osm_tag(props.get("bridge"))
        else:
            is_tunnel = bool("隧道" in nm and cls in ("major", "secondary", "tertiary", "local", "rail"))
            is_bridge = bool(
                nm.endswith(("大桥", "特大桥", "高架桥", "跨线桥", "立交桥"))
                and cls in ("major", "secondary", "tertiary", "local", "rail")
            )
        rebuilt.append(
            {
                "wid": w["wid"],
                "cls": w["cls"],
                "name": w["name"],
                "xy": w["xy"],
                "tunnel": bool(is_tunnel),
                "bridge": bool(is_bridge),
            }
        )

    if write_disk:
        with osm_pkl_path.open("wb") as f:
            pickle.dump(rebuilt, f, protocol=4)
    return rebuilt


def compute_bnd_pairs(
    coords: np.ndarray,
    groups: np.ndarray,
    labels: np.ndarray,
    tr_idx: np.ndarray,
    radius_m: float = BND_PAIR_RADIUS_M,
) -> np.ndarray:
    """Compute cross-group, label-disagreeing local `tr_idx` boundary pairs within `radius_m` meters."""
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


def load_authoritative_gold(repo_root: Path) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[str, list[str]]]]:
    """Load and verify SHA-256 locked Shenzhen (`2,045g`) and Changsha (`3,864r / 3,762g`) Gold."""
    sz_dir = repo_root / "data/gold/shenzhen"
    sha_lock = json.loads((sz_dir / "source_labels_sha256.json").read_text(encoding="utf-8"))
    assert set(sha_lock.keys()) == {f"{d}.json" for d in SZ_DISTRICTS}

    sz_gold: dict[str, dict[str, list[str]]] = {}
    for d in SZ_DISTRICTS:
        p = sz_dir / "source_labels" / f"{d}.json"
        raw = p.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        assert actual_sha == sha_lock[f"{d}.json"], f"SHA-256 mismatch on {p}: {actual_sha} != {sha_lock[f'{d}.json']}"
        rows = json.loads(raw.decode("utf-8"))
        sz_gold[d] = {}
        for r in rows:
            sid = str(r["site_id"])
            schs = [str(s) for s in r["schools"]]
            assert sid not in sz_gold[d] and len(schs) > 0
            sz_gold[d][sid] = schs

    cs_path = repo_root / "data/gold/changsha/changsha_complete_gold.json"
    cs_doc = json.loads(cs_path.read_text(encoding="utf-8"))
    entries = cs_doc["entries"]
    assert int(cs_doc["count"]) == len(entries) == 3864

    cs_gold: dict[str, dict[str, list[str]]] = {d: {} for d in CS_DISTRICTS}
    for e in entries:
        d = str(e["district"])
        sid = str(e["site_id"])
        schs = [str(s) for s in e["schools"]]
        assert d in cs_gold and sid not in cs_gold[d] and len(schs) > 0
        cs_gold[d][sid] = schs

    return sz_gold, cs_gold


def build_district_supervision(
    pk_g1: dict[str, Any],
    gold_map: dict[str, list[str]],
    va_groups: set[str],
) -> dict[str, np.ndarray]:
    """Deterministically build a single district's `source_supervision/<district>.npz` arrays."""
    site_ids = [str(x) for x in pk_g1["site_ids"]]
    school_ids = [str(x) for x in pk_g1["school_ids"]]
    groups = np.asarray(pk_g1["groups"])
    coords = np.asarray(pk_g1["coords"], dtype=np.float32)
    nq, ns = len(site_ids), len(school_ids)
    s2i = {s: i for i, s in enumerate(school_ids)}

    assert set(gold_map.keys()).issubset(set(site_ids)), "Gold contains site_id absent from compiled pack!"
    gold_q = sorted(q for q, sid in enumerate(site_ids) if sid in gold_map)

    labels = np.zeros((nq, ns), dtype=np.float32)
    for q in gold_q:
        for sc in gold_map[site_ids[q]]:
            assert sc in s2i, f"Unknown Gold school_id {sc}"
            labels[q, s2i[sc]] = 1.0

    tr_idx = np.asarray([q for q in gold_q if str(groups[q]) not in va_groups], dtype=np.int32)
    va_idx = np.asarray([q for q in gold_q if str(groups[q]) in va_groups], dtype=np.int32)
    assert len(np.intersect1d(tr_idx, va_idx)) == 0
    assert (set(groups[tr_idx].tolist()) & set(groups[va_idx].tolist())) == set()

    is_ref_group = np.isin(groups, list(set(pk_g1["unit_grp"].tolist()))).astype(bool)
    rk = np.asarray([bool(r["rule_known"] and r["rule_school_ids"]) for r in pk_g1["rule_records"]], dtype=bool)
    rk_or_ref = (rk | is_ref_group).astype(bool)
    scope_mask = np.ones(ns, dtype=bool)
    has_scope_set = np.asarray(False, dtype=bool)
    bnd_pairs = compute_bnd_pairs(coords, groups, labels, tr_idx, radius_m=BND_PAIR_RADIUS_M)

    return {
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "labels": labels,
        "is_ref_group": is_ref_group,
        "rk_or_ref": rk_or_ref,
        "scope_mask": scope_mask,
        "has_scope_set": has_scope_set,
        "bnd_pairs": bnd_pairs,
    }


def _verify_datapackage(pkg_dir: Path, expected_rows: dict[str, int]) -> dict[str, list[dict[str, str]]]:
    dp_path = pkg_dir / "datapackage.json"
    dp = json.loads(dp_path.read_text(encoding="utf-8"))
    loaded: dict[str, list[dict[str, str]]] = {}
    seen_files = set()
    for res in dp["resources"]:
        fn = str(res["path"])
        seen_files.add(fn)
        p = pkg_dir / fn
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        assert int(res["bytes"]) == len(raw), f"{p}: datapackage bytes {res['bytes']} != {len(raw)}"
        assert str(res["hash"]) == f"sha256:{sha}", f"{p}: datapackage sha256 mismatch"
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert int(res["rows"]) == len(rows) == expected_rows[fn], (
            f"{p}: expected {expected_rows[fn]} rows, datapackage={res['rows']}, actual={len(rows)}"
        )
        assert all(r["city"] in ("深圳", "长沙") for r in rows), f"{p}: unexpected city found!"
        pk_fields = res["schema"]["primaryKey"]
        pks = {tuple(r[k] for k in pk_fields) for r in rows}
        assert len(pks) == len(rows), f"{p}: duplicate primary keys!"
        loaded[fn] = rows
    assert seen_files == set(expected_rows.keys())
    return loaded


def run_build_and_verify(repo_root: Path, *, rebuild: bool = False) -> dict[str, Any]:
    # 0. Active Hangzhou absence check
    assert not (repo_root / "data/hangzhou").exists(), "data/hangzhou must be archived outside active data/!"
    assert not (repo_root / "data/gold/hangzhou").exists(), "data/gold/hangzhou must be archived outside active data/!"

    # 1. Rebuild / verify Shenzhen & Changsha OSM lines
    rebuilt_sz_osm = build_shenzhen_osm_lines(repo_root, write_disk=rebuild)
    with (repo_root / "data/shenzhen/raw/map/osm_lines.pkl").open("rb") as f:
        disk_sz_osm = pickle.load(f)
    with (repo_root / "data/changsha/raw/map/osm_lines.pkl").open("rb") as f:
        disk_cs_osm = pickle.load(f)

    expected_osm_keys = {"wid", "cls", "name", "xy", "tunnel", "bridge"}
    assert len(disk_sz_osm) == len(rebuilt_sz_osm) == 42404
    for a, b in zip(disk_sz_osm, rebuilt_sz_osm):
        assert set(a.keys()) == expected_osm_keys
        assert a["wid"] == b["wid"] and a["cls"] == b["cls"] and a["name"] == b["name"]
        assert isinstance(a["tunnel"], bool) and isinstance(a["bridge"], bool)
        assert a["tunnel"] == b["tunnel"] and a["bridge"] == b["bridge"]
        assert np.array_equal(a["xy"], b["xy"])

    assert len(disk_cs_osm) == 26111
    for w in disk_cs_osm:
        assert set(w.keys()) == expected_osm_keys
        assert isinstance(w["tunnel"], bool) and isinstance(w["bridge"], bool)

    sz_named_road_tunnels = [
        w for w in disk_sz_osm if "隧道" in (w["name"] or "") and w["cls"] in ("major", "secondary", "tertiary", "local")
    ]
    assert len(sz_named_road_tunnels) == 63 and all(w["tunnel"] is True for w in sz_named_road_tunnels), (
        f"Expected 63/63 explicit Shenzhen road tunnels with tunnel=True, got {len(sz_named_road_tunnels)}"
    )
    sz_tunnel_total = sum(1 for w in disk_sz_osm if w["tunnel"])
    sz_bridge_total = sum(1 for w in disk_sz_osm if w["bridge"])

    # 2. Load locked 5,807g Gold & verify single-district Changsha Gold JSON sync
    sz_gold, cs_gold = load_authoritative_gold(repo_root)
    assert sum(len(v) for v in sz_gold.values()) == 2045
    assert sum(len(v) for v in cs_gold.values()) == 3864

    for d in CS_DISTRICTS:
        g_dist_path = repo_root / f"data/gold/changsha/{d}/小区_学校Gold.json"
        g_dist_rows = json.loads(g_dist_path.read_text(encoding="utf-8"))
        assert len(g_dist_rows) == len(cs_gold[d]), f"{g_dist_path}: len {len(g_dist_rows)} != {len(cs_gold[d])}"

    # 3. Verify purified tabular_catalog & tabular_labels
    pub_tables = _verify_datapackage(
        repo_root / "data/tabular_catalog",
        {"sites.csv": 5978, "schools.csv": 532, "policy.csv": 882},
    )
    gold_tables = _verify_datapackage(
        repo_root / "data/gold/tabular_labels",
        {"label_status.csv": 5978, "labels.csv": 8881},
    )

    sch_pks = {(r["district"], r["school_id"]) for r in pub_tables["schools.csv"]}
    site_pks = {(r["district"], r["site_id"]) for r in pub_tables["sites.csv"]}
    assert all((r["district"], r["school_id"]) in sch_pks for r in pub_tables["policy.csv"])
    assert {(r["district"], r["site_id"]) for r in gold_tables["label_status.csv"]} == site_pks
    assert all((r["district"], r["site_id"]) in site_pks for r in gold_tables["labels.csv"])
    assert all((r["school_district"], r["school_id"]) in sch_pks for r in gold_tables["labels.csv"])

    mapped_rows = [r for r in gold_tables["label_status.csv"] if r["status"] == "mapped"]
    assert len(mapped_rows) == 5909  # 2045 SZ + 3864 CS
    lbl_by_site: dict[tuple[str, str], set[str]] = {}
    for r in gold_tables["labels.csv"]:
        lbl_by_site.setdefault((r["district"], r["site_id"]), set()).add(r["school_id"])
    auth_flat = {
        **{(d, sid): set(schs) for d, mp in sz_gold.items() for sid, schs in mp.items()},
        **{(d, sid): set(schs) for d, mp in cs_gold.items() for sid, schs in mp.items()},
    }
    assert set(lbl_by_site.keys()) == set(auth_flat.keys()) == {(r["district"], r["site_id"]) for r in mapped_rows}
    for k, sset in auth_flat.items():
        assert lbl_by_site[k] == sset, f"tabular_labels mismatch on {k}"

    # Index schools & sites from tabular_catalog for pack parity checks
    sch_xy_by_id = {r["school_id"]: (float(r["x"]), float(r["y"])) for r in pub_tables["schools.csv"]}
    sch_by_dist: dict[str, list[dict[str, str]]] = {}
    for r in pub_tables["schools.csv"]:
        sch_by_dist.setdefault(r["district"], []).append(r)
    for d in sch_by_dist:
        sch_by_dist[d].sort(key=lambda x: int(x["column_index"]))
        assert [int(x["column_index"]) for x in sch_by_dist[d]] == list(range(len(sch_by_dist[d])))

    sites_by_dist: dict[str, list[dict[str, str]]] = {}
    for r in pub_tables["sites.csv"]:
        sites_by_dist.setdefault(r["district"], []).append(r)
    for d in sites_by_dist:
        sites_by_dist[d].sort(key=lambda x: int(x["row_index"]))
        assert [int(x["row_index"]) for x in sites_by_dist[d]] == list(range(len(sites_by_dist[d])))

    # 4. Rebuild / verify 8-district source_supervision/*.npz + zero-leakage compiled_v13 pack contracts
    split_man = json.loads((repo_root / "data/gold/source_split_manifest.json").read_text(encoding="utf-8"))
    cnf_sz = json.loads((repo_root / "data/shenzhen/compiled_v13/policy_cnf_schools.json").read_text(encoding="utf-8"))
    assert sum(len(cnf_sz[d]) for d in SZ_DISTRICTS) == 281

    total_scored_groups = 0
    city_coords: dict[str, list[tuple[str, np.ndarray]]] = {"shenzhen": [], "changsha": []}
    district_summaries: list[dict[str, Any]] = []

    for city, dists, gold_dict in [
        ("shenzhen", SZ_DISTRICTS, sz_gold),
        ("changsha", CS_DISTRICTS, cs_gold),
    ]:
        for d in dists:
            pack_path = repo_root / f"data/{city}/compiled_v13/{d}_pack.pkl.gz"
            neural_path = repo_root / f"data/{city}/compiled_v13/{d}_neural.npz"
            sup_path = repo_root / f"data/{city}/source_supervision/{d}.npz"
            raw_sites_path = repo_root / f"data/{city}/raw/{d}/sites.json"

            with gzip.open(pack_path, "rb") as f:
                bundle = pickle.load(f)
            pk = bundle["u_hard_g1"]
            nd = dict(np.load(neural_path, allow_pickle=False))
            raw_sites = json.loads(raw_sites_path.read_text(encoding="utf-8"))

            site_ids = [str(x) for x in pk["site_ids"]]
            school_ids = [str(x) for x in pk["school_ids"]]
            groups = np.asarray(pk["groups"])
            coords = np.asarray(pk["coords"], dtype=np.float64)
            nq, ns = len(site_ids), len(school_ids)
            city_coords[city].append((d, coords))

            # (a) sites.csv <-> raw/sites.json <-> pack parity
            cat_sites = sites_by_dist[d]
            assert len(cat_sites) == len(raw_sites) == nq
            for q in range(nq):
                assert cat_sites[q]["site_id"] == raw_sites[q]["site_id"] == site_ids[q]
                assert cat_sites[q]["group_id"] == raw_sites[q]["group_id"] == str(groups[q])
                cx, cy = float(cat_sites[q]["x"]), float(cat_sites[q]["y"])
                assert abs(cx - float(raw_sites[q]["x"])) < 1e-6 and abs(cy - float(raw_sites[q]["y"])) < 1e-6
                assert abs(float(np.float32(cx)) - float(pk["coords"][q, 0])) < 1e-4
                assert abs(float(np.float32(cy)) - float(pk["coords"][q, 1])) < 1e-4

            # (b) schools.csv column_index <-> pack["school_ids"] rotation contract & <=5m campus distance parity
            if city == "shenzhen":
                expected_sids = [r["school_id"] for r in sch_by_dist[d]]
            else:
                expected_sids = [r["school_id"] for r in sch_by_dist[d]]
                for other_d in CS_DISTRICTS:
                    if other_d != d:
                        expected_sids.extend(r["school_id"] for r in sch_by_dist[other_d])
            assert school_ids == expected_sids, f"School column order mismatch in {city}/{d}"

            camp_xy_csv = np.asarray([sch_xy_by_id[s] for s in school_ids], dtype=np.float64)
            dist_expected = cdist(coords, camp_xy_csv)
            max_dist_err = float(np.max(np.abs(dist_expected - np.asarray(pk["dist_qs"], dtype=np.float64))))
            assert max_dist_err <= 5.0, f"{city}/{d} stale campus coords in dist_qs: max_err={max_dist_err:.2f}m"

            # (c) Rebuild / verify source_supervision/*.npz
            va_grps = set(split_man["va_groups"][city][d])
            rebuilt_sup = build_district_supervision(pk, gold_dict[d], va_grps)
            if rebuild:
                np.savez_compressed(sup_path, **rebuilt_sup)

            disk_sup = dict(np.load(sup_path, allow_pickle=False))
            assert set(disk_sup.keys()) == set(rebuilt_sup.keys())
            for k, arr in rebuilt_sup.items():
                assert np.array_equal(disk_sup[k], arr) and disk_sup[k].dtype == arr.dtype, (
                    f"source_supervision mismatch in {city}/{d} key={k}"
                )

            gold_q_indices = np.union1d(disk_sup["tr_idx"], disk_sup["va_idx"])
            n_gold_groups = len({str(groups[int(q)]) for q in gold_q_indices})
            total_scored_groups += n_gold_groups

            # (d) Zero-leakage & algebraic contracts on neural.npz and pack
            px, ax, mem, valid, h_self = nd["px"], nd["ax"], nd["mem"], nd["valid"], nd["h_self"]
            r_cnt = px.shape[1]
            d_ax = ax.shape[2]
            assert mem.shape == (r_cnt + ns, ns)
            assert float(np.max(np.abs(mem[r_cnt:] - np.eye(ns, dtype=np.float32)))) == 0.0
            assert np.allclose(mem[:r_cnt].sum(axis=1), 1.0)
            ref_s = np.argmax(mem[:r_cnt], axis=1)
            px_ax_err = float(np.max(np.abs(px[:, :, -d_ax:] - ax[:, ref_s, :])))
            assert px_ax_err == 0.0, f"{city}/{d} px-ax algebraic mismatch: {px_ax_err}"

            # Cross-group isolation on `valid` (no self-group reference token active)
            if "ref_to_comp" in nd:
                r2c = nd["ref_to_comp"]
                comp_grps = pk["u_hard_g1"]["comp_groups"] if "u_hard_g1" in pk else pk["comp_groups"]
                if city == "changsha":
                    delta_1025 = bundle["g2_hard_deltas"][(1.0, 0.25)]
                    cg_raw = delta_1025.get("comp_groups", pk["comp_groups"])
                    comp_grps = pk[cg_raw[1]] if isinstance(cg_raw, tuple) and cg_raw[0] == SHARED_G1_SENTINEL else cg_raw
                for r_i in range(r_cnt):
                    ci = int(r2c[r_i])
                    if ci >= 0:
                        t_grp = str(comp_grps[ci])
                        leaked = np.where(valid[:, r_i] & (groups == t_grp))[0]
                        assert len(leaked) == 0, f"{city}/{d} self-group leak in neural valid at token {r_i}!"

            # Cross-group isolation on pack `unit_weights_all` across G1 and all G2 deltas
            variants = [("u_hard_g1", pk)]
            for wk, delta in bundle["g2_hard_deltas"].items():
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
                assert float(np.max(np.abs(uw_arr[same_g]))) == 0.0 if same_g.any() else True, (
                    f"{city}/{d} self-group weight leak in {vname}"
                )

            # Public policy grounding check on G1 anchors & h_self physical formulas
            pol_mat = np.asarray(pk["pol_mat"], dtype=np.float32)
            assert float(np.max(np.abs(h_self[:, :, 0] - np.asarray(pk["dist_qs"]) / 1000.0))) < 1e-3
            assert set(np.unique(h_self[:, :, -1]).tolist()).issubset({0.0, 1.0})
            z_pos = np.asarray(nd["z_pos"], dtype=np.float32)
            comp_grps_g1 = np.asarray(pk["comp_groups"])
            comp_mat = np.asarray(pk["comp_mat"], dtype=np.float32)
            for ci, cg in enumerate(comp_grps_g1):
                qs = np.where(groups == cg)[0]
                pos_s = np.flatnonzero(comp_mat[ci] > 0.0)
                has_pub_basis = any(
                    bool(pk["rule_records"][int(q_u)]["rule_known"])
                    or bool(pk["inc_sets"][int(q_u)])
                    or float(pol_mat[int(q_u), pos_s].sum() + z_pos[int(q_u), pos_s].sum()) > 0.0
                    or len(pk["site_obs_facts"][int(q_u)]) > 0
                    for q_u in qs
                )
                assert has_pub_basis, f"{city}/{d} anchor ci={ci} group={cg} lacks public policy basis!"

            district_summaries.append(
                {
                    "city": city,
                    "district": d,
                    "sites": nq,
                    "schools": ns,
                    "gold_rows": int(len(gold_q_indices)),
                    "gold_groups": n_gold_groups,
                    "tr_rows": int(len(disk_sup["tr_idx"])),
                    "va_rows": int(len(disk_sup["va_idx"])),
                    "bnd_pairs": int(len(disk_sup["bnd_pairs"])),
                    "max_campus_dist_err_m": round(max_dist_err, 4),
                }
            )

    assert total_scored_groups == 5807, f"Expected 5,807 locked Gold groups, got {total_scored_groups}"

    # 5. Cross-district LODO spatial disjointness check (< 30.0 m == 0 pairs)
    for city, d_list in city_coords.items():
        for i in range(len(d_list)):
            for j in range(i + 1, len(d_list)):
                min_cross_d = float(np.min(cdist(d_list[i][1], d_list[j][1])))
                assert min_cross_d >= 30.0, (
                    f"{city} cross-district proximity <30m between {d_list[i][0]} and {d_list[j][0]}: {min_cross_d:.2f}m"
                )

    return {
        "status": "PASS",
        "mode": "rebuild_and_verify" if rebuild else "verify_only",
        "locked_scored_groups": total_scored_groups,
        "shenzhen_scored_groups": sum(x["gold_groups"] for x in district_summaries if x["city"] == "shenzhen"),
        "changsha_scored_groups": sum(x["gold_groups"] for x in district_summaries if x["city"] == "changsha"),
        "tabular_catalog_rows": {"sites.csv": 5978, "schools.csv": 532, "policy.csv": 882},
        "tabular_labels_rows": {"label_status.csv": 5978, "labels.csv": 8881, "mapped_rows": 5909},
        "shenzhen_osm": {
            "total_ways": len(disk_sz_osm),
            "tunnel_true": sz_tunnel_total,
            "bridge_true": sz_bridge_total,
            "explicit_named_road_tunnels": len(sz_named_road_tunnels),
        },
        "changsha_osm": {
            "total_ways": len(disk_cs_osm),
            "tunnel_true": sum(1 for w in disk_cs_osm if w["tunnel"]),
            "bridge_true": sum(1 for w in disk_cs_osm if w["bridge"]),
        },
        "districts": district_summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Deterministically rebuild SZ osm_lines.pkl tunnel/bridge fields and all 8 source_supervision/*.npz before verifying.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON verification summary.")
    args = parser.parse_args()

    summary = run_build_and_verify(REPO_ROOT, rebuild=bool(args.rebuild))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print(f"[STAGE-0 VERIFICATION PASS] mode={summary['mode']}")
    print(
        f"  Locked Gold Cohort : {summary['locked_scored_groups']} groups "
        f"(SZ={summary['shenzhen_scored_groups']}g, CS={summary['changsha_scored_groups']}g; 5,909 mapped rows)"
    )
    print("  tabular_catalog    : sites=5,978 | schools=532 | policy=882 (SHA-256 & PK/FK 100% verified)")
    print("  tabular_labels     : label_status=5,978 | labels=8,881 (100% synced with Gold)")
    print(
        f"  Shenzhen OSM       : {summary['shenzhen_osm']['total_ways']} ways | "
        f"tunnel={summary['shenzhen_osm']['tunnel_true']} "
        f"(explicit '*隧道' road ways: {summary['shenzhen_osm']['explicit_named_road_tunnels']}/63) | "
        f"bridge={summary['shenzhen_osm']['bridge_true']}"
    )
    print(
        f"  Changsha OSM       : {summary['changsha_osm']['total_ways']} ways | "
        f"tunnel={summary['changsha_osm']['tunnel_true']} | bridge={summary['changsha_osm']['bridge_true']}"
    )
    print("  8-District Supervision & Zero-Leakage Pack Contracts:")
    for d in summary["districts"]:
        print(
            f"    - {d['city']:8s}/{d['district']}: sites={d['sites']:4d}, schools={d['schools']:3d}, "
            f"gold={d['gold_rows']:4d}r/{d['gold_groups']:4d}g, tr={d['tr_rows']:4d}, va={d['va_rows']:3d}, "
            f"bnd_pairs={d['bnd_pairs']:5d}, max_camp_err={d['max_campus_dist_err_m']:.4f}m"
        )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
