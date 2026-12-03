"""Stage-1 Gold-Blind Single-Factor Redundancy Audit on V3 Three-Module Framework (12 Folds x 3 Seeds).

Tests every suspected redundant component in `V3_SparseAware_XGB` one factor at a time (plus two
simultaneously pruned lean variants) across all 3 cities (12 districts), strictly under Gate-A
anti-leakage protection and bit-exact baseline reproduction:

  1. `Ctrl_V3_Full`                  : Exact `V3_SparseAware_XGB` baseline (0-diff verified on SZ+CS).
  2. `Abl1_NoComp8`                  : Remove 8D `comp8` rival competition features from all tree branches.
  3. `Abl2a_SingleDense_SyncGeoOnly` : Merge dense `SyncRef` & `SyncRef+Geo` -> keep ONLY `SyncRef+Geo` (`beta_geo=1.0`).
  4. `Abl2b_SingleDense_SyncRefOnly` : Opposite check -> keep ONLY `SyncRef` (`beta_geo=0.0`).
  5. `Abl2c_NoSparseBranch_SingleXGB`: Drop sparse `AnchorFree+Geo` & `psi_q` gate -> single `SyncRef+Geo` everywhere.
  6. `Abl3_NoBlockDiffusion`         : Remove Module-02 2-hop superblock neighbor diffusion (`alpha_prop=0.0`).
  7. `Abl4a_NoVoidRefPrune`          : Remove Module-03 1850m far-reference cutoff in sparse zones (`psi<0.25`).
  8. `Abl4c_Mod3_NoG2Search`         : Remove Module-03 6-point G2 soft-pool grid search (fix G1 `(0.0, 0.0)`).
  9. `Abl4b_Mod3_NoNeighborVote`     : Remove ALL query-level neighbor voting inside Module-03 (pure feasible
                                       menu + district `AutoRegime` prior + Expected-Jaccard decoding).
 10. `Abl5_PrunedLean_2Branch`       : Simultaneously remove `comp8` + merge dense branch (`beta_geo=1.0`)
                                       + remove block diffusion (`alpha_prop=0.0`).
 11. `Abl5b_PrunedLean_2Branch_NoG2` : `Abl5_PrunedLean_2Branch` + remove Module-03 G2 soft-pool grid search.
"""
from __future__ import annotations

import collections
import datetime
import gc
import math
import os
from pathlib import Path
import pickle
import re
import sys
import time
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
sys.dont_write_bytecode = True

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT_GUESS = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT_GUESS / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from multisource_zoning.audit_guard import (  # noqa: E402
    REPO_ROOT,
    _GUARD_STATE,
    install_blind_audit_hook,
    load_registry,
    read_json,
    set_guard_stage,
    sha256_file,
)

STUDY_DIR = REPO_ROOT / "outputs" / "v3_redundancy_audit_20261202"
STAGE1_OUT = STUDY_DIR / "stage1_blind"
install_blind_audit_hook(write_root=STAGE1_OUT)

import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
import shapely  # noqa: E402
import torch  # noqa: E402
import xgboost as xgb  # noqa: E402

from multisource_zoning import decoder_core as DEC  # noqa: E402
from multisource_zoning.decoder import (  # noqa: E402
    _calibrate_single_channel_regime,
    _finalize_comm_prior_once,
    _select_best_w,
    calibrate_auto_only_standalone,
    decode_target_unified,
)
from multisource_zoning.geo_network_zoning import (  # noqa: E402
    FastPurifiedCorridorIndex,
    _assign_enclosure_ids,
    build_district_geotopo_bundle,
    extract_geotopo14_features,
)
from multisource_zoning.set_tabm import (  # noqa: E402
    build_gpu_task,
    quick_val_jaccard,
)
from multisource_zoning.spatial_barrier import (  # noqa: E402
    VALID_DIVIDER_SUFFIX,
    load_district_policy_texts,
    recover_exact_campus_xy_from_pack,
)
from multisource_zoning.v13_data import (  # noqa: E402
    attach_source_val_preds,
    load_compiled_city_view,
    load_three_source_supervision,
    serialize_cal_slim,
    write_stage1_json,
)
from sparse_ref_methods import (  # noqa: E402
    DEFAULT_W_NEG_PRIOR,
    DEFAULT_W_POS_PRIOR,
    EXC_CLAUSE_SPLIT_RE,
    EXC_MARKER_RE,
    WATERWAY_SPECIAL_NAMES,
    _clean_zh,
    _detect_hself_reference_columns_algebraic,
    _extract_core_estate_names,
    _extract_school_cited_roads_and_dirs,
    _extract_sync_ref_base_features,
    _tokenize_geo_lexical,
    apply_eds_censoring_torch,
    compute_rival_competition_torch,
    extract_agg7_and_attn_torch,
    extract_anchor_free_tensors,
    extract_policy_dividers_enhanced,
    load_public_catalogs_and_raw,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GEO_PLACE_PAT = re.compile(
    r"([\u4e00-\u9fa5]{2,6}?)(?:街道办事处|街道|镇|乡|社区|行政村|居委会|村委会|片区|新区|新城|"
    r"大道|东路|西路|南路|北路|中路|支路|公路|路|街|道|巷|冲|湾|岭|坪|塘|湖|溪|河|桥)"
)
TAU0_REACH_GRID: tuple[float, ...] = (0.07, 0.11, 0.16)
BETA_GEO_GRID: tuple[float, ...] = (0.00, 0.25, 0.50, 0.75)
ALPHA_PROP_GRID: tuple[float, ...] = (0.00, 0.22, 0.38)
VOID_REF_CUTOFF_EUC_M: float = 1850.0

STUDY_ARMS: tuple[str, ...] = (
    "Ctrl_V3_Full",
    "Abl1_NoComp8",
    "Abl2a_SingleDense_SyncGeoOnly",
    "Abl2b_SingleDense_SyncRefOnly",
    "Abl2c_NoSparseBranch_SingleXGB",
    "Abl3_NoBlockDiffusion",
    "Abl4a_NoVoidRefPrune",
    "Abl4c_Mod3_NoG2Search",
    "Abl4b_Mod3_NoNeighborVote",
    "Abl5_PrunedLean_2Branch",
    "Abl5b_PrunedLean_2Branch_NoG2",
)


def compute_psi_from_reach(m_reach: np.ndarray, tau0: float) -> np.ndarray:
    ratio = np.maximum(m_reach.astype(np.float64), 0.0) / max(float(tau0), 1e-4)
    return 1.0 - np.exp(-np.power(ratio, 1.35))


def build_stepping_stone_graph(
    xy: np.ndarray,
    groups: np.ndarray,
    p_idx: FastPurifiedCorridorIndex,
    cpol_q: np.ndarray,
    cmacro_q: np.ndarray,
    cmeso_q: np.ndarray,
    max_r: float = 900.0,
) -> csr_matrix:
    nq = len(xy)
    if nq < 2:
        return csr_matrix((nq, nq), dtype=np.float32)

    tree = cKDTree(xy)
    pairs = tree.query_pairs(r=max_r, output_type="ndarray")
    if len(pairs) == 0:
        return csr_matrix((nq, nq), dtype=np.float32)

    i_arr, j_arr = pairs[:, 0], pairs[:, 1]
    diff_grp = groups[i_arr] != groups[j_arr]
    i_arr, j_arr = i_arr[diff_grp], j_arr[diff_grp]
    if len(i_arr) == 0:
        return csr_matrix((nq, nq), dtype=np.float32)

    d_euc = np.linalg.norm(xy[i_arr] - xy[j_arr], axis=1).astype(np.float64)
    pen = p_idx.penalty(xy[i_arr], xy[j_arr]).astype(np.float64)
    same_pol = np.where(cpol_q[i_arr] == cpol_q[j_arr], 1.0, 0.06)
    same_mac = np.where(cmacro_q[i_arr] == cmacro_q[j_arr], 1.0, 0.22)
    same_mes = np.where(cmeso_q[i_arr] == cmeso_q[j_arr], 1.0, 0.55)

    w = np.exp(-d_euc / 320.0) * np.exp(-pen / 135.0) * same_pol * same_mac * same_mes
    keep = w > 1e-3
    if not np.any(keep):
        return csr_matrix((nq, nq), dtype=np.float32)

    ik, jk, wk = i_arr[keep], j_arr[keep], w[keep].astype(np.float32)
    rows = np.r_[ik, jk]
    cols = np.r_[jk, ik]
    vals = np.r_[wk, wk]

    mat = csr_matrix((vals, (rows, cols)), shape=(nq, nq), dtype=np.float32)
    indptr = mat.indptr
    indices = mat.indices.copy()
    data = mat.data.copy()
    for r in range(nq):
        s, e = indptr[r], indptr[r + 1]
        if e - s > 12:
            sub = data[s:e]
            drop_idx = np.argsort(-sub, kind="stable")[12:]
            data[s + drop_idx] = 0.0
    mat = csr_matrix((data, indices, indptr), shape=(nq, nq), dtype=np.float32)
    mat.eliminate_zeros()
    return mat


def diffuse_same_block_logits(
    full_logits: np.ndarray,
    u_pack: dict[str, Any],
    elig_s: np.ndarray,
    w_graph: csr_matrix,
    psi_all: np.ndarray,
    alpha_prop: float,
    *,
    sender_discount_mask: np.ndarray | None = None,
) -> np.ndarray:
    if alpha_prop <= 1e-6 or w_graph.nnz == 0:
        return full_logits.astype(np.float32)

    nq, ns = full_logits.shape
    lg_cur = np.clip(full_logits.astype(np.float64), -25.0, 25.0)
    p_cur = 1.0 / (1.0 + np.exp(-lg_cur))

    by_s = {str(s): i for i, s in enumerate(u_pack["school_ids"])}
    rk_mask = np.zeros(nq, dtype=bool)
    for q, rr in enumerate(u_pack["rule_records"]):
        if rr["rule_known"] and rr["rule_school_ids"]:
            ks = [by_s[str(s)] for s in rr["rule_school_ids"] if str(s) in by_s]
            if ks:
                rk_mask[q] = True
                p_cur[q, :] = 1e-4
                p_cur[q, ks] = 1.0 - 1e-4

    blk = np.asarray(u_pack["blk_neg"], dtype=np.float64)
    pol_mat = np.asarray(u_pack["pol_mat"], dtype=np.float64)
    soft_neg = pol_mat[:, :, 3] if pol_mat.shape[-1] > 3 else np.zeros_like(blk)
    hard_allow = elig_s & (blk < 0.75) & (soft_neg < 0.75)
    too_few = hard_allow.sum(axis=1, keepdims=True) < 1
    hard_allow = np.where(too_few, elig_s, hard_allow)

    psi_c = np.clip(psi_all.astype(np.float64), 0.0, 1.0)

    for _step in range(2):
        p_masked = np.where(hard_allow, p_cur, -1.0)
        if ns >= 2:
            ord2 = np.argsort(-p_masked, axis=1, kind="stable")[:, :2]
            p1 = np.maximum(np.take_along_axis(p_masked, ord2[:, 0:1], axis=1)[:, 0], 0.0)
            p2 = np.maximum(np.take_along_axis(p_masked, ord2[:, 1:2], axis=1)[:, 0], 0.0)
            margin = np.clip(p1 - p2, 0.0, 1.0)
        else:
            margin = np.ones(nq, dtype=np.float64)

        conf_u = np.where(rk_mask, 1.0, np.clip(0.35 * psi_c + 0.65 * margin, 0.05, 0.98))
        if sender_discount_mask is not None:
            conf_u = np.where(sender_discount_mask & (~rk_mask), 0.65 * conf_u, conf_u)

        receptivity_q = np.where(
            rk_mask,
            0.0,
            float(alpha_prop) * (1.0 - 0.72 * psi_c) * (1.0 - 0.45 * margin),
        )

        weighted_sender = (conf_u[:, None] * np.where(hard_allow, p_cur, 0.0)).astype(np.float32)
        num = (w_graph @ weighted_sender).astype(np.float64)
        den = np.asarray(w_graph @ conf_u.astype(np.float32), dtype=np.float64)[:, None]

        has_nbr = den > 0.08
        nbr_p = np.where(has_nbr, num / np.maximum(den, 1e-6), p_cur)
        sup_gate = np.clip(den / (den + 0.35), 0.0, 1.0)
        eff_lam = receptivity_q[:, None] * sup_gate
        p_next = (1.0 - eff_lam) * p_cur + eff_lam * nbr_p
        p_cur = np.where(hard_allow, np.clip(p_next, 1e-4, 1.0 - 1e-4), np.minimum(p_cur, 1e-4))

    p_out = np.clip(p_cur, 1e-5, 1.0 - 1e-5)
    lg_diffused = np.log(p_out / (1.0 - p_out))
    changed = (~rk_mask)[:, None] & hard_allow
    return np.where(changed, lg_diffused, lg_cur).astype(np.float32)


def build_v3_city_bundles(
    repo_root: Path,
    view_cfg: dict[str, Any],
    packs_g1: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    catalogs: dict[str, Any],
    device: torch.device,
    *,
    g2_anchor_packs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    city_key = str(view_cfg["city_key"])
    city_zh = str(view_cfg["city_name_zh"])
    districts = [str(d) for d in view_cfg["districts"]]
    raw_city_dir = repo_root / "data" / city_key / "raw"

    with open(raw_city_dir / "map" / "osm_lines.pkl", "rb") as f:
        ways_all = pickle.load(f)
    city_wtree = shapely.STRtree([shapely.LineString(w["xy"]) for w in ways_all])

    raw_schools_by_id: dict[str, dict[str, Any]] = {}
    for d in districts:
        sp = raw_city_dir / d / "schools.json"
        if sp.is_file():
            for sr in read_json(sp):
                raw_schools_by_id[str(sr["school_id"])] = sr

    schools_csv = catalogs["schools_csv"]
    sites_csv = catalogs["sites_csv"]
    policy_csv = catalogs["policy_csv"]

    bundles: dict[str, dict[str, Any]] = {}
    for d in districts:
        t0 = time.monotonic()
        pk = packs_g1[d]
        nd = neural_u[d]
        xy = np.asarray(pk["coords"], dtype=np.float64)
        nq = len(xy)
        school_ids = [str(s) for s in pk["school_ids"]]
        site_ids = [str(s) for s in pk["site_ids"]]
        ns = len(school_ids)

        pol_texts = load_district_policy_texts(repo_root, city_key, city_zh, d)
        geotopo_bundle = build_district_geotopo_bundle(pk, ways_all, city_wtree, pol_texts)
        geotopo14_clean = extract_geotopo14_features(geotopo_bundle, pk, nd, use_roads=True)

        camp_xy = recover_exact_campus_xy_from_pack(pk)
        valid_c = np.asarray(pk["valid_camp"], dtype=bool)
        refs_xy = np.asarray(pk["unit_xy"], dtype=np.float64)
        unit_grp = np.asarray(pk["unit_grp"])
        unit_mat = np.asarray(pk["unit_mat"], dtype=np.float32)
        q_grp = np.asarray(pk["groups"])
        nr = len(refs_xy)
        nc = int(valid_c.sum())

        xy_min, xy_max = xy.min(axis=0), xy.max(axis=0)
        if nc > 0:
            c_in_box = (
                valid_c
                & (camp_xy[:, 0] >= xy_min[0] - 4500.0)
                & (camp_xy[:, 0] <= xy_max[0] + 4500.0)
                & (camp_xy[:, 1] >= xy_min[1] - 4500.0)
                & (camp_xy[:, 1] <= xy_max[1] + 4500.0)
            )
            core_pts = np.vstack([xy, camp_xy[c_in_box]]) if c_in_box.any() else xy
        else:
            core_pts = xy
        pad_box = shapely.box(*(core_pts.min(axis=0) - 2200.0), *(core_pts.max(axis=0) + 2200.0))
        hit_w = np.unique(city_wtree.query(pad_box, predicate="intersects"))
        ways = [ways_all[int(i)] for i in hit_w]

        osm_names = {str(w.get("name") or "").strip() for w in ways if w.get("name")}
        div_counts = extract_policy_dividers_enhanced(pol_texts, osm_names)
        p_idx = FastPurifiedCorridorIndex(ways, div_counts)

        anchors = np.vstack([refs_xy, camp_xy[valid_c]]) if (nr + nc) > 0 else np.zeros((0, 2), dtype=np.float64)
        all_pts = np.vstack([xy, anchors]) if len(anchors) > 0 else xy
        bbox = shapely.box(*(core_pts.min(axis=0) - 1500.0), *(core_pts.max(axis=0) + 1500.0))
        cmeso = _assign_enclosure_ids(all_pts, p_idx.meso_lines, bbox)
        cmacro = _assign_enclosure_ids(all_pts, p_idx.macro_lines, bbox)
        cpol = _assign_enclosure_ids(all_pts, p_idx.pol_lines, bbox)
        cmeso_q, cmeso_c = cmeso[:nq], cmeso[nq + nr :]
        cmacro_q, cmacro_c = cmacro[:nq], cmacro[nq + nr :]
        cpol_q, cpol_c = cpol[:nq], cpol[nq + nr :]

        w_step_graph = build_stepping_stone_graph(xy, q_grp, p_idx, cpol_q, cmacro_q, cmeso_q, max_r=900.0)

        if nr > 0:
            elig_qr = (q_grp[:, None] != unit_grp[None, :]) & (unit_mat.sum(axis=1)[None, :] > 0.5)
            d_euc_qr = cdist(xy, refs_xy).astype(np.float32)
            chk_r = elig_qr & (d_euc_qr > 1e-3) & (d_euc_qr <= 3500.0)
            q_ri, u_ri = np.nonzero(chk_r)
            pen_qr = np.where(chk_r, 0.0, 600.0).astype(np.float32)
            if len(q_ri) > 0:
                pen_qr[q_ri, u_ri] = p_idx.penalty(xy[q_ri], refs_xy[u_ri])
            pen_qr[d_euc_qr <= 1e-3] = 0.0
            d_eff_qr = np.where(elig_qr, d_euc_qr + pen_qr, np.inf).astype(np.float64)
            s16 = np.sort(d_eff_qr, axis=1)[:, : min(16, nr)]
            w_reach = np.where(
                s16 <= 3200.0,
                np.exp(-s16 / 1050.0) * np.exp(-np.square(np.maximum(0.0, s16 - 1350.0) / 550.0)),
                0.0,
            )
            m_reach_g1 = w_reach.sum(axis=1).astype(np.float64)
        else:
            d_eff_qr = np.zeros((nq, 0), dtype=np.float64)
            m_reach_g1 = np.zeros(nq, dtype=np.float64)

        pk_soft = g2_anchor_packs[d] if (g2_anchor_packs is not None and d in g2_anchor_packs) else pk
        comm_vec = np.maximum(
            np.asarray(pk.get("has_same_comm_ref", np.zeros(nq)), dtype=np.float64),
            np.asarray(pk_soft.get("has_same_comm_ref", np.zeros(nq)), dtype=np.float64),
        )
        m_extra = 2.0 * comm_vec
        if g2_anchor_packs is not None and d in g2_anchor_packs:
            umat_g2 = np.asarray(pk_soft["unit_mat"], dtype=np.float64)
            if len(umat_g2) > nr:
                extra_u = umat_g2[nr:]
                tot_ex = float(extra_u.sum())
                if tot_ex >= 2.0:
                    sch_sh = extra_u.sum(axis=0) / tot_ex
                    cap_sc = np.where(sch_sh > (0.22 if tot_ex >= 15.0 else 0.35), 0.0, 1.0)
                    raw_us = np.maximum(extra_u.sum(axis=1), 1e-6)
                    keep_r = (extra_u * cap_sc[None, :]).sum(axis=1) / raw_us
                    ex_xy = np.asarray(pk_soft["unit_xy"][nr:], dtype=np.float64)
                    ex_grp = pk_soft["unit_grp"][nr:]
                    elig_ex = (q_grp[:, None] != ex_grp[None, :]) & (keep_r[None, :] > 1e-4)
                    d_ex = np.where(elig_ex, cdist(xy, ex_xy), np.inf)
                    s_ex = np.argsort(d_ex, axis=1, kind="stable")[:, : min(12, len(ex_xy))]
                    d_top = np.take_along_axis(d_ex, s_ex, axis=1)
                    w_top = keep_r[s_ex]
                    m_extra = m_extra + np.where(
                        d_top <= 1650.0,
                        0.45 * w_top * np.exp(-d_top / 800.0) * np.exp(-np.square(np.maximum(0.0, d_top - 1200.0) / 400.0)),
                        0.0,
                    ).sum(axis=1)
        m_reach_full = (m_reach_g1 + m_extra).astype(np.float32)

        not_forb = nd["h_self"][:, :, -1] > 0.05
        not_carved = nd["ood_flags"][:, :, 3] < 0.85
        elig_s = (not_forb & not_carved).copy()
        for qi in range(nq):
            for s_ex_i in pk["exc_sets"][qi]:
                if 0 <= s_ex_i < ns:
                    elig_s[qi, s_ex_i] = False
        too_few = elig_s.sum(axis=1, keepdims=True) < 2
        elig_s = np.where(too_few, True, elig_s)
        elig_c = elig_s & valid_c[None, :]
        has_any_ec = elig_c.any(axis=1, keepdims=True)
        eff_elig_c = np.where(has_any_ec, elig_c, valid_c[None, :])

        d_euc_qs = np.asarray(pk["dist_qs"], dtype=np.float64)
        d_topo_qs = np.full((nq, ns), 1e7, dtype=np.float64)
        d_geod_qs = np.full((nq, ns), 1e7, dtype=np.float64)
        same_pol_qs = np.zeros((nq, ns), dtype=np.float32)
        same_comp_encl = np.zeros((nq, ns), dtype=np.float32)
        if nc > 0:
            c_xy = camp_xy[valid_c]
            de_sub = cdist(xy, c_xy)
            chk_c = (de_sub > 1e-3) & (de_sub <= 6500.0)
            q_ci, c_ci = np.nonzero(chk_c)
            pen_c = np.where(chk_c, 0.0, 850.0).astype(np.float64)
            if len(q_ci) > 0:
                pen_c[q_ci, c_ci] = p_idx.penalty(xy[q_ci], c_xy[c_ci]).astype(np.float64)
            pen_c[de_sub <= 1e-3] = 0.0
            d_pol = (cpol_q[:, None] != cpol_c[None, :]).astype(np.float64)
            d_mac = (cmacro_q[:, None] != cmacro_c[None, :]).astype(np.float64)
            d_mes = (cmeso_q[:, None] != cmeso_c[None, :]).astype(np.float64)
            dt_sub = de_sub + pen_c + 150.0 * d_pol + 110.0 * d_mac + 80.0 * d_mes
            d_topo_qs[:, valid_c] = dt_sub
            gt_raw = geotopo_bundle["graph_topo"][:, nr:]
            d_geod_qs[:, valid_c] = np.where(np.isfinite(gt_raw), gt_raw, dt_sub * 1.20)
            same_pol_qs[:, valid_c] = (1.0 - d_pol).astype(np.float32)
            same_comp_encl[:, valid_c] = (0.45 * (1.0 - d_pol) + 0.35 * (1.0 - d_mac) + 0.20 * (1.0 - d_mes)).astype(np.float32)

        d_comb_qs = 0.55 * d_topo_qs + 0.45 * d_geod_qs
        s_ar = np.arange(ns)[None, :]
        dt_el = np.where(eff_elig_c, d_comb_qs, 1e7)
        de_el = np.where(eff_elig_c, d_euc_qs, 1e7)
        min_dt = np.minimum(np.min(dt_el, axis=1, keepdims=True), 50000.0)
        min_de = np.minimum(np.min(de_el, axis=1, keepdims=True), 50000.0)

        bw_t = np.maximum(450.0, 0.75 * min_dt)
        bw_e = np.maximum(450.0, 0.75 * min_de)
        kt = np.where(eff_elig_c, np.exp(-np.minimum((dt_el - min_dt) / bw_t, 50.0)), 0.0)
        ke = np.where(eff_elig_c, np.exp(-np.minimum((de_el - min_de) / bw_e, 50.0)), 0.0)
        huff_topo = kt / np.maximum(kt.sum(axis=1, keepdims=True), 1e-12)
        huff_euc = ke / np.maximum(ke.sum(axis=1, keepdims=True), 1e-12)
        huff_diff = huff_topo - huff_euc

        def _rival_gap(mat: np.ndarray, mask: np.ndarray, fill_val: float = -1e4) -> np.ndarray:
            if ns < 2:
                return np.zeros_like(mat)
            m_mat = np.where(mask, mat, fill_val)
            ord2 = np.argsort(-m_mat, axis=1, kind="stable")[:, :2]
            i0, i1 = ord2[:, 0:1], ord2[:, 1:2]
            v0 = np.take_along_axis(m_mat, i0, axis=1)
            v1 = np.take_along_axis(m_mat, i1, axis=1)
            rb = np.where(s_ar == i0, v1, v0)
            rb = np.where(rb <= fill_val * 0.5, 0.0, rb)
            return np.where(mask, mat - rb, 0.0)

        huff_gap = _rival_gap(huff_topo, eff_elig_c)
        ord_dt = np.argsort(dt_el, axis=1, kind="stable")
        ranks_dt = np.empty_like(ord_dt)
        ranks_dt[np.arange(nq)[:, None], ord_dt] = np.arange(ns)[None, :]
        topo_recip_rank = np.where(eff_elig_c, 1.0 / (1.0 + ranks_dt.astype(np.float64)), 0.0)

        c0 = np.take_along_axis(dt_el, ord_dt[:, 0:1], axis=1)
        c1 = np.take_along_axis(dt_el, ord_dt[:, 1:2], axis=1) if ns >= 2 else c0
        c2 = np.take_along_axis(dt_el, ord_dt[:, 2:3], axis=1) if ns >= 3 else c1
        riv1_d = np.where(s_ar == ord_dt[:, 0:1], c1, c0)
        riv2_d = np.where((s_ar == ord_dt[:, 0:1]) | (s_ar == ord_dt[:, 1:2]), c2, c1)
        vor_m1 = np.where(eff_elig_c & (riv1_d < 5e6), (riv1_d - dt_el) / (dt_el + riv1_d + 120.0), 0.0)
        vor_m2 = np.where(eff_elig_c & (riv2_d < 5e6), (riv2_d - dt_el) / (dt_el + riv2_d + 120.0), 0.0)

        same_encl_adv = _rival_gap(same_comp_encl.astype(np.float64), eff_elig_c)
        detour = np.maximum(d_comb_qs - d_euc_qs, 0.0)
        det_el = np.where(eff_elig_c, detour, 1e7)
        ord_det = np.argsort(det_el, axis=1, kind="stable")
        d0 = np.take_along_axis(det_el, ord_det[:, 0:1], axis=1)
        d1 = np.take_along_axis(det_el, ord_det[:, 1:2], axis=1) if ns >= 2 else d0
        riv_det = np.where(s_ar == ord_det[:, 0:1], d1, d0)
        detour_adv = np.where(eff_elig_c & (riv_det < 5e6), np.tanh((riv_det - det_el) / 350.0), 0.0)

        q_admin = np.array(
            [str(sites_csv[(d, sid)]["administrative_district"]) if (d, sid) in sites_csv else d for sid in site_ids],
            dtype=object,
        )
        s_admin = np.array([str(schools_csv[sid]["district"]) if sid in schools_csv else d for sid in school_ids], dtype=object)
        same_admin = (q_admin[:, None] == s_admin[None, :]).astype(np.float32)

        by_rname: dict[str, list[shapely.Geometry]] = collections.defaultdict(list)
        for w in ways:
            if bool(w.get("tunnel", False)):
                continue
            nm = str(w.get("name") or "").strip()
            g = shapely.LineString(w["xy"])
            if len(nm) >= 2 and (nm.endswith(VALID_DIVIDER_SUFFIX) or nm in WATERWAY_SPECIAL_NAMES):
                by_rname[nm].append(g)

        named_geoms: dict[str, shapely.Geometry] = {
            nm: (shapely.unary_union(gs) if len(gs) > 1 else gs[0]) for nm, gs in by_rname.items()
        }
        rname_list = sorted(named_geoms.keys())
        rgeom_list = [named_geoms[nm] for nm in rname_list]
        rtree = shapely.STRtree(rgeom_list) if rgeom_list else None

        q_near_roads: list[list[str]] = [[] for _ in range(nq)]
        if rtree is not None and nq > 0:
            q_bufs = shapely.buffer(shapely.points(xy), 250.0)
            qi_h, ri_h = rtree.query(q_bufs, predicate="intersects")
            for qi_v, ri_v in zip(qi_h, ri_h):
                q_near_roads[int(qi_v)].append(rname_list[int(ri_v)])

        s_near_roads: list[list[str]] = [[] for _ in range(ns)]
        if rtree is not None and nc > 0:
            vc_idx = np.flatnonzero(valid_c)
            s_bufs = shapely.buffer(shapely.points(camp_xy[vc_idx]), 250.0)
            si_h, ri_h = rtree.query(s_bufs, predicate="intersects")
            for si_v, ri_v in zip(si_h, ri_h):
                s_near_roads[int(vc_idx[int(si_v)])].append(rname_list[int(ri_v)])

        pts_geom = shapely.points(xy)
        s_pos_raw: list[str] = []
        s_neg_raw: list[str] = []
        s_cited_roads: list[list[str]] = []
        s_dir_rules: list[list[tuple[str, int, int]]] = []
        all_needed_rnames: set[str] = set()

        for si, sid in enumerate(school_ids):
            p_rows = policy_csv.get(sid, [])
            pos_parts, exc_parts = [], []
            for pr in p_rows:
                txt = str(pr.get("text") or "")
                for seg in EXC_CLAUSE_SPLIT_RE.split(txt):
                    if not seg.strip():
                        continue
                    m_ex = EXC_MARKER_RE.search(seg)
                    if m_ex:
                        pos_parts.append(seg[: m_ex.start()])
                        exc_parts.append(seg[max(0, m_ex.start() - 12) :])
                    else:
                        pos_parts.append(seg)
            pos_str = "；".join(pos_parts)
            neg_str = "；".join(exc_parts)
            s_pos_raw.append(pos_str)
            s_neg_raw.append(neg_str)
            cited_r, dir_r = _extract_school_cited_roads_and_dirs(pos_str, named_geoms)
            s_cited_roads.append(cited_r)
            s_dir_rules.append(dir_r)
            for nm, _, _ in dir_r:
                all_needed_rnames.add(nm)

        road_delta_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for nm in sorted(all_needed_rnames):
            lg = named_geoms[nm]
            sl = shapely.shortest_line(pts_geom, lg)
            ca = shapely.get_coordinates(sl).reshape(nq, 2, 2)
            dx = ca[:, 0, 0] - ca[:, 1, 0]
            dy = ca[:, 0, 1] - ca[:, 1, 1]
            road_delta_cache[nm] = (dx, dy, np.hypot(dx, dy))

        own_bnd_uncrossed = np.full((nq, ns), 0.5, dtype=np.float32)
        in_cited_loop = np.zeros((nq, ns), dtype=np.float32)
        dir_local_sat = np.full((nq, ns), 0.5, dtype=np.float32)
        dir_all_sat = np.zeros((nq, ns), dtype=np.float32)
        dir_min_margin = np.zeros((nq, ns), dtype=np.float32)

        for si in range(ns):
            cited_r = s_cited_roads[si]
            if cited_r and valid_c[si]:
                u_pt = shapely.Point(camp_xy[si])
                active_bnds = [named_geoms[nm] for nm in cited_r if shapely.distance(u_pt, named_geoms[nm]) > 32.0]
                if active_bnds:
                    near_q = np.flatnonzero((d_euc_qs[:, si] > 1.0) & (d_euc_qs[:, si] <= 5500.0))
                    own_bnd_uncrossed[:, si] = 0.15
                    own_bnd_uncrossed[d_euc_qs[:, si] <= 1.0, si] = 1.0
                    if len(near_q) > 0:
                        segs = shapely.linestrings(
                            np.stack([xy[near_q], np.broadcast_to(camp_xy[si], (len(near_q), 2))], axis=1)
                        )
                        if len(active_bnds) == 1:
                            n_cr = shapely.intersects(segs, active_bnds[0]).astype(np.float64)
                        else:
                            bt = shapely.STRtree(active_bnds)
                            sh, _ = bt.query(segs, predicate="intersects")
                            n_cr = np.bincount(sh, minlength=len(near_q)).astype(np.float64)
                        own_bnd_uncrossed[near_q, si] = np.exp(-1.15 * n_cr).astype(np.float32)

            if len(cited_r) >= 3:
                loop_lines = [named_geoms[nm] for nm in cited_r]
                snapped = shapely.boundary(shapely.unary_union([shapely.buffer(g, 18.0) for g in loop_lines]))
                cand_polys = [
                    p for p in shapely.get_parts(shapely.polygonize([snapped]))
                    if 1.5e4 <= float(shapely.area(p)) <= 4.0e7
                ]
                if cand_polys:
                    target_poly = None
                    if valid_c[si]:
                        u_pt = shapely.Point(camp_xy[si])
                        containing = [p for p in cand_polys if shapely.contains(p, u_pt)]
                        if containing:
                            target_poly = min(containing, key=lambda p: float(shapely.area(p)))
                        else:
                            near_p = min(cand_polys, key=lambda p: float(shapely.distance(p, u_pt)))
                            if float(shapely.distance(near_p, u_pt)) <= 450.0:
                                target_poly = near_p
                    elif len(cand_polys) == 1:
                        target_poly = cand_polys[0]
                    if target_poly is not None:
                        inside = shapely.contains(shapely.buffer(target_poly, 25.0), pts_geom)
                        in_cited_loop[:, si] = np.where(inside, 1.0, -0.4).astype(np.float32)

            drules = s_dir_rules[si]
            if drules:
                nr_d = len(drules)
                margins = np.zeros((nq, nr_d), dtype=np.float64)
                weights = np.zeros((nq, nr_d), dtype=np.float64)
                for ri_d, (nm, axis, sign) in enumerate(drules):
                    dx, dy, dist_r = road_delta_cache[nm]
                    delta = dx if axis == 0 else dy
                    margins[:, ri_d] = sign * delta
                    weights[:, ri_d] = np.exp(-dist_r / 900.0) + 0.05
                sat = (margins >= -25.0).astype(np.float64)
                dir_local_sat[:, si] = (np.sum(weights * sat, axis=1) / np.sum(weights, axis=1)).astype(np.float32)
                active_local = weights >= np.exp(-1800.0 / 900.0)
                any_loc = active_local.any(axis=1)
                all_ok = np.all(np.where(active_local, margins >= -25.0, True), axis=1)
                dir_all_sat[:, si] = np.where(any_loc, np.where(all_ok, 1.0, -0.8), 0.0).astype(np.float32)
                w_norm = weights / np.sum(weights, axis=1, keepdims=True)
                soft_min = np.min(np.where(active_local, margins, 250.0), axis=1)
                soft_min = np.where(any_loc, soft_min, np.sum(w_norm * margins, axis=1))
                dir_min_margin[:, si] = np.tanh(soft_min / 200.0).astype(np.float32)

        dir_rival_gap = _rival_gap(dir_local_sat.astype(np.float64), elig_s)

        dynamic_stops = {
            city_zh, city_zh.rstrip("市"), d, d.rstrip("区县市"),
            *(str(x).rstrip("区县市") for x in view_cfg["districts"]),
            *(str(x) for x in view_cfg["districts"]),
        }
        dynamic_stops.discard("")

        raw_sites = read_json(raw_city_dir / d / "sites.json")
        raw_blds = read_json(raw_city_dir / d / "buildings.json")
        site_by_id = {str(r["site_id"]): r for r in raw_sites}
        bld_by_id: dict[str, dict[str, Any]] = {}
        bld_by_cgrp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        bld_by_name: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

        all_blocks_raw: list[str] = []
        for b in raw_blds:
            if b.get("building_id"):
                bld_by_id[str(b["building_id"])] = b
            if b.get("coordinate_group_id"):
                bld_by_cgrp[str(b["coordinate_group_id"])].append(b)
            if b.get("building_name"):
                bld_by_name[str(b["building_name"])].append(b)
            for ak in ("source_block", "source_business_area"):
                if b.get(ak):
                    all_blocks_raw.append(str(b[ak]))

        geo_place_sources: list[str] = [*rname_list, *all_blocks_raw]
        for pos_s in s_pos_raw:
            for m_gp in GEO_PLACE_PAT.finditer(pos_s):
                geo_place_sources.append(m_gp.group(1))
        for sid in school_ids:
            rs = raw_schools_by_id.get(sid, {})
            if rs.get("school_address"):
                for m_gp in GEO_PLACE_PAT.finditer(str(rs["school_address"])):
                    geo_place_sources.append(m_gp.group(1))
        verified_geo_stems: set[str] = _tokenize_geo_lexical(geo_place_sources, dynamic_stops)

        s_id_toks: list[set[str]] = []
        s_pol_toks: list[set[str]] = []
        s_road_toks: list[set[str]] = []
        s_clean_pos: list[str] = []
        s_clean_neg: list[str] = []

        for si, sid in enumerate(school_ids):
            id_strs: list[str] = []
            if sid in schools_csv and schools_csv[sid].get("name"):
                id_strs.append(str(schools_csv[sid]["name"]))
            rs = raw_schools_by_id.get(sid, {})
            for k in ("school_name", "campus_name", "general_school_name", "school_address"):
                if rs.get(k):
                    id_strs.append(str(rs[k]))
            for m_obj in rs.get("map_markers") or ():
                if isinstance(m_obj, dict) and m_obj.get("address"):
                    id_strs.append(str(m_obj["address"]))

            s_id_toks.append(_tokenize_geo_lexical(id_strs, dynamic_stops) & verified_geo_stems)
            s_pol_toks.append(_tokenize_geo_lexical([s_pos_raw[si]], dynamic_stops) & verified_geo_stems)
            s_road_toks.append(_tokenize_geo_lexical([*s_near_roads[si], *s_cited_roads[si]], dynamic_stops))
            s_clean_pos.append(_clean_zh(s_pos_raw[si]))
            s_clean_neg.append(_clean_zh(s_neg_raw[si]))

        in_dist_schools = [si for si in range(ns) if s_admin[si] == d] or list(range(ns))
        n_doc_s = len(in_dist_schools)
        df_counter: collections.Counter[str] = collections.Counter()
        for si in in_dist_schools:
            for tok in (s_id_toks[si] | s_pol_toks[si] | s_road_toks[si]):
                df_counter[tok] += 1

        max_df = max(2, int(0.20 * n_doc_s))
        vocab: dict[str, int] = {}
        idf_list: list[float] = []
        for tok, df in sorted(df_counter.items()):
            if df <= max_df:
                vocab[tok] = len(idf_list)
                idf_list.append(math.log((n_doc_s + 1.0) / (df + 1.0)))
        idf_vec = np.asarray(idf_list, dtype=np.float32)
        v_sz = len(vocab)

        q_geo_toks: list[set[str]] = []
        q_road_only_toks: list[set[str]] = []
        direct_net_hit = np.zeros((nq, ns), dtype=np.float32)

        for qi, sid in enumerate(site_ids):
            sr = site_by_id.get(sid, {})
            nm_list: list[str] = []
            blk_list: list[str] = []
            if (d, sid) in sites_csv and sites_csv[(d, sid)].get("name"):
                nm_list.append(str(sites_csv[(d, sid)]["name"]))
            for k in ("name", "building_name"):
                if sr.get(k):
                    nm_list.append(str(sr[k]))
            for k in ("building_names", "coordinate_group_building_names"):
                for x in sr.get(k) or ():
                    nm_list.append(str(x))
            gid_str = str(sr.get("group_id") or "")
            if ":project:" in gid_str:
                nm_list.append(gid_str.split(":project:", 1)[1])

            b_recs: list[dict[str, Any]] = []
            if sr.get("building_id") and str(sr["building_id"]) in bld_by_id:
                b_recs.append(bld_by_id[str(sr["building_id"])])
            for bid in (sr.get("building_ids") or sr.get("coordinate_group_building_ids") or ()):
                if str(bid) in bld_by_id:
                    b_recs.append(bld_by_id[str(bid)])
            if sr.get("coordinate_group_id") and str(sr["coordinate_group_id"]) in bld_by_cgrp:
                b_recs.extend(bld_by_cgrp[str(sr["coordinate_group_id"])])
            if not b_recs and sr.get("name") and str(sr["name"]) in bld_by_name:
                b_recs.extend(bld_by_name[str(sr["name"])])

            for br in b_recs:
                for bk in ("building_name", "building_name_original"):
                    if br.get(bk):
                        nm_list.append(str(br[bk]))
                for al in br.get("building_name_aliases") or ():
                    nm_list.append(str(al))
                for al_o in br.get("aliases") or ():
                    if isinstance(al_o, dict) and al_o.get("name"):
                        nm_list.append(str(al_o["name"]))
                    elif isinstance(al_o, str):
                        nm_list.append(al_o)
                for ak in ("source_block", "source_business_area"):
                    if br.get(ak):
                        blk_list.append(str(br[ak]))

            nm_geo_only = _tokenize_geo_lexical(nm_list, dynamic_stops) & verified_geo_stems
            blk_toks = _tokenize_geo_lexical(blk_list, dynamic_stops) & verified_geo_stems
            rd_toks = _tokenize_geo_lexical(q_near_roads[qi], dynamic_stops)
            q_geo_toks.append(nm_geo_only | blk_toks | rd_toks)
            q_road_only_toks.append(rd_toks)

            f_names, c_names = _extract_core_estate_names(nm_list, dynamic_stops)
            b_clean = {_clean_zh(b) for b in blk_list if len(_clean_zh(b)) >= 2} - dynamic_stops
            if f_names or c_names or b_clean:
                for si in range(ns):
                    cp, cn = s_clean_pos[si], s_clean_neg[si]
                    pos_v = 0.0
                    if cp:
                        if any(fn in cp for fn in f_names):
                            pos_v = 1.0
                        elif any(cnm in cp for cnm in c_names):
                            pos_v = 0.75
                        elif b_clean and any(bc in cp for bc in b_clean):
                            pos_v = 0.45
                    neg_v = 0.0
                    if cn and (any(fn in cn for fn in f_names) or any(cnm in cn for cnm in c_names)):
                        neg_v = 1.0
                    direct_net_hit[qi, si] = pos_v - neg_v

        def _build_idf_csr(tok_sets: list[set[str]], weighted: bool) -> tuple[csr_matrix, np.ndarray]:
            rows_i, cols_i, vals_i = [], [], []
            norms = np.zeros(len(tok_sets), dtype=np.float32)
            for idx_r, tset in enumerate(tok_sets):
                v_ids = [vocab[t] for t in tset if t in vocab]
                if not v_ids:
                    continue
                if weighted:
                    ws = idf_vec[v_ids]
                    norms[idx_r] = float(ws.sum())
                    rows_i.extend([idx_r] * len(v_ids))
                    cols_i.extend(v_ids)
                    vals_i.extend(ws.tolist())
                else:
                    rows_i.extend([idx_r] * len(v_ids))
                    cols_i.extend(v_ids)
                    vals_i.extend([1.0] * len(v_ids))
            mat = csr_matrix((vals_i, (rows_i, cols_i)), shape=(len(tok_sets), v_sz), dtype=np.float32)
            return mat, norms

        if v_sz > 0:
            q_mat, q_norm = _build_idf_csr(q_geo_toks, weighted=True)
            qr_mat, qr_norm = _build_idf_csr(q_road_only_toks, weighted=True)
            sid_mat, _ = _build_idf_csr(s_id_toks, weighted=False)
            spol_mat, _ = _build_idf_csr(s_pol_toks, weighted=False)
            srd_mat, _ = _build_idf_csr(s_road_toks, weighted=False)

            idf_sch_id = np.clip((q_mat @ sid_mat.T).toarray() / np.maximum(q_norm[:, None], 1.8), 0.0, 1.0).astype(np.float32)
            idf_pol_pos = np.clip((q_mat @ spol_mat.T).toarray() / np.maximum(q_norm[:, None], 1.8), 0.0, 1.0).astype(np.float32)
            osm_corridor = np.clip((qr_mat @ srd_mat.T).toarray() / np.maximum(qr_norm[:, None], 1.8), 0.0, 1.0).astype(np.float32)
        else:
            idf_sch_id = np.zeros((nq, ns), dtype=np.float32)
            idf_pol_pos = np.zeros((nq, ns), dtype=np.float32)
            osm_corridor = np.zeros((nq, ns), dtype=np.float32)

        idf_sch_gap = _rival_gap(idf_sch_id.astype(np.float64), elig_s)
        idf_pol_gap = _rival_gap(idf_pol_pos.astype(np.float64), elig_s)
        same_pol_support = np.zeros((nq, ns), dtype=np.float32)

        prior_logit = (
            1.40 * np.log(np.maximum(huff_topo, 1e-4))
            + 0.95 * same_pol_qs
            + 1.05 * (own_bnd_uncrossed - 0.5)
            + 0.75 * in_cited_loop
            + 0.90 * (dir_local_sat - 0.5)
            + 1.25 * idf_sch_id
            + 1.55 * idf_pol_pos
            + 0.95 * osm_corridor
            + 2.20 * direct_net_hit
            + 1.50 * (same_admin - 1.0)
        )
        prior_masked = np.where(elig_s, prior_logit, -1e4)
        p_mx = np.max(prior_masked, axis=1, keepdims=True)
        p_exp = np.where(elig_s, np.exp(np.clip(prior_masked - p_mx, -30.0, 0.0)), 0.0)
        anchor_free_prior = (p_exp / np.maximum(p_exp.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

        geo_prior24 = np.stack(
            [
                huff_topo.astype(np.float32),
                huff_gap.astype(np.float32),
                vor_m1.astype(np.float32),
                vor_m2.astype(np.float32),
                topo_recip_rank.astype(np.float32),
                huff_diff.astype(np.float32),
                same_pol_qs.astype(np.float32),
                same_encl_adv.astype(np.float32),
                detour_adv.astype(np.float32),
                same_admin.astype(np.float32),
                own_bnd_uncrossed.astype(np.float32),
                in_cited_loop.astype(np.float32),
                dir_local_sat.astype(np.float32),
                dir_all_sat.astype(np.float32),
                dir_min_margin.astype(np.float32),
                dir_rival_gap.astype(np.float32),
                idf_sch_id.astype(np.float32),
                idf_sch_gap.astype(np.float32),
                idf_pol_pos.astype(np.float32),
                idf_pol_gap.astype(np.float32),
                osm_corridor.astype(np.float32),
                direct_net_hit.astype(np.float32),
                same_pol_support,
                anchor_free_prior,
            ],
            axis=-1,
        ).astype(np.float32)

        ref_col_meta_d = _detect_hself_reference_columns_algebraic(pk, pk_soft, nd, device)

        bundles[d] = {
            "district": d,
            "geo_prior24": geo_prior24,
            "geotopo_bundle": geotopo_bundle,
            "geotopo14_clean": geotopo14_clean,
            "elig_s": elig_s,
            "w_step_graph": w_step_graph,
            "m_reach": m_reach_full,
            "d_eff_qr_g1": d_eff_qr.astype(np.float32),
            "ref_col_meta": ref_col_meta_d,
            "vocab_size": v_sz,
            "step_edges": int(w_step_graph.nnz),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }

    union_rel = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["rel_ok_cols"]})
    union_censor_std = sorted({c for d in districts for c in bundles[d]["ref_col_meta"]["censor_std_cols"]} - set(union_rel))
    nonspatial_any = {c for d in districts for c in bundles[d]["ref_col_meta"]["nonspatial_cols"]}
    part_any = {c for d in districts for c in bundles[d]["ref_col_meta"]["part_cols"]}
    union_shrink_std = sorted(set(union_censor_std) - nonspatial_any)
    union_af_zero = sorted(set(union_censor_std) - part_any)
    unified_censor_bases: list[float] = []
    for c in union_censor_std:
        b_vals = [
            bundles[d]["ref_col_meta"]["censor_std_baselines"][bundles[d]["ref_col_meta"]["censor_std_cols"].index(c)]
            for d in districts if c in bundles[d]["ref_col_meta"]["censor_std_cols"]
        ]
        unified_censor_bases.append(float(np.median(b_vals)) if b_vals else 0.0)
    base_lookup = dict(zip(union_censor_std, unified_censor_bases))
    unified_meta = {
        "censor_std_cols": union_censor_std,
        "censor_std_baselines": unified_censor_bases,
        "shrink_std_cols": union_shrink_std,
        "shrink_std_baselines": [base_lookup[c] for c in union_shrink_std],
        "af_zero_cols": union_af_zero,
        "af_zero_baselines": [base_lookup[c] for c in union_af_zero],
        "rel_ok_cols": union_rel,
    }
    for d in districts:
        bundles[d]["ref_col_meta"] = unified_meta
    return bundles


@torch.no_grad()
def extract_spatial_hole_ref_features(
    task: dict[str, Any],
    ref_col_meta: dict[str, Any],
    device: torch.device,
    hole_radius_km: float = 2.2,
) -> np.ndarray:
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)
    x_parts = []
    for lo in range(0, task["n"], 256):
        hi = min(lo + 256, task["n"])
        bsz = hi - lo
        ix = torch.arange(lo, hi, dtype=torch.long, device=device)
        b = {
            "px": task["px"][ix],
            "ax": task["ax"][ix],
            "valid": task["valid"][ix] & (task["px"][ix][:, :, 0] > hole_radius_km),
            "mem": task["mem"],
            "gb": task["gb"],
            "h_self": task["h_self"][ix],
            "z_pos": task["z_pos"][ix],
            "z_neg": task["z_neg"][ix],
            "ood_flags": task["ood_flags"][ix],
        }
        hole_t = torch.ones(bsz, dtype=torch.bool, device=device)
        ag_h, _ = extract_agg7_and_attn_torch(b, log_count_for_neural=True)
        hs_s, zp_s, zn_s = apply_eds_censoring_torch(
            b["h_self"], b["z_pos"], b["z_neg"], ref_col_meta, drop_s=None, hole_rows=hole_t
        )
        cp_h, _, _ = compute_rival_competition_torch(hs_s, zp_s, zn_s, b["ood_flags"], ag_h, w_pos_t, w_neg_t)
        x_parts.append(torch.cat([hs_s, zp_s, zn_s, ag_h, cp_h], dim=-1).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(x_parts, axis=0)


def _train_and_predict_one_xgb_seed(
    seed: int,
    n_thr: int,
    x_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
    w_rows: list[np.ndarray],
    sources: list[str],
    all_ds: list[str],
    packs_h: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    full_x_map: dict[str, np.ndarray],
    va_hole_map: dict[str, np.ndarray] | None,
    it_grid: tuple[int, ...],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Memory-lean bit-exact XGBoost training: frees `dtr` BEFORE constructing test `DMatrix`es."""
    dtr = xgb.DMatrix(
        np.concatenate(x_rows, axis=0),
        label=np.concatenate(y_rows, axis=0),
        weight=np.concatenate(w_rows, axis=0),
    )
    bst = xgb.train(
        {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "max_depth": 5,
            "learning_rate": 0.05,
            "min_child_weight": 8.0,
            "colsample_bytree": 0.80,
            "subsample": 0.85,
            "reg_lambda": 3.0,
            "seed": int(seed),
            "nthread": n_thr,
        },
        dtr,
        num_boost_round=320,
    )
    del dtr
    gc.collect()

    va_dmats = {
        sd: xgb.DMatrix(full_x_map[sd][src_sup[sd]["va_idx"]].reshape(-1, full_x_map[sd].shape[-1]))
        for sd in sources
    }
    best_it, best_key = 320, None
    for it in it_grid:
        cur_va = {}
        for sd in sources:
            n_v = len(src_sup[sd]["va_idx"])
            s_v = full_x_map[sd].shape[1]
            cur_va[sd] = (
                bst.predict(va_dmats[sd], iteration_range=(0, it), output_margin=True).reshape(n_v, s_v) - np.log(4.5)
            ).astype(np.float32)
        jv, prv = quick_val_jaccard(sources, packs_h, src_sup, cur_va)
        rk = (round(jv, 6), round(prv, 6), -it)
        if best_key is None or rk > best_key:
            best_key, best_it = rk, it
    del va_dmats

    full_pred: dict[str, np.ndarray] = {}
    for d in all_ds:
        nq_d, ns_d, nf_d = full_x_map[d].shape
        dm = xgb.DMatrix(full_x_map[d].reshape(-1, nf_d))
        full_pred[d] = (
            bst.predict(dm, iteration_range=(0, best_it), output_margin=True).reshape(nq_d, ns_d) - np.log(4.5)
        ).astype(np.float32)
        del dm

    vh_pred: dict[str, np.ndarray] | None = None
    if va_hole_map is not None:
        vh_pred = {}
        for sd in sources:
            nv_d, ns_d, nf_d = va_hole_map[sd].shape
            dm = xgb.DMatrix(va_hole_map[sd].reshape(-1, nf_d))
            vh_pred[sd] = (
                bst.predict(dm, iteration_range=(0, best_it), output_margin=True).reshape(nv_d, ns_d) - np.log(4.5)
            ).astype(np.float32)
            del dm

    del bst
    gc.collect()
    return full_pred, vh_pred


def fit_both_sync_ref_xgb_3seeds(
    seeds: list[int],
    sources: list[str],
    target: str,
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    use_geoprior_and_geotopo: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Simultaneously fit `(Full_with_comp8, Abl_without_comp8)` sharing exact RNG censoring draws."""
    all_ds = [*sources, target]
    full_tasks = {d: build_gpu_task(neural_u[d], np.arange(len(packs_h[d]["coords"])), device) for d in all_ds}
    tr_tasks = {
        sd: build_gpu_task(
            neural_u[sd], src_sup[sd]["tr_idx"], device,
            labels=src_sup[sd]["labels"], scope_mask=src_sup[sd]["scope_mask"], rk_or_ref_rows=src_sup[sd]["rk_or_ref"],
        )
        for sd in sources
    }
    va_tasks = {
        sd: build_gpu_task(neural_u[sd], src_sup[sd]["va_idx"], device, scope_mask=src_sup[sd]["scope_mask"])
        for sd in sources
    }

    base_d = 0
    full_x: dict[str, np.ndarray] = {}
    nc8_x: dict[str, np.ndarray] = {}
    full_at: dict[str, np.ndarray] = {}
    for d in all_ds:
        xb, at = _extract_sync_ref_base_features(full_tasks[d], bundles_by_d[d]["ref_col_meta"], device)
        base_d = int(xb.shape[-1])
        xb_nc8 = xb[..., :-8]
        if use_geoprior_and_geotopo:
            gp = bundles_by_d[d]["geo_prior24"]
            gt = bundles_by_d[d]["geotopo14_clean"]
            full_x[d] = np.concatenate([xb, gp, gt], axis=-1)
            nc8_x[d] = np.concatenate([xb_nc8, gp, gt], axis=-1)
        else:
            full_x[d] = xb
            nc8_x[d] = np.ascontiguousarray(xb_nc8)
        full_at[d] = at

    va_hole_full: dict[str, np.ndarray] = {}
    va_hole_nc8: dict[str, np.ndarray] = {}
    for sd in sources:
        va_idx = src_sup[sd]["va_idx"]
        xh = extract_spatial_hole_ref_features(va_tasks[sd], bundles_by_d[sd]["ref_col_meta"], device)
        xh_nc8 = xh[..., :-8]
        if use_geoprior_and_geotopo:
            gt_h = bundles_by_d[sd]["geotopo14_clean"][va_idx].copy()
            gt_h[:, :, 8:] = 0.0
            gp_v = bundles_by_d[sd]["geo_prior24"][va_idx]
            va_hole_full[sd] = np.concatenate([xh, gp_v, gt_h], axis=-1)
            va_hole_nc8[sd] = np.concatenate([xh_nc8, gp_v, gt_h], axis=-1)
        else:
            va_hole_full[sd] = xh
            va_hole_nc8[sd] = np.ascontiguousarray(xh_nc8)

    clean_x_full, clean_x_nc8, clean_y_list, clean_w_list = [], [], [], []
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        tr_idx = sup["tr_idx"]
        xc_f = full_x[sd][tr_idx][:, sm, :]
        xc_n = nc8_x[sd][tr_idx][:, sm, :]
        yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
        clean_x_full.append(xc_f.reshape(-1, xc_f.shape[-1]))
        clean_x_nc8.append(xc_n.reshape(-1, xc_n.shape[-1]))
        clean_y_list.append(yc)
        clean_w_list.append(np.where(yc > 0.5, 4.5, 1.0).astype(np.float32))

    n_thr = max(8, int(os.cpu_count() or 8))
    full_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}
    vh_full_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}
    nc8_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}
    vh_nc8_seeds: dict[str, list[np.ndarray]] = {sd: [] for sd in sources}

    for seed in seeds:
        rng_s = np.random.default_rng(int(seed) + 303)
        x_rows_f = list(clean_x_full)
        x_rows_n = list(clean_x_nc8)
        y_rows = list(clean_y_list)
        w_rows = list(clean_w_list)

        for sd in sources:
            sup = src_sup[sd]
            sm = sup["scope_mask"]
            tr_idx = sup["tr_idx"]
            s_len = int(full_x[sd].shape[1])

            drop_rng = np.random.default_rng(int(rng_s.integers(0, 2**31 - 1)))
            xb_c, _ = _extract_sync_ref_base_features(
                tr_tasks[sd], bundles_by_d[sd]["ref_col_meta"], device, censor_rng=drop_rng, censor_prob=0.30
            )
            assert int(xb_c.shape[-1]) == base_d
            xb_c_nc8 = xb_c[..., :-8]
            if use_geoprior_and_geotopo:
                drop_mask_s = rng_s.random(s_len) < 0.30
                gt_c = extract_geotopo14_features(
                    bundles_by_d[sd]["geotopo_bundle"],
                    packs_h[sd],
                    neural_u[sd],
                    use_roads=True,
                    dropped_schools=drop_mask_s[None, :],
                )[tr_idx]
                gp_tr = bundles_by_d[sd]["geo_prior24"][tr_idx]
                xc_f_aug = np.concatenate([xb_c, gp_tr, gt_c], axis=-1)[:, sm, :]
                xc_n_aug = np.concatenate([xb_c_nc8, gp_tr, gt_c], axis=-1)[:, sm, :]
            else:
                xc_f_aug = xb_c[:, sm, :]
                xc_n_aug = xb_c_nc8[:, sm, :]

            yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
            x_rows_f.append(xc_f_aug.reshape(-1, xc_f_aug.shape[-1]))
            x_rows_n.append(xc_n_aug.reshape(-1, xc_n_aug.shape[-1]))
            y_rows.append(yc)
            w_rows.append((np.where(yc > 0.5, 4.5, 1.0) * 0.65).astype(np.float32))

        fp_f, vh_f = _train_and_predict_one_xgb_seed(
            seed, n_thr, x_rows_f, y_rows, w_rows, sources, all_ds, packs_h, src_sup,
            full_x, va_hole_full, (120, 180, 240, 280, 320),
        )
        del x_rows_f
        fp_n, vh_n = _train_and_predict_one_xgb_seed(
            seed, n_thr, x_rows_n, y_rows, w_rows, sources, all_ds, packs_h, src_sup,
            nc8_x, va_hole_nc8, (120, 180, 240, 280, 320),
        )
        del x_rows_n, y_rows, w_rows
        assert vh_f is not None and vh_n is not None
        for d in all_ds:
            full_lgs_seeds[d].append(fp_f[d])
            nc8_lgs_seeds[d].append(fp_n[d])
        for sd in sources:
            vh_full_seeds[sd].append(vh_f[sd])
            vh_nc8_seeds[sd].append(vh_n[sd])

    del full_tasks, tr_tasks, va_tasks, full_x, nc8_x, va_hole_full, va_hole_nc8
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    def _pack_res(lg_seeds: dict[str, list[np.ndarray]], vh_seeds: dict[str, list[np.ndarray]]) -> dict[str, Any]:
        flg = {d: np.mean(lg_seeds[d], axis=0).astype(np.float32) for d in all_ds}
        vlg = {sd: np.mean(vh_seeds[sd], axis=0).astype(np.float32) for sd in sources}
        return {
            "full_lg": flg,
            "full_at": full_at,
            "va_lg": {sd: flg[sd][src_sup[sd]["va_idx"]] for sd in sources},
            "va_hole_lg": vlg,
            "va_at": {sd: full_at[sd][src_sup[sd]["va_idx"]] for sd in sources},
        }

    return _pack_res(full_lgs_seeds, vh_full_seeds), _pack_res(nc8_lgs_seeds, vh_nc8_seeds)


def fit_both_anchor_free_xgb_3seeds(
    seeds: list[int],
    sources: list[str],
    target: str,
    packs_h: dict[str, dict[str, Any]],
    neural_u: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Simultaneously fit Anchor-Free XGBoost `(Full_with_comp8, Abl_without_comp8)`."""
    all_ds = [*sources, target]
    full_x: dict[str, np.ndarray] = {}
    nc8_x: dict[str, np.ndarray] = {}
    for d in all_ds:
        nq_d = len(packs_h[d]["coords"])
        x_af, _, _, _ = extract_anchor_free_tensors(
            neural_u[d],
            np.arange(nq_d),
            bundles_by_d[d]["ref_col_meta"],
            device,
            geo_prior_sub=bundles_by_d[d]["geo_prior24"],
        )
        # x_af = [hs, zp, zn, cp_af(8), geo_prior24(24)]
        camp_geod8 = bundles_by_d[d]["geotopo14_clean"][:, :, :8]
        fx = np.concatenate([x_af, camp_geod8], axis=-1).astype(np.float32)
        full_x[d] = fx
        nc8_x[d] = np.concatenate([fx[..., :-40], fx[..., -32:]], axis=-1).astype(np.float32)

    xs_f, xs_n, ys, ws = [], [], [], []
    for sd in sources:
        sup = src_sup[sd]
        sm = sup["scope_mask"]
        tr_idx = sup["tr_idx"]
        xc_f = full_x[sd][tr_idx][:, sm, :]
        xc_n = nc8_x[sd][tr_idx][:, sm, :]
        yc = (sup["labels"][tr_idx][:, sm] > 0.5).astype(np.float32).reshape(-1)
        xs_f.append(xc_f.reshape(-1, xc_f.shape[-1]))
        xs_n.append(xc_n.reshape(-1, xc_n.shape[-1]))
        ys.append(yc)
        ws.append(np.where(yc > 0.5, 4.5, 1.0).astype(np.float32))

    n_thr = max(8, int(os.cpu_count() or 8))
    full_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}
    nc8_lgs_seeds: dict[str, list[np.ndarray]] = {d: [] for d in all_ds}

    for seed in seeds:
        fp_f, _ = _train_and_predict_one_xgb_seed(
            seed, n_thr, xs_f, ys, ws, sources, all_ds, packs_h, src_sup,
            full_x, None, (100, 160, 220, 270, 320),
        )
        fp_n, _ = _train_and_predict_one_xgb_seed(
            seed, n_thr, xs_n, ys, ws, sources, all_ds, packs_h, src_sup,
            nc8_x, None, (100, 160, 220, 270, 320),
        )
        for d in all_ds:
            full_lgs_seeds[d].append(fp_f[d])
            nc8_lgs_seeds[d].append(fp_n[d])

    del full_x, nc8_x, xs_f, xs_n, ys, ws
    gc.collect()

    def _pack_af(lg_seeds: dict[str, list[np.ndarray]]) -> dict[str, Any]:
        flg = {d: np.mean(lg_seeds[d], axis=0).astype(np.float32) for d in all_ds}
        return {
            "full_lg": flg,
            "va_lg": {sd: flg[sd][src_sup[sd]["va_idx"]] for sd in sources},
        }

    return _pack_af(full_lgs_seeds), _pack_af(nc8_lgs_seeds)


def calibrate_v3_stage_configurable(
    sources: list[str],
    target: str,
    tgt_queries: np.ndarray,
    packs_h: dict[str, dict[str, Any]],
    bundles_by_d: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    res_sync_ref: dict[str, Any],
    res_sync_geo: dict[str, Any],
    res_af_geo: dict[str, Any],
    *,
    tau0_grid: tuple[float, ...] = TAU0_REACH_GRID,
    beta_grid: tuple[float, ...] = BETA_GEO_GRID,
    alpha_prop_grid: tuple[float, ...] = ALPHA_PROP_GRID,
    force_psi_one: bool = False,
) -> dict[str, Any]:
    """Configurable V3 Module-02 fusion & diffusion calibration strictly on the 3 source districts."""
    all_ds = [*sources, target]

    if force_psi_one:
        best_tau0 = 0.0
        best_beta = float(beta_grid[0])
        psi_full = {d: np.ones(len(packs_h[d]["coords"]), dtype=np.float64) for d in all_ds}
    else:
        best_tau0 = float(tau0_grid[0])
        best_beta = float(beta_grid[0])
        best_key = None
        for tau_c in tau0_grid:
            psi_va = {sd: compute_psi_from_reach(bundles_by_d[sd]["m_reach"][src_sup[sd]["va_idx"]], tau_c)[:, None] for sd in sources}
            psi_hole_scalar = float(compute_psi_from_reach(np.array([0.008]), tau_c)[0])
            for beta_c in beta_grid:
                va_nat, va_hole = {}, {}
                for sd in sources:
                    dense_va = (1.0 - beta_c) * res_sync_ref["va_lg"][sd] + beta_c * res_sync_geo["va_lg"][sd]
                    dense_hole = (1.0 - beta_c) * res_sync_ref["va_hole_lg"][sd] + beta_c * res_sync_geo["va_hole_lg"][sd]
                    pv = psi_va[sd]
                    va_nat[sd] = (pv * dense_va + (1.0 - pv) * res_af_geo["va_lg"][sd]).astype(np.float32)
                    va_hole[sd] = (psi_hole_scalar * dense_hole + (1.0 - psi_hole_scalar) * res_af_geo["va_lg"][sd]).astype(np.float32)

                j_nat, pr_nat = quick_val_jaccard(sources, packs_h, src_sup, va_nat)
                j_hole, _ = quick_val_jaccard(sources, packs_h, src_sup, va_hole)
                comb = 0.82 * j_nat + 0.18 * j_hole
                rk = (round(comb, 6), round(j_nat, 6), round(pr_nat, 6))
                if best_key is None or rk > best_key:
                    best_key, best_tau0, best_beta = rk, float(tau_c), float(beta_c)
        psi_full = {d: compute_psi_from_reach(bundles_by_d[d]["m_reach"], best_tau0) for d in all_ds}

    fused_full_raw: dict[str, np.ndarray] = {}
    for d in all_ds:
        dense_d = (1.0 - best_beta) * res_sync_ref["full_lg"][d] + best_beta * res_sync_geo["full_lg"][d]
        if force_psi_one:
            fused_full_raw[d] = dense_d.astype(np.float32)
        else:
            pd = psi_full[d][:, None]
            fused_full_raw[d] = (pd * dense_d + (1.0 - pd) * res_af_geo["full_lg"][d]).astype(np.float32)

    tr_masks_src: dict[str, np.ndarray] = {}
    unk_sup = {}
    for sd in sources:
        nq_sd = len(packs_h[sd]["coords"])
        tm = np.zeros(nq_sd, dtype=bool)
        tm[src_sup[sd]["tr_idx"]] = True
        tr_masks_src[sd] = tm
        va_idx = src_sup[sd]["va_idx"]
        um = ~src_sup[sd]["rk_or_ref"][va_idx]
        unk_sup[sd] = {**src_sup[sd], "va_idx": va_idx[um] if np.any(um) else va_idx}

    if len(alpha_prop_grid) == 1 and float(alpha_prop_grid[0]) == 0.0:
        best_alpha_prop = 0.0
    else:
        best_alpha_prop = 0.0
        best_prop_key = None
        base_score_p = 0.0
        for ap in alpha_prop_grid:
            va_prop, unk_prop = {}, {}
            for sd in sources:
                diff_sd = diffuse_same_block_logits(
                    fused_full_raw[sd],
                    packs_h[sd],
                    bundles_by_d[sd]["elig_s"],
                    bundles_by_d[sd]["w_step_graph"],
                    psi_full[sd],
                    ap,
                    sender_discount_mask=tr_masks_src[sd],
                )
                va_idx = src_sup[sd]["va_idx"]
                va_prop[sd] = diff_sd[va_idx]
                unk_prop[sd] = diff_sd[unk_sup[sd]["va_idx"]]
            j_all, pr_all = quick_val_jaccard(sources, packs_h, src_sup, va_prop)
            j_unk, _ = quick_val_jaccard(sources, packs_h, unk_sup, unk_prop)
            score_p = 0.55 * j_unk + 0.45 * j_all
            rk_p = (round(score_p, 6), round(j_all, 6), round(pr_all, 6))
            if ap == 0.0:
                base_score_p = score_p
                best_prop_key, best_alpha_prop = rk_p, 0.0
            elif score_p > base_score_p + 0.0001 and rk_p > best_prop_key:
                best_prop_key, best_alpha_prop = rk_p, float(ap)

    va_lg, va_at = {}, {}
    for sd in sources:
        diff_sd = diffuse_same_block_logits(
            fused_full_raw[sd],
            packs_h[sd],
            bundles_by_d[sd]["elig_s"],
            bundles_by_d[sd]["w_step_graph"],
            psi_full[sd],
            best_alpha_prop,
            sender_discount_mask=tr_masks_src[sd],
        )
        va_idx = src_sup[sd]["va_idx"]
        va_lg[sd] = diff_sd[va_idx]
        at_s = res_sync_ref["va_at"][sd].copy()
        at_s[psi_full[sd][va_idx] < 0.25] = 0.0
        va_at[sd] = at_s

    diff_tgt_full = diffuse_same_block_logits(
        fused_full_raw[target],
        packs_h[target],
        bundles_by_d[target]["elig_s"],
        bundles_by_d[target]["w_step_graph"],
        psi_full[target],
        best_alpha_prop,
        sender_discount_mask=None,
    )
    tgt_lg = diff_tgt_full[tgt_queries]
    tgt_at = res_sync_ref["full_at"][target][tgt_queries].copy()
    tgt_at[psi_full[target][tgt_queries] < 0.25] = 0.0

    return {
        "tau0": best_tau0,
        "beta_geo": best_beta,
        "alpha_prop": best_alpha_prop,
        "psi_full": psi_full,
        "psi_va": {sd: psi_full[sd][src_sup[sd]["va_idx"]] for sd in sources},
        "psi_tgt": psi_full[target][tgt_queries],
        "va_lg": va_lg,
        "va_at": va_at,
        "tgt_lg": tgt_lg,
        "tgt_at": tgt_at,
    }


def build_void_pruned_pack_copy(u_pack: dict[str, Any], psi_vec: np.ndarray) -> dict[str, Any]:
    u_pack.setdefault("_feas_cache", {})
    u_pack.setdefault("_obs_tuple_cache", {})
    u_pack.setdefault("_nb_cache", {})
    out = {k: v for k, v in u_pack.items() if not k.startswith("_")}
    out["_feas_cache"] = u_pack["_feas_cache"]
    out["_obs_tuple_cache"] = u_pack["_obs_tuple_cache"]
    xy = np.asarray(u_pack["coords"], dtype=np.float64)
    u_xy = np.asarray(u_pack["unit_xy"], dtype=np.float64)
    if len(u_xy) == 0:
        out["_nb_cache"] = u_pack["_nb_cache"]
        out["_unpruned"] = True
        return out

    d_qu = cdist(xy, u_xy)
    far_mask = d_qu > VOID_REF_CUTOFF_EUC_M
    void_q = psi_vec < 0.25
    prune_mask = void_q[:, None] & far_mask
    if not np.any(prune_mask):
        out["_nb_cache"] = u_pack["_nb_cache"]
        out["_unpruned"] = True
        return out

    out["_unpruned"] = False

    uw_all = np.asarray(u_pack["unit_weights_all"], dtype=np.float32).copy()
    uw_all[prune_mask] = 0.0
    out["unit_weights_all"] = uw_all

    if "unit_weights_by_k" in u_pack and u_pack["unit_weights_by_k"] is not None:
        new_by_k = {}
        for k_val, mat_k in u_pack["unit_weights_by_k"].items():
            mk = np.asarray(mat_k, dtype=np.float32).copy()
            mk[prune_mask] = 0.0
            new_by_k[k_val] = mk
        out["unit_weights_by_k"] = new_by_k

    no_close = void_q & (uw_all.sum(axis=1) <= 1e-6)
    if np.any(no_close):
        ok_v = np.asarray(u_pack["ok_votes"], dtype=np.float32).copy()
        unb_v = np.asarray(u_pack["unb_pos"], dtype=np.float32).copy()
        lk_v = np.asarray(u_pack["local_ref_k"], dtype=np.float32).copy()
        ok_v[no_close] = 0.0
        unb_v[no_close] = 0.0
        lk_v[no_close] = 1.0
        out["ok_votes"] = ok_v
        out["unb_pos"] = unb_v
        out["local_ref_k"] = lk_v
    return out


def build_void_pruned_g2_grid(
    g2_grid_packs: dict[tuple[float, float], tuple[dict[str, dict], dict[str, dict]]],
    psi_full: dict[str, np.ndarray],
) -> dict[tuple[float, float], tuple[dict[str, dict], dict[str, dict]]]:
    out_grid = {}
    for w_pair, (ps_map, ph_map) in g2_grid_packs.items():
        same_ch = all(ps_map[d] is ph_map[d] for d in ps_map)
        new_ph = {d: build_void_pruned_pack_copy(ph_map[d], psi_full[d]) for d in ph_map}
        new_ps = new_ph if same_ch else {d: build_void_pruned_pack_copy(ps_map[d], psi_full[d]) for d in ps_map}
        out_grid[w_pair] = (new_ps, new_ph)
    return out_grid


def build_zero_neighbor_vote_pack(u_pack: dict[str, Any], default_lk: float) -> dict[str, Any]:
    """Strip all query-level neighbor vote weights from Module-03 while preserving symbolic policy
    feasibility (`inc_sets`, `exc_sets`, `site_edges_list`, `dom`) and district-level `pool_unit_mat`."""
    u_pack.setdefault("_feas_cache", {})
    u_pack.setdefault("_obs_tuple_cache", {})
    out = {k: v for k, v in u_pack.items() if not k.startswith("_")}
    out["_feas_cache"] = u_pack["_feas_cache"]
    out["_obs_tuple_cache"] = u_pack["_obs_tuple_cache"]
    out["unit_weights_all"] = np.zeros_like(u_pack["unit_weights_all"], dtype=np.float32)
    if u_pack.get("unit_weights_by_k") is not None:
        out["unit_weights_by_k"] = {k: np.zeros_like(v, dtype=np.float32) for k, v in u_pack["unit_weights_by_k"].items()}
    out["ok_votes"] = np.zeros_like(u_pack["ok_votes"], dtype=np.float32)
    out["unb_pos"] = np.zeros_like(u_pack["unb_pos"], dtype=np.float32)
    out["local_ref_k"] = np.full_like(u_pack["local_ref_k"], float(default_lk), dtype=np.float32)
    if "has_same_comm_ref" in u_pack:
        out["has_same_comm_ref"] = np.zeros_like(u_pack["has_same_comm_ref"], dtype=np.float32)
    if "same_comm_vote" in u_pack:
        out["same_comm_vote"] = np.zeros_like(u_pack["same_comm_vote"], dtype=np.float32)
    return out


def calibrate_mod3_no_neighbor_vote(
    packs_h: dict[str, dict[str, Any]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Module-03 with ZERO query-level neighbor voting (`alpha_sp=0`, `lam_base=0`, `comm_prior_weight=0`,
    `tau_rc=None`), keeping ONLY symbolic feasibility menu + `AutoRegime` district prior + Expected-Jaccard."""
    src_regime = DEC.compute_source_empirical_regime_stats(packs_h, src_sup_by_sd, sources)
    dist_priors_src = {sd: DEC.compute_district_pool_regime_prior(packs_h[sd], src_regime) for sd in sources}
    dist_prior_tgt = DEC.compute_district_pool_regime_prior(packs_h[target], src_regime)

    z_packs = {
        sd: build_zero_neighbor_vote_pack(
            packs_h[sd],
            1.0 if float(dist_priors_src[sd]["pi_dist_free_multi"]) < 0.02 else (1.0 + min(0.8, float(dist_priors_src[sd]["pi_dist_free_multi"]))),
        )
        for sd in sources
    }
    tgt_z_pack = build_zero_neighbor_vote_pack(
        packs_h[target],
        1.0 if float(dist_prior_tgt["pi_dist_free_multi"]) < 0.02 else (1.0 + min(0.8, float(dist_prior_tgt["pi_dist_free_multi"]))),
    )

    zero_vote_discs = (
        ("M0_PureMarginal", 0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 0.0, False),
        ("M0_PureV2Menu", 0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 0.0, True),
    )

    all_recs = []
    for sd in sources:
        pk = z_packs[sd]
        sup = src_sup_by_sd[sd]
        dp = dist_priors_src[sd]
        va_idx = sup["va_idx"]
        mlg = sup["mean_lg"]
        scope_set = sup.get("scope_set")
        grp_cnt = collections.Counter(str(pk["groups"][int(q)]) for q in va_idx)
        for ri, q in enumerate(va_idx):
            q = int(q)
            ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
            ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
            if not ys:
                continue
            gk = f"{sd}::{pk['groups'][q]}"
            gw = 1.0 / grp_cnt[str(pk["groups"][q])]
            rr = pk["rule_records"][q]
            if rr["rule_known"] and rr["rule_school_ids"]:
                rk_pred = set(
                    DEC.complete_rule_known_superset_canonical(
                        pk, mlg[ri], None, q, dp, tau_rc=None, ref_k=DEC.DEFAULT_REF_K, precomputed_p_net=None,
                    )
                )
                all_recs.append(({"known": True, "known_set": sorted(rk_pred)}, gk, ys, scope_set, sd, ri))
            else:
                it = DEC._prepare_item_core(
                    pk, mlg[ri], None, q, dp,
                    alpha_sp=0.0, ref_k=DEC.DEFAULT_REF_K, cozoning_prop_cfg=None,
                    precomputed_p_net=None, ablation_regime=None,
                )
                all_recs.append((it, gk, ys, scope_set, sd, ri))

    def _eval(bcfg: dict[str, float], dcfg: tuple) -> tuple[float, float, float]:
        by_g = collections.defaultdict(list)
        for it, gk, ys, scope_set, _, _ in all_recs:
            pr_raw = set(DEC.decode_canonical_item(it, bcfg, dcfg, None))
            pr = (pr_raw & scope_set) if scope_set is not None else pr_raw
            if not pr:
                by_g[gk].append((0.0, 0.0, 0.0))
            else:
                inter = len(pr & ys)
                by_g[gk].append((inter / len(pr | ys), 1.0 if pr == ys else 0.0, inter / len(pr) + inter / len(ys)))
        arr = np.array([np.mean(v, axis=0) for v in by_g.values()], dtype=np.float64)
        m = arr.mean(axis=0)
        return float(m[0]), float(m[1]), float(m[2])

    best_base = {"tau_lik": 0.85, "eta_thresh": -0.30, "rho_excl": 2.0, "kappa_card": DEC.KAPPA_CARD_GRID[0]}
    best_disc = zero_vote_discs[0]
    best_key = None
    for dcfg in zero_vote_discs:
        for tl, et, re_v in DEC.BASE_LIK_GRID:
            for kp in DEC.KAPPA_CARD_GRID:
                bc = {"tau_lik": tl, "eta_thresh": et, "rho_excl": re_v, "kappa_card": kp}
                mj, mex, mpr = _eval(bc, dcfg)
                kt = (round(mj, 6), round(mex, 6), round(mpr, 6), 1 if dcfg is zero_vote_discs[0] else 0)
                if best_key is None or kt > best_key:
                    best_key = kt
                    best_base = bc
                    best_disc = dcfg

    preds_map: dict[tuple[str, int], set[int]] = {
        (sd, ri): set() for sd in sources for ri in range(len(src_sup_by_sd[sd]["va_idx"]))
    }
    for it, _, _, _, sd, ri in all_recs:
        preds_map[(sd, ri)] = set(DEC.decode_canonical_item(it, best_base, best_disc, None))

    src_metrics = DEC._score_pred_map_on_sources(z_packs, src_sup_by_sd, sources, preds_map)
    cal = {
        "declared_city_regime": "auto_zero_decl",
        "ablation_regime": None,
        "chosen_policy_channel": "hard",
        "selected_pubref_weights": [0.0, 0.0],
        "ref_k": int(DEC.DEFAULT_REF_K),
        "alpha_sp": 0.0,
        "base_cfg": best_base,
        "disc_cfg": best_disc,
        "theta": None,
        "selected_theta_l2": "disabled_lean_decoder",
        "tau_rc": None,
        "cozoning_prop_cfg": None,
        "comm_prior_weight": 0.0,
        "source_regime": src_regime,
        "source_dist_priors": dist_priors_src,
        "target_pool_regime": dist_prior_tgt,
        "source_val_metrics": src_metrics,
    }
    return tgt_z_pack, cal


def _calibrate_auto_and_g1_together(
    g2_grid_packs: dict[tuple[float, float], tuple[dict[str, dict], dict[str, dict]]],
    src_sup_by_sd: dict[str, dict[str, Any]],
    sources: list[str],
    target: str,
    *,
    anchor_weights: tuple[float, float] = (0.75, 0.25),
    ref_k: int = DEC.DEFAULT_REF_K,
) -> tuple[tuple[dict[str, Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]]:
    """Single 6-grid sweep returning BOTH `(best_6grid_tpk, best_6grid_cal)` AND `(g1_tpk, g1_cal)`."""
    auto_by_w: dict[tuple[float, float], tuple[dict[str, Any], dict[str, Any]]] = {}
    for w_pair, (ps_map, ph_map) in g2_grid_packs.items():
        same_channel = all(ps_map[d] is ph_map[d] for d in [*sources, target])
        cands: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        c_s = _calibrate_single_channel_regime(
            {sd: ps_map[sd] for sd in sources}, src_sup_by_sd, sources, ps_map[target],
            ablation_regime=None, ref_k=ref_k,
        )
        c_s["chosen_policy_channel"] = "hard" if same_channel else "soft"
        cands.append(("soft", ps_map[target], c_s))
        if not same_channel:
            c_h = _calibrate_single_channel_regime(
                {sd: ph_map[sd] for sd in sources}, src_sup_by_sd, sources, ph_map[target],
                ablation_regime=None, ref_k=ref_k,
            )
            c_h["chosen_policy_channel"] = "hard"
            cands.append(("hard", ph_map[target], c_h))

        bt, bc, bk = None, None, None
        for ch_n, tpk, cal in cands:
            m = cal["source_val_metrics"]
            rk = (round(m["jaccard"], 6), round(m["exact"], 6), round(m["pr_sum"], 6), 1 if ch_n == "hard" else 0)
            if bk is None or rk > bk:
                bk, bt, bc = rk, tpk, dict(cal)
        assert bt is not None and bc is not None
        auto_by_w[w_pair] = (bt, bc)

    def _fin_one(w_sel: tuple[float, float], tpk_in: dict[str, Any], cal_in: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        c_cp = dict(cal_in)
        if "_preds_c0" in c_cp and c_cp["_preds_c0"] is not None:
            c_cp["_preds_c0"] = dict(c_cp["_preds_c0"])
        ps_w, ph_w = g2_grid_packs[w_sel]
        src_map = ph_w if c_cp["chosen_policy_channel"] == "hard" else ps_w
        c_out = _finalize_comm_prior_once(src_map, src_sup_by_sd, sources, c_cp)
        c_out["selected_pubref_weights"] = [float(w_sel[0]), float(w_sel[1])]
        c_out["declared_city_regime"] = "auto_zero_decl"
        return tpk_in, c_out

    g1_tpk_raw, g1_cal_raw = auto_by_w[(1.0, 0.0)]
    g1_pair = _fin_one((1.0, 0.0), g1_tpk_raw, g1_cal_raw)

    aw, a_tpk_raw, a_cal_raw = _select_best_w(auto_by_w, anchor_weights)
    if aw == (1.0, 0.0):
        best_pair = g1_pair
    else:
        best_pair = _fin_one(aw, a_tpk_raw, a_cal_raw)
    return best_pair, g1_pair


def run_view(view_cfg: dict[str, Any], registry: dict[str, Any], catalogs: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    view_id = str(view_cfg["view_id"])
    city_key = str(view_cfg["city_key"])
    seeds = [int(s) for s in registry["seeds"]]

    pred_path = STAGE1_OUT / "predictions" / f"predictions_{view_id}.json"
    if pred_path.is_file():
        existing = read_json(pred_path)
        if (
            existing.get("arms") == list(STUDY_ARMS)
            and set(existing.get("fold_audits", {}).keys()) == set(str(d) for d in view_cfg["districts"])
        ):
            print(f"\n=== [Resume] Using completed `{view_id}` ({existing['n_rows']} rows) ===", flush=True)
            return {
                "view_id": view_id,
                "pred_file": pred_path.relative_to(STAGE1_OUT).as_posix(),
                "pred_sha256": sha256_file(pred_path),
                "n_rows": int(existing["n_rows"]),
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }

    set_guard_stage("public_inputs", None, None, allow_supervision=False, active_view=view_id)
    print(f"\n=== [V3 Redundancy Audit Stage-1] Loading `{view_id}` (device={DEVICE}) ===", flush=True)
    compiled = load_compiled_city_view(view_cfg, registry)
    districts = [str(d) for d in compiled["districts"]]
    packs_h = compiled["u_hard_g1"]
    packs_s_025 = compiled["g2_grid_packs"][(1.0, 0.25)][0]
    neural_u = compiled["neural_u"]

    bundles_by_d = build_v3_city_bundles(
        REPO_ROOT, view_cfg, packs_h, neural_u, catalogs, DEVICE, g2_anchor_packs=packs_s_025
    )
    print(
        f"  Compiled bundles for {city_key}: "
        f"{[(d, bundles_by_d[d]['vocab_size'], bundles_by_d[d]['step_edges']) for d in districts]}",
        flush=True,
    )

    all_rows_out: list[dict[str, Any]] = []
    fold_audits: dict[str, Any] = {}
    pruned_grid_by_tau0: dict[float, dict] = {}
    fold_cache_dir = STAGE1_OUT / "fold_cache"

    for target in districts:
        f_ckpt = fold_cache_dir / f"{view_id}_{target}.json"
        if f_ckpt.is_file():
            fc_doc = read_json(f_ckpt)
            if fc_doc.get("arms") == list(STUDY_ARMS):
                fold_audits[target] = fc_doc["fold_audit"]
                all_rows_out.extend(fc_doc["rows"])
                print(f"  [Resume {view_id} -> {target}] n={len(fc_doc['rows'])} loaded from fold_cache", flush=True)
                continue

        ft0 = time.monotonic()
        sources = [d for d in districts if d != target]
        src_sup = load_three_source_supervision(compiled, view_cfg, sources, target)
        pk_tgt_h = packs_h[target]
        tgt_queries = pk_tgt_h["target_candidate_queries"]
        orig_man = pk_tgt_h.get("decision_manifest")

        # Fit Full (`with comp8`) and `NoComp8` XGBoost experts with 100% shared RNG draws
        res_sync_ref, res_sync_ref_nc8 = fit_both_sync_ref_xgb_3seeds(
            seeds, sources, target, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            use_geoprior_and_geotopo=False,
        )
        res_sync_geo, res_sync_geo_nc8 = fit_both_sync_ref_xgb_3seeds(
            seeds, sources, target, packs_h, neural_u, bundles_by_d, src_sup, DEVICE,
            use_geoprior_and_geotopo=True,
        )
        res_af_geo, res_af_geo_nc8 = fit_both_anchor_free_xgb_3seeds(
            seeds, sources, target, packs_h, neural_u, bundles_by_d, src_sup, DEVICE
        )

        # Stage-1 Module-02 variants calibrated strictly on 3 source districts
        m2_ctrl = calibrate_v3_stage_configurable(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref, res_sync_geo, res_af_geo,
        )
        m2_nc8 = calibrate_v3_stage_configurable(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref_nc8, res_sync_geo_nc8, res_af_geo_nc8,
        )
        m2_geo_only = calibrate_v3_stage_configurable(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref, res_sync_geo, res_af_geo,
            beta_grid=(1.0,),
        )
        m2_ref_only = calibrate_v3_stage_configurable(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref, res_sync_geo, res_af_geo,
            beta_grid=(0.0,),
        )
        m2_single_xgb = calibrate_v3_stage_configurable(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref, res_sync_geo, res_af_geo,
            beta_grid=(1.0,),
            force_psi_one=True,
        )
        m2_nodiff = calibrate_v3_stage_configurable(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref, res_sync_geo, res_af_geo,
            tau0_grid=(m2_ctrl["tau0"],),
            beta_grid=(m2_ctrl["beta_geo"],),
            alpha_prop_grid=(0.0,),
        )
        m2_lean = calibrate_v3_stage_configurable(
            sources, target, tgt_queries, packs_h, bundles_by_d, src_sup,
            res_sync_ref_nc8, res_sync_geo_nc8, res_af_geo_nc8,
            beta_grid=(1.0,),
            alpha_prop_grid=(0.0,),
        )

        def _get_pruned_grid(m2_res: dict[str, Any]) -> dict:
            t_key = round(float(m2_res["tau0"]), 4)
            if t_key not in pruned_grid_by_tau0:
                pruned_grid_by_tau0[t_key] = build_void_pruned_g2_grid(compiled["g2_grid_packs"], m2_res["psi_full"])
            return pruned_grid_by_tau0[t_key]

        def _cal_full_mod3(m2_res: dict[str, Any], *, void_prune: bool = True) -> tuple[dict, dict]:
            grid_use = _get_pruned_grid(m2_res) if void_prune else compiled["g2_grid_packs"]
            return calibrate_auto_only_standalone(
                grid_use,
                attach_source_val_preds(src_sup, sources, m2_res["va_lg"], m2_res["va_at"]),
                sources, target,
            )

        dec_specs: dict[str, tuple[dict, dict, dict[str, Any], bool]] = {}
        ctrl_grid = _get_pruned_grid(m2_ctrl)
        (tpk_ctrl, cal_ctrl), (tpk_ctrl_g1, cal_ctrl_g1) = _calibrate_auto_and_g1_together(
            ctrl_grid,
            attach_source_val_preds(src_sup, sources, m2_ctrl["va_lg"], m2_ctrl["va_at"]),
            sources, target,
        )
        dec_specs["Ctrl_V3_Full"] = (tpk_ctrl, cal_ctrl, m2_ctrl, True)
        dec_specs["Abl4c_Mod3_NoG2Search"] = (tpk_ctrl_g1, cal_ctrl_g1, m2_ctrl, True)

        tpk, cal = _cal_full_mod3(m2_nc8)
        dec_specs["Abl1_NoComp8"] = (tpk, cal, m2_nc8, True)

        tpk, cal = _cal_full_mod3(m2_geo_only)
        dec_specs["Abl2a_SingleDense_SyncGeoOnly"] = (tpk, cal, m2_geo_only, True)

        tpk, cal = _cal_full_mod3(m2_ref_only)
        dec_specs["Abl2b_SingleDense_SyncRefOnly"] = (tpk, cal, m2_ref_only, True)

        tpk, cal = _cal_full_mod3(m2_single_xgb, void_prune=False)
        dec_specs["Abl2c_NoSparseBranch_SingleXGB"] = (tpk, cal, m2_single_xgb, True)

        if float(m2_ctrl["alpha_prop"]) == 0.0:
            dec_specs["Abl3_NoBlockDiffusion"] = (tpk_ctrl, cal_ctrl, m2_nodiff, True)
        else:
            tpk, cal = _cal_full_mod3(m2_nodiff)
            dec_specs["Abl3_NoBlockDiffusion"] = (tpk, cal, m2_nodiff, True)

        src_all_unpruned = all(
            ctrl_grid[w][ch][sd].get("_unpruned", False)
            for w in ctrl_grid for ch in (0, 1) for sd in sources
        )
        if src_all_unpruned:
            w_sel_ctrl = (float(cal_ctrl["selected_pubref_weights"][0]), float(cal_ctrl["selected_pubref_weights"][1]))
            ch_idx_ctrl = 1 if cal_ctrl["chosen_policy_channel"] == "hard" else 0
            tpk_noprune = compiled["g2_grid_packs"][w_sel_ctrl][ch_idx_ctrl][target]
            dec_specs["Abl4a_NoVoidRefPrune"] = (tpk_noprune, cal_ctrl, m2_ctrl, True)
        else:
            tpk, cal = _cal_full_mod3(m2_ctrl, void_prune=False)
            dec_specs["Abl4a_NoVoidRefPrune"] = (tpk, cal, m2_ctrl, True)

        tpk_z, cal_z = calibrate_mod3_no_neighbor_vote(
            packs_h,
            attach_source_val_preds(src_sup, sources, m2_ctrl["va_lg"], {sd: None for sd in sources}),
            sources, target,
        )
        dec_specs["Abl4b_Mod3_NoNeighborVote"] = (tpk_z, cal_z, m2_ctrl, False)

        lean_grid = _get_pruned_grid(m2_lean)
        (tpk_lean, cal_lean), (tpk_lean_g1, cal_lean_g1) = _calibrate_auto_and_g1_together(
            lean_grid,
            attach_source_val_preds(src_sup, sources, m2_lean["va_lg"], m2_lean["va_at"]),
            sources, target,
        )
        dec_specs["Abl5_PrunedLean_2Branch"] = (tpk_lean, cal_lean, m2_lean, True)
        dec_specs["Abl5b_PrunedLean_2Branch_NoG2"] = (tpk_lean_g1, cal_lean_g1, m2_lean, True)

        # Exit `fit_source` BEFORE decoding held-out target
        set_guard_stage("infer_target", target, None, allow_supervision=False, active_view=view_id)

        preds_by_arm: dict[str, list[list[str]]] = {}
        audits_by_arm: dict[str, dict[str, Any]] = {}
        cal_slim_by_arm: dict[str, dict[str, Any]] = {}

        for arm_k in STUDY_ARMS:
            tpk_a, cal_a, m2_a, use_at = dec_specs[arm_k]
            pr_a, aud_a = decode_target_unified(
                tpk_a,
                cal_a,
                tgt_queries,
                m2_a["tgt_lg"],
                m2_a["tgt_at"] if use_at else None,
                ablation_regime=None,
                arm_label=arm_k,
                orig_manifest=orig_man,
            )
            assert aud_a["policy_violations"] == 0 and aud_a["empty_predictions"] == 0
            preds_by_arm[arm_k] = pr_a
            audits_by_arm[arm_k] = aud_a
            cal_slim_by_arm[arm_k] = serialize_cal_slim(cal_a)

        fold_audits[target] = {
            "sources": sources,
            "n_target_queries": int(len(tgt_queries)),
            "ctrl_selected_tau0": m2_ctrl["tau0"],
            "ctrl_selected_beta_geo": m2_ctrl["beta_geo"],
            "ctrl_selected_alpha_prop": m2_ctrl["alpha_prop"],
            "nc8_selected_tau0": m2_nc8["tau0"],
            "nc8_selected_beta_geo": m2_nc8["beta_geo"],
            "nc8_selected_alpha_prop": m2_nc8["alpha_prop"],
            "lean_selected_tau0": m2_lean["tau0"],
            "mean_psi_tgt": round(float(np.mean(m2_ctrl["psi_tgt"])), 4),
            "arm_audits": audits_by_arm,
            "calibrated_decoders": cal_slim_by_arm,
            "elapsed_sec": round(time.monotonic() - ft0, 2),
        }

        fold_rows: list[dict[str, Any]] = []
        for ri, q in enumerate(tgt_queries):
            q = int(q)
            rr = pk_tgt_h["rule_records"][q]
            fold_rows.append({
                "district": target,
                "q": q,
                "query_index": q,
                "site_id": str(pk_tgt_h["site_ids"][q]),
                "group": str(pk_tgt_h["groups"][q]),
                "rule_known": bool(rr["rule_known"] and rr["rule_school_ids"]),
                "psi_v3": round(float(m2_ctrl["psi_tgt"][ri]), 6),
                "predictions": {ak: preds_by_arm[ak][ri] for ak in STUDY_ARMS},
            })

        write_stage1_json(
            f_ckpt,
            {"arms": list(STUDY_ARMS), "fold_audit": fold_audits[target], "rows": fold_rows},
            STAGE1_OUT,
        )
        all_rows_out.extend(fold_rows)

        print(
            f"  [{view_id} -> {target}] n={len(tgt_queries)} | "
            f"ctrl(tau0={m2_ctrl['tau0']}, beta={m2_ctrl['beta_geo']}, prop={m2_ctrl['alpha_prop']}) | "
            f"lean(tau0={m2_lean['tau0']}) | ({fold_audits[target]['elapsed_sec']}s)",
            flush=True,
        )
        del res_sync_ref, res_sync_ref_nc8, res_sync_geo, res_sync_geo_nc8, res_af_geo, res_af_geo_nc8, dec_specs
        gc.collect()

    out_doc = {
        "schema": "v3_redundancy_audit_stage1_v1",
        "view_id": view_id,
        "city_key": city_key,
        "seeds": seeds,
        "arms": list(STUDY_ARMS),
        "n_rows": len(all_rows_out),
        "fold_audits": fold_audits,
        "rows": all_rows_out,
    }
    write_stage1_json(pred_path, out_doc, STAGE1_OUT)
    del compiled, bundles_by_d
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "view_id": view_id,
        "pred_file": pred_path.relative_to(STAGE1_OUT).as_posix(),
        "pred_sha256": sha256_file(pred_path),
        "n_rows": len(all_rows_out),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    t0 = time.monotonic()
    reg = load_registry()
    set_guard_stage("public_inputs", None, None, allow_supervision=False, active_view="catalog")
    catalogs = load_public_catalogs_and_raw(REPO_ROOT)

    view_summaries = [run_view(v, reg, catalogs) for v in reg["views"]]

    set_guard_stage("seal", None, None, allow_supervision=False, active_view="seal")
    opened_doc = {
        "schema": "v3_redundancy_opened_files_audit_v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "opened_files_count": len(_GUARD_STATE["opened_files"]),
        "opened_files": sorted(_GUARD_STATE["opened_files"]),
    }
    audit_path = STAGE1_OUT / "opened_files_audit.json"
    write_stage1_json(audit_path, opened_doc, STAGE1_OUT)

    seal_doc = {
        "schema": "v3_redundancy_stage1_seal_v1",
        "created_utc": opened_doc["created_utc"],
        "script_sha256": sha256_file(Path(__file__)),
        "opened_files_audit_sha256": sha256_file(audit_path),
        "arms": list(STUDY_ARMS),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "views": view_summaries,
    }
    write_stage1_json(STAGE1_OUT / "seal_stage1.json", seal_doc, STAGE1_OUT)
    print(f"\n[DONE] Sealed V3 Redundancy Audit Stage-1 in {seal_doc['elapsed_sec']}s -> {STAGE1_OUT}", flush=True)


if __name__ == "__main__":
    main()
