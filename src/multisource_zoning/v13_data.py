"""Standardized Three-City V1.3 Benchmark Data & Supervision Loader (`v13_data.py`).

Loads the lossless compiled Module-01 district packs (`<district>_pack.pkl.gz`),
neural tensors (`<district>_neural.npz`), and fold-scoped 3-source supervision (`<district>.npz`)
strictly under `audit_guard.py` anti-leakage protection.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from .audit_guard import REPO_ROOT, read_json, set_guard_stage
from .policy_cnf import PolicyCNF
from .schemas import sigmoid_np

SHARED_G1_SENTINEL = "__SHARED_FROM_G1__"


def _restore_g2_pack(base_g1: dict[str, Any], delta: dict[str, Any], dom_obj: PolicyCNF | None) -> dict[str, Any]:
    out = dict(base_g1)
    for k, v in delta.items():
        if isinstance(v, tuple) and len(v) == 2 and v[0] == SHARED_G1_SENTINEL:
            out[k] = base_g1[v[1]]
        else:
            out[k] = v
    out["dom"] = dom_obj
    out.pop("_feas_cache", None)
    out.pop("_obs_tuple_cache", None)
    out.pop("_complete_single_refs", None)
    return out


def load_compiled_city_view(view_cfg: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    districts = [str(d) for d in view_cfg["districts"]]
    comp_dir = (REPO_ROOT / str(view_cfg["compiled_dir"])).resolve()
    sup_dir = (REPO_ROOT / str(view_cfg["source_supervision_dir"])).resolve()
    w_grid = [(float(w[0]), float(w[1])) for w in registry["pubref_weight_grid"]]

    cnf_path_rel = view_cfg.get("policy_cnf_path")
    domains: dict[str, PolicyCNF | None] = {d: None for d in districts}
    if cnf_path_rel:
        cnf_schools = read_json(REPO_ROOT / str(cnf_path_rel))
        domains = {d: PolicyCNF(cnf_schools[d]) for d in districts}

    u_hard_g1: dict[str, dict[str, Any]] = {}
    g2_grid_packs: dict[tuple[float, float], tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]] = {
        wk: ({}, {}) for wk in w_grid
    }
    neural_u: dict[str, dict[str, Any]] = {}

    for d in districts:
        with gzip.open(comp_dir / f"{d}_pack.pkl.gz", "rb") as f:
            bundle = pickle.load(f)

        dom_d = domains[d]
        same_ch = bool(bundle["same_channel"])
        hard_base = dict(bundle["u_hard_g1"])
        hard_base["dom"] = dom_d
        u_hard_g1[d] = hard_base

        soft_base = hard_base if same_ch else dict(bundle["u_soft_g1"])
        if not same_ch:
            soft_base["dom"] = dom_d

        for wk in w_grid:
            if same_ch:
                pk_w = _restore_g2_pack(hard_base, bundle["g2_hard_deltas"][wk], dom_d)
                g2_grid_packs[wk][0][d] = pk_w
                g2_grid_packs[wk][1][d] = pk_w
            else:
                g2_grid_packs[wk][0][d] = _restore_g2_pack(soft_base, bundle["g2_soft_deltas"][wk], dom_d)
                g2_grid_packs[wk][1][d] = _restore_g2_pack(hard_base, bundle["g2_hard_deltas"][wk], dom_d)

        with np.load(comp_dir / f"{d}_neural.npz", allow_pickle=False) as zn:
            nd: dict[str, Any] = {
                "px": zn["px"],
                "ax": zn["ax"],
                "valid": zn["valid"],
                "mem": zn["mem"],
                "gb": zn["gb"],
                "h_self": zn["h_self"],
                "z_pos": zn["z_pos"],
                "z_neg": zn["z_neg"],
                "ood_flags": zn["ood_flags"],
                "ax_zero_cols": zn["ax_zero_cols"].astype(int).tolist(),
                "h_zero_cols": zn["h_zero_cols"].astype(int).tolist(),
            }
            if "tok_Unit_mat" in zn.files:
                nd["tok_Unit_mat"] = zn["tok_Unit_mat"]
            if "ref_to_comp" in zn.files:
                nd["ref_to_comp"] = zn["ref_to_comp"]
            neural_u[d] = nd

    return {
        "view_id": str(view_cfg["view_id"]),
        "pack_family": str(view_cfg["pack_family"]),
        "districts": districts,
        "u_hard_g1": u_hard_g1,
        "g2_grid_packs": g2_grid_packs,
        "neural_u": neural_u,
        "sup_dir": sup_dir,
    }


def load_three_source_supervision(
    compiled: dict[str, Any],
    view_cfg: dict[str, Any],
    sources: list[str],
    target: str,
    *,
    fingerprint: bool = False,
) -> dict[str, dict[str, Any]]:
    assert target not in sources, "Held-out target district must never appear in sources!"
    sup_dir: Path = compiled["sup_dir"]
    set_guard_stage(
        "fit_source",
        target,
        sup_dir,
        allowed_sources=sources,
        allow_supervision=True,
        active_view=str(view_cfg["view_id"]),
    )

    out_sup: dict[str, dict[str, Any]] = {}
    for sd in sources:
        path = sup_dir / f"{sd}.npz"
        blob = path.read_bytes() if fingerprint else None
        with np.load(path if blob is None else io.BytesIO(blob), allow_pickle=False) as zs:
            scope_mask = zs["scope_mask"].astype(bool)
            has_scope_set = bool(zs["has_scope_set"].item())
            bnd_arr = zs["bnd_pairs"].astype(int)
            out_sup[sd] = {
                "tr_idx": zs["tr_idx"].astype(int),
                "va_idx": zs["va_idx"].astype(int),
                "labels": zs["labels"].astype(np.float32),
                "is_ref_group": zs["is_ref_group"].astype(bool),
                "rk_or_ref": zs["rk_or_ref"].astype(bool),
                "scope_mask": scope_mask,
                "scope_set": set(np.flatnonzero(scope_mask).tolist()) if has_scope_set else None,
                "bnd_pairs": [(int(a), int(b)) for a, b in bnd_arr],
            }
        if blob is not None:
            out_sup[sd]["source_sha256"] = hashlib.sha256(blob).hexdigest()
    return out_sup


def write_stage1_json(path: Path, obj: Any, allowed_root: Path) -> None:
    """Write JSON strictly inside `allowed_root` with deterministic formatting and NaN rejection."""
    path = Path(path).resolve()
    assert path.is_relative_to(Path(allowed_root).resolve()), f"Refusing write outside {allowed_root}: {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compute_marginal_confidences(
    tgt_pk: dict[str, Any],
    tgt_queries: np.ndarray,
    tgt_logits: np.ndarray,
    preds: list[list[str]],
) -> list[float]:
    """Compute mean marginal sigmoid confidence across predicted schools for selective risk-coverage."""
    probs = sigmoid_np(tgt_logits)
    by_s = {s: i for i, s in enumerate(tgt_pk["school_ids"])}
    out: list[float] = []
    for ri, q in enumerate(tgt_queries):
        q = int(q)
        rr = tgt_pk["rule_records"][q]
        if rr["rule_known"] and rr["rule_school_ids"]:
            out.append(1.0)
            continue
        p_row = probs[ri]
        pred_idx = [by_s[s] for s in preds[ri] if s in by_s]
        out.append(round(float(np.mean([p_row[i] for i in pred_idx])), 6) if pred_idx else 0.0)
    return out


def attach_source_val_preds(
    src_sup: dict[str, dict[str, Any]],
    sources: list[str],
    va_lg: dict[str, np.ndarray],
    va_at: dict[str, np.ndarray | None],
) -> dict[str, dict[str, Any]]:
    """Attach source validation `mean_lg` and `mean_at` arrays onto fold supervision dicts."""
    out: dict[str, dict[str, Any]] = {}
    for sd in sources:
        sc = dict(src_sup[sd])
        sc["mean_lg"] = va_lg[sd]
        sc["mean_at"] = va_at[sd]
        out[sd] = sc
    return out


def serialize_cal_slim(cal: dict[str, Any]) -> dict[str, Any]:
    """Serialize calibrated Module-03 decoder hyperparameters for Stage-1 fold audit logs."""
    out: dict[str, Any] = {}
    if "decoder_version" in cal:
        out["decoder_version"] = str(cal["decoder_version"])
    out.update({
        "declared_city_regime": cal.get("declared_city_regime"),
        "ablation_regime": cal.get("ablation_regime"),
        "chosen_policy_channel": str(cal["chosen_policy_channel"]),
        "selected_pubref_weights": list(cal.get("selected_pubref_weights", [0.75, 0.25])),
        "ref_k": int(cal["ref_k"]),
        "alpha_sp": float(cal["alpha_sp"]),
        "base_cfg": {k: float(v) for k, v in cal["base_cfg"].items()},
        "disc_cfg": list(cal["disc_cfg"]),
        "tau_rc": float(cal["tau_rc"]) if cal["tau_rc"] is not None else None,
        "comm_prior_weight": float(cal.get("comm_prior_weight", 0.0)),
        "source_val_metrics": {
            k: (round(float(v), 6) if isinstance(v, (int, float, np.floating)) and v is not None else v)
            for k, v in cal["source_val_metrics"].items()
        },
    })
    if "beam_b" in cal and cal["beam_b"] is not None:
        out["beam_b"] = int(cal["beam_b"])
    if "selected_l2_reg" in cal and cal["selected_l2_reg"] is not None:
        out["selected_l2_reg"] = float(cal["selected_l2_reg"])
    if "learned_weights" in cal and cal["learned_weights"] is not None:
        out["learned_weights"] = [float(x) for x in cal["learned_weights"]]
    if "learned_feature_names" in cal and cal["learned_feature_names"] is not None:
        out["learned_feature_names"] = [str(x) for x in cal["learned_feature_names"]]
    return out
