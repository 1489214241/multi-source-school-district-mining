"""Unified End-to-End Three-Module Pipeline (`pipeline.py`).

Provides:
1. `PACEZoneScorer`: Streamlined `PACE-Zone` 3-seed synchronized school-censoring + rival competition
   `XGBoost` scorer on `DistrictEvidenceIR` with deterministic `.ubj` checkpoint persistence.
2. `PolicySpatialPipeline`: Unified Module-01 -> Module-02 -> Module-03 pipeline defaulting to
   `PACEZoneScorer` + `ConstrainedExpectedJaccardDecoder` (and compatible with `SetTabMScorer`).
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import xgboost as xgb

from .audit_guard import sha256_file
from .compiler import PolicySpatialCompiler
from .decoder import ConstrainedExpectedJaccardDecoder
from .schemas import DistrictEvidenceIR, ScorerOutput, SetDecisionResult, sigmoid_np
from .set_tabm import SetTabMScorer


def _compute_ir_comp_features(x_pair: np.ndarray, *, mask_refs: bool = False) -> np.ndarray:
    """Build candidate-vs-rival leave-one-out competition features on `(N, S, D)` `pair_features`."""
    x = np.asarray(x_pair, dtype=np.float32).copy()
    if mask_refs and x.shape[-1] >= 10:
        x[:, :, 7:10] = 0.0

    n_q, n_s, _ = x.shape
    camp_prox = x[:, :, 0]
    sdf_fine = x[:, :, 4] if x.shape[-1] > 4 else np.zeros_like(camp_prox)
    bar_pen = x[:, :, 6] if x.shape[-1] > 6 else np.zeros_like(camp_prox)
    ok_votes = x[:, :, 7] if x.shape[-1] > 7 else np.zeros_like(camp_prox)
    inc_m = x[:, :, 10] if x.shape[-1] > 10 else np.zeros_like(camp_prox)
    exc_m = x[:, :, 11] if x.shape[-1] > 11 else np.zeros_like(camp_prox)

    strength = (
        1.20 * camp_prox
        + 0.70 * sdf_fine
        - 0.85 * bar_pen
        + (0.0 if mask_refs else 1.35 * ok_votes)
        + 2.00 * inc_m
        - 3.50 * exc_m
    ).astype(np.float32)

    if n_s <= 1:
        loo_max = np.zeros_like(strength)
        loo_sec = np.zeros_like(strength)
    else:
        neg_inf = np.float32(-1e6)
        elig_strength = np.where(exc_m > 0.5, neg_inf, strength)
        order = np.argsort(-elig_strength, axis=1)
        idx_r = np.arange(n_q)[:, None]
        top1_idx = order[:, 0:1]
        top1_val = elig_strength[idx_r, top1_idx]
        top2_val = elig_strength[idx_r, order[:, 1:2]]
        top3_val = elig_strength[idx_r, order[:, min(2, n_s - 1) : min(2, n_s - 1) + 1]]
        is_top1 = np.arange(n_s)[None, :] == top1_idx
        loo_max = np.where(is_top1, top2_val, top1_val)
        loo_sec = np.where(is_top1, top3_val, top2_val)
        loo_max = np.where(loo_max <= -1e5, 0.0, loo_max)
        loo_sec = np.where(loo_sec <= -1e5, 0.0, loo_sec)

    margin1 = np.clip(strength - loo_max, -6.0, 6.0)
    margin2 = np.clip(strength - loo_sec, -6.0, 6.0)
    exp_s = np.exp(np.clip(strength - np.max(strength, axis=1, keepdims=True), -20.0, 0.0))
    exp_s = np.where(exc_m > 0.5, 0.0, exp_s)
    prob_share = exp_s / np.maximum(exp_s.sum(axis=1, keepdims=True), 1e-6)
    comp4 = np.stack([strength, margin1, margin2, prob_share.astype(np.float32)], axis=-1)
    return np.concatenate([x, comp4], axis=-1).astype(np.float32)


def _censor_ir_schools_sync(x_pair: np.ndarray, drop_mask_s: np.ndarray) -> np.ndarray:
    """Apply synchronized school-level reference dropout `drop_mask_s` to `pair_features`."""
    out = np.asarray(x_pair, dtype=np.float32).copy()
    if out.shape[-1] >= 10 and np.any(drop_mask_s):
        out[:, drop_mask_s, 7] = 0.0
        out[:, drop_mask_s, 9] = 0.0
        ok_c = out[:, :, 7]
        out[:, :, 8] = ok_c - ok_c.max(axis=1, keepdims=True)
    return out


def _compute_ir_psi_qs(
    d: DistrictEvidenceIR,
    tau0: float = 0.15,
    tau_s: float = 0.0,
    *,
    lg_af: np.ndarray | None = None,
    temp: float = 0.50,
) -> np.ndarray:
    """Compute `(q, s)` anchor-coverage gate from unnormalized cross-group distance kernel & `w_af` softmax projection."""
    n_q, n_s = len(d.site_ids), len(d.school_ids)
    if len(d.ref_coords) == 0:
        return np.zeros((n_q, n_s), dtype=np.float32)

    q_xy = np.asarray(d.coords, dtype=np.float64)
    r_xy = np.asarray(d.ref_coords, dtype=np.float64)
    d_qu = np.linalg.norm(q_xy[:, None, :] - r_xy[None, :, :], axis=-1)
    q_grp = np.asarray([str(g) for g in d.groups], dtype=object)
    r_grp = np.asarray([str(g) for g in d.ref_groups], dtype=object)
    r_w = np.asarray(d.ref_weights, dtype=np.float64) if len(d.ref_weights) == len(r_xy) else np.ones(len(r_xy), dtype=np.float64)
    elig_qr = (q_grp[:, None] != r_grp[None, :]) & (r_w[None, :] > 1e-8)
    d_elig = np.where(elig_qr, d_qu, np.inf)

    k_top = min(16, len(r_xy))
    ord_r = np.argsort(d_elig, axis=1, kind="stable")[:, :k_top]
    s16 = np.take_along_axis(d_elig, ord_r, axis=1)
    w16 = r_w[ord_r]
    w_reach = np.where(
        s16 <= 3200.0,
        w16 * np.exp(-s16 / 1050.0) * np.exp(-np.square(np.maximum(0.0, s16 - 1350.0) / 550.0)),
        0.0,
    )
    m_reach = w_reach.sum(axis=1)
    psi_q = 1.0 - np.exp(-np.power(np.maximum(m_reach, 0.0) / max(tau0, 1e-4), 1.35))

    if tau_s <= 1e-6:
        return np.clip(np.broadcast_to(psi_q[:, None], (n_q, n_s)), 0.0, 1.0).astype(np.float32)

    n_anc_s = np.maximum(0.0, d.ref_labels.sum(axis=0).astype(np.float64))
    phi_s = (1.0 - np.exp(-n_anc_s / tau_s))[None, :]
    psi_qs = psi_q[:, None] * phi_s
    if lg_af is None:
        return np.clip(psi_qs, 0.0, 1.0).astype(np.float32)

    exc_m = (d.pair_features[:, :, 11] > 0.5) if d.pair_features.shape[-1] > 11 else np.zeros((n_q, n_s), dtype=bool)
    elig_s = ~exc_m
    elig_s = np.where(elig_s.any(axis=1, keepdims=True), elig_s, True)
    z = np.where(elig_s, lg_af.astype(np.float64) / max(float(temp), 1e-3), -1e9)
    mx = np.max(z, axis=1, keepdims=True)
    ex = np.where(elig_s, np.exp(np.clip(z - mx, -40.0, 0.0)), 0.0)
    w_af = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    psi_cand = np.clip((w_af * psi_qs).sum(axis=1, keepdims=True), 0.0, 1.0)
    return np.broadcast_to(psi_cand, (n_q, n_s)).astype(np.float32)


class PACEZoneScorer:
    """`PACE-Zone` 3-seed synchronized-censoring + anchor-free `XGBoost` scorer on `DistrictEvidenceIR`."""

    name = "PACEZone_XGB"

    def __init__(
        self,
        seeds: Sequence[int] = (2026112201, 2026112202, 2026112203),
        num_boost_round: int = 160,
        max_depth: int = 5,
        learning_rate: float = 0.06,
        censor_prob: float = 0.30,
        pos_weight: float = 4.5,
        nthread: int = 8,
    ) -> None:
        self.seeds = [int(s) for s in seeds]
        self.num_boost_round = int(num_boost_round)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.censor_prob = float(censor_prob)
        self.pos_weight = float(pos_weight)
        self.nthread = int(nthread)
        self.tau0: float = 0.15
        self.tau_s: float = 0.0
        self._sync_boosters: list[xgb.Booster] = []
        self._af_boosters: list[xgb.Booster] = []
        self._d_feat: int = 0
        self.val_indices_: list[np.ndarray] = []
        self.val_outputs_: list[ScorerOutput] = []

    @staticmethod
    def _split_tr_va_by_group(d: DistrictEvidenceIR) -> tuple[np.ndarray, np.ndarray]:
        by_g: dict[str, list[int]] = collections.defaultdict(list)
        for qi, g in enumerate(d.groups):
            by_g[str(g)].append(qi)
        g_keys = sorted(by_g.keys())
        if len(g_keys) < 5:
            all_idx = np.arange(len(d.site_ids), dtype=int)
            return all_idx, all_idx
        va_set = {g_keys[i] for i in range(0, len(g_keys), 5)}
        tr_idx = np.array([q for g in g_keys if g not in va_set for q in by_g[g]], dtype=int)
        va_idx = np.array([q for g in g_keys if g in va_set for q in by_g[g]], dtype=int)
        return tr_idx, va_idx

    def _predict_branch(self, boosters: Sequence[xgb.Booster], x_3d: np.ndarray) -> np.ndarray:
        n_q, n_s, d_f = x_3d.shape
        dmat = xgb.DMatrix(x_3d.reshape(n_q * n_s, d_f), nthread=self.nthread)
        shift = float(math.log(max(self.pos_weight, 1e-6)))
        preds = [
            bst.predict(dmat, output_margin=True).reshape(n_q, n_s).astype(np.float64) - shift
            for bst in boosters
        ]
        return np.mean(preds, axis=0).astype(np.float32)

    def fit(self, source_districts: Sequence[DistrictEvidenceIR]) -> "PACEZoneScorer":
        splits = []
        for d in source_districts:
            assert d.labels is not None, f"Source district {d.district_id} missing supervision labels!"
            splits.append(self._split_tr_va_by_group(d))

        self._d_feat = int(source_districts[0].pair_features.shape[-1]) + 4
        self._sync_boosters = []
        self._af_boosters = []

        params_base = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "max_depth": self.max_depth,
            "eta": self.learning_rate,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 2.0,
            "lambda": 1.5,
            "nthread": self.nthread,
            "verbosity": 0,
        }

        for seed in self.seeds:
            rng = np.random.default_rng(seed + 707)
            x_sync_tr, y_sync_tr, w_sync_tr = [], [], []
            x_sync_va, y_sync_va, w_sync_va = [], [], []
            x_af_tr, y_af_tr, w_af_tr = [], [], []
            x_af_va, y_af_va, w_af_va = [], [], []

            for d, (tr_idx, va_idx) in zip(source_districts, splits):
                assert d.labels is not None
                n_s = len(d.school_ids)
                pf_tr = d.pair_features[tr_idx]
                yb_tr = (d.labels[tr_idx] > 0.5).astype(np.float32)

                # Clean uncensored view + 100% synchronized school-censored view
                xc_clean = _compute_ir_comp_features(pf_tr, mask_refs=False)
                drop_mask_s = rng.random(n_s) < self.censor_prob
                pf_cens = _censor_ir_schools_sync(pf_tr, drop_mask_s)
                xc_cens = _compute_ir_comp_features(pf_cens, mask_refs=False)

                w_clean = np.where(yb_tr > 0.5, self.pos_weight, 1.0).astype(np.float32)
                w_cens = (0.65 * w_clean).astype(np.float32)
                x_sync_tr.append(xc_clean.reshape(-1, self._d_feat))
                x_sync_tr.append(xc_cens.reshape(-1, self._d_feat))
                y_sync_tr.append(yb_tr.reshape(-1))
                y_sync_tr.append(yb_tr.reshape(-1))
                w_sync_tr.append(w_clean.reshape(-1))
                w_sync_tr.append(w_cens.reshape(-1))

                xaf_tr = _compute_ir_comp_features(pf_tr, mask_refs=True)
                x_af_tr.append(xaf_tr.reshape(-1, self._d_feat))
                y_af_tr.append(yb_tr.reshape(-1))
                w_af_tr.append(w_clean.reshape(-1))

                pf_va = d.pair_features[va_idx]
                yb_va = (d.labels[va_idx] > 0.5).astype(np.float32)
                w_va = np.where(yb_va > 0.5, self.pos_weight, 1.0).astype(np.float32)
                x_sync_va.append(_compute_ir_comp_features(pf_va, mask_refs=False).reshape(-1, self._d_feat))
                y_sync_va.append(yb_va.reshape(-1))
                w_sync_va.append(w_va.reshape(-1))
                x_af_va.append(_compute_ir_comp_features(pf_va, mask_refs=True).reshape(-1, self._d_feat))
                y_af_va.append(yb_va.reshape(-1))
                w_af_va.append(w_va.reshape(-1))

            p_seed = {**params_base, "seed": int(seed % (2**31 - 1))}
            dtr_s = xgb.DMatrix(
                np.concatenate(x_sync_tr, axis=0),
                label=np.concatenate(y_sync_tr, axis=0),
                weight=np.concatenate(w_sync_tr, axis=0),
                nthread=self.nthread,
            )
            dva_s = xgb.DMatrix(
                np.concatenate(x_sync_va, axis=0),
                label=np.concatenate(y_sync_va, axis=0),
                weight=np.concatenate(w_sync_va, axis=0),
                nthread=self.nthread,
            )
            bst_s = xgb.train(
                p_seed,
                dtr_s,
                num_boost_round=self.num_boost_round,
                evals=[(dva_s, "va")],
                early_stopping_rounds=25,
                verbose_eval=False,
            )
            self._sync_boosters.append(bst_s)

            dtr_af = xgb.DMatrix(
                np.concatenate(x_af_tr, axis=0),
                label=np.concatenate(y_af_tr, axis=0),
                weight=np.concatenate(w_af_tr, axis=0),
                nthread=self.nthread,
            )
            dva_af = xgb.DMatrix(
                np.concatenate(x_af_va, axis=0),
                label=np.concatenate(y_af_va, axis=0),
                weight=np.concatenate(w_af_va, axis=0),
                nthread=self.nthread,
            )
            bst_af = xgb.train(
                p_seed,
                dtr_af,
                num_boost_round=self.num_boost_round,
                evals=[(dva_af, "va")],
                early_stopping_rounds=25,
                verbose_eval=False,
            )
            self._af_boosters.append(bst_af)

        # Calibrate `(tau0, tau_s)` on held-out source validation splits (`w_af`-projected gating)
        va_sync_lgs, va_af_lgs = [], []
        for d, (_, va_idx) in zip(source_districts, splits):
            pf_all = d.pair_features
            va_sync_lgs.append(self._predict_branch(self._sync_boosters, _compute_ir_comp_features(pf_all, mask_refs=False)))
            va_af_lgs.append(self._predict_branch(self._af_boosters, _compute_ir_comp_features(pf_all, mask_refs=True)))

        best_gate = (0.15, 0.0)
        best_j = -1.0
        for tau0_c in (0.08, 0.15, 0.30):
            for tau_s_c in (0.0, 0.80, 2.00):
                j_vals = []
                for d, (_, va_idx), lg_s, lg_af in zip(source_districts, splits, va_sync_lgs, va_af_lgs):
                    assert d.labels is not None
                    psi_qs = _compute_ir_psi_qs(d, tau0=tau0_c, tau_s=tau_s_c, lg_af=lg_af)
                    lg_f = psi_qs * lg_s + (1.0 - psi_qs) * lg_af
                    pr_va = sigmoid_np(lg_f[va_idx])
                    for ri, q in enumerate(va_idx):
                        ys = set(np.flatnonzero(d.labels[int(q)] > 0.5).tolist())
                        if not ys:
                            continue
                        exc = set(d.feasible_spaces[int(q)].exclude)
                        avail = [s for s in range(len(d.school_ids)) if s not in exc]
                        if not avail:
                            continue
                        picked = {s for s in avail if float(pr_va[ri, s]) >= 0.45} or {max(avail, key=lambda s: float(pr_va[ri, s]))}
                        j_vals.append(len(picked & ys) / len(picked | ys))
                mj = float(np.mean(j_vals)) if j_vals else 0.0
                if mj > best_j + 1e-6:
                    best_j = mj
                    best_gate = (tau0_c, tau_s_c)
        self.tau0, self.tau_s = best_gate

        self.val_indices_ = [va_idx for _, va_idx in splits]
        self.val_outputs_ = []
        for d, lg_s, lg_af in zip(source_districts, va_sync_lgs, va_af_lgs):
            psi_qs = _compute_ir_psi_qs(d, tau0=self.tau0, tau_s=self.tau_s, lg_af=lg_af)
            lg_f = (psi_qs * lg_s + (1.0 - psi_qs) * lg_af).astype(np.float32)
            self.val_outputs_.append(ScorerOutput(logits=lg_f, probs=sigmoid_np(lg_f), scorer_name=self.name))
        return self

    def predict(self, target_district: DistrictEvidenceIR) -> ScorerOutput:
        assert self._sync_boosters and self._af_boosters, "Call fit() or load() before predict()!"
        pf = target_district.pair_features
        lg_s = self._predict_branch(self._sync_boosters, _compute_ir_comp_features(pf, mask_refs=False))
        lg_af = self._predict_branch(self._af_boosters, _compute_ir_comp_features(pf, mask_refs=True))
        psi_qs = _compute_ir_psi_qs(target_district, tau0=self.tau0, tau_s=self.tau_s, lg_af=lg_af)
        lg_fused = (psi_qs * lg_s + (1.0 - psi_qs) * lg_af).astype(np.float32)
        return ScorerOutput(logits=lg_fused, probs=sigmoid_np(lg_fused), scorer_name=self.name)

    def save(self, ckpt_dir: str | Path) -> dict[str, Any]:
        """Persist 3-seed `PACEZoneScorer` `.ubj` checkpoints + `fold_meta.json` with SHA-256 verification."""
        assert self._sync_boosters and self._af_boosters, "Call fit() before save()!"
        out_dir = Path(ckpt_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_shas: dict[str, str] = {}
        for seed, bst_s, bst_af in zip(self.seeds, self._sync_boosters, self._af_boosters):
            fn_s = f"pace_sync_seed{seed}.ubj"
            fn_af = f"pace_af_seed{seed}.ubj"
            cp_s = out_dir / fn_s
            cp_af = out_dir / fn_af
            bst_s.save_model(cp_s)
            bst_af.save_model(cp_af)
            ckpt_shas[fn_s] = sha256_file(cp_s)
            ckpt_shas[fn_af] = sha256_file(cp_af)
        meta = {
            "model": self.name,
            "seeds": list(self.seeds),
            "d_feat": self._d_feat,
            "pos_weight": self.pos_weight,
            "nthread": self.nthread,
            "tau0": self.tau0,
            "tau_s": self.tau_s,
            "ckpt_sha256": ckpt_shas,
        }
        (out_dir / "fold_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    def load(
        self,
        ckpt_dir: str | Path,
        *,
        verify_dual_reload: bool = True,
        probe_district: DistrictEvidenceIR | None = None,
    ) -> "PACEZoneScorer":
        """Reload `.ubj` boosters, verifying SHA-256 integrity and `max_reload_err == 0.0`."""
        in_dir = Path(ckpt_dir)
        meta = json.loads((in_dir / "fold_meta.json").read_text(encoding="utf-8"))
        self.seeds = [int(s) for s in meta["seeds"]]
        self._d_feat = int(meta["d_feat"])
        self.pos_weight = float(meta.get("pos_weight", self.pos_weight))
        self.nthread = int(meta.get("nthread", self.nthread))
        self.tau0 = float(meta.get("tau0", 0.15))
        self.tau_s = float(meta.get("tau_s", 0.80))
        self._sync_boosters = []
        self._af_boosters = []
        max_err = 0.0

        for seed in self.seeds:
            fn_s = f"pace_sync_seed{seed}.ubj"
            fn_af = f"pace_af_seed{seed}.ubj"
            cp_s = in_dir / fn_s
            cp_af = in_dir / fn_af
            assert sha256_file(cp_s) == meta["ckpt_sha256"][fn_s], f"Checkpoint SHA-256 mismatch on {cp_s}"
            assert sha256_file(cp_af) == meta["ckpt_sha256"][fn_af], f"Checkpoint SHA-256 mismatch on {cp_af}"
            b_s1 = xgb.Booster(params={"nthread": self.nthread})
            b_s1.load_model(cp_s)
            b_af1 = xgb.Booster(params={"nthread": self.nthread})
            b_af1.load_model(cp_af)
            if verify_dual_reload:
                b_s2 = xgb.Booster(params={"nthread": self.nthread})
                b_s2.load_model(cp_s)
                b_af2 = xgb.Booster(params={"nthread": self.nthread})
                b_af2.load_model(cp_af)
                if probe_district is not None:
                    xp_s = _compute_ir_comp_features(probe_district.pair_features, mask_refs=False).reshape(-1, self._d_feat)
                    xp_af = _compute_ir_comp_features(probe_district.pair_features, mask_refs=True).reshape(-1, self._d_feat)
                else:
                    xp_s = np.zeros((8, self._d_feat), dtype=np.float32)
                    xp_af = np.zeros((8, self._d_feat), dtype=np.float32)
                dm_s = xgb.DMatrix(xp_s, nthread=self.nthread)
                dm_af = xgb.DMatrix(xp_af, nthread=self.nthread)
                max_err = max(
                    max_err,
                    float(np.max(np.abs(b_s1.predict(dm_s, output_margin=True) - b_s2.predict(dm_s, output_margin=True)))),
                    float(np.max(np.abs(b_af1.predict(dm_af, output_margin=True) - b_af2.predict(dm_af, output_margin=True)))),
                )
            self._sync_boosters.append(b_s1)
            self._af_boosters.append(b_af1)
        assert max_err == 0.0, f"Dual-reload determinism check failed: max_err={max_err}"
        return self


class PolicySpatialPipeline:
    """Three-stage Policy-Spatial Compilation -> `PACE-Zone` / `Set-TabM` Scoring -> Expected-Jaccard Set Decoding."""

    def __init__(
        self,
        *,
        compiler: PolicySpatialCompiler | None = None,
        scorer: PACEZoneScorer | SetTabMScorer | Any | None = None,
        decoder: ConstrainedExpectedJaccardDecoder | None = None,
    ) -> None:
        self.compiler = compiler or PolicySpatialCompiler()
        self.scorer = scorer or PACEZoneScorer()
        self.decoder = decoder or ConstrainedExpectedJaccardDecoder()
        self._fitted = False

    def fit(self, source_districts: Sequence[DistrictEvidenceIR]) -> "PolicySpatialPipeline":
        assert len(source_districts) >= 1, "At least one source district is required!"
        self.scorer.fit(source_districts)
        val_indices = getattr(self.scorer, "val_indices_", None)
        val_outputs = getattr(self.scorer, "val_outputs_", None)
        if val_outputs is not None and val_indices is not None and len(val_outputs) == len(source_districts):
            self.decoder.calibrate(source_districts, val_outputs, val_indices=val_indices)
        else:
            src_outputs = [self.scorer.predict(d) for d in source_districts]
            self.decoder.calibrate(source_districts, src_outputs)
        self._fitted = True
        return self

    def predict(self, target_district: DistrictEvidenceIR) -> SetDecisionResult:
        assert self._fitted, "Call fit(source_districts) or load(ckpt_dir) before predict(target_district)!"
        assert target_district.labels is None, "Held-out target district must not expose ground-truth labels!"
        scores = self.scorer.predict(target_district)
        return self.decoder.decode(target_district, scores)

    def save(self, ckpt_dir: str | Path) -> dict[str, Any]:
        assert self._fitted, "Call fit(source_districts) before save(ckpt_dir)!"
        out_dir = Path(ckpt_dir)
        scorer_meta = self.scorer.save(out_dir)
        dec_meta = self.decoder.to_dict()
        (out_dir / "decoder_meta.json").write_text(json.dumps(dec_meta, indent=2) + "\n", encoding="utf-8")
        return {"scorer": scorer_meta, "decoder": dec_meta}

    def load(
        self,
        ckpt_dir: str | Path,
        *,
        verify_dual_reload: bool = True,
        probe_district: DistrictEvidenceIR | None = None,
    ) -> "PolicySpatialPipeline":
        in_dir = Path(ckpt_dir)
        fold_meta_p = in_dir / "fold_meta.json"
        if fold_meta_p.is_file():
            model_tag = json.loads(fold_meta_p.read_text(encoding="utf-8")).get("model")
            if model_tag == SetTabMScorer.name and not isinstance(self.scorer, SetTabMScorer):
                self.scorer = SetTabMScorer()
            elif model_tag == PACEZoneScorer.name and not isinstance(self.scorer, PACEZoneScorer):
                self.scorer = PACEZoneScorer()
        self.scorer.load(in_dir, verify_dual_reload=verify_dual_reload, probe_district=probe_district)
        dec_cfg = json.loads((in_dir / "decoder_meta.json").read_text(encoding="utf-8"))
        self.decoder.load_dict(dec_cfg)
        self._fitted = True
        return self
