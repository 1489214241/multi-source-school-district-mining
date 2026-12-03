"""Module 02: Finalized Candidate-Set Competitive Deep Scorer (`set_tabm.py`).

Contains ONLY our finalized Module-02 scoring architecture (`Set-TabM`):
1. `SetTabMNet` + `train_or_reload_set_tabm_3seeds`:
   - 7D barrier-aware cross-group reference summaries (`agg7`)
   - 8D within-query leave-one-out rival margin & dominance features (`comp8`)
   - Zero-initialized LayerScale-gated fold-quantile piecewise linear embeddings (`GatedFoldQuantilePLE`)
   - Plausibility-masked Top-8 candidate-school arena self-attention (`TopKArenaSetAttention`)
   - `k = 8` rank-1 BatchEnsemble tabular submodels
   - Shift-invariant Non-Cannibalizing Multi-Positive `SoftCE` + spatial boundary margin loss
   - Supports BOTH instant deterministic reload verification from `checkpoints/` (`max_reload_err == 0.0`)
     AND full 3-seed retraining from scratch (`--mode retrain`).
2. `SetTabMScorer`:
   - Clean `DistrictEvidenceIR` wrapper for custom cities/districts via `PolicySpatialPipeline`.
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .audit_guard import sha256_file
from .schemas import DistrictEvidenceIR, ScorerOutput, close_set_indices, sigmoid_np

DEFAULT_W_POS_PRIOR: tuple[float, ...] = (
    0.550, 0.425, 0.325, 0.240, 0.300, 0.210, 0.320, 0.320, 0.275, 0.425,
)
DEFAULT_W_NEG_PRIOR: tuple[float, ...] = (
    0.450, 0.650, 0.415, 0.300, 0.195, 0.275, 0.350, 0.290, 0.200, 0.600,
)


class BatchEnsembleLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int, k: int = 8, is_first: bool = False) -> None:
        super().__init__()
        self.k = k
        self.linear = nn.Linear(d_in, d_out, bias=False)
        self.r = nn.Parameter(torch.ones(k, d_in))
        self.s = nn.Parameter(torch.ones(k, d_out))
        self.bias = nn.Parameter(torch.zeros(k, d_out))
        if is_first:
            with torch.no_grad():
                signs_r = torch.randint(0, 2, (k, d_in), dtype=torch.float32) * 2.0 - 1.0
                self.r.copy_(signs_r * torch.empty(k, d_in).normal_(1.0, 0.05))
                self.s.normal_(1.0, 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x * self.r) * self.s + self.bias


class GatedFoldQuantilePLE(nn.Module):
    def __init__(self, ple_lo: np.ndarray, ple_inv_w: np.ndarray, dim: int = 64, k_ens: int = 8, d_emb: int = 2) -> None:
        super().__init__()
        n_feat, n_bins = ple_lo.shape
        self.register_buffer("ple_lo", torch.as_tensor(ple_lo, dtype=torch.float32))
        self.register_buffer("ple_inv_w", torch.as_tensor(ple_inv_w, dtype=torch.float32))
        self.weight = nn.Parameter(torch.empty(n_feat, n_bins, d_emb))
        self.bias = nn.Parameter(torch.zeros(n_feat, d_emb))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(n_bins))
        self.proj = BatchEnsembleLinear(int(n_feat * d_emb), dim, k=k_ens, is_first=False)
        self.ple_gate = nn.Parameter(torch.zeros(k_ens, 1))

    def forward(self, x_ple: torch.Tensor) -> torch.Tensor:
        bins = ((x_ple.unsqueeze(-1) - self.ple_lo[None, None, :, :]) * self.ple_inv_w[None, None, :, :]).clamp(0.0, 1.0)
        emb = F.silu(torch.einsum("bsfm,fmd->bsfd", bins, self.weight) + self.bias[None, None, :, :]).flatten(start_dim=-2)
        emb_k = emb[:, :, None, :].expand(-1, -1, self.proj.k, -1)
        return torch.tanh(self.ple_gate)[None, None, :, :] * self.proj(emb_k)


class TopKArenaSetAttention(nn.Module):
    def __init__(self, dim: int = 64, k_ens: int = 8, n_heads: int = 4, k_arena: int = 8) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.k_ens = k_ens
        self.n_heads = n_heads
        self.d_head = dim // n_heads
        self.k_arena = k_arena

        self.norm = nn.LayerNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.rival_head_bias = nn.Parameter(torch.tensor([0.35, -0.35, 0.15, -0.15], dtype=torch.float32)[:n_heads])
        self.attn_drop = nn.Dropout(0.08)
        self.wo = BatchEnsembleLinear(dim, dim, k=k_ens, is_first=False)
        self.attn_gate = nn.Parameter(torch.zeros(k_ens, 1))

    def forward(self, h: torch.Tensor, plaus: torch.Tensor) -> torch.Tensor:
        b_sz, s_len, k_e, dim = h.shape
        ka = min(self.k_arena, s_len)

        top_v, top_idx = plaus.topk(ka, dim=1)
        arena_valid = top_v > -5e3
        arena_valid[:, 0] = True

        h_norm = self.norm(h)
        hq = h_norm.permute(0, 2, 1, 3).reshape(b_sz * k_e, s_len, dim)
        idx_exp = top_idx[:, None, :, None].expand(b_sz, k_e, ka, dim).reshape(b_sz * k_e, ka, dim)
        hkv = torch.gather(hq, dim=1, index=idx_exp)

        q = self.wq(hq).view(b_sz * k_e, s_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(hkv).view(b_sz * k_e, ka, self.n_heads, self.d_head).transpose(1, 2)
        v = self.wv(hkv).view(b_sz * k_e, ka, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        s_arange = torch.arange(s_len, device=h.device)[None, :, None]
        is_rival = (s_arange != top_idx[:, None, :]).to(h.dtype)
        rival_b = is_rival[:, None, :, :] * self.rival_head_bias[None, :, None, None]
        scores = scores + rival_b[:, None, :, :, :].expand(b_sz, k_e, self.n_heads, s_len, ka).reshape(
            b_sz * k_e, self.n_heads, s_len, ka
        )

        mask_ka = arena_valid[:, None, None, None, :].expand(b_sz, k_e, self.n_heads, s_len, ka).reshape(
            b_sz * k_e, self.n_heads, s_len, ka
        )
        scores = scores.masked_fill(~mask_ka, -1e9)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b_sz, k_e, s_len, dim).permute(0, 2, 1, 3)
        ctx_proj = self.wo(ctx)
        return h + torch.tanh(self.attn_gate)[None, None, :, :] * ctx_proj


def extract_agg7_and_attn_torch(
    t: dict[str, torch.Tensor],
    *,
    log_count_for_neural: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    px = t["px"]
    valid = t["valid"]
    val_f = valid.float()
    r = px.shape[1]
    mem_r = t["mem"][:r]

    gb_exp = t["gb"].exp()
    w_near = (px[:, :, 4].clamp_min(0.0) * gb_exp[None, :]) * val_f
    tot_w = w_near.sum(dim=1, keepdim=True).clamp_min(1e-8)
    ref_attn = torch.where(tot_w > 1e-7, w_near / tot_w, torch.zeros_like(w_near))

    w_sum_s = w_near @ mem_r
    cnt_s = val_f @ mem_r
    has_ref_b = cnt_s > 0.5

    agg0 = torch.log1p(w_sum_s.clamp_min(0.0))
    agg1 = w_sum_s / tot_w

    v_bsr = valid.unsqueeze(-1) & (mem_r.unsqueeze(0) > 0.5)
    agg2 = torch.where(v_bsr, px[:, :, 4:5].clamp_min(0.0), torch.zeros_like(px[:, :, 4:5])).amax(dim=1)
    min_d = torch.where(v_bsr, px[:, :, 0:1], torch.full_like(px[:, :, 0:1], 10.0)).amin(dim=1)
    agg3 = torch.where(has_ref_b, min_d, torch.full_like(min_d, 10.0))

    agg4 = torch.log1p(cnt_s.clamp_min(0.0)) if log_count_for_neural else cnt_s
    agg5 = has_ref_b.to(px.dtype)
    max_sh = agg1.max(dim=1, keepdim=True).values.clamp_min(1e-6)
    agg6 = agg1 / max_sh

    agg7 = torch.stack([agg0, agg1, agg2, agg3, agg4, agg5, agg6], dim=-1)
    return agg7, ref_attn


def compute_rival_competition_torch(
    h_self: torch.Tensor,
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    ood_flags: torch.Tensor,
    agg7: torch.Tensor,
    w_pos_ref: torch.Tensor,
    w_neg_ref: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b_sz, s_len, _ = z_pos.shape
    not_forb = h_self[:, :, -1] > 0.05
    not_carved = ood_flags[:, :, 3] < 0.85
    elig = not_forb & not_carved
    too_few = elig.sum(dim=1, keepdim=True) < 2
    elig = torch.where(too_few, torch.ones_like(elig), elig)

    v0 = torch.matmul(z_pos, w_pos_ref) - torch.matmul(z_neg, w_neg_ref)
    v1 = z_pos[:, :, 4] + 0.60 * z_pos[:, :, 5] - z_neg[:, :, 3] - 0.50 * z_neg[:, :, 4]
    v2 = z_pos[:, :, 0] + z_pos[:, :, 1] + 0.70 * z_pos[:, :, 2] + 0.50 * z_pos[:, :, 8] - z_neg[:, :, 9]
    v3 = z_pos[:, :, 3] + 0.50 * z_pos[:, :, 9] - z_neg[:, :, 6] - 0.80 * z_neg[:, :, 7]
    v4 = 0.60 * agg7[:, :, 1] + 0.40 * z_pos[:, :, 7] - 0.40 * z_neg[:, :, 8]
    v5 = agg7[:, :, 2] - 0.15 * agg7[:, :, 3]
    v_stack = torch.stack([v0, v1, v2, v3, v4, v5], dim=-1)

    if s_len >= 2:
        v_masked = torch.where(elig.unsqueeze(-1), v_stack, torch.full_like(v_stack, -1e4))
        top2_v, top2_i = v_masked.topk(2, dim=1)
        s_idx = torch.arange(s_len, device=z_pos.device)[None, :, None]
        is_top1 = s_idx == top2_i[:, 0:1, :]
        rival_best = torch.where(is_top1, top2_v[:, 1:2, :], top2_v[:, 0:1, :])
        rival_best = torch.where(rival_best < -5e3, torch.zeros_like(rival_best), rival_best)
        rival_gap = (v_stack - rival_best).clamp(-6.0, 6.0)
    else:
        rival_gap = torch.zeros_like(v_stack)

    plaus_raw = v0 + 1.40 * agg7[:, :, 1] + 0.70 * z_pos[:, :, 7]
    plaus = torch.where(elig, plaus_raw, torch.full_like(plaus_raw, -1e4))
    p_dom = torch.softmax(plaus, dim=-1) * elig.float()

    p_max = plaus.max(dim=1, keepdim=True).values
    n_eff = (torch.exp((plaus - p_max).clamp_min(-20.0)) * elig.float()).sum(dim=1, keepdim=True)
    log_n_comp = torch.log1p(n_eff).expand(b_sz, s_len)

    comp8 = torch.cat([rival_gap, p_dom.unsqueeze(-1), log_n_comp.unsqueeze(-1)], dim=-1)
    return comp8, plaus, elig


class SetTabMNet(nn.Module):
    """Finalized `Set-TabM` Candidate-Set Competitive Deep Network."""

    def __init__(
        self,
        d_self: int,
        stats: dict[str, np.ndarray],
        *,
        seed: int = 2026112201,
        dim: int = 64,
        k: int = 8,
    ) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.d_self = int(d_self)
        self.k = int(k)

        self.register_buffer("w_pos_ref", torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32))
        self.register_buffer("w_neg_ref", torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32))
        self.register_buffer("mean_full", torch.as_tensor(stats["mean_full"], dtype=torch.float32))
        self.register_buffer("std_full", torch.as_tensor(stats["std_full"], dtype=torch.float32))

        d_in = int(stats["mean_full"].shape[0])
        self.ple = GatedFoldQuantilePLE(stats["ple_lo"], stats["ple_inv_w"], dim=dim, k_ens=k, d_emb=2)
        self.set_attn = TopKArenaSetAttention(dim=dim, k_ens=k, n_heads=4, k_arena=8)

        self.l1 = BatchEnsembleLinear(d_in, dim, k=k, is_first=True)
        self.n1 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(0.10)
        self.l2 = BatchEnsembleLinear(dim, 32, k=k, is_first=False)
        self.n2 = nn.LayerNorm(32)
        self.head = BatchEnsembleLinear(32, 1, k=k, is_first=False)
        self.binary_bias = nn.Parameter(torch.full((k,), -2.25))

    def forward_features(
        self,
        full_raw: torch.Tensor,
        ple_raw: torch.Tensor,
        plaus: torch.Tensor,
    ) -> torch.Tensor:
        x_norm = ((full_raw - self.mean_full) / self.std_full).clamp(-6.0, 6.0)
        xk = x_norm[:, :, None, :].expand(-1, -1, self.k, -1)
        h = F.silu(self.n1(self.l1(xk) + self.ple(ple_raw)))
        h = self.set_attn(h, plaus)
        h = F.silu(self.n2(self.l2(self.drop(h))))
        return self.binary_bias[None, None, :] + self.head(h).squeeze(-1)

    def forward(
        self,
        t: dict[str, torch.Tensor],
        *,
        return_ref_attn: bool = False,
        return_per_head: bool = False,
    ):
        if "pre_agg7" in t:
            agg7 = t["pre_agg7"]
            ref_attn = t["pre_attn"]
            comp8 = t["pre_comp8"]
            plaus = t["pre_plaus"]
        else:
            agg7, ref_attn = extract_agg7_and_attn_torch(t, log_count_for_neural=True)
            comp8, plaus, _ = compute_rival_competition_torch(
                t["h_self"], t["z_pos"], t["z_neg"], t["ood_flags"], agg7, self.w_pos_ref, self.w_neg_ref
            )

        zp, zn, hs = t["z_pos"], t["z_neg"], t["h_self"]
        full_raw = torch.cat([hs, zp, zn, agg7, comp8], dim=-1)
        ple_raw = torch.cat([zp, zn, agg7, comp8, hs[:, :, -6:]], dim=-1)
        lg_k = self.forward_features(full_raw, ple_raw, plaus)

        if return_per_head:
            return lg_k, ref_attn
        mean_lg = lg_k.mean(dim=-1)
        if not return_ref_attn:
            gb_exp = t["gb"].exp()
            w_loc = (t["px"][:, :, 4].clamp_min(0.0) * gb_exp[None, :]) * t["valid"].float()
            return mean_lg, torch.log(w_loc.clamp_min(1e-30)).masked_fill(~t["valid"], -torch.inf)
        return mean_lg, ref_attn

    def regularization(self, reg: float = 0.003) -> torch.Tensor:
        dec_terms = [
            p.square().mean()
            for n, p in self.named_parameters()
            if not n.endswith((".r", ".s", "binary_bias", "attn_gate", "ple_gate", "rival_head_bias"))
        ]
        return reg * sum(dec_terms)


def build_gpu_task(
    neural_d: dict[str, Any],
    indices: np.ndarray,
    device: torch.device,
    *,
    labels: np.ndarray | None = None,
    scope_mask: np.ndarray | None = None,
    rk_or_ref_rows: np.ndarray | None = None,
) -> dict[str, Any]:
    idx = np.asarray(indices, dtype=int)
    px = neural_d["px"][idx].copy()
    ax = neural_d["ax"][idx].copy()
    valid = neural_d["valid"][idx].copy()
    h_self = neural_d["h_self"][idx].copy()
    z_pos = neural_d["z_pos"][idx].copy()
    z_neg = neural_d["z_neg"][idx].copy()
    ood_flags = neural_d["ood_flags"][idx].copy()

    if rk_or_ref_rows is not None:
        rk_sub = rk_or_ref_rows[idx]
        if rk_sub.any():
            z_pos[rk_sub, :, 0:2] = 0.0

    mem_t = torch.as_tensor(neural_d["mem"], dtype=torch.float32, device=device)
    r_len = px.shape[1]
    ref_sch = mem_t[:r_len].argmax(dim=1)

    ax_zmask = torch.zeros((1, 1, ax.shape[-1]), dtype=torch.bool, device=device)
    for col in neural_d["ax_zero_cols"]:
        if col < ax.shape[-1]:
            ax_zmask[0, 0, int(col)] = True
    h_zmask = torch.zeros((1, 1, h_self.shape[-1]), dtype=torch.bool, device=device)
    for col in neural_d["h_zero_cols"]:
        if col < h_self.shape[-1]:
            h_zmask[0, 0, int(col)] = True

    out: dict[str, Any] = {
        "n": len(idx),
        "px": torch.as_tensor(px, dtype=torch.float32, device=device),
        "ax": torch.as_tensor(ax, dtype=torch.float32, device=device),
        "valid": torch.as_tensor(valid, dtype=torch.bool, device=device),
        "mem": mem_t,
        "gb": torch.as_tensor(neural_d["gb"], dtype=torch.float32, device=device),
        "ref_sch": ref_sch,
        "h_self": torch.as_tensor(h_self, dtype=torch.float32, device=device),
        "z_pos": torch.as_tensor(z_pos, dtype=torch.float32, device=device),
        "z_neg": torch.as_tensor(z_neg, dtype=torch.float32, device=device),
        "ood_flags": torch.as_tensor(ood_flags, dtype=torch.float32, device=device),
        "ax_zero_mask": ax_zmask,
        "h_zero_mask": h_zmask,
        "scope_mask": (
            torch.as_tensor(scope_mask, dtype=torch.bool, device=device)
            if scope_mask is not None
            else torch.ones(ax.shape[1], dtype=torch.bool, device=device)
        ),
    }
    if labels is not None:
        out["labels"] = torch.as_tensor(labels[idx].astype(np.float32), dtype=torch.float32, device=device)
    return out


def slice_task_fast(
    task: dict[str, Any],
    batch_idx: np.ndarray,
    device: torch.device,
    *,
    censor_rng: np.random.Generator | None = None,
    censor_prob: float = 0.30,
) -> dict[str, Any]:
    if censor_rng is not None and censor_prob > 0.0 and censor_rng.random() < 0.55:
        ix = torch.as_tensor(batch_idx, dtype=torch.long, device=device)
        s_len = task["ax"].shape[1]
        drop_np = censor_rng.random(s_len) < censor_prob
        if drop_np.any():
            drop_s = torch.as_tensor(drop_np, dtype=torch.bool, device=device)
            valid = task["valid"][ix].masked_fill(drop_s[task["ref_sch"]][None, :], False)
            ax = task["ax"][ix].masked_fill(drop_s[None, :, None] & task["ax_zero_mask"], 0.0)
            h_self = task["h_self"][ix].masked_fill(drop_s[None, :, None] & task["h_zero_mask"], 0.0)
            out = {
                "px": task["px"][ix],
                "ax": ax,
                "valid": valid,
                "mem": task["mem"],
                "gb": task["gb"],
                "h_self": h_self,
                "z_pos": task["z_pos"][ix],
                "z_neg": task["z_neg"][ix],
                "ood_flags": task["ood_flags"][ix],
                "scope_mask": task["scope_mask"],
            }
            if "labels" in task:
                out["labels"] = task["labels"][ix]
            return out

    ix = torch.as_tensor(batch_idx, dtype=torch.long, device=device)
    out = {
        "px": task["px"][ix],
        "ax": task["ax"][ix],
        "valid": task["valid"][ix],
        "mem": task["mem"],
        "gb": task["gb"],
        "h_self": task["h_self"][ix],
        "z_pos": task["z_pos"][ix],
        "z_neg": task["z_neg"][ix],
        "ood_flags": task["ood_flags"][ix],
        "scope_mask": task["scope_mask"],
    }
    if "pre_agg7" in task:
        out["pre_agg7"] = task["pre_agg7"][ix]
        out["pre_attn"] = task["pre_attn"][ix]
        out["pre_comp8"] = task["pre_comp8"][ix]
        out["pre_plaus"] = task["pre_plaus"][ix]
    if "labels" in task:
        out["labels"] = task["labels"][ix]
    return out


@torch.no_grad()
def attach_precomputed_uncensored_feats(task: dict[str, Any], device: torch.device) -> dict[str, Any]:
    w_pos_t = torch.tensor(DEFAULT_W_POS_PRIOR, dtype=torch.float32, device=device)
    w_neg_t = torch.tensor(DEFAULT_W_NEG_PRIOR, dtype=torch.float32, device=device)
    agg_parts, at_parts, comp_parts, pl_parts = [], [], [], []
    for lo in range(0, task["n"], 128):
        b = slice_task_fast(task, np.arange(lo, min(lo + 128, task["n"])), device)
        ag, at = extract_agg7_and_attn_torch(b, log_count_for_neural=True)
        cp, pl, _ = compute_rival_competition_torch(
            b["h_self"], b["z_pos"], b["z_neg"], b["ood_flags"], ag, w_pos_t, w_neg_t
        )
        agg_parts.append(ag)
        at_parts.append(at)
        comp_parts.append(cp)
        pl_parts.append(pl)
    out = dict(task)
    out["pre_agg7"] = torch.cat(agg_parts, dim=0)
    out["pre_attn"] = torch.cat(at_parts, dim=0)
    out["pre_comp8"] = torch.cat(comp_parts, dim=0)
    out["pre_plaus"] = torch.cat(pl_parts, dim=0)
    return out


def _fit_quantile_edges(mat_np: np.ndarray, n_bins: int = 8) -> tuple[np.ndarray, np.ndarray]:
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(mat_np, qs, axis=0).T.astype(np.float32)
    lo, hi = edges[:, :-1].copy(), edges[:, 1:].copy()
    widths = hi - lo
    inv_w = np.where(widths > 1e-4, 1.0 / np.maximum(widths, 1e-4), 0.0).astype(np.float32)
    for j in range(lo.shape[0]):
        if np.all(inv_w[j] == 0.0):
            u_ed = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
            lo[j] = u_ed[:-1]
            inv_w[j] = 1.0 / (u_ed[1:] - u_ed[:-1])
    return lo, inv_w


def fit_fold_norm_and_ple_bins(
    tr_tasks: dict[str, dict[str, Any]],
    sources: list[str],
    n_bins: int = 8,
) -> dict[str, np.ndarray]:
    all_full, all_ple = [], []
    for sd in sources:
        tk = tr_tasks[sd]
        sm = tk["scope_mask"]
        with torch.no_grad():
            agg7, comp8 = tk["pre_agg7"], tk["pre_comp8"]
            hs, zp, zn = tk["h_self"], tk["z_pos"], tk["z_neg"]
            full_x = torch.cat([hs, zp, zn, agg7, comp8], dim=-1)
            ple_x = torch.cat([zp, zn, agg7, comp8, hs[:, :, -6:]], dim=-1)
            all_full.append(full_x[:, sm, :].reshape(-1, full_x.shape[-1]).detach().cpu().numpy())
            all_ple.append(ple_x[:, sm, :].reshape(-1, ple_x.shape[-1]).detach().cpu().numpy())

    cat_full = np.concatenate(all_full, axis=0).astype(np.float64)
    cat_ple = np.concatenate(all_ple, axis=0).astype(np.float64)
    mean_full = cat_full.mean(axis=0).astype(np.float32)
    std_full = np.maximum(cat_full.std(axis=0), 1e-3).astype(np.float32)
    ple_lo, ple_inv_w = _fit_quantile_edges(cat_ple, n_bins=n_bins)
    return {
        "mean_full": mean_full,
        "std_full": std_full,
        "ple_lo": ple_lo,
        "ple_inv_w": ple_inv_w,
    }


def calibrated_non_cannibalizing_set_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    scope_mask: torch.Tensor,
    *,
    w_soft_ce: float = 0.22,
) -> torch.Tensor:
    lg = logits[:, scope_mask]
    yb = labels[:, scope_mask]
    bce = F.binary_cross_entropy_with_logits(lg, yb, reduction="none").sum(dim=1).mean() / 4.5

    pos_mask = yb > 0.5
    pos_sum = yb.sum(dim=1, keepdim=True)
    has_pos_f = (pos_sum.squeeze(1) > 0.5).to(lg.dtype)
    neg_only = lg.masked_fill(pos_mask, -1e9)
    lse_neg = torch.logsumexp(neg_only, dim=-1, keepdim=True)
    denom_s = torch.logaddexp(lg, lse_neg.expand_as(lg))
    log_p_nc = lg - denom_s
    tgt = yb / pos_sum.clamp_min(1.0)
    row_nc = -(tgt * log_p_nc).sum(dim=1) * has_pos_f
    return bce + float(w_soft_ce) * (row_nc.sum() / has_pos_f.sum().clamp_min(1.0))


def boundary_margin_loss_masked(
    lg_a: torch.Tensor,
    lg_b: torch.Tensor,
    ya: torch.Tensor,
    yb: torch.Tensor,
    scope_mask: torch.Tensor,
    margin: float = 1.35,
) -> torch.Tensor:
    la, lb = lg_a[:, scope_mask], lg_b[:, scope_mask]
    ta, tb = ya[:, scope_mask], yb[:, scope_mask]
    f_ab = ((ta > 0.5) & (tb < 0.5)).to(la.dtype)
    f_ba = ((tb > 0.5) & (ta < 0.5)).to(la.dtype)
    cnt_ab, cnt_ba = f_ab.sum(), f_ba.sum()
    has_ab, has_ba = (cnt_ab > 0.5).to(la.dtype), (cnt_ba > 0.5).to(la.dtype)
    t_ab = (F.softplus(margin - (la - lb)) * f_ab).sum() / cnt_ab.clamp_min(1.0)
    t_ba = (F.softplus(margin - (lb - la)) * f_ba).sum() / cnt_ba.clamp_min(1.0)
    return (has_ab * t_ab + has_ba * t_ba) / (has_ab + has_ba).clamp_min(1.0)


def quick_val_jaccard(
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    va_lg_by_sd: dict[str, np.ndarray],
) -> tuple[float, float]:
    by_g = collections.defaultdict(list)
    for sd in sources:
        pk = packs_by_sd[sd]
        sup = src_sup[sd]
        va_idx = sup["va_idx"]
        scope_set = sup.get("scope_set")
        lg_mat = va_lg_by_sd[sd]
        by_s = {s: i for i, s in enumerate(pk["school_ids"])}

        for ri, q in enumerate(va_idx):
            q = int(q)
            ys_raw = set(np.flatnonzero(sup["labels"][q] > 0.5).tolist())
            ys = (ys_raw & scope_set) if scope_set is not None else ys_raw
            if not ys:
                continue
            gk = f"{sd}::{pk['groups'][q]}"
            rr = pk["rule_records"][q]
            inc = set(pk["inc_sets"][q])
            exc = set(pk["exc_sets"][q])
            edges = pk["site_edges_list"][q]
            if rr["rule_known"] and rr["rule_school_ids"]:
                ks = {by_s[s] for s in rr["rule_school_ids"] if s in by_s}
                pr_raw = set(close_set_indices(ks, inc | ks, exc - ks, edges)) or ks
            else:
                avail = [s for s in range(len(pk["school_ids"])) if s not in exc]
                p_vec = sigmoid_np(lg_mat[ri])
                above = {s for s in avail if p_vec[s] >= 0.45}
                top1 = max(avail, key=lambda s: (float(p_vec[s]), -s)) if avail else 0
                seed = above if above else {top1}
                pr_raw = set(close_set_indices(seed, inc, exc, edges)) or {top1}
            pr = (pr_raw & scope_set) if scope_set is not None else pr_raw
            if not pr:
                by_g[gk].append((0.0, 0.0))
            else:
                inter = len(pr & ys)
                by_g[gk].append((inter / len(pr | ys), inter / len(pr) + inter / len(ys)))

    arr = np.array([np.mean(v, axis=0) for v in by_g.values()], dtype=np.float64)
    m = arr.mean(axis=0)
    return float(m[0]), float(m[1])


@torch.no_grad()
def infer_set_tabm(model: SetTabMNet, task: dict[str, Any], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    lgs, ats = [], []
    for lo in range(0, task["n"], 128):
        b = slice_task_fast(task, np.arange(lo, min(lo + 128, task["n"])), device)
        lg, at = model(b, return_ref_attn=True)
        lgs.append(lg.detach().cpu().numpy().astype(np.float32))
        ats.append(at.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(lgs, axis=0), np.concatenate(ats, axis=0)


def build_fold_gpu_cache(
    sources: list[str],
    neural_by_d: dict[str, dict[str, Any]],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    target_neural: dict[str, Any],
    tgt_queries: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    tr_tasks, va_tasks, pools = {}, {}, {}
    for sd in sources:
        sup = src_sup[sd]
        tk_tr = build_gpu_task(
            neural_by_d[sd], sup["tr_idx"], device,
            labels=sup["labels"], scope_mask=sup["scope_mask"], rk_or_ref_rows=sup["rk_or_ref"],
        )
        tk_va = build_gpu_task(neural_by_d[sd], sup["va_idx"], device, scope_mask=sup["scope_mask"])
        tr_tasks[sd] = attach_precomputed_uncensored_feats(tk_tr, device)
        va_tasks[sd] = attach_precomputed_uncensored_feats(tk_va, device)
        by_g = collections.defaultdict(list)
        for li, g in enumerate(packs_by_sd[sd]["groups"][sup["tr_idx"]]):
            by_g[str(g)].append(li)
        pools[sd] = list(by_g.values())

    tgt_task = attach_precomputed_uncensored_feats(build_gpu_task(target_neural, tgt_queries, device), device)
    stats = fit_fold_norm_and_ple_bins(tr_tasks, sources, n_bins=8)
    return {
        "tr_tasks": tr_tasks,
        "va_tasks": va_tasks,
        "tgt_task": tgt_task,
        "pools": pools,
        "stats": stats,
    }


def reload_set_tabm_3seeds(
    *,
    seeds: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    fold_gpu: dict[str, Any],
    ckpt_fold_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Load saved 3-seed `.pt` checkpoints, verify SHA-256 & dual-load repeatability (`max_reload_err == 0.0`)."""
    meta_doc = json.loads((ckpt_fold_dir / "fold_meta.json").read_text(encoding="utf-8"))
    va_tasks = fold_gpu["va_tasks"]
    tgt_task = fold_gpu["tgt_task"]

    va_lgs, va_ats = {sd: [] for sd in sources}, {sd: [] for sd in sources}
    tgt_lgs, tgt_ats = [], []
    max_reload_err = 0.0
    verified_shas: dict[str, str] = {}
    n_params = 0

    for seed in seeds:
        fn = f"set_tabm_seed{seed}.pt"
        cp = ckpt_fold_dir / fn
        actual_sha = sha256_file(cp)
        assert actual_sha == meta_doc["ckpt_sha256"][fn], f"Checkpoint SHA-256 mismatch on {cp}"
        verified_shas[fn] = actual_sha

        loaded = torch.load(cp, map_location="cpu", weights_only=False)
        m1 = SetTabMNet(int(loaded["d_self"]), loaded["stats"], seed=int(seed), dim=64, k=8).to(device)
        m1.load_state_dict(loaded["state_dict"])
        m2 = SetTabMNet(int(loaded["d_self"]), loaded["stats"], seed=int(seed), dim=64, k=8).to(device)
        m2.load_state_dict(loaded["state_dict"])
        n_params = sum(p.numel() for p in m1.parameters())

        lt1, at1 = infer_set_tabm(m1, tgt_task, device)
        lt2, at2 = infer_set_tabm(m2, tgt_task, device)
        max_reload_err = max(max_reload_err, float(np.max(np.abs(lt1 - lt2))), float(np.max(np.abs(at1 - at2))))
        tgt_lgs.append(lt1)
        tgt_ats.append(at1)

        for vd in sources:
            lv1, av1 = infer_set_tabm(m1, va_tasks[vd], device)
            lv2, av2 = infer_set_tabm(m2, va_tasks[vd], device)
            max_reload_err = max(max_reload_err, float(np.max(np.abs(lv1 - lv2))), float(np.max(np.abs(av1 - av2))))
            va_lgs[vd].append(lv1)
            va_ats[vd].append(av1)
        del m1, m2

    mean_va_lg = {vd: np.mean(va_lgs[vd], axis=0).astype(np.float32) for vd in sources}
    mean_va_at = {vd: np.mean(va_ats[vd], axis=0).astype(np.float32) for vd in sources}
    mean_tgt_lg = np.mean(tgt_lgs, axis=0).astype(np.float32)
    mean_tgt_at = np.mean(tgt_ats, axis=0).astype(np.float32)
    jv_ens, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, mean_va_lg)

    return {
        "va_lg": mean_va_lg,
        "va_at": mean_va_at,
        "tgt_lg": mean_tgt_lg,
        "tgt_at": mean_tgt_at,
        "max_reload_err": max_reload_err,
        "ckpt_sha256": verified_shas,
        "meta": {
            "model": "SetTabM",
            "mode": "reload",
            "params": n_params,
            "source_val_jaccard": round(jv_ens, 6),
            "max_reload_err": max_reload_err,
        },
    }


def train_set_tabm_3seeds(
    *,
    seeds: list[int],
    train_steps: int,
    eval_steps: list[int],
    sources: list[str],
    packs_by_sd: dict[str, dict[str, Any]],
    src_sup: dict[str, dict[str, Any]],
    fold_gpu: dict[str, Any],
    out_fold_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Train all 3 seeds of `Set-TabM` from scratch on GPU and verify `max_reload_err == 0.0`."""
    torch.use_deterministic_algorithms(True)
    tr_tasks = fold_gpu["tr_tasks"]
    va_tasks = fold_gpu["va_tasks"]
    tgt_task = fold_gpu["tgt_task"]
    pools = fold_gpu["pools"]
    stats = fold_gpu["stats"]
    d_self = int(tgt_task["h_self"].shape[-1])
    eval_set = {int(x) for x in eval_steps}

    va_lgs, va_ats = {sd: [] for sd in sources}, {sd: [] for sd in sources}
    tgt_lgs, tgt_ats = [], []
    n_params = 0
    max_reload_err = 0.0
    ckpt_shas: dict[str, str] = {}
    out_fold_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        net = SetTabMNet(d_self, stats, seed=int(seed), dim=64, k=8).to(device)
        n_params = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=1e-4)
        rng = np.random.default_rng(int(seed) + 505)
        best, best_st = None, None

        for step in range(1, int(train_steps) + 1):
            sd = sources[(step - 1) % len(sources)]
            pl = pools[sd]
            picked = rng.choice(len(pl), min(32, len(pl)), replace=False)
            b_idx = np.array([rng.choice(pl[j]) for j in picked], dtype=int)
            net.train()

            b = slice_task_fast(tr_tasks[sd], b_idx, device, censor_rng=rng, censor_prob=0.30)
            smask = b["scope_mask"]
            yb = b["labels"]

            lg_k, _ = net(b, return_per_head=True)
            loss = sum(
                calibrated_non_cannibalizing_set_loss(lg_k[:, :, h], yb, smask, w_soft_ce=0.22)
                for h in range(lg_k.shape[-1])
            ) / lg_k.shape[-1]

            pairs = src_sup[sd]["bnd_pairs"]
            if pairs:
                m_p = min(12, len(pairs))
                psel = rng.choice(len(pairs), m_p, replace=False)
                ab_idx = np.array([pairs[k_i][0] for k_i in psel] + [pairs[k_i][1] for k_i in psel], dtype=int)
                bab = slice_task_fast(tr_tasks[sd], ab_idx, device)
                lg_ab, _ = net(bab, return_ref_attn=False)
                y_ab = bab["labels"]
                loss = loss + 0.18 * boundary_margin_loss_masked(
                    lg_ab[:m_p], lg_ab[m_p:], y_ab[:m_p], y_ab[m_p:], smask, margin=1.35
                )

            loss = loss + net.regularization(0.003)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

            if step in eval_set:
                cur_va = {vd: infer_set_tabm(net, va_tasks[vd], device)[0] for vd in sources}
                jv, prv = quick_val_jaccard(sources, packs_by_sd, src_sup, cur_va)
                rec = (round(jv, 6), round(prv, 6), -int(step))
                if best is None or rec > best:
                    best = rec
                    best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        assert best_st is not None
        net.load_state_dict(best_st)
        lt, at = infer_set_tabm(net, tgt_task, device)

        fn = f"set_tabm_seed{seed}.pt"
        ckpt_p = out_fold_dir / fn
        torch.save({"state_dict": best_st, "stats": stats, "d_self": d_self, "variant": "a4_full_attn", "seed": int(seed)}, ckpt_p)
        ckpt_shas[fn] = sha256_file(ckpt_p)

        loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        net_chk = SetTabMNet(int(loaded["d_self"]), loaded["stats"], seed=int(loaded["seed"]), dim=64, k=8).to(device)
        net_chk.load_state_dict(loaded["state_dict"])
        lt_chk, at_chk = infer_set_tabm(net_chk, tgt_task, device)
        max_reload_err = max(max_reload_err, float(np.max(np.abs(lt - lt_chk))), float(np.max(np.abs(at - at_chk))))

        for vd in sources:
            lv, av = infer_set_tabm(net, va_tasks[vd], device)
            lv_c, _ = infer_set_tabm(net_chk, va_tasks[vd], device)
            max_reload_err = max(max_reload_err, float(np.max(np.abs(lv - lv_c))))
            va_lgs[vd].append(lv)
            va_ats[vd].append(av)
        tgt_lgs.append(lt)
        tgt_ats.append(at)
        del net, net_chk, opt, best_st

    mean_va_lg = {vd: np.mean(va_lgs[vd], axis=0).astype(np.float32) for vd in sources}
    mean_va_at = {vd: np.mean(va_ats[vd], axis=0).astype(np.float32) for vd in sources}
    mean_tgt_lg = np.mean(tgt_lgs, axis=0).astype(np.float32)
    mean_tgt_at = np.mean(tgt_ats, axis=0).astype(np.float32)
    jv_ens, _ = quick_val_jaccard(sources, packs_by_sd, src_sup, mean_va_lg)
    return {
        "va_lg": mean_va_lg,
        "va_at": mean_va_at,
        "tgt_lg": mean_tgt_lg,
        "tgt_at": mean_tgt_at,
        "max_reload_err": max_reload_err,
        "ckpt_sha256": ckpt_shas,
        "meta": {
            "model": "SetTabM",
            "mode": "retrain",
            "params": n_params,
            "source_val_jaccard": round(jv_ens, 6),
            "max_reload_err": max_reload_err,
        },
    }


# =====================================================================
# UNIFIED `SetTabMScorer` ON `DistrictEvidenceIR` (SHARING `SetTabMNet`)
# =====================================================================
def compute_ir_rival_competition_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 8D leave-one-out rival margin & arena dominance (`comp8`) on `DistrictEvidenceIR.pair_features`."""
    n_sz, s_len, d_in = x.shape
    exc = x[:, :, 11] > 0.5 if d_in > 11 else torch.zeros((n_sz, s_len), dtype=torch.bool, device=x.device)
    elig = ~exc
    elig = torch.where(elig.sum(dim=1, keepdim=True) < 2, torch.ones_like(elig), elig)

    def _col(idx: int) -> torch.Tensor:
        return x[:, :, idx] if d_in > idx else torch.zeros((n_sz, s_len), dtype=x.dtype, device=x.device)

    prox, log_d, rel_prox, rel_d = _col(0), _col(1), _col(2), _col(3)
    sdf_f, sdf_c, bar_p = _col(4), _col(5), _col(6)
    ok_v, rel_ok, has_ref = _col(7), _col(8), _col(9)
    inc_v = _col(10)

    v0 = 1.2 * prox + 1.0 * sdf_f + 1.4 * ok_v + 2.0 * inc_v - 1.0 * bar_p
    v1 = sdf_f + 0.5 * sdf_c - 0.5 * bar_p
    v2 = ok_v + 0.4 * rel_ok
    v3 = prox - 0.6 * bar_p - 0.25 * rel_d
    v4 = inc_v + 0.5 * has_ref - 0.5 * bar_p
    v5 = rel_prox - 0.15 * log_d
    v_stack = torch.stack([v0, v1, v2, v3, v4, v5], dim=-1)

    if s_len >= 2:
        v_masked = torch.where(elig.unsqueeze(-1), v_stack, torch.full_like(v_stack, -1e4))
        top2_v, top2_i = v_masked.topk(2, dim=1)
        s_idx = torch.arange(s_len, device=x.device)[None, :, None]
        rival_best = torch.where(s_idx == top2_i[:, 0:1, :], top2_v[:, 1:2, :], top2_v[:, 0:1, :])
        rival_best = torch.where(rival_best < -5e3, torch.zeros_like(rival_best), rival_best)
        rival_gap = (v_stack - rival_best).clamp(-6.0, 6.0)
    else:
        rival_gap = torch.zeros_like(v_stack)

    plaus = torch.where(elig, v0, torch.full_like(v0, -1e4))
    p_dom = torch.softmax(plaus, dim=-1) * elig.float()
    n_eff = (torch.exp((plaus - plaus.max(dim=1, keepdim=True).values).clamp_min(-20.0)) * elig.float()).sum(
        dim=1, keepdim=True
    )
    comp8 = torch.cat([rival_gap, p_dom.unsqueeze(-1), torch.log1p(n_eff).expand(n_sz, s_len).unsqueeze(-1)], dim=-1)
    return comp8, plaus


def _censor_ir_batch_torch(
    x_batch: torch.Tensor,
    rng: np.random.Generator,
    censor_prob: float = 0.30,
) -> torch.Tensor:
    """Apply 30% school-level reference censoring to IR channels `(ok_votes, rel_ok, has_ref_s)`."""
    if censor_prob <= 0.0 or x_batch.shape[-1] <= 9 or rng.random() >= 0.55:
        return x_batch
    s_len = x_batch.shape[1]
    drop_np = rng.random(s_len) < censor_prob
    if not drop_np.any():
        return x_batch
    drop_s = torch.as_tensor(drop_np, dtype=torch.bool, device=x_batch.device)
    out = x_batch.clone()
    out[:, drop_s, 7] = 0.0
    out[:, drop_s, 9] = 0.0
    ok_c = out[:, :, 7]
    out[:, :, 8] = ok_c - ok_c.max(dim=1, keepdim=True).values
    return out


class SetTabMScorer:
    """Finalized Module 02 `Set-TabM` scorer on `DistrictEvidenceIR` using the unified `SetTabMNet`."""

    name = "SetTabM"

    def __init__(
        self,
        seeds: Sequence[int] = (2026112201, 2026112202, 2026112203),
        steps: int = 260,
        lr: float = 2.5e-3,
        hidden: int = 64,
        k: int = 8,
        k_arena: int = 8,
        n_bins: int = 8,
        censor_prob: float = 0.30,
        reg_weight: float = 0.003,
        device: str | None = None,
    ) -> None:
        self.seeds = [int(s) for s in seeds]
        self.steps = int(steps)
        self.lr = float(lr)
        self.hidden = int(hidden)
        self.k = int(k)
        self.k_arena = int(k_arena)
        self.n_bins = int(n_bins)
        self.censor_prob = float(censor_prob)
        self.reg_weight = float(reg_weight)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._nets: list[SetTabMNet] = []
        self._stats: dict[str, np.ndarray] | None = None
        self._d_self: int = 0

    def _forward_ir_net(self, net: SetTabMNet, x_raw: torch.Tensor) -> torch.Tensor:
        comp8, plaus = compute_ir_rival_competition_torch(x_raw)
        x_full = torch.cat([x_raw, comp8], dim=-1)
        return net.forward_features(x_full, x_full, plaus)

    def fit(self, source_districts: Sequence[DistrictEvidenceIR]) -> "SetTabMScorer":
        src_bundles: list[tuple[torch.Tensor, torch.Tensor, list[list[int]], list[tuple[int, int]]]] = []
        full_np_rows = []
        with torch.no_grad():
            for d in source_districts:
                assert d.labels is not None, f"Source district {d.district_id} missing supervision labels!"
                xt = torch.as_tensor(d.pair_features, dtype=torch.float32, device=self.device)
                yt = torch.as_tensor(d.labels, dtype=torch.float32, device=self.device)
                c8, _ = compute_ir_rival_competition_torch(xt)
                xf = torch.cat([xt, c8], dim=-1)
                full_np_rows.append(xf.reshape(-1, xf.shape[-1]).cpu().numpy())
                by_g: dict[str, list[int]] = collections.defaultdict(list)
                for qi, g in enumerate(d.groups):
                    by_g[str(g)].append(qi)
                src_bundles.append((xt, yt, list(by_g.values()), list(d.boundary_pairs)))

        cat_f = np.concatenate(full_np_rows, axis=0).astype(np.float64)
        mean_v = cat_f.mean(axis=0).astype(np.float32)
        std_v = np.maximum(cat_f.std(axis=0), 1e-3).astype(np.float32)
        lo, inv_w = _fit_quantile_edges(cat_f, n_bins=self.n_bins)
        stats = {"mean_full": mean_v, "std_full": std_v, "ple_lo": lo, "ple_inv_w": inv_w}
        d_self = int(source_districts[0].pair_features.shape[-1])

        self._stats = stats
        self._d_self = d_self
        self._nets = []
        for seed in self.seeds:
            net = SetTabMNet(d_self, stats, seed=seed, dim=self.hidden, k=self.k).to(self.device)
            net.set_attn.k_arena = self.k_arena
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
            rng = np.random.default_rng(seed + 505)
            net.train()
            for step in range(self.steps):
                x_d, y_d, g_pools, bnd_pairs = src_bundles[step % len(src_bundles)]
                picked = rng.choice(len(g_pools), min(32, len(g_pools)), replace=False)
                b_idx = np.array([rng.choice(g_pools[j]) for j in picked], dtype=int)
                idx = torch.as_tensor(b_idx, dtype=torch.long, device=self.device)

                xb = _censor_ir_batch_torch(x_d[idx], rng, censor_prob=self.censor_prob)
                lg_k = self._forward_ir_net(net, xb)
                yb = y_d[idx]
                sm = torch.ones(yb.shape[1], dtype=torch.bool, device=self.device)
                loss = sum(
                    calibrated_non_cannibalizing_set_loss(lg_k[:, :, h], yb, sm, w_soft_ce=0.22)
                    for h in range(self.k)
                ) / self.k

                if bnd_pairs:
                    m_p = min(12, len(bnd_pairs))
                    psel = rng.choice(len(bnd_pairs), m_p, replace=False)
                    ab_idx = torch.as_tensor(
                        [bnd_pairs[i][0] for i in psel] + [bnd_pairs[i][1] for i in psel],
                        dtype=torch.long,
                        device=self.device,
                    )
                    lg_ab = self._forward_ir_net(net, x_d[ab_idx]).mean(dim=-1)
                    y_ab = y_d[ab_idx]
                    loss = loss + 0.18 * boundary_margin_loss_masked(
                        lg_ab[:m_p], lg_ab[m_p:], y_ab[:m_p], y_ab[m_p:], sm, margin=1.35
                    )

                loss = loss + net.regularization(self.reg_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            net.eval()
            self._nets.append(net)
        return self

    @torch.no_grad()
    def predict(self, target_district: DistrictEvidenceIR) -> ScorerOutput:
        assert self._nets, "Call fit() or load() before predict()!"
        x_t = torch.as_tensor(target_district.pair_features, dtype=torch.float32, device=self.device)
        lgs = []
        for net in self._nets:
            net.eval()
            lgs.append(self._forward_ir_net(net, x_t).mean(dim=-1).cpu().numpy().astype(np.float32))
        mean_lg = np.mean(lgs, axis=0).astype(np.float32)
        return ScorerOutput(logits=mean_lg, probs=sigmoid_np(mean_lg), scorer_name=self.name)

    def save(self, ckpt_dir: str | Path) -> dict[str, Any]:
        """Persist 3-seed `SetTabMNet` checkpoints + `fold_meta.json` with SHA-256 verification."""
        assert self._nets and self._stats is not None, "Call fit() before save()!"
        out_dir = Path(ckpt_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_shas: dict[str, str] = {}
        for seed, net in zip(self.seeds, self._nets):
            fn = f"set_tabm_seed{seed}.pt"
            cp = out_dir / fn
            state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            torch.save(
                {
                    "state_dict": state_cpu,
                    "stats": self._stats,
                    "d_self": self._d_self,
                    "hidden": self.hidden,
                    "k": self.k,
                    "k_arena": self.k_arena,
                    "variant": "ir_set_tabm_unified",
                    "seed": int(seed),
                },
                cp,
            )
            ckpt_shas[fn] = sha256_file(cp)
        meta = {
            "model": self.name,
            "seeds": list(self.seeds),
            "d_self": self._d_self,
            "hidden": self.hidden,
            "k": self.k,
            "k_arena": self.k_arena,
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
    ) -> "SetTabMScorer":
        """Reload `SetTabMNet` checkpoints, verifying SHA-256 integrity and `max_reload_err == 0.0`."""
        in_dir = Path(ckpt_dir)
        meta = json.loads((in_dir / "fold_meta.json").read_text(encoding="utf-8"))
        self.seeds = [int(s) for s in meta["seeds"]]
        self.hidden = int(meta.get("hidden", self.hidden))
        self.k = int(meta.get("k", self.k))
        self.k_arena = int(meta.get("k_arena", self.k_arena))
        self._nets = []
        max_err = 0.0

        for seed in self.seeds:
            fn = f"set_tabm_seed{seed}.pt"
            cp = in_dir / fn
            assert sha256_file(cp) == meta["ckpt_sha256"][fn], f"Checkpoint SHA-256 mismatch on {cp}"
            loaded = torch.load(cp, map_location="cpu", weights_only=False)
            self._d_self = int(loaded["d_self"])
            self._stats = loaded["stats"]
            m1 = SetTabMNet(self._d_self, self._stats, seed=int(seed), dim=self.hidden, k=self.k).to(self.device)
            m1.set_attn.k_arena = self.k_arena
            m1.load_state_dict(loaded["state_dict"])
            m1.eval()
            if verify_dual_reload:
                m2 = SetTabMNet(self._d_self, self._stats, seed=int(seed), dim=self.hidden, k=self.k).to(self.device)
                m2.set_attn.k_arena = self.k_arena
                m2.load_state_dict(loaded["state_dict"])
                m2.eval()
                with torch.no_grad():
                    if probe_district is not None:
                        xp = torch.as_tensor(probe_district.pair_features, dtype=torch.float32, device=self.device)
                    else:
                        xp = torch.zeros((4, max(2, self.k_arena), self._d_self), dtype=torch.float32, device=self.device)
                    o1 = self._forward_ir_net(m1, xp).detach().cpu().numpy()
                    o2 = self._forward_ir_net(m2, xp).detach().cpu().numpy()
                    max_err = max(max_err, float(np.max(np.abs(o1 - o2))))
                del m2
            self._nets.append(m1)
        assert max_err == 0.0, f"Dual-reload determinism check failed: max_err={max_err}"
        return self
