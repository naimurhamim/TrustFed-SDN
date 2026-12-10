"""Likelihood Ratio Attack (LiRA) Shadow-Model MIA Evaluation (`P-03`, Carlini et al. 2022)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from trustfed.models.base import BaseFlowClassifier
from trustfed.models.trainer import get_default_device, set_all_seeds
from trustfed.privacy.accountant import calibrate_noise_multiplier
from trustfed.privacy.dp_sgd import (
    DPConfig,
    add_gaussian_noise,
    clip_and_sum_per_sample_grads,
    compute_per_sample_grads,
    steps_per_epoch,
)


@torch.no_grad()
def logit_confidence_scores(
    model: BaseFlowClassifier,
    X: np.ndarray,
    y: np.ndarray,
    *,
    batch_size: int = 4096,
    device: torch.device | None = None,
) -> np.ndarray:
    """Compute true-class logit confidence `phi = log(p_y / (1 - p_y))` per sample."""
    dev = device if device is not None else get_default_device(prefer_gpu=True)
    was_training = model.training
    model.eval()
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    if len(X_arr) == 0:
        return np.empty(0, dtype=np.float64)

    out_chunks: list[np.ndarray] = []
    for start in range(0, len(X_arr), max(1, int(batch_size))):
        xb = torch.as_tensor(
            X_arr[start : start + int(batch_size)], dtype=torch.float32, device=dev
        )
        yb = torch.as_tensor(y_arr[start : start + int(batch_size)], dtype=torch.long, device=dev)
        logits = model(xb)
        log_probs = F.log_softmax(logits, dim=1)
        idx = torch.arange(len(yb), device=dev)
        p_y = torch.exp(log_probs[idx, yb]).clamp(1e-7, 1.0 - 1e-7)
        phi = torch.log(p_y / (1.0 - p_y))
        out_chunks.append(phi.detach().cpu().numpy().astype(np.float64))

    if was_training:
        model.train()
    return np.concatenate(out_chunks, axis=0)


def train_shadow_classifier(
    model_fn: Callable[[], BaseFlowClassifier],
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    dp_config: DPConfig | None = None,
    seed: int = 0,
    device: torch.device | None = None,
) -> BaseFlowClassifier:
    """Train one LiRA shadow model cleanly (standard SGD or matching DP-SGD)."""
    dev = device if device is not None else get_default_device(prefer_gpu=True)
    set_all_seeds(int(seed))
    model = model_fn().to(dev)
    model.train()

    X_t = torch.as_tensor(np.asarray(X_train, dtype=np.float32), device=dev)
    y_t = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=dev)
    n_samp = len(X_t)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    if dp_config is None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        eff_b = max(1, int(batch_size))
        for _ in range(max(1, int(epochs))):
            perm = torch.randperm(n_samp, generator=gen).to(dev)
            xs = X_t.index_select(0, perm)
            ys = y_t.index_select(0, perm)
            for s in range(0, n_samp, eff_b):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xs[s : s + eff_b]), ys[s : s + eff_b])
                loss.backward()
                opt.step()
        model.eval()
        return model

    q = dp_config.sample_rate(n_samp)
    spr = steps_per_epoch(q)
    total_steps = max(1, int(epochs)) * spr
    sigma = (
        float(dp_config.noise_multiplier)
        if dp_config.noise_multiplier is not None
        else calibrate_noise_multiplier(dp_config.target_epsilon, q, total_steps, dp_config.delta)
    )
    gen_s = torch.Generator(device="cpu").manual_seed(int(seed) + 31)
    gen_n = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    exp_b = q * n_samp

    for _ in range(total_steps):
        mask = torch.rand(n_samp, generator=gen_s) < q
        idx = torch.nonzero(mask, as_tuple=False).squeeze(1).to(dev)
        params = {n: p.detach() for n, p in named}
        if idx.numel() > 0:
            ps = compute_per_sample_grads(
                model, params, X_t.index_select(0, idx), y_t.index_select(0, idx)
            )
            summed, _ = clip_and_sum_per_sample_grads(ps, dp_config.max_grad_norm)
        else:
            summed = {n: torch.zeros_like(p) for n, p in named}
        noisy = add_gaussian_noise(summed, sigma, dp_config.max_grad_norm, generator=gen_n)
        opt.zero_grad(set_to_none=True)
        for n, p in named:
            p.grad = noisy[n] / float(exp_b)
        opt.step()

    model.eval()
    return model


def _tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = fpr <= float(target_fpr)
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def run_lira_attack(
    model_fn: Callable[[], BaseFlowClassifier],
    target_model: BaseFlowClassifier,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    target_member_mask: np.ndarray,
    *,
    num_shadow_models: int = 16,
    shadow_epochs: int = 15,
    shadow_batch_size: int = 64,
    shadow_lr: float = 3e-3,
    shadow_dp_config: DPConfig | None = None,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute online and offline LiRA (`Carlini et al., 2022`) with paired shadow splits."""
    dev = device if device is not None else get_default_device(prefer_gpu=True)
    X_arr = np.asarray(X_pool, dtype=np.float32)
    y_arr = np.asarray(y_pool, dtype=np.int64)
    y_true = np.asarray(target_member_mask, dtype=np.int64)
    n_pool = len(X_arr)
    if n_pool < 8:
        raise ValueError("LiRA X_pool requires at least 8 samples.")

    n_pairs = max(2, int(num_shadow_models) // 2)
    total_shadows = 2 * n_pairs
    rng = np.random.default_rng(int(seed))

    in_scores: list[list[float]] = [[] for _ in range(n_pool)]
    out_scores: list[list[float]] = [[] for _ in range(n_pool)]

    half = n_pool // 2
    for pair_idx in range(n_pairs):
        perm = rng.permutation(n_pool)
        in_mask_a = np.zeros(n_pool, dtype=bool)
        in_mask_a[perm[:half]] = True
        masks = (in_mask_a, ~in_mask_a)

        for side_idx, m_in in enumerate(masks):
            s_seed = int(seed) * 1009 + pair_idx * 2 + side_idx + 1
            s_model = train_shadow_classifier(
                model_fn,
                X_arr[m_in],
                y_arr[m_in],
                epochs=int(shadow_epochs),
                batch_size=int(shadow_batch_size),
                lr=float(shadow_lr),
                dp_config=shadow_dp_config,
                seed=s_seed,
                device=dev,
            )
            phis = logit_confidence_scores(s_model, X_arr, y_arr, device=dev)
            for i in range(n_pool):
                if m_in[i]:
                    in_scores[i].append(float(phis[i]))
                else:
                    out_scores[i].append(float(phis[i]))

    in_mat = np.asarray(in_scores, dtype=np.float64)
    out_mat = np.asarray(out_scores, dtype=np.float64)

    mu_in = np.mean(in_mat, axis=1)
    mu_out = np.mean(out_mat, axis=1)
    std_in_raw = np.std(in_mat, axis=1, ddof=1)
    std_out_raw = np.std(out_mat, axis=1, ddof=1)
    pooled_in = float(np.median(std_in_raw))
    pooled_out = float(np.median(std_out_raw))

    std_in = np.maximum(1e-2, 0.5 * std_in_raw + 0.5 * pooled_in)
    std_out = np.maximum(1e-2, 0.5 * std_out_raw + 0.5 * pooled_out)

    phi_target = logit_confidence_scores(target_model, X_arr, y_arr, device=dev)

    log_p_in = -0.5 * (((phi_target - mu_in) / std_in) ** 2) - np.log(std_in)
    log_p_out = -0.5 * (((phi_target - mu_out) / std_out) ** 2) - np.log(std_out)
    llr_online = np.nan_to_num(log_p_in - log_p_out, nan=0.0, posinf=100.0, neginf=-100.0)
    z_offline = np.nan_to_num((phi_target - mu_out) / std_out, nan=0.0, posinf=100.0, neginf=-100.0)

    return {
        "num_shadow_models": int(total_shadows),
        "num_members": int(np.sum(y_true == 1)),
        "num_non_members": int(np.sum(y_true == 0)),
        "lira_auc": float(roc_auc_score(y_true, llr_online)),
        "tpr_at_0_1pct_fpr": _tpr_at_fpr(y_true, llr_online, 0.001),
        "tpr_at_1pct_fpr": _tpr_at_fpr(y_true, llr_online, 0.01),
        "tpr_at_5pct_fpr": _tpr_at_fpr(y_true, llr_online, 0.05),
        "offline_lira_auc": float(roc_auc_score(y_true, z_offline)),
        "offline_tpr_at_0_1pct_fpr": _tpr_at_fpr(y_true, z_offline, 0.001),
        "offline_tpr_at_1pct_fpr": _tpr_at_fpr(y_true, z_offline, 0.01),
    }


__all__ = ["logit_confidence_scores", "run_lira_attack", "train_shadow_classifier"]
