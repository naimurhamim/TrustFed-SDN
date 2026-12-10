"""Deep Leakage / Cosine Gradient Inversion Audit (`P-03`, Zhu et al. / Geiping et al.).

Demonstrates feature reconstruction risk on unmasked plaintext single-sample/small-batch
gradients vs. DP-SGD noise injection and blinded SecAgg masked payloads. Uses pure-PyTorch
`functional_gru_forward` so second-order `create_graph=True` autograd works cleanly for GRUs
on both CPU and CUDA.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from trustfed.models.base import BaseFlowClassifier
from trustfed.models.trainer import get_default_device
from trustfed.privacy.dp_sgd import _forward_with_params


def compute_single_batch_gradient(
    model: BaseFlowClassifier,
    X_batch: np.ndarray,
    y_batch: np.ndarray,
    *,
    clip_norm: float | None = None,
    noise_multiplier: float = 0.0,
    seed: int = 0,
    device: torch.device | None = None,
) -> list[torch.Tensor]:
    """Compute (optionally DP-clipped & Gaussian-noised) average batch parameter gradients."""
    dev = device if device is not None else get_default_device(prefer_gpu=False)
    model = model.to(dev)
    was_training = model.training
    model.train()

    x_t = torch.as_tensor(np.asarray(X_batch, dtype=np.float32), device=dev)
    y_t = torch.as_tensor(np.asarray(y_batch, dtype=np.int64), device=dev)
    params = {
        n: p.detach().clone().requires_grad_(True)
        for n, p in model.named_parameters()
        if p.requires_grad
    }

    logits = _forward_with_params(model, params, x_t)
    loss = F.cross_entropy(logits, y_t)
    raw_grads = list(torch.autograd.grad(loss, list(params.values()), create_graph=False))

    if clip_norm is not None:
        sq = sum(float(g.pow(2).sum().item()) for g in raw_grads)
        norm = math.sqrt(sq)
        scale = min(1.0, float(clip_norm) / (norm + 1e-6))
        raw_grads = [g * scale for g in raw_grads]

    if float(noise_multiplier) > 0.0:
        eff_c = float(clip_norm) if clip_norm is not None else 1.0
        std = (float(noise_multiplier) * eff_c) / max(1, len(x_t))
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        raw_grads = [
            g + std * torch.randn(g.shape, generator=gen, dtype=g.dtype).to(dev) for g in raw_grads
        ]

    if not was_training:
        model.eval()
    return [g.detach() for g in raw_grads]


def run_gradient_inversion_attack(
    model: BaseFlowClassifier,
    target_grads: list[torch.Tensor],
    target_x: np.ndarray,
    target_y: np.ndarray,
    *,
    steps: int = 180,
    lr: float = 0.15,
    cosine_weight: float = 1.0,
    l2_weight: float = 0.05,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Optimize dummy features `x_hat` to match observed `target_grads`."""
    dev = device if device is not None else get_default_device(prefer_gpu=False)
    model = model.to(dev)
    was_training = model.training
    model.train()

    x_true = torch.as_tensor(np.asarray(target_x, dtype=np.float32), device=dev)
    y_true = torch.as_tensor(np.asarray(target_y, dtype=np.int64), device=dev)
    params = {
        n: p.detach().clone().requires_grad_(True)
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    param_tensors = list(params.values())

    tgt_flat = torch.cat([g.reshape(-1) for g in target_grads]).detach().to(dev)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x_init = torch.randn(x_true.shape, generator=gen, dtype=torch.float32) * 0.5
    x_hat = x_init.to(dev).requires_grad_(True)

    opt = torch.optim.Adam([x_hat], lr=float(lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)))

    best_loss = float("inf")
    best_x = x_hat.detach().clone()

    for _ in range(max(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        logits = _forward_with_params(model, params, x_hat)
        ce = F.cross_entropy(logits, y_true)
        dummy_grads = torch.autograd.grad(ce, param_tensors, create_graph=True)
        d_flat = torch.cat([g.reshape(-1) for g in dummy_grads])

        cos_loss = 1.0 - F.cosine_similarity(d_flat, tgt_flat, dim=0)
        l2_loss = F.mse_loss(d_flat, tgt_flat)
        obj = float(cosine_weight) * cos_loss + float(l2_weight) * l2_loss
        obj.backward()
        opt.step()
        scheduler.step()

        cur_val = float(obj.item())
        if cur_val < best_loss:
            best_loss = cur_val
            best_x = x_hat.detach().clone()

    if not was_training:
        model.eval()

    diff = best_x - x_true
    mse = float(torch.mean(diff * diff).item())
    mae = float(torch.mean(diff.abs()).item())
    x_f = best_x.reshape(-1)
    t_f = x_true.reshape(-1)
    feat_cos = float(F.cosine_similarity(x_f, t_f, dim=0).item())
    sig_p = float(torch.mean(t_f * t_f).item())
    snr_db = 10.0 * math.log10(max(1e-12, sig_p) / max(1e-12, mse))

    return {
        "reconstruction_mse": mse,
        "reconstruction_mae": mae,
        "feature_cosine_sim": feat_cos,
        "best_grad_loss": best_loss,
        "snr_db": float(snr_db),
    }


def evaluate_gradient_inversion_defenses(
    model: BaseFlowClassifier,
    X_samples: np.ndarray,
    y_samples: np.ndarray,
    *,
    dp_sigmas: tuple[float, ...] = (0.0, 1.25, 2.5, 5.0),
    clip_norm: float = 1.0,
    steps: int = 180,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compare single-flow DLG feature inversion across No-DP, DP-SGD, and SecAgg masking."""
    dev = device if device is not None else get_default_device(prefer_gpu=False)
    X_arr = np.asarray(X_samples, dtype=np.float32)
    y_arr = np.asarray(y_samples, dtype=np.int64)

    regimes: dict[str, list[dict[str, Any]]] = {}
    for s in dp_sigmas:
        key = "plaintext_no_dp" if float(s) == 0.0 else f"dp_sigma_{s}"
        regimes[key] = []
    regimes["secagg_masked"] = []

    for i in range(len(X_arr)):
        xi = X_arr[i : i + 1]
        yi = y_arr[i : i + 1]

        plain_grads = compute_single_batch_gradient(
            model, xi, yi, clip_norm=None, noise_multiplier=0.0, seed=seed + i, device=dev
        )
        grad_norm = math.sqrt(sum(float(g.pow(2).sum().item()) for g in plain_grads))

        for s in dp_sigmas:
            s_val = float(s)
            key = "plaintext_no_dp" if s_val == 0.0 else f"dp_sigma_{s}"
            tgt = (
                plain_grads
                if s_val == 0.0
                else compute_single_batch_gradient(
                    model,
                    xi,
                    yi,
                    clip_norm=clip_norm,
                    noise_multiplier=s_val,
                    seed=seed + 100 * i + int(round(s_val * 10)),
                    device=dev,
                )
            )
            regimes[key].append(
                run_gradient_inversion_attack(
                    model, tgt, xi, yi, steps=steps, seed=seed + i, device=dev
                )
            )

        # Pairwise SecAgg residue hides direction completely behind PRG noise
        gen_m = torch.Generator(device="cpu").manual_seed(seed + 5000 + i)
        masked_grads = [
            torch.randn(g.shape, generator=gen_m, dtype=g.dtype).to(dev) for g in plain_grads
        ]
        m_norm = math.sqrt(sum(float(g.pow(2).sum().item()) for g in masked_grads))
        masked_grads = [g * (grad_norm / max(1e-8, m_norm)) for g in masked_grads]
        regimes["secagg_masked"].append(
            run_gradient_inversion_attack(
                model, masked_grads, xi, yi, steps=steps, seed=seed + i, device=dev
            )
        )

    summary: dict[str, Any] = {}
    for key, rows in regimes.items():
        mses = [r["reconstruction_mse"] for r in rows]
        coss = [r["feature_cosine_sim"] for r in rows]
        snrs = [r["snr_db"] for r in rows]
        summary[key] = {
            "num_samples": len(rows),
            "reconstruction_mse_mean": round(float(np.mean(mses)), 4),
            "reconstruction_mse_std": round(float(np.std(mses, ddof=0)), 4),
            "feature_cosine_sim_mean": round(float(np.mean(coss)), 4),
            "feature_cosine_sim_std": round(float(np.std(coss, ddof=0)), 4),
            "snr_db_mean": round(float(np.mean(snrs)), 2),
        }
    return summary


__all__ = [
    "compute_single_batch_gradient",
    "evaluate_gradient_inversion_defenses",
    "run_gradient_inversion_attack",
]
