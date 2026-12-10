"""Open-set energy-score detector and Leave-One-Attack-Out (LOAO) evaluation (`M-03`).

Uses Liu et al. (2020) Helmholtz free-energy scoring over raw classifier logits:
    `E(x) = -T * logsumexp(logits / T, dim=-1)`
Low free energy indicates confident in-distribution fit; elevated free energy flags
anomalous / unseen zero-day traffic, calibrated strictly on held-out validation Benign flows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from trustfed.metrics.classification import compute_detection_metrics
from trustfed.models.base import BaseFlowClassifier


@torch.no_grad()
def predict_logits(
    model: BaseFlowClassifier,
    X: np.ndarray,
    *,
    batch_size: int = 4096,
    device: torch.device | None = None,
) -> np.ndarray:
    """Run batched forward pass returning raw float32 logits `(N, num_classes)`."""
    if len(X) == 0:
        raise ValueError("Cannot predict logits on empty array X.")
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    X_tensor = torch.as_tensor(X, dtype=torch.float32, device=device)
    chunks: list[torch.Tensor] = []
    for start in range(0, len(X), batch_size):
        chunks.append(model(X_tensor[start : start + batch_size]))
    return torch.cat(chunks, dim=0).cpu().numpy().astype(np.float32)


def compute_energy_scores(
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    """Compute free-energy anomaly scores `-T * logsumexp(logits / T)` (higher = more OOD)."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z_max = np.max(z, axis=-1, keepdims=True)
    lse = z_max[:, 0] + np.log(np.sum(np.exp(z - z_max), axis=-1))
    return (-float(temperature) * lse).astype(np.float64)


def calibrate_energy_threshold(
    benign_val_energies: np.ndarray,
    *,
    target_fpr: float = 0.05,
) -> float:
    """Calibrate energy anomaly threshold strictly on held-out Benign validation flows."""
    vals = np.asarray(benign_val_energies, dtype=np.float64)
    if vals.size == 0:
        raise ValueError("Cannot calibrate energy threshold on empty validation benign set.")
    if not 0.0 < float(target_fpr) < 1.0:
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
    return float(np.quantile(vals, 1.0 - float(target_fpr)))


def _softmax_attack_prob(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shift)
    probs = exp_z / np.sum(exp_z, axis=-1, keepdims=True)
    # Class index 0 is canonical Benign in both binary and multi-class mappings
    return np.clip(1.0 - probs[:, 0], 0.0, 1.0)


def _safe_binary_auc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return float("nan")
    y_true = np.concatenate(
        [np.zeros(len(neg_scores), dtype=np.int64), np.ones(len(pos_scores), dtype=np.int64)]
    )
    scores = np.concatenate([neg_scores, pos_scores])
    return float(roc_auc_score(y_true, scores))


def evaluate_zeroday_detection(
    model: BaseFlowClassifier,
    X_val_benign: np.ndarray,
    X_test_benign: np.ndarray,
    X_test_unseen: np.ndarray,
    X_test_known: np.ndarray,
    y_test_known_bin: np.ndarray,
    *,
    temperature: float = 1.0,
    target_fpr: float = 0.05,
    batch_size: int = 4096,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate supervised, energy-only, and hybrid zero-day detection on held-out attack class."""
    logits_val_b = predict_logits(model, X_val_benign, batch_size=batch_size, device=device)
    energies_val_b = compute_energy_scores(logits_val_b, temperature=temperature)
    tau_energy = calibrate_energy_threshold(energies_val_b, target_fpr=target_fpr)

    logits_te_b = predict_logits(model, X_test_benign, batch_size=batch_size, device=device)
    energies_te_b = compute_energy_scores(logits_te_b, temperature=temperature)
    p_atk_te_b = _softmax_attack_prob(logits_te_b)

    logits_unseen = predict_logits(model, X_test_unseen, batch_size=batch_size, device=device)
    energies_unseen = compute_energy_scores(logits_unseen, temperature=temperature)
    p_atk_unseen = _softmax_attack_prob(logits_unseen)

    sup_hit_unseen = p_atk_unseen >= 0.5
    energy_hit_unseen = energies_unseen >= tau_energy
    hybrid_hit_unseen = sup_hit_unseen | energy_hit_unseen

    sup_fp_benign = p_atk_te_b >= 0.5
    energy_fp_benign = energies_te_b >= tau_energy
    hybrid_fp_benign = sup_fp_benign | energy_fp_benign

    # Known-class binary performance (class 0 = Benign, class >= 1 = Attack)
    logits_known = predict_logits(model, X_test_known, batch_size=batch_size, device=device)
    p_atk_known = _softmax_attack_prob(logits_known)
    y_pred_known_bin = (p_atk_known >= 0.5).astype(np.int64)
    y_prob_known_bin = np.column_stack([1.0 - p_atk_known, p_atk_known]).astype(np.float32)
    known_metrics = compute_detection_metrics(
        np.asarray(y_test_known_bin, dtype=np.int64),
        y_pred_known_bin,
        y_prob_known_bin,
        num_classes=2,
        class_names=["Benign", "Attack"],
    )

    return {
        "tau_energy": float(tau_energy),
        "target_energy_fpr": float(target_fpr),
        "temperature": float(temperature),
        "n_val_benign": int(len(X_val_benign)),
        "n_test_benign": int(len(X_test_benign)),
        "n_test_unseen": int(len(X_test_unseen)),
        "n_test_known": int(len(X_test_known)),
        "zeroday_recall_supervised": float(np.mean(sup_hit_unseen)),
        "zeroday_recall_energy_only": float(np.mean(energy_hit_unseen)),
        "zeroday_recall_hybrid": float(np.mean(hybrid_hit_unseen)),
        "energy_auroc_vs_benign": _safe_binary_auc(energies_te_b, energies_unseen),
        "p_attack_auroc_vs_benign": _safe_binary_auc(p_atk_te_b, p_atk_unseen),
        "benign_fpr_supervised": float(np.mean(sup_fp_benign)),
        "benign_fpr_energy": float(np.mean(energy_fp_benign)),
        "benign_fpr_hybrid": float(np.mean(hybrid_fp_benign)),
        "known_f1_macro": float(known_metrics["f1_macro"]),
        "known_adr": float(known_metrics["attack_detection_rate"]),
        "known_fpr": float(known_metrics["false_positive_rate"]),
    }
