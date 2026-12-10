"""Probability calibration, ROC analysis, CORAL alignment, and Wilson CIs (`L-04`, `D-04`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np
import torch
from scipy import optimize
from sklearn.metrics import roc_auc_score, roc_curve

# InSDN selected features directly observable from OpenFlow/PCAP headers without
# relying on OS-stack-specific initial TCP receive window sizes (`Init Bwd Win Byts`).
OPENFLOW_COMPATIBLE_INSDN_FEATURES: tuple[str, ...] = (
    "Bwd Header Len",
    "Pkt Len Var",
    "Pkt Len Std",
    "Bwd Seg Size Avg",
    "Bwd Pkt Len Mean",
    "Pkt Len Max",
    "Pkt Len Mean",
    "Bwd Pkt Len Max",
    "Pkt Size Avg",
    "TotLen Bwd Pkts",
    "Subflow Bwd Byts",
    "Fwd Header Len",
    "Bwd IAT Tot",
    "Bwd IAT Max",
    "Flow Duration",
    "Flow IAT Min",
    "Bwd IAT Mean",
    "Fwd IAT Tot",
)

# Features shared directly across InSDN & ASEADOS-SDN-IoT OpenFlow/PCAP telemetry.
OPENFLOW_NATIVE_COMMON_FEATURES: tuple[str, ...] = (
    "Bwd Header Len",
    "Fwd Header Len",
    "Flow Duration",
    "Flow IAT Min",
    "Pkt Len Max",
    "Pkt Len Std",
    "Pkt Len Var",
)

EXTENDED_THRESHOLD_GRID: np.ndarray = np.concatenate(
    [
        np.linspace(0.05, 0.99, 95, dtype=np.float64),
        np.linspace(0.991, 0.999, 9, dtype=np.float64),
    ]
)


def _binary_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s: list[float] = []
    for cls in (0, 1):
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return 0.5 * (f1s[0] + f1s[1])


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute exact two-sided Wilson score binomial confidence interval in `[0, 1]`."""
    n = int(total)
    if n <= 0:
        return 0.0, 0.0
    k = max(0, min(n, int(successes)))
    p_hat = k / float(n)
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / float(n)
    center = (p_hat + z2 / (2.0 * float(n))) / denom
    half = float(z) * sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * float(n))) / float(n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) on positive-class probabilities."""
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if len(p) == 0:
        return 0.0

    # For binary scores, evaluate confidence calibration against predicted class + P(attack)
    # Using binary probability calibration on P(y=1) gives smooth, strictly comparable ECE.
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(len(p))
    for idx in range(int(n_bins)):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == int(n_bins) - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(y[mask]))
        bin_conf = float(np.mean(p[mask]))
        ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def _normalize_logits(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.stack([np.zeros_like(arr), arr], axis=1)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        col = arr[:, 0]
        arr = np.stack([np.zeros_like(col), col], axis=1)
    return arr


def _softmax_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    arr = _normalize_logits(logits) / max(1e-3, float(temperature))
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    return np.asarray(probs, dtype=np.float64)


class TemperatureCalibrator:
    """Single-scalar post-hoc Temperature Scaling (Guo et al., ICML 2017)."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> TemperatureCalibrator:
        """Fit temperature `T` minimizing multi-class/binary cross-entropy on calibration data."""
        arr = _normalize_logits(logits)
        y = np.asarray(y_true, dtype=np.int64).reshape(-1)
        if len(y) == 0:
            self.temperature = 1.0
            return self

        def _nll(temp: float) -> float:
            scaled = arr / max(1e-3, float(temp))
            m = np.max(scaled, axis=1, keepdims=True)
            log_sum = m[:, 0] + np.log(np.sum(np.exp(scaled - m), axis=1))
            target_logits = scaled[np.arange(len(y)), np.clip(y, 0, arr.shape[1] - 1)]
            return float(np.mean(log_sum - target_logits))

        res = optimize.minimize_scalar(_nll, bounds=(0.05, 50.0), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Return calibrated positive-class probability `P(attack)` in `[0, 1]`."""
        probs = _softmax_probs(logits, temperature=self.temperature)
        return probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]


@dataclass
class CalibrationResult:
    """Summary of post-hoc temperature scaling and threshold search on calibration data."""

    temperature: float
    threshold: float
    ece_before: float
    ece_after: float
    cal_roc_auc: float
    cal_f1_macro: float
    cal_adr: float
    cal_fpr: float
    threshold_interior: bool
    operating_points: list[dict[str, float]]


def compute_live_roc_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    fpr_budgets: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.15),
) -> dict[str, Any]:
    """Compute ROC curve points, AUC, Youden J optimum, and FPR-budget operating points."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    unique_cls = np.unique(y)
    if len(unique_cls) < 2:
        return {
            "roc_auc": float("nan"),
            "fpr": [0.0, 1.0],
            "tpr": [0.0, 1.0],
            "thresholds": [1.0, 0.0],
            "operating_points": [],
            "youden_j": {"threshold": 0.5, "adr": 0.0, "fpr": 0.0, "f1_macro": 0.0},
        }

    auc = float(roc_auc_score(y, p))
    fpr_arr, tpr_arr, thr_arr = roc_curve(y, p)
    # Downsample to <= 200 points cleanly for compact JSON serialization
    if len(fpr_arr) > 200:
        idx = np.unique(np.linspace(0, len(fpr_arr) - 1, 200, dtype=np.int64))
        fpr_arr = fpr_arr[idx]
        tpr_arr = tpr_arr[idx]
        thr_arr = thr_arr[idx]

    benign_mask = y == 0
    attack_mask = y == 1
    op_points: list[dict[str, float]] = []
    for budget in fpr_budgets:
        best_key = (False, -1.0, -1.0)
        best_row = {
            "target_max_fpr": float(budget),
            "threshold": 0.5,
            "adr": 0.0,
            "fpr": 1.0,
            "f1": 0.0,
        }
        for th in EXTENDED_THRESHOLD_GRID:
            preds = (p >= float(th)).astype(np.int64)
            cur_fpr = float((preds[benign_mask] == 1).mean()) if benign_mask.any() else 0.0
            cur_adr = float((preds[attack_mask] == 1).mean()) if attack_mask.any() else 0.0
            cur_f1 = _binary_macro_f1(y, preds)
            key = (cur_fpr <= float(budget), cur_adr, -cur_fpr, -abs(float(th) - 0.5))
            if key > best_key:
                best_key = key
                best_row = {
                    "target_max_fpr": float(budget),
                    "threshold": round(float(th), 4),
                    "adr": round(cur_adr, 4),
                    "fpr": round(cur_fpr, 4),
                    "f1_macro": round(cur_f1, 4),
                }
        op_points.append(best_row)

    j_scores = tpr_arr - fpr_arr
    j_idx = int(np.argmax(j_scores))
    j_th = float(np.clip(thr_arr[j_idx], 0.0, 1.0))
    j_preds = (p >= j_th).astype(np.int64)
    youden = {
        "threshold": round(j_th, 4),
        "adr": round(float(tpr_arr[j_idx]), 4),
        "fpr": round(float(fpr_arr[j_idx]), 4),
        "f1_macro": round(_binary_macro_f1(y, j_preds), 4),
    }
    return {
        "roc_auc": round(auc, 4),
        "fpr": [round(float(v), 5) for v in fpr_arr],
        "tpr": [round(float(v), 5) for v in tpr_arr],
        "thresholds": [round(float(min(1.0, max(0.0, v))), 5) for v in thr_arr],
        "operating_points": op_points,
        "youden_j": youden,
    }


def _infer_model_device(model: torch.nn.Module, device: torch.device | None) -> torch.device:
    if device is not None:
        return device
    first_param = next(model.parameters(), None)
    if first_param is not None:
        return first_param.device
    first_buf = next(model.buffers(), None)
    if first_buf is not None:
        return first_buf.device
    return torch.device("cpu")


def extract_model_logits(
    model: torch.nn.Module,
    X: np.ndarray,
    *,
    device: torch.device | None = None,
    batch_size: int = 2048,
) -> np.ndarray:
    """Compute raw `(N, C)` logits cleanly in eval mode without gradient tracking."""
    dev = _infer_model_device(model, device)
    model.eval()
    arr = np.asarray(X, dtype=np.float32)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(arr), int(batch_size)):
            xb = torch.from_numpy(arr[start : start + int(batch_size)]).to(dev)
            chunks.append(model(xb).detach().cpu().numpy())
    if not chunks:
        return np.zeros((0, 2), dtype=np.float64)
    return np.concatenate(chunks, axis=0).astype(np.float64)


def fit_temperature_and_threshold(
    model: torch.nn.Module,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    max_fpr: float = 0.05,
    device: torch.device | None = None,
    fit_temperature: bool = True,
) -> CalibrationResult:
    """Fit post-hoc temperature scaling and search `[0.05, 0.999]` on disjoint `X_cal`."""
    logits = extract_model_logits(model, X_cal, device=device)
    y = np.asarray(y_cal, dtype=np.int64).reshape(-1)
    raw_probs = _softmax_probs(logits, temperature=1.0)[:, 1]
    ece_before = compute_ece(raw_probs, y)

    calibrator = TemperatureCalibrator()
    if fit_temperature:
        calibrator.fit(logits, y)
    cal_probs = calibrator.predict_proba(logits)
    ece_after = compute_ece(cal_probs, y)

    benign_mask = y == 0
    attack_mask = y == 1
    best_th = 0.5
    best_key = (False, -1.0, -1.0, -1.0)
    best_metrics = (0.0, 1.0, 0.0)
    for th in EXTENDED_THRESHOLD_GRID:
        preds = (cal_probs >= float(th)).astype(np.int64)
        cur_fpr = float((preds[benign_mask] == 1).mean()) if benign_mask.any() else 0.0
        cur_adr = float((preds[attack_mask] == 1).mean()) if attack_mask.any() else 0.0
        cur_f1 = _binary_macro_f1(y, preds)
        # Center threshold near 0.5 when multiple grid points tie on optimal F1/ADR/FPR
        key = (cur_fpr <= float(max_fpr), cur_f1, cur_adr, -cur_fpr, -abs(float(th) - 0.5))
        if key > best_key:
            best_key = key
            best_th = float(th)
            best_metrics = (cur_f1, cur_adr, cur_fpr)

    roc_info = compute_live_roc_curve(y, cal_probs)
    return CalibrationResult(
        temperature=float(calibrator.temperature),
        threshold=float(best_th),
        ece_before=float(ece_before),
        ece_after=float(ece_after),
        cal_roc_auc=float(roc_info["roc_auc"]),
        cal_f1_macro=float(best_metrics[0]),
        cal_adr=float(best_metrics[1]),
        cal_fpr=float(best_metrics[2]),
        threshold_interior=bool(0.05 < best_th < 0.999),
        operating_points=list(roc_info["operating_points"]),
    )


class CoralDomainAligner:
    """Unsupervised Correlation Alignment (Sun et al., AAAI 2016) for domain adaptation.

    Fits strictly on unlabeled target calibration flows and transforms disjoint target
    evaluation flows into the source standardized feature geometry via
    ``A = C_T^{-1/2} C_S^{1/2}``.
    """

    def __init__(self, reg: float = 1e-1) -> None:
        self.reg = float(reg)
        self.src_mean_: np.ndarray | None = None
        self.tgt_mean_: np.ndarray | None = None
        self.tgt_std_: np.ndarray | None = None
        self.align_matrix_: np.ndarray | None = None

    @staticmethod
    def _cov_power(cov: np.ndarray, power: float, min_eig: float = 1e-4) -> np.ndarray:
        sym = 0.5 * (cov + cov.T)
        evals, evecs = np.linalg.eigh(sym)
        clamped = np.maximum(evals, float(min_eig))
        return (evecs * (clamped ** float(power))) @ evecs.T

    def fit(self, X_source_scaled: np.ndarray, X_target_cal_raw: np.ndarray) -> CoralDomainAligner:
        """Estimate unsupervised whitening-recoloring transform from source & target stats."""
        xs = np.asarray(X_source_scaled, dtype=np.float64)
        xt_raw = np.asarray(X_target_cal_raw, dtype=np.float64)
        if xs.ndim != 2 or xt_raw.ndim != 2 or xs.shape[1] != xt_raw.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch in CORAL: source={xs.shape}, target={xt_raw.shape}"
            )
        dim = xs.shape[1]
        self.src_mean_ = np.mean(xs, axis=0)
        xs_c = xs - self.src_mean_
        cov_s = (xs_c.T @ xs_c) / max(1, len(xs) - 1) + self.reg * np.eye(dim, dtype=np.float64)

        self.tgt_mean_ = np.mean(xt_raw, axis=0)
        raw_std = np.std(xt_raw, axis=0)
        self.tgt_std_ = np.where(raw_std < 1e-6, 1.0, raw_std)
        xt_z = (xt_raw - self.tgt_mean_) / self.tgt_std_
        cov_t = (xt_z.T @ xt_z) / max(1, len(xt_z) - 1) + self.reg * np.eye(dim, dtype=np.float64)

        c_t_inv_sqrt = self._cov_power(cov_t, -0.5)
        c_s_sqrt = self._cov_power(cov_s, 0.5)
        self.align_matrix_ = c_t_inv_sqrt @ c_s_sqrt
        return self

    def transform_target(self, X_target_raw: np.ndarray) -> np.ndarray:
        """Map raw target features into aligned source space using fitted CORAL transform."""
        if (
            self.src_mean_ is None
            or self.tgt_mean_ is None
            or self.tgt_std_ is None
            or self.align_matrix_ is None
        ):
            raise RuntimeError("CoralDomainAligner must be fitted before transform_target.")
        xt_raw = np.asarray(X_target_raw, dtype=np.float64)
        xt_z = (xt_raw - self.tgt_mean_) / self.tgt_std_
        aligned = xt_z @ self.align_matrix_ + self.src_mean_
        return aligned.astype(np.float32)
