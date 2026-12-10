"""Pure-NumPy GRU flow inference runtime & `.npz` exporter for Python 3.10 VM execution.

Allows executing an exact trained TrustFed-SDN `GRUClassifier` (with `LayerNorm`, `GELU`,
feature standardization, and post-hoc Temperature Scaling) inside lightweight SDN controller
environments (`.venv-ryu`) without installing PyTorch.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SQRT2 = math.sqrt(2.0)


def _compute_sequence_dims(
    input_dim: int,
    seq_mode: str = "feature_chunks",
    num_chunks: int = 4,
) -> tuple[int, int, int]:
    """Pure-Python sequence-shape calculation (zero PyTorch dependency)."""
    if input_dim <= 0:
        raise ValueError(f"input_dim must be positive, got {input_dim}")
    if seq_mode == "single_step":
        return 1, int(input_dim), 0
    if seq_mode == "per_feature":
        return int(input_dim), 1, 0
    if seq_mode == "feature_chunks":
        eff_chunks = max(1, min(int(num_chunks), int(input_dim)))
        step_width = math.ceil(int(input_dim) / eff_chunks)
        pad_len = eff_chunks * step_width - int(input_dim)
        return eff_chunks, step_width, pad_len
    raise ValueError(f"Unsupported seq_mode '{seq_mode}'")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _gelu(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    flat_erf = np.fromiter((math.erf(float(v) / _SQRT2) for v in arr.ravel()), dtype=np.float64)
    return 0.5 * arr * (1.0 + flat_erf.reshape(arr.shape))


def _layer_norm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    normed = (x - mean) / np.sqrt(var + eps)
    return normed * weight + bias


def export_gru_to_npz(
    model: Any,
    out_path: str | Path,
    *,
    feature_names: Sequence[str],
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    temperature: float = 1.0,
    threshold: float = 0.5,
    rate_limit_threshold: float | None = None,
) -> Path:
    """Export a trained PyTorch `GRUClassifier` to a portable NumPy `.npz` archive."""
    if getattr(model, "model_type", "") != "gru":
        raise ValueError(f"Expected GRUClassifier, got {type(model).__name__}.")
    if getattr(model, "bidirectional", False):
        raise ValueError("export_gru_to_npz currently supports unidirectional GRUClassifier.")
    if getattr(model, "norm_type", "layernorm") != "layernorm":
        raise ValueError("export_gru_to_npz requires norm_type='layernorm'.")

    state = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    seq_len, step_width, pad_len = _compute_sequence_dims(
        int(model.input_dim), seq_mode=model.seq_mode, num_chunks=int(model.num_chunks)
    )
    meta = {
        "input_dim": int(model.input_dim),
        "num_classes": int(model.num_classes),
        "hidden_dim": int(model.hidden_dim),
        "num_layers": int(model.num_layers),
        "seq_mode": str(model.seq_mode),
        "num_chunks": int(model.num_chunks),
        "seq_len": int(seq_len),
        "step_width": int(step_width),
        "pad_len": int(pad_len),
        "feature_names": list(feature_names),
        "temperature": float(temperature),
        "threshold": float(threshold),
        "rate_limit_threshold": (
            float(rate_limit_threshold) if rate_limit_threshold is not None else None
        ),
    }

    arrays: dict[str, np.ndarray] = {
        "meta_json": np.asarray(json.dumps(meta)),
        "scaler_mean": np.asarray(scaler_mean, dtype=np.float64),
        "scaler_scale": np.where(
            np.asarray(scaler_scale, dtype=np.float64) == 0.0,
            1.0,
            np.asarray(scaler_scale, dtype=np.float64),
        ),
    }
    for layer_idx in range(int(model.num_layers)):
        arrays[f"gru_w_ih_l{layer_idx}"] = state[f"gru.weight_ih_l{layer_idx}"]
        arrays[f"gru_w_hh_l{layer_idx}"] = state[f"gru.weight_hh_l{layer_idx}"]
        arrays[f"gru_b_ih_l{layer_idx}"] = state[f"gru.bias_ih_l{layer_idx}"]
        arrays[f"gru_b_hh_l{layer_idx}"] = state[f"gru.bias_hh_l{layer_idx}"]

    # Head Sequential order: 0=LayerNorm, 1=Dropout/Identity, 2=Linear1, 3=GELU, 4=Linear2
    arrays["head_ln_weight"] = state["head.0.weight"]
    arrays["head_ln_bias"] = state["head.0.bias"]
    arrays["head_fc1_weight"] = state["head.2.weight"]
    arrays["head_fc1_bias"] = state["head.2.bias"]
    arrays["head_fc2_weight"] = state["head.4.weight"]
    arrays["head_fc2_bias"] = state["head.4.bias"]

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **arrays)
    return dst


class NumpyGRUClassifier:
    """Zero-PyTorch NumPy forward pass matching `GRUClassifier` within `<1e-4`."""

    def __init__(self, weights: dict[str, Any]) -> None:
        raw_meta = weights["meta_json"]
        meta_str = str(raw_meta.item() if hasattr(raw_meta, "item") else raw_meta)
        self.meta: dict[str, Any] = json.loads(meta_str)
        self.input_dim = int(self.meta["input_dim"])
        self.hidden_dim = int(self.meta["hidden_dim"])
        self.num_layers = int(self.meta["num_layers"])
        self.seq_len = int(self.meta["seq_len"])
        self.step_width = int(self.meta["step_width"])
        self.pad_len = int(self.meta["pad_len"])
        self.feature_names: list[str] = list(self.meta["feature_names"])
        self.temperature = max(1e-3, float(self.meta.get("temperature", 1.0)))
        self.threshold = float(self.meta.get("threshold", 0.5))
        rlt = self.meta.get("rate_limit_threshold")
        self.rate_limit_threshold: float | None = float(rlt) if rlt is not None else None

        self.scaler_mean = np.asarray(weights["scaler_mean"], dtype=np.float64)
        self.scaler_scale = np.asarray(weights["scaler_scale"], dtype=np.float64)
        self.layers = [
            {
                "w_ih": np.asarray(weights[f"gru_w_ih_l{idx}"], dtype=np.float64),
                "w_hh": np.asarray(weights[f"gru_w_hh_l{idx}"], dtype=np.float64),
                "b_ih": np.asarray(weights[f"gru_b_ih_l{idx}"], dtype=np.float64),
                "b_hh": np.asarray(weights[f"gru_b_hh_l{idx}"], dtype=np.float64),
            }
            for idx in range(self.num_layers)
        ]
        self.ln_w = np.asarray(weights["head_ln_weight"], dtype=np.float64)
        self.ln_b = np.asarray(weights["head_ln_bias"], dtype=np.float64)
        self.fc1_w = np.asarray(weights["head_fc1_weight"], dtype=np.float64)
        self.fc1_b = np.asarray(weights["head_fc1_bias"], dtype=np.float64)
        self.fc2_w = np.asarray(weights["head_fc2_weight"], dtype=np.float64)
        self.fc2_b = np.asarray(weights["head_fc2_bias"], dtype=np.float64)

    @classmethod
    def from_npz(cls, path: str | Path) -> NumpyGRUClassifier:
        with np.load(Path(path), allow_pickle=False) as data:
            weights = {k: data[k] for k in data.files}
        return cls(weights)

    def _to_sequence(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self.pad_len > 0:
            pad = np.zeros((arr.shape[0], self.pad_len), dtype=np.float64)
            arr = np.concatenate([arr, pad], axis=1)
        return arr.reshape(arr.shape[0], self.seq_len, self.step_width)

    def forward_logits(self, x: np.ndarray, *, apply_scaler: bool = False) -> np.ndarray:
        """Compute raw `(B, C)` logits; set `apply_scaler=True` for raw live flow vectors."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if apply_scaler:
            arr = (arr - self.scaler_mean) / self.scaler_scale
        seq = self._to_sequence(arr)
        batch = seq.shape[0]
        cur = seq
        h_dim = self.hidden_dim

        for layer in self.layers:
            w_ih_t = layer["w_ih"].T
            w_hh_t = layer["w_hh"].T
            b_ih = layer["b_ih"]
            b_hh = layer["b_hh"]
            h = np.zeros((batch, h_dim), dtype=np.float64)
            outputs = np.zeros((batch, self.seq_len, h_dim), dtype=np.float64)

            for step in range(self.seq_len):
                gx = cur[:, step, :] @ w_ih_t + b_ih
                gh = h @ w_hh_t + b_hh
                r = _sigmoid(gx[:, :h_dim] + gh[:, :h_dim])
                z = _sigmoid(gx[:, h_dim : 2 * h_dim] + gh[:, h_dim : 2 * h_dim])
                n = np.tanh(gx[:, 2 * h_dim :] + r * gh[:, 2 * h_dim :])
                h = (1.0 - z) * n + z * h
                outputs[:, step, :] = h
            cur = outputs

        if self.seq_len > 1:
            feat = 0.5 * (cur[:, -1, :] + np.mean(cur, axis=1))
        else:
            feat = cur[:, -1, :]

        normed = _layer_norm(feat, self.ln_w, self.ln_b)
        mid = _gelu(normed @ self.fc1_w.T + self.fc1_b)
        return mid @ self.fc2_w.T + self.fc2_b

    def predict_proba(self, x: np.ndarray, *, apply_scaler: bool = False) -> np.ndarray:
        """Return temperature-calibrated `P(attack)` array of shape `(B,)`."""
        logits = self.forward_logits(x, apply_scaler=apply_scaler) / self.temperature
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        return probs[:, 1]

    def classify_flow(
        self, x: np.ndarray, *, apply_scaler: bool = True
    ) -> tuple[int, float, float]:
        """Classify one flow vector and return `(pred_label, prob_attack, infer_ms)`."""
        t0 = time.perf_counter()
        prob_atk = float(self.predict_proba(x, apply_scaler=apply_scaler)[0])
        pred = 1 if prob_atk >= self.threshold else 0
        return pred, prob_atk, float((time.perf_counter() - t0) * 1000.0)
