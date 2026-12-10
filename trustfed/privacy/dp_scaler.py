"""End-to-End Differentially Private Feature Standardization (`P-02`).

Eliminates the non-DP global scaler gap noted in `docs/DP_DESIGN.md` §6.3 by:
  1. Applying a data-independent public `signed_log1p` transform (`sign(x) * log1p(|x|)`) +
     public bounding `clip([-B, B])` so per-flow sensitivity is strictly bounded without
     inspecting private min/max statistics.
  2. Releasing Gaussian-noised sufficient statistics `(n_dp, sum_dp, sum_sq_dp)` under the
     Gaussian Mechanism (`q = 1.0`, `steps = 3`) and recording their exact Rényi DP loss into
     each tenant's `RDPAccountant` before `DPFLClient` calibrates training noise.
"""

from __future__ import annotations

import math
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from trustfed.privacy.accountant import RDPAccountant, calibrate_noise_multiplier, compute_epsilon


def signed_log1p(X: np.ndarray) -> np.ndarray:
    """Data-independent order-preserving log compression `sign(x) * log1p(|x|)`."""
    arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.sign(arr) * np.log1p(np.abs(arr))


@dataclass
class DPStandardScaler:
    """Record-level Differentially Private feature scaler with RDP accountant tracking."""

    clip_bound: float = 20.0
    use_signed_log1p: bool = True
    epsilon_scaler: float = 0.25
    delta: float = 1e-5
    min_std: float = 0.5
    seed: int | None = None

    mean_: np.ndarray | None = field(default=None, repr=False)
    std_: np.ndarray | None = field(default=None, repr=False)
    noise_multiplier_: float = 0.0
    epsilon_spent_: float = 0.0
    n_dp_: float = 0.0

    def _preprocess(self, X_raw: np.ndarray) -> np.ndarray:
        arr = (
            signed_log1p(X_raw)
            if self.use_signed_log1p
            else np.nan_to_num(np.asarray(X_raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        )
        return np.clip(arr, -float(self.clip_bound), float(self.clip_bound))

    def _rng(self) -> np.random.Generator:
        if self.seed is not None:
            return np.random.default_rng(int(self.seed))
        return np.random.default_rng(secrets.randbits(128))

    def fit_dp(
        self,
        X_raw: np.ndarray,
        *,
        accountant: RDPAccountant | None = None,
    ) -> DPStandardScaler:
        """Fit `(mean_, std_)` on one dataset using 3 Gaussian releases recorded in `accountant`."""
        z = self._preprocess(X_raw)
        if z.ndim != 2 or z.shape[0] == 0:
            raise ValueError("DPStandardScaler.fit_dp requires a non-empty 2-D array.")
        n, d = z.shape
        b = float(self.clip_bound)
        sigma = calibrate_noise_multiplier(
            float(self.epsilon_scaler), q=1.0, steps=3, delta=float(self.delta)
        )
        rng = self._rng()

        sens_n = 1.0
        sens_s1 = b * math.sqrt(float(d))
        sens_s2 = (b * b) * math.sqrt(float(d))

        n_dp = max(1.0, float(n) + float(rng.normal(0.0, sigma * sens_n)))
        s1_dp = np.sum(z, axis=0) + rng.normal(0.0, sigma * sens_s1, size=d)
        s2_dp = np.sum(z * z, axis=0) + rng.normal(0.0, sigma * sens_s2, size=d)

        mean_dp = np.clip(s1_dp / n_dp, -b, b)
        var_dp = np.maximum(float(self.min_std) ** 2, (s2_dp / n_dp) - (mean_dp * mean_dp))

        self.mean_ = mean_dp.astype(np.float64)
        self.std_ = np.sqrt(var_dp).astype(np.float64)
        self.noise_multiplier_ = float(sigma)
        self.epsilon_spent_ = float(compute_epsilon(1.0, sigma, 3, float(self.delta)))
        self.n_dp_ = float(n_dp)

        if accountant is not None:
            accountant.step(q=1.0, noise_multiplier=sigma, num_steps=3)
        return self

    @classmethod
    def fit_federated_dp(
        cls,
        tenant_raw_map: Mapping[str, np.ndarray],
        *,
        accountants: Mapping[str, RDPAccountant] | None = None,
        clip_bound: float = 20.0,
        use_signed_log1p: bool = True,
        epsilon_scaler: float = 0.25,
        delta: float = 1e-5,
        min_std: float = 0.5,
        seed: int | None = None,
    ) -> DPStandardScaler:
        """Fit shared global scaler by summing independently DP-noised per-tenant moments."""
        if not tenant_raw_map:
            raise ValueError("tenant_raw_map cannot be empty.")

        scaler = cls(
            clip_bound=float(clip_bound),
            use_signed_log1p=bool(use_signed_log1p),
            epsilon_scaler=float(epsilon_scaler),
            delta=float(delta),
            min_std=float(min_std),
            seed=seed,
        )
        sigma = calibrate_noise_multiplier(
            float(epsilon_scaler), q=1.0, steps=3, delta=float(delta)
        )
        b = float(clip_bound)
        base_rng = scaler._rng()

        n_tot = 0.0
        s1_tot: np.ndarray | None = None
        s2_tot: np.ndarray | None = None

        for tid in sorted(tenant_raw_map.keys()):
            z_i = scaler._preprocess(tenant_raw_map[tid])
            if z_i.ndim != 2 or z_i.shape[0] == 0:
                raise ValueError(f"Tenant '{tid}' array must be non-empty 2-D.")
            n_i, d = z_i.shape
            t_rng = (
                np.random.default_rng(int(base_rng.integers(0, 2**31 - 1)))
                if seed is not None
                else np.random.default_rng(secrets.randbits(128))
            )
            sens_n = 1.0
            sens_s1 = b * math.sqrt(float(d))
            sens_s2 = (b * b) * math.sqrt(float(d))

            n_i_dp = float(n_i) + float(t_rng.normal(0.0, sigma * sens_n))
            s1_i_dp = np.sum(z_i, axis=0) + t_rng.normal(0.0, sigma * sens_s1, size=d)
            s2_i_dp = np.sum(z_i * z_i, axis=0) + t_rng.normal(0.0, sigma * sens_s2, size=d)

            n_tot += n_i_dp
            s1_tot = s1_i_dp if s1_tot is None else (s1_tot + s1_i_dp)
            s2_tot = s2_i_dp if s2_tot is None else (s2_tot + s2_i_dp)

            if accountants is not None and tid in accountants:
                accountants[tid].step(q=1.0, noise_multiplier=sigma, num_steps=3)

        assert s1_tot is not None and s2_tot is not None
        n_safe = max(1.0, float(n_tot))
        mean_dp = np.clip(s1_tot / n_safe, -b, b)
        var_dp = np.maximum(float(min_std) ** 2, (s2_tot / n_safe) - (mean_dp * mean_dp))

        scaler.mean_ = mean_dp.astype(np.float64)
        scaler.std_ = np.sqrt(var_dp).astype(np.float64)
        scaler.noise_multiplier_ = float(sigma)
        scaler.epsilon_spent_ = float(compute_epsilon(1.0, sigma, 3, float(delta)))
        scaler.n_dp_ = float(n_safe)
        return scaler

    @classmethod
    def fit_public_reference(
        cls,
        X_public_raw: np.ndarray,
        *,
        clip_bound: float = 20.0,
        use_signed_log1p: bool = True,
        min_std: float = 0.5,
    ) -> DPStandardScaler:
        """Fit exact standardization on non-private public reference traffic (`eps=0`)."""
        scaler = cls(
            clip_bound=float(clip_bound),
            use_signed_log1p=bool(use_signed_log1p),
            epsilon_scaler=0.0,
            min_std=float(min_std),
        )
        z = scaler._preprocess(X_public_raw)
        if z.ndim != 2 or z.shape[0] == 0:
            raise ValueError("fit_public_reference requires a non-empty 2-D array.")
        scaler.mean_ = np.mean(z, axis=0).astype(np.float64)
        scaler.std_ = np.maximum(float(min_std), np.std(z, axis=0)).astype(np.float64)
        scaler.noise_multiplier_ = 0.0
        scaler.epsilon_spent_ = 0.0
        scaler.n_dp_ = float(z.shape[0])
        return scaler

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        """Transform raw flow matrix into bounded standardized `float32` features."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("DPStandardScaler must be fitted before transform().")
        z = self._preprocess(X_raw)
        out = (z - self.mean_) / self.std_
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


__all__ = ["DPStandardScaler", "signed_log1p"]
