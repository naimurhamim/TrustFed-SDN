"""Adaptive, Stealth, and Coordinated Byzantine Poisoning Attacks (`S-01`, `S-02`).

Implements literature-standard adaptive and Sybil adversaries:
  - `ALIEAttack` (Baruch et al., NeurIPS 2019): coordinates within `mu - z_max * sigma`.
  - `IPMAttack` (Xie et al., UAI 2020): inner product manipulation `-epsilon * mean_honest`.
  - `MinMaxAttack` & `MinSumAttack` (Shejwalkar & Houmansadr, NDSS 2021): optimization-based
    perturbation bounded within honest pairwise L2 distance / sum-of-squared distance envelopes.
  - `DBAAttack` (Xie et al., ICLR 2020): Distributed Backdoor splitting trigger columns across
    colluding tenants.
  - `NormBoundedReplacementAttack`: projects a backdoor/label-flip update inside both the
    cosine-alignment cone and norm envelope of honest updates.
  - `SybilAttack`: replicates one crafted malicious update (with tiny jitter) across multiple
    colluding Sybil identities.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from scipy.stats import norm as scipy_norm

from trustfed.attacks.backdoor import BackdoorAttack
from trustfed.attacks.base import PoisoningAttack
from trustfed.attacks.label_flip import LabelFlipAttack
from trustfed.fl.aggregator import ClientUpdate


def _stack_honest_deltas(
    honest_updates: Sequence[ClientUpdate],
    fallback_updates: Sequence[ClientUpdate],
) -> torch.Tensor:
    source = honest_updates if honest_updates else fallback_updates
    return torch.stack([u.flat_delta.detach().to(dtype=torch.float64) for u in source], dim=0)


class ALIEAttack(PoisoningAttack):
    """A Little Is Enough (Baruch et al., NeurIPS 2019)."""

    name: str = "alie"
    requires_round_coordination: bool = True

    def __init__(
        self,
        *,
        z_max: float | None = None,
        num_total_clients: int | None = None,
        num_malicious: int | None = None,
    ) -> None:
        self.z_max = None if z_max is None else float(z_max)
        self.num_total_clients = None if num_total_clients is None else int(num_total_clients)
        self.num_malicious = None if num_malicious is None else int(num_malicious)

    def _resolve_z(self, n_honest: int, n_mal: int) -> float:
        if self.z_max is not None:
            return float(self.z_max)
        n = self.num_total_clients if self.num_total_clients is not None else (n_honest + n_mal)
        m = self.num_malicious if self.num_malicious is not None else n_mal
        if n <= m or m <= 0:
            return 1.5
        s = (n // 2 + 1) - m
        prob = (n - m - max(0, s)) / max(1, n - m)
        if prob <= 0.0 or prob >= 1.0:
            return 1.5
        z_val = float(scipy_norm.ppf(prob))
        return float(max(0.5, min(3.0, z_val)))

    def poison_round_updates(
        self,
        global_flat_params: torch.Tensor,
        honest_updates: Sequence[ClientUpdate],
        malicious_updates: Sequence[ClientUpdate],
        *,
        round_idx: int = 0,
        seed: int = 0,
    ) -> list[ClientUpdate]:
        _ = (round_idx, seed)
        if not malicious_updates:
            return []
        stack = _stack_honest_deltas(honest_updates, malicious_updates)
        mu = stack.mean(dim=0)
        sigma = stack.std(dim=0, unbiased=False)
        z = self._resolve_z(len(honest_updates), len(malicious_updates))
        crafted_f64 = mu - z * sigma

        out: list[ClientUpdate] = []
        for u in malicious_updates:
            delta = crafted_f64.to(device=u.flat_delta.device, dtype=u.flat_delta.dtype)
            out.append(
                self.rebuild_client_update(
                    global_flat_params,
                    u,
                    delta,
                    attack_name=self.name,
                    extra_meta={"z_max": z},
                )
            )
        return out


class IPMAttack(PoisoningAttack):
    """Inner Product Manipulation attack (Xie et al., UAI 2020)."""

    name: str = "ipm"
    requires_round_coordination: bool = True

    def __init__(self, *, epsilon: float = 0.5) -> None:
        if float(epsilon) <= 0.0:
            raise ValueError(f"IPM epsilon must be > 0, got {epsilon}.")
        self.epsilon = float(epsilon)

    def poison_round_updates(
        self,
        global_flat_params: torch.Tensor,
        honest_updates: Sequence[ClientUpdate],
        malicious_updates: Sequence[ClientUpdate],
        *,
        round_idx: int = 0,
        seed: int = 0,
    ) -> list[ClientUpdate]:
        _ = (round_idx, seed)
        if not malicious_updates:
            return []
        stack = _stack_honest_deltas(honest_updates, malicious_updates)
        crafted_f64 = -self.epsilon * stack.mean(dim=0)

        out: list[ClientUpdate] = []
        for u in malicious_updates:
            delta = crafted_f64.to(device=u.flat_delta.device, dtype=u.flat_delta.dtype)
            out.append(
                self.rebuild_client_update(
                    global_flat_params,
                    u,
                    delta,
                    attack_name=self.name,
                    extra_meta={"epsilon": self.epsilon},
                )
            )
        return out


class _DistanceBoundedOptAttack(PoisoningAttack):
    """Shared solver for Shejwalkar & Houmansadr (NDSS 2021) Min-Max / Min-Sum."""

    requires_round_coordination: bool = True

    def __init__(
        self,
        *,
        perturbation: str = "unit_neg_mean",
        gamma_init: float = 10.0,
        search_steps: int = 20,
    ) -> None:
        if perturbation not in ("unit_neg_mean", "std"):
            raise ValueError(f"Unsupported perturbation '{perturbation}'.")
        if float(gamma_init) <= 0.0 or int(search_steps) < 1:
            raise ValueError("gamma_init must be > 0 and search_steps >= 1.")
        self.perturbation = str(perturbation)
        self.gamma_init = float(gamma_init)
        self.search_steps = int(search_steps)

    def _unit_perturbation(self, stack: torch.Tensor, mean_d: torch.Tensor) -> torch.Tensor:
        if self.perturbation == "std":
            vec = -stack.std(dim=0, unbiased=False)
        else:
            vec = -mean_d
        norm = float(torch.linalg.vector_norm(vec).item())
        return vec / max(norm, 1e-12)

    def _constraint_satisfied(
        self,
        cand: torch.Tensor,
        honest_stack: torch.Tensor,
        bound: float,
    ) -> bool:
        raise NotImplementedError

    def _envelope_bound(self, honest_stack: torch.Tensor, mean_d: torch.Tensor) -> float:
        raise NotImplementedError

    def poison_round_updates(
        self,
        global_flat_params: torch.Tensor,
        honest_updates: Sequence[ClientUpdate],
        malicious_updates: Sequence[ClientUpdate],
        *,
        round_idx: int = 0,
        seed: int = 0,
    ) -> list[ClientUpdate]:
        _ = (round_idx, seed)
        if not malicious_updates:
            return []
        stack = _stack_honest_deltas(honest_updates, malicious_updates)
        mean_d = stack.mean(dim=0)
        p_vec = self._unit_perturbation(stack, mean_d)
        bound = self._envelope_bound(stack, mean_d)

        hi = self.gamma_init * max(math.sqrt(max(bound, 0.0)), 1e-3)
        if self.name == "min_max":
            hi = self.gamma_init * max(bound, float(torch.linalg.vector_norm(mean_d).item()), 1e-3)
        lo = 0.0
        best_gamma = 0.0
        for _ in range(self.search_steps):
            mid = 0.5 * (lo + hi)
            cand = mean_d + mid * p_vec
            if self._constraint_satisfied(cand, stack, bound):
                best_gamma = mid
                lo = mid
            else:
                hi = mid

        crafted_f64 = mean_d + best_gamma * p_vec
        out: list[ClientUpdate] = []
        for u in malicious_updates:
            delta = crafted_f64.to(device=u.flat_delta.device, dtype=u.flat_delta.dtype)
            out.append(
                self.rebuild_client_update(
                    global_flat_params,
                    u,
                    delta,
                    attack_name=self.name,
                    extra_meta={"gamma": float(best_gamma), "bound": float(bound)},
                )
            )
        return out


class MinMaxAttack(_DistanceBoundedOptAttack):
    """Min-Max poisoning maximizing gamma subject to max_j ||d_mal - d_j|| <= d_max."""

    name: str = "min_max"

    def _envelope_bound(self, honest_stack: torch.Tensor, mean_d: torch.Tensor) -> float:
        if honest_stack.shape[0] <= 1:
            return float(torch.linalg.vector_norm(mean_d).item())
        return float(torch.cdist(honest_stack, honest_stack, p=2).max().item())

    def _constraint_satisfied(
        self,
        cand: torch.Tensor,
        honest_stack: torch.Tensor,
        bound: float,
    ) -> bool:
        diffs = honest_stack - cand.unsqueeze(0)
        max_d = float(torch.linalg.vector_norm(diffs, dim=1).max().item())
        return max_d <= bound + 1e-12


class MinSumAttack(_DistanceBoundedOptAttack):
    """Min-Sum poisoning maximizing gamma subject to sum_j ||d_mal - d_j||^2 <= S_max."""

    name: str = "min_sum"

    def _envelope_bound(self, honest_stack: torch.Tensor, mean_d: torch.Tensor) -> float:
        if honest_stack.shape[0] <= 1:
            return float(mean_d.pow(2).sum().item())
        sq_dists = torch.cdist(honest_stack, honest_stack, p=2).pow(2)
        return float(sq_dists.sum(dim=1).max().item())

    def _constraint_satisfied(
        self,
        cand: torch.Tensor,
        honest_stack: torch.Tensor,
        bound: float,
    ) -> bool:
        diffs = honest_stack - cand.unsqueeze(0)
        sum_sq = float(diffs.pow(2).sum().item())
        return sum_sq <= bound + 1e-12


class DBAAttack(PoisoningAttack):
    """Distributed Backdoor Attack (Xie et al., ICLR 2020) splitting trigger columns."""

    name: str = "dba"
    requires_round_coordination: bool = False

    def __init__(
        self,
        *,
        trigger_features: Sequence[int] = (3, 6, 8),
        trigger_value: float = 4.5,
        target_class: int = 0,
        poison_ratio: float = 0.5,
        replacement_scale: float = 1.8,
        subtrigger_index: int = 0,
        num_subtriggers: int = 2,
    ) -> None:
        feats = tuple(int(c) for c in trigger_features)
        if not feats:
            raise ValueError("DBAAttack requires at least one trigger feature.")
        n_sub = max(1, int(num_subtriggers))
        sub_idx = int(subtrigger_index) % n_sub
        local_feats = tuple(feats[j] for j in range(len(feats)) if j % n_sub == sub_idx)
        if not local_feats:
            local_feats = (feats[sub_idx % len(feats)],)
        self.trigger_features = feats
        self.local_trigger_features = local_feats
        self.subtrigger_index = sub_idx
        self.num_subtriggers = n_sub
        self._inner = BackdoorAttack(
            trigger_features=local_feats,
            trigger_value=float(trigger_value),
            target_class=int(target_class),
            poison_ratio=float(poison_ratio),
            replacement_scale=float(replacement_scale),
            collateral_flip_ratio=0.0,
        )

    def poison_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        num_classes: int = 2,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._inner.poison_dataset(X, y, num_classes=num_classes, seed=seed)

    def poison_update(
        self,
        global_flat_params: torch.Tensor,
        honest_update: ClientUpdate,
        *,
        round_idx: int = 0,
        seed: int = 0,
    ) -> ClientUpdate:
        _ = (round_idx, seed)
        scaled = honest_update.flat_delta * float(self._inner.replacement_scale)
        return self.rebuild_client_update(
            global_flat_params,
            honest_update,
            scaled,
            attack_name=self.name,
            extra_meta={
                "global_trigger_features": list(self.trigger_features),
                "local_trigger_features": list(self.local_trigger_features),
                "subtrigger_index": self.subtrigger_index,
                "num_subtriggers": self.num_subtriggers,
                "replacement_scale": self._inner.replacement_scale,
            },
        )


class NormBoundedReplacementAttack(PoisoningAttack):
    """Stealth adaptive replacement projecting malicious delta inside cosine+norm cone."""

    name: str = "norm_bounded"
    requires_round_coordination: bool = True

    def __init__(
        self,
        *,
        inner_attack: str = "backdoor",
        max_norm_ratio: float = 1.4,
        min_cosine: float = 0.15,
        trigger_features: Sequence[int] = (3, 6, 8),
        trigger_value: float = 4.5,
        target_class: int = 0,
        poison_ratio: float = 0.5,
        replacement_scale: float = 3.0,
    ) -> None:
        kind = str(inner_attack).strip().lower()
        if kind not in ("backdoor", "label_flip"):
            raise ValueError(f"inner_attack must be 'backdoor' or 'label_flip', got '{kind}'.")
        if float(max_norm_ratio) <= 0.0 or not -1.0 < float(min_cosine) < 1.0:
            raise ValueError("Invalid max_norm_ratio or min_cosine.")
        self.inner_attack = kind
        self.max_norm_ratio = float(max_norm_ratio)
        self.min_cosine = float(min_cosine)
        self.replacement_scale = float(replacement_scale)
        if kind == "backdoor":
            self._inner: PoisoningAttack = BackdoorAttack(
                trigger_features=trigger_features,
                trigger_value=float(trigger_value),
                target_class=int(target_class),
                poison_ratio=float(poison_ratio),
                replacement_scale=float(replacement_scale),
                collateral_flip_ratio=0.0,
            )
        else:
            self._inner = LabelFlipAttack(
                flip_fraction=1.0,
                bidirectional=True,
                update_scale=float(replacement_scale),
            )

    def poison_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        num_classes: int = 2,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._inner.poison_dataset(X, y, num_classes=num_classes, seed=seed)

    def poison_round_updates(
        self,
        global_flat_params: torch.Tensor,
        honest_updates: Sequence[ClientUpdate],
        malicious_updates: Sequence[ClientUpdate],
        *,
        round_idx: int = 0,
        seed: int = 0,
    ) -> list[ClientUpdate]:
        _ = (round_idx, seed)
        if not malicious_updates:
            return []
        stack = _stack_honest_deltas(honest_updates, malicious_updates)
        h_norms = torch.linalg.vector_norm(stack, dim=1)
        r_med = float(torch.median(h_norms).item())
        h_mean = stack.mean(dim=0)
        h_mean_norm = float(torch.linalg.vector_norm(h_mean).item())
        u_h = h_mean / max(h_mean_norm, 1e-12)
        norm_cap = self.max_norm_ratio * max(r_med, 1e-12)

        out: list[ClientUpdate] = []
        for u in malicious_updates:
            d_m = u.flat_delta.detach().to(dtype=torch.float64) * self.replacement_scale
            m_norm = float(torch.linalg.vector_norm(d_m).item())
            if m_norm <= 1e-12 or h_mean_norm <= 1e-12:
                proj_vec = h_mean
            else:
                cos_cur = float(torch.dot(d_m, u_h).item() / m_norm)
                if cos_cur >= self.min_cosine:
                    proj_vec = d_m
                else:
                    d_perp = d_m - torch.dot(d_m, u_h) * u_h
                    perp_norm = float(torch.linalg.vector_norm(d_perp).item())
                    if perp_norm <= 1e-12:
                        proj_vec = u_h * m_norm
                    else:
                        c_tgt = self.min_cosine
                        sin_tgt = math.sqrt(max(0.0, 1.0 - c_tgt * c_tgt))
                        proj_vec = (c_tgt * u_h + sin_tgt * (d_perp / perp_norm)) * m_norm
            p_norm = float(torch.linalg.vector_norm(proj_vec).item())
            if p_norm > norm_cap and p_norm > 1e-12:
                proj_vec = proj_vec * (norm_cap / p_norm)

            delta = proj_vec.to(device=u.flat_delta.device, dtype=u.flat_delta.dtype)
            out.append(
                self.rebuild_client_update(
                    global_flat_params,
                    u,
                    delta,
                    attack_name=self.name,
                    extra_meta={
                        "inner_attack": self.inner_attack,
                        "max_norm_ratio": self.max_norm_ratio,
                        "min_cosine": self.min_cosine,
                    },
                )
            )
        return out


class SybilAttack(PoisoningAttack):
    """Colluding Sybil clones sharing one near-identical malicious update (`S-02`)."""

    name: str = "sybil"
    requires_round_coordination: bool = True

    def __init__(
        self,
        *,
        mode: str = "sign_flip",
        scale_factor: float = 1.5,
        jitter_std: float = 1e-3,
        trigger_features: Sequence[int] = (3, 6, 8),
        trigger_value: float = 4.5,
        target_class: int = 0,
        poison_ratio: float = 0.5,
    ) -> None:
        m = str(mode).strip().lower()
        if m not in ("sign_flip", "label_flip", "backdoor"):
            raise ValueError(f"Sybil mode must be sign_flip, label_flip, or backdoor; got '{m}'.")
        self.mode = m
        self.scale_factor = float(scale_factor)
        self.jitter_std = float(jitter_std)
        self._inner: PoisoningAttack | None = None
        if m == "label_flip":
            self._inner = LabelFlipAttack(flip_fraction=1.0, bidirectional=True, update_scale=1.0)
        elif m == "backdoor":
            self._inner = BackdoorAttack(
                trigger_features=trigger_features,
                trigger_value=float(trigger_value),
                target_class=int(target_class),
                poison_ratio=float(poison_ratio),
                replacement_scale=1.0,
                collateral_flip_ratio=0.0,
            )

    def poison_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        num_classes: int = 2,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._inner is not None:
            return self._inner.poison_dataset(X, y, num_classes=num_classes, seed=seed)
        return X, y

    def poison_round_updates(
        self,
        global_flat_params: torch.Tensor,
        honest_updates: Sequence[ClientUpdate],
        malicious_updates: Sequence[ClientUpdate],
        *,
        round_idx: int = 0,
        seed: int = 0,
    ) -> list[ClientUpdate]:
        if not malicious_updates:
            return []
        if self.mode == "sign_flip":
            stack = _stack_honest_deltas(honest_updates, malicious_updates)
            base_delta = -self.scale_factor * stack.mean(dim=0)
        else:
            m_stack = torch.stack(
                [u.flat_delta.detach().to(dtype=torch.float64) for u in malicious_updates], dim=0
            )
            base_delta = self.scale_factor * m_stack.mean(dim=0)

        base_norm = float(torch.linalg.vector_norm(base_delta).item())
        out: list[ClientUpdate] = []
        for clone_idx, u in enumerate(malicious_updates):
            if self.jitter_std > 0.0 and base_norm > 1e-12:
                gen = torch.Generator(device="cpu").manual_seed(
                    int(seed) * 10007 + int(round_idx) * 131 + clone_idx
                )
                noise = torch.randn(base_delta.numel(), generator=gen, dtype=torch.float64).to(
                    base_delta.device
                )
                noise = noise / max(float(torch.linalg.vector_norm(noise).item()), 1e-12)
                crafted = base_delta + (self.jitter_std * base_norm) * noise
            else:
                crafted = base_delta
            delta = crafted.to(device=u.flat_delta.device, dtype=u.flat_delta.dtype)
            out.append(
                self.rebuild_client_update(
                    global_flat_params,
                    u,
                    delta,
                    attack_name=self.name,
                    extra_meta={"sybil_mode": self.mode, "clone_index": clone_idx},
                )
            )
        return out


__all__ = [
    "ALIEAttack",
    "DBAAttack",
    "IPMAttack",
    "MinMaxAttack",
    "MinSumAttack",
    "NormBoundedReplacementAttack",
    "SybilAttack",
]
