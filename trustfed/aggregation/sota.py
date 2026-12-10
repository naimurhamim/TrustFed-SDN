"""State-of-the-Art Byzantine-Robust FL Aggregator Baselines (`D-06`, `S-02`, `S-03`).

Implements canonical robust aggregation defenses on TrustFed-SDN's `Aggregator` interface:
  - `KrumAggregator` & `MultiKrumAggregator` (Blanchard et al., NeurIPS 2017)
  - `BulyanAggregator` (El Mhamdi et al., ICML 2018)
  - `RFAAggregator` (Pillutla et al., IEEE TSP 2022)
  - `CenteredClippingAggregator` (Karimireddy et al., ICML 2021)
  - `FoolsGoldAggregator` (Fung et al., RAID 2020) — stateful historical Sybil suppression
  - `FLTrustAggregator` (Cao et al., NDSS 2021) — server clean-root trust bootstrapping
  - `FLAMEAggregator` (Nguyen et al., USENIX Security 2022) — HDBSCAN cosine clustering + noise
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import HDBSCAN

from trustfed.fl.aggregator import AggregationResult, Aggregator, ClientUpdate
from trustfed.models.base import BaseFlowClassifier
from trustfed.models.trainer import get_default_device, set_all_seeds


def _extract_deltas(
    global_flat_params: torch.Tensor,
    updates: Sequence[ClientUpdate],
) -> tuple[torch.Tensor, torch.Tensor]:
    if not updates:
        raise ValueError("Aggregator received an empty updates sequence.")
    device = global_flat_params.device
    ref_global = global_flat_params.detach().to(device=device, dtype=torch.float64)
    deltas: list[torch.Tensor] = []
    for u in updates:
        if u.flat_params.numel() != global_flat_params.numel():
            raise ValueError(
                f"Client '{u.client_id}' flat_params length ({u.flat_params.numel()}) "
                f"!= global_flat_params length ({global_flat_params.numel()})."
            )
        deltas.append(u.flat_params.detach().to(device=device, dtype=torch.float64) - ref_global)
    return ref_global, torch.stack(deltas, dim=0)


def _resolve_byzantine_count(
    k: int,
    byzantine_fraction: float,
    num_byzantine: int | None,
) -> int:
    f = int(num_byzantine) if num_byzantine is not None else int(round(byzantine_fraction * k))
    if k <= 2:
        return 0
    return max(0, min(f, k - 2))


def _krum_scores(delta_stack: torch.Tensor, f: int) -> np.ndarray:
    k = delta_stack.shape[0]
    if k <= 1:
        return np.zeros(k, dtype=np.float64)
    m_nn = min(k - 1, max(1, k - f - 2))
    dists_sq = torch.cdist(delta_stack, delta_stack, p=2).pow(2)
    dists_sq.fill_diagonal_(float("inf"))
    sorted_d, _ = torch.sort(dists_sq, dim=1)
    scores = sorted_d[:, :m_nn].sum(dim=1)
    return scores.detach().cpu().numpy().astype(np.float64)


class KrumAggregator(Aggregator):
    """Single-winner Krum aggregator (Blanchard et al., NeurIPS 2017)."""

    name: str = "krum"

    def __init__(
        self,
        *,
        byzantine_fraction: float = 0.2,
        num_byzantine: int | None = None,
    ) -> None:
        self.byzantine_fraction = float(byzantine_fraction)
        self.num_byzantine = None if num_byzantine is None else int(num_byzantine)

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
    ) -> AggregationResult:
        t0 = time.perf_counter()
        ref_global, stack = _extract_deltas(global_flat_params, updates)
        k = len(updates)
        f = _resolve_byzantine_count(k, self.byzantine_fraction, self.num_byzantine)
        scores = _krum_scores(stack, f)
        winner = int(np.argmin(scores))
        agg_delta = stack[winner]
        weights = {updates[i].client_id: (1.0 if i == winner else 0.0) for i in range(k)}
        return AggregationResult(
            new_global_flat_params=(ref_global + agg_delta).to(dtype=global_flat_params.dtype),
            aggregation_time_sec=float(time.perf_counter() - t0),
            accepted_clients=[updates[winner].client_id],
            rejected_clients=[updates[i].client_id for i in range(k) if i != winner],
            weights=weights,
            metadata={"aggregator": self.name, "f": f, "krum_scores": scores.tolist()},
        )


class MultiKrumAggregator(Aggregator):
    """Multi-Krum averaging top `m` lowest-Krum-score updates (Blanchard et al., 2017)."""

    name: str = "multi_krum"

    def __init__(
        self,
        *,
        byzantine_fraction: float = 0.2,
        num_byzantine: int | None = None,
        num_selected: int | None = None,
    ) -> None:
        self.byzantine_fraction = float(byzantine_fraction)
        self.num_byzantine = None if num_byzantine is None else int(num_byzantine)
        self.num_selected = None if num_selected is None else int(num_selected)

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
    ) -> AggregationResult:
        t0 = time.perf_counter()
        ref_global, stack = _extract_deltas(global_flat_params, updates)
        k = len(updates)
        f = _resolve_byzantine_count(k, self.byzantine_fraction, self.num_byzantine)
        m_sel = self.num_selected if self.num_selected is not None else max(1, k - f)
        m_sel = max(1, min(k, int(m_sel)))
        scores = _krum_scores(stack, f)
        ranked = np.argsort(scores, kind="mergesort")
        selected = sorted(int(idx) for idx in ranked[:m_sel])
        sel_set = set(selected)
        agg_delta = stack[selected].mean(dim=0)
        w = 1.0 / float(len(selected))
        weights = {updates[i].client_id: (w if i in sel_set else 0.0) for i in range(k)}
        return AggregationResult(
            new_global_flat_params=(ref_global + agg_delta).to(dtype=global_flat_params.dtype),
            aggregation_time_sec=float(time.perf_counter() - t0),
            accepted_clients=[updates[i].client_id for i in selected],
            rejected_clients=[updates[i].client_id for i in range(k) if i not in sel_set],
            weights=weights,
            metadata={"aggregator": self.name, "f": f, "num_selected": len(selected)},
        )


class BulyanAggregator(Aggregator):
    """Bulyan iterative-Krum selection + coordinate trimmed mean (El Mhamdi et al., 2018)."""

    name: str = "bulyan"

    def __init__(
        self,
        *,
        byzantine_fraction: float = 0.2,
        num_byzantine: int | None = None,
    ) -> None:
        self.byzantine_fraction = float(byzantine_fraction)
        self.num_byzantine = None if num_byzantine is None else int(num_byzantine)

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
    ) -> AggregationResult:
        t0 = time.perf_counter()
        ref_global, stack = _extract_deltas(global_flat_params, updates)
        k = len(updates)
        f = _resolve_byzantine_count(k, self.byzantine_fraction, self.num_byzantine)
        theta = max(1, k - 2 * f)

        remaining = list(range(k))
        selected: list[int] = []
        while len(selected) < theta and remaining:
            sub_stack = stack[remaining]
            f_rem = min(f, max(0, len(remaining) - 2))
            sub_scores = _krum_scores(sub_stack, f_rem)
            best_pos = int(np.argmin(sub_scores))
            selected.append(remaining.pop(best_pos))

        sel_stack = stack[selected]
        n_sel = len(selected)
        beta_k = min(f, max(0, (n_sel - 1) // 2))
        if beta_k > 0 and 2 * beta_k < n_sel:
            sorted_vals, _ = torch.sort(sel_stack, dim=0)
            agg_delta = sorted_vals[beta_k : n_sel - beta_k, :].mean(dim=0)
        else:
            agg_delta = sel_stack.mean(dim=0)

        sel_set = set(selected)
        w = 1.0 / float(max(1, n_sel - 2 * beta_k))
        weights = {updates[i].client_id: (w if i in sel_set else 0.0) for i in range(k)}
        return AggregationResult(
            new_global_flat_params=(ref_global + agg_delta).to(dtype=global_flat_params.dtype),
            aggregation_time_sec=float(time.perf_counter() - t0),
            accepted_clients=[updates[i].client_id for i in sorted(selected)],
            rejected_clients=[updates[i].client_id for i in range(k) if i not in sel_set],
            weights=weights,
            metadata={"aggregator": self.name, "f": f, "theta": n_sel, "beta_k": beta_k},
        )


class RFAAggregator(Aggregator):
    """Robust Federated Aggregation via smoothed Weiszfeld geometric median (Pillutla et al.)."""

    name: str = "rfa"

    def __init__(self, *, max_iter: int = 8, nu: float = 1e-5) -> None:
        if int(max_iter) < 1 or float(nu) <= 0.0:
            raise ValueError("max_iter must be >= 1 and nu > 0.")
        self.max_iter = int(max_iter)
        self.nu = float(nu)

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
    ) -> AggregationResult:
        t0 = time.perf_counter()
        ref_global, stack = _extract_deltas(global_flat_params, updates)
        k = len(updates)
        samples = torch.tensor(
            [float(max(1, u.num_samples)) for u in updates],
            dtype=torch.float64,
            device=stack.device,
        )
        alphas = samples / samples.sum()
        v = torch.sum(alphas.unsqueeze(1) * stack, dim=0)

        weights_t = alphas
        for _ in range(self.max_iter):
            dists = torch.linalg.vector_norm(stack - v.unsqueeze(0), dim=1).clamp(min=self.nu)
            betas = alphas / dists
            weights_t = betas / betas.sum().clamp(min=1e-12)
            v = torch.sum(weights_t.unsqueeze(1) * stack, dim=0)

        w_list = weights_t.detach().cpu().tolist()
        weights = {updates[i].client_id: float(w_list[i]) for i in range(k)}
        return AggregationResult(
            new_global_flat_params=(ref_global + v).to(dtype=global_flat_params.dtype),
            aggregation_time_sec=float(time.perf_counter() - t0),
            accepted_clients=[u.client_id for u in updates],
            rejected_clients=[],
            weights=weights,
            metadata={"aggregator": self.name, "max_iter": self.max_iter},
        )


class CenteredClippingAggregator(Aggregator):
    """Iterative Centered Clipping aggregator (Karimireddy et al., ICML 2021)."""

    name: str = "centered_clipping"

    def __init__(
        self,
        *,
        clip_factor: float = 1.5,
        tau: float | None = None,
        num_iters: int = 3,
    ) -> None:
        if int(num_iters) < 1 or float(clip_factor) <= 0.0:
            raise ValueError("num_iters >= 1 and clip_factor > 0 required.")
        self.clip_factor = float(clip_factor)
        self.tau = None if tau is None else float(tau)
        self.num_iters = int(num_iters)

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
    ) -> AggregationResult:
        t0 = time.perf_counter()
        ref_global, stack = _extract_deltas(global_flat_params, updates)
        k = len(updates)
        norms = torch.linalg.vector_norm(stack, dim=1)
        pos_norms = norms[norms > 1e-12]
        r_med = float(torch.median(pos_norms).item()) if pos_norms.numel() > 0 else 1.0
        eff_tau = float(self.tau) if self.tau is not None else self.clip_factor * r_med

        v = torch.zeros_like(ref_global)
        for _ in range(self.num_iters):
            diff = stack - v.unsqueeze(0)
            d_norms = torch.linalg.vector_norm(diff, dim=1)
            scales = torch.clamp(eff_tau / d_norms.clamp(min=1e-12), max=1.0)
            step = torch.mean(diff * scales.unsqueeze(1), dim=0)
            v = v + step

        weights = {u.client_id: 1.0 / float(k) for u in updates}
        return AggregationResult(
            new_global_flat_params=(ref_global + v).to(dtype=global_flat_params.dtype),
            aggregation_time_sec=float(time.perf_counter() - t0),
            accepted_clients=[u.client_id for u in updates],
            rejected_clients=[],
            weights=weights,
            metadata={"aggregator": self.name, "tau": eff_tau, "num_iters": self.num_iters},
        )


class FoolsGoldAggregator(Aggregator):
    """Stateful FoolsGold Sybil-resistant aggregator (Fung et al., RAID 2020)."""

    name: str = "foolsgold"

    def __init__(self, *, kappa: float = 1.0, use_pardoning: bool = True) -> None:
        if float(kappa) <= 0.0:
            raise ValueError(f"kappa must be > 0, got {kappa}.")
        self.kappa = float(kappa)
        self.use_pardoning = bool(use_pardoning)
        self._history: dict[str, torch.Tensor] = {}

    def reset_state(self) -> None:
        """Clear accumulated per-client update history between independent runs."""
        self._history.clear()

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
    ) -> AggregationResult:
        t0 = time.perf_counter()
        ref_global, stack = _extract_deltas(global_flat_params, updates)
        k = len(updates)

        hist_vecs: list[torch.Tensor] = []
        for idx, u in enumerate(updates):
            cid = u.client_id
            d_cpu = stack[idx].detach().to(device="cpu", dtype=torch.float64)
            prev = self._history.get(cid)
            updated = d_cpu if prev is None or prev.numel() != d_cpu.numel() else (prev + d_cpu)
            self._history[cid] = updated
            hist_vecs.append(updated)

        hist_mat = torch.stack(hist_vecs, dim=0)
        h_norms = torch.linalg.vector_norm(hist_mat, dim=1).clamp(min=1e-12)
        unit_h = hist_mat / h_norms.unsqueeze(1)
        cs = torch.mm(unit_h, unit_h.t()).numpy().astype(np.float64)
        np.fill_diagonal(cs, 0.0)
        cs = np.clip(cs, 0.0, 1.0)

        v_vec = np.max(cs, axis=1)
        if self.use_pardoning and k > 1:
            for i in range(k):
                for j in range(k):
                    if i == j:
                        continue
                    if v_vec[j] > v_vec[i] and v_vec[j] > 1e-12:
                        cs[i, j] *= v_vec[i] / v_vec[j]

        wv = 1.0 - np.max(cs, axis=1)
        wv = np.clip(wv, 0.0, 1.0)
        max_wv = float(np.max(wv)) if len(wv) > 0 else 1.0
        if max_wv > 1e-12:
            wv = wv / max_wv

        rescaled = np.zeros_like(wv)
        for i, val in enumerate(wv):
            if val >= 1.0 - 1e-12:
                rescaled[i] = 1.0
            elif val <= 1e-12:
                rescaled[i] = 0.0
            else:
                logit = self.kappa * (math.log(val / (1.0 - val)) + 0.5)
                rescaled[i] = float(np.clip(logit, 0.0, 1.0))

        w_sum = float(np.sum(rescaled))
        if w_sum <= 1e-12:
            norm_w = np.full(k, 1.0 / float(k), dtype=np.float64)
        else:
            norm_w = rescaled / w_sum

        w_tensor = torch.as_tensor(norm_w, dtype=torch.float64, device=stack.device)
        agg_delta = torch.sum(w_tensor.unsqueeze(1) * stack, dim=0)
        w_thresh = 0.05 * float(np.max(norm_w)) if np.max(norm_w) > 0 else 0.0
        accepted = [updates[i].client_id for i in range(k) if norm_w[i] >= w_thresh]
        rejected = [updates[i].client_id for i in range(k) if norm_w[i] < w_thresh]
        weights = {updates[i].client_id: float(norm_w[i]) for i in range(k)}
        return AggregationResult(
            new_global_flat_params=(ref_global + agg_delta).to(dtype=global_flat_params.dtype),
            aggregation_time_sec=float(time.perf_counter() - t0),
            accepted_clients=accepted,
            rejected_clients=rejected,
            weights=weights,
            metadata={"aggregator": self.name, "raw_weights": rescaled.tolist()},
        )


class FLTrustAggregator(Aggregator):
    """Server-root-bootstrapped FLTrust aggregator (Cao et al., NDSS 2021)."""

    name: str = "fltrust"

    def __init__(
        self,
        *,
        root_model: BaseFlowClassifier,
        X_root: np.ndarray,
        y_root: np.ndarray,
        root_epochs: int = 2,
        root_batch_size: int = 64,
        root_lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        device: torch.device | None = None,
        seed: int = 0,
    ) -> None:
        if len(X_root) == 0 or len(X_root) != len(y_root):
            raise ValueError("FLTrustAggregator requires non-empty matched X_root and y_root.")
        self.device = device if device is not None else get_default_device(prefer_gpu=True)
        self.root_model = root_model.to(self.device)
        self.X_root_t = torch.as_tensor(np.asarray(X_root, dtype=np.float32), device=self.device)
        self.y_root_t = torch.as_tensor(np.asarray(y_root, dtype=np.int64), device=self.device)
        self.root_epochs = max(1, int(root_epochs))
        self.root_batch_size = max(1, int(root_batch_size))
        self.root_lr = float(root_lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)

    def _compute_root_delta(self, global_flat_params: torch.Tensor, round_idx: int) -> torch.Tensor:
        r_seed = self.seed * 1009 + int(round_idx) * 37 + 7
        set_all_seeds(r_seed)
        self.root_model.set_flat_params(global_flat_params.detach().to(device=self.device))
        self.root_model.train()
        opt = torch.optim.Adam(
            self.root_model.parameters(),
            lr=self.root_lr,
            weight_decay=self.weight_decay,
            fused=(self.device.type == "cuda"),
        )
        crit = nn.CrossEntropyLoss()
        gen = torch.Generator(device="cpu").manual_seed(r_seed)
        n_root = len(self.X_root_t)
        for _ in range(self.root_epochs):
            perm = torch.randperm(n_root, generator=gen).to(self.device)
            xs = self.X_root_t.index_select(0, perm)
            ys = self.y_root_t.index_select(0, perm)
            for s in range(0, n_root, self.root_batch_size):
                opt.zero_grad(set_to_none=True)
                loss = crit(
                    self.root_model(xs[s : s + self.root_batch_size]),
                    ys[s : s + self.root_batch_size],
                )
                loss.backward()
                opt.step()
        root_new = self.root_model.get_flat_params().to(
            device=global_flat_params.device, dtype=torch.float64
        )
        ref = global_flat_params.detach().to(device=global_flat_params.device, dtype=torch.float64)
        return root_new - ref

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
    ) -> AggregationResult:
        t0 = time.perf_counter()
        ref_global, stack = _extract_deltas(global_flat_params, updates)
        k = len(updates)
        r_idx = int(updates[0].round_idx)
        g0 = self._compute_root_delta(global_flat_params, r_idx)
        g0_norm = float(torch.linalg.vector_norm(g0).item())

        c_norms = torch.linalg.vector_norm(stack, dim=1)
        cos_vals: list[float] = []
        ts_vals: list[float] = []
        norm_deltas: list[torch.Tensor] = []
        for i in range(k):
            ni = float(c_norms[i].item())
            if ni <= 1e-12 or g0_norm <= 1e-12:
                c_val = 0.0
                norm_d = torch.zeros_like(g0)
            else:
                c_val = float(torch.dot(stack[i], g0).item() / (ni * g0_norm))
                norm_d = stack[i] * (g0_norm / ni)
            cos_vals.append(c_val)
            ts_vals.append(max(0.0, c_val))
            norm_deltas.append(norm_d)

        ts_arr = np.asarray(ts_vals, dtype=np.float64)
        ts_sum = float(np.sum(ts_arr))
        if ts_sum > 1e-12:
            norm_w = ts_arr / ts_sum
            norm_stack = torch.stack(norm_deltas, dim=0)
            w_t = torch.as_tensor(norm_w, dtype=torch.float64, device=stack.device)
            agg_delta = torch.sum(w_t.unsqueeze(1) * norm_stack, dim=0)
        else:
            norm_w = np.zeros(k, dtype=np.float64)
            agg_delta = g0

        accepted = [updates[i].client_id for i in range(k) if ts_vals[i] > 0.0]
        rejected = [updates[i].client_id for i in range(k) if ts_vals[i] <= 0.0]
        weights = {updates[i].client_id: float(norm_w[i]) for i in range(k)}
        return AggregationResult(
            new_global_flat_params=(ref_global + agg_delta).to(dtype=global_flat_params.dtype),
            aggregation_time_sec=float(time.perf_counter() - t0),
            accepted_clients=accepted,
            rejected_clients=rejected,
            weights=weights,
            metadata={
                "aggregator": self.name,
                "root_norm": g0_norm,
                "trust_scores": {updates[i].client_id: ts_vals[i] for i in range(k)},
            },
        )


class FLAMEAggregator(Aggregator):
    """HDBSCAN cosine clustering + adaptive norm clipping + DP smoothing (Nguyen et al., 2022)."""

    name: str = "flame"

    def __init__(
        self,
        *,
        min_cluster_size: int | None = None,
        noise_scale: float = 0.001,
        seed: int = 0,
    ) -> None:
        self.min_cluster_size = None if min_cluster_size is None else int(min_cluster_size)
        self.noise_scale = float(noise_scale)
        self.seed = int(seed)

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
    ) -> AggregationResult:
        t0 = time.perf_counter()
        ref_global, stack = _extract_deltas(global_flat_params, updates)
        k = len(updates)
        norms = torch.linalg.vector_norm(stack, dim=1)
        pos_norms = norms[norms > 1e-12]
        s_t = float(torch.median(pos_norms).item()) if pos_norms.numel() > 0 else 1.0

        unit = stack / norms.clamp(min=1e-12).unsqueeze(1)
        cos_mat = torch.mm(unit, unit.t()).detach().cpu().numpy().astype(np.float64)
        dist_mat = np.clip(1.0 - cos_mat, 0.0, 2.0)
        dist_mat = 0.5 * (dist_mat + dist_mat.T)
        np.fill_diagonal(dist_mat, 0.0)

        eff_mcs = self.min_cluster_size if self.min_cluster_size is not None else max(2, k // 2 + 1)
        eff_mcs = max(2, eff_mcs)

        if k < eff_mcs:
            selected = list(range(k))
        else:
            labels = HDBSCAN(min_cluster_size=eff_mcs, metric="precomputed", copy=True).fit_predict(
                dist_mat
            )
            unique_pos = [int(lbl) for lbl in set(labels.tolist()) if int(lbl) >= 0]
            if unique_pos:
                counts = {lbl: int(np.sum(labels == lbl)) for lbl in unique_pos}
                best_lbl = max(unique_pos, key=lambda lbl: counts[lbl])
                selected = [i for i in range(k) if int(labels[i]) == best_lbl]
            else:
                # Fallback when HDBSCAN treats all peers as noise: pick top majority core by cosine
                mean_cos = np.array(
                    [float(np.mean(np.delete(cos_mat[i], i))) if k > 1 else 1.0 for i in range(k)]
                )
                top_k = min(k, (k // 2) + 1)
                selected = sorted(int(idx) for idx in np.argsort(mean_cos)[-top_k:])

        sel_set = set(selected)
        clipped: list[torch.Tensor] = []
        for idx in selected:
            r_i = float(norms[idx].item())
            scale = min(1.0, s_t / max(r_i, 1e-12)) if s_t > 0.0 else 1.0
            clipped.append(stack[idx] * scale)
        agg_delta = torch.stack(clipped, dim=0).mean(dim=0)

        if self.noise_scale > 0.0 and s_t > 0.0:
            r_idx = int(updates[0].round_idx)
            gen = torch.Generator(device="cpu").manual_seed(self.seed + 1009 * r_idx + 13)
            noise = torch.randn(agg_delta.numel(), generator=gen, dtype=torch.float64).to(
                agg_delta.device
            )
            agg_delta = agg_delta + (self.noise_scale * s_t) * noise

        w = 1.0 / float(len(selected))
        weights = {updates[i].client_id: (w if i in sel_set else 0.0) for i in range(k)}
        return AggregationResult(
            new_global_flat_params=(ref_global + agg_delta).to(dtype=global_flat_params.dtype),
            aggregation_time_sec=float(time.perf_counter() - t0),
            accepted_clients=[updates[i].client_id for i in selected],
            rejected_clients=[updates[i].client_id for i in range(k) if i not in sel_set],
            weights=weights,
            metadata={"aggregator": self.name, "median_clip_norm": s_t, "eff_mcs": eff_mcs},
        )


__all__ = [
    "BulyanAggregator",
    "CenteredClippingAggregator",
    "FLAMEAggregator",
    "FLTrustAggregator",
    "FoolsGoldAggregator",
    "KrumAggregator",
    "MultiKrumAggregator",
    "RFAAggregator",
]
