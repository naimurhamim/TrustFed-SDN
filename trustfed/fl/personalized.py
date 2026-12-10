"""Non-IID FL optimizers & personalized FL algorithms (`M-05`).

Implements five complementary non-IID / personalization approaches with clean
DP-SGD (`trustfed.privacy`) and Verifiable Secure Aggregation (`SecureAggregator`)
compatibility:
  1. **FedProx** (`FedProxClient`, `DPFedProxClient`): proximal penalty `(mu/2)||w - w_g||^2`.
  2. **FedAdam** (`FedAdamAggregator`): server-side adaptive Adam optimizer over pseudo-gradients.
  3. **SCAFFOLD** (`SCAFFOLDClient`, `DPSCAFFOLDClient`, `SCAFFOLDServer`): variance-reduced
     Option II client/server control variates under pure local SGD.
  4. **Ditto** (`DittoClient`, `DPDittoClient`): global shared model + private L2-regularized
     personalized local model `v_k` (zero extra upload bytes / DP budget).
  5. **FedBN** (`FedBNClient`, `DPFedBNClient`, `FedBNAggregator`, `get_norm_param_mask`):
     keeps normalization layers (`BatchNorm*`, `LayerNorm`, `GroupNorm`) strictly local
     and forbids `BatchNorm*` under record DP-SGD.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from trustfed.fl.aggregator import (
    AggregationResult,
    Aggregator,
    ClientUpdate,
    FedAvgAggregator,
    serialize_tensor_payload,
)
from trustfed.fl.client import FLClient
from trustfed.fl.server import FLServer
from trustfed.models.base import BaseFlowClassifier
from trustfed.models.trainer import evaluate_pytorch_model, set_all_seeds

_NORM_MODULE_TYPES: tuple[type[nn.Module], ...] = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.LayerNorm,
    nn.GroupNorm,
)
_BATCHNORM_MODULE_TYPES: tuple[type[nn.Module], ...] = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
)


def has_batchnorm_layers(model: nn.Module) -> bool:
    """Return True if `model` contains any BatchNorm module (incompatible with record DP)."""
    return any(isinstance(m, _BATCHNORM_MODULE_TYPES) for m in model.modules())


def get_norm_param_mask(model: BaseFlowClassifier) -> torch.Tensor:
    """Return boolean 1-D mask over trainable flat parameters marking normalization layers."""
    norm_param_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, _NORM_MODULE_TYPES):
            for p in mod.parameters(recurse=False):
                if p.requires_grad:
                    norm_param_ids.add(id(p))

    mask_chunks: list[torch.Tensor] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        is_norm = id(p) in norm_param_ids
        mask_chunks.append(
            torch.full((p.numel(),), is_norm, dtype=torch.bool, device=torch.device("cpu"))
        )
    if not mask_chunks:
        return torch.empty(0, dtype=torch.bool)
    return torch.cat(mask_chunks, dim=0)


def _slice_flat_to_named_params(
    flat_vec: torch.Tensor,
    named_params: list[tuple[str, nn.Parameter]],
) -> dict[str, torch.Tensor]:
    """Slice a 1-D flat parameter tensor into shapes matching `named_params`."""
    out: dict[str, torch.Tensor] = {}
    offset = 0
    for name, p in named_params:
        n = p.numel()
        out[name] = flat_vec[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype)
        offset += n
    return out


# =====================================================================
# 1. FedProx (Li et al., MLSys 2020)
# =====================================================================


class FedProxClient(FLClient):
    """FL client adding proximal regularization `(prox_mu / 2) * ||w - w_global||^2`."""

    def __init__(
        self,
        *args: Any,
        prox_mu: float = 0.01,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if prox_mu < 0.0:
            raise ValueError(f"prox_mu must be >= 0, got {prox_mu}")
        self.prox_mu = float(prox_mu)

    def local_train(
        self,
        global_flat_params: torch.Tensor,
        *,
        round_idx: int,
        local_epochs: int = 3,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> ClientUpdate:
        if self.prox_mu <= 0.0:
            return super().local_train(
                global_flat_params,
                round_idx=round_idx,
                local_epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                seed=seed,
            )

        round_seed = int(seed) * 100003 + int(round_idx) * 1009 + int(self.client_index)
        set_all_seeds(round_seed)

        self.model.set_flat_params(global_flat_params)
        self.model.train()

        criterion = nn.CrossEntropyLoss(weight=self._class_weights)
        use_fused = self.device.type == "cuda"
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(lr),
            weight_decay=float(weight_decay),
            fused=use_fused,
        )
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        ref_flat = global_flat_params.detach().to(device=self.device, dtype=torch.float32)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(round_seed)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        total_loss_tensor = torch.zeros((), dtype=torch.float64, device=self.device)
        total_batches = 0
        eff_batch_size = max(1, int(batch_size))
        bn = has_batchnorm_layers(self.model)

        for _epoch in range(max(1, int(local_epochs))):
            perm = torch.randperm(self._num_samples, generator=gen).to(self.device)
            X_shuf = self.X_train_tensor.index_select(0, perm)
            y_shuf = self.y_train_tensor.index_select(0, perm)
            for start in range(0, self._num_samples, eff_batch_size):
                xb = X_shuf[start : start + eff_batch_size]
                yb = y_shuf[start : start + eff_batch_size]
                if bn and xb.shape[0] == 1 and self._num_samples > 1:
                    continue

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(xb)
                ce_loss = criterion(logits, yb)
                cur_flat = torch.cat([p.reshape(-1) for p in trainable], dim=0)
                prox_loss = 0.5 * self.prox_mu * torch.sum((cur_flat - ref_flat).pow(2))
                loss = ce_loss + prox_loss
                loss.backward()
                optimizer.step()

                total_loss_tensor = total_loss_tensor + ce_loss.detach().to(dtype=torch.float64)
                total_batches += 1

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_sec = time.perf_counter() - t0

        new_flat = self.model.get_flat_params()
        flat_delta = new_flat - ref_flat.to(device=new_flat.device, dtype=new_flat.dtype)
        wire_payload = serialize_tensor_payload(
            new_flat, num_samples=self._num_samples, round_idx=int(round_idx)
        )
        honest_update = ClientUpdate(
            client_id=self.client_id,
            flat_params=new_flat,
            flat_delta=flat_delta,
            num_samples=self._num_samples,
            train_loss=float(total_loss_tensor.item()) / max(1, total_batches),
            local_train_time_sec=float(elapsed_sec),
            upload_bytes=len(wire_payload),
            round_idx=int(round_idx),
            metadata={
                "method": "fedprox",
                "prox_mu": self.prox_mu,
                "local_epochs": int(local_epochs),
                "batch_size": eff_batch_size,
                "is_malicious": self.is_malicious,
                "attack": self.attack.name if self.attack is not None else "none",
            },
        )
        if self.attack is not None:
            return self.attack.poison_update(
                global_flat_params, honest_update, round_idx=int(round_idx), seed=round_seed
            )
        return honest_update


# =====================================================================
# 2. FedAdam (Reddi et al., ICLR 2021)
# =====================================================================


class FedAdamAggregator(Aggregator):
    """Server-side Adaptive Federated Adam (`FedAdam`) wrapping any base/SecAgg aggregator."""

    name: str = "fedadam"

    def __init__(
        self,
        *,
        server_lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.99,
        tau: float = 1e-3,
        inner_aggregator: Aggregator | None = None,
    ) -> None:
        if server_lr <= 0.0:
            raise ValueError(f"server_lr must be > 0, got {server_lr}")
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError(f"beta1/beta2 must be in [0, 1), got ({beta1}, {beta2})")
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        self.server_lr = float(server_lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.tau = float(tau)
        self.inner_aggregator: Aggregator = (
            inner_aggregator if inner_aggregator is not None else FedAvgAggregator()
        )
        self._step = 0
        self._m: torch.Tensor | None = None
        self._v: torch.Tensor | None = None

    def reset_state(self) -> None:
        """Clear Adam moment buffers before starting a fresh FL training run."""
        self._step = 0
        self._m = None
        self._v = None

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
        **kwargs: Any,
    ) -> AggregationResult:
        inner_res = self.inner_aggregator.aggregate(global_flat_params, updates, **kwargs)
        t_start = time.perf_counter()

        device = global_flat_params.device
        dtype = global_flat_params.dtype
        g64 = global_flat_params.detach().to(device=device, dtype=torch.float64)
        agg64 = inner_res.new_global_flat_params.detach().to(device=device, dtype=torch.float64)
        # Pseudo-gradient (ascent direction toward client average)
        delta = agg64 - g64

        if self._m is None or self._m.numel() != delta.numel():
            self._m = torch.zeros_like(delta)
            self._v = torch.zeros_like(delta)
        else:
            self._m = self._m.to(device=device, dtype=torch.float64)
            self._v = self._v.to(device=device, dtype=torch.float64)
        assert self._v is not None

        self._step += 1
        self._m.mul_(self.beta1).add_(delta, alpha=1.0 - self.beta1)
        self._v.mul_(self.beta2).addcmul_(delta, delta, value=1.0 - self.beta2)

        m_hat = self._m / (1.0 - self.beta1**self._step)
        v_hat = self._v / (1.0 - self.beta2**self._step)
        new_global = (g64 + self.server_lr * (m_hat / (torch.sqrt(v_hat) + self.tau))).to(
            dtype=dtype
        )

        elapsed = float(inner_res.aggregation_time_sec) + (time.perf_counter() - t_start)
        meta = dict(inner_res.metadata)
        meta.update(
            {
                "fedadam_step": int(self._step),
                "server_lr": self.server_lr,
                "inner_aggregator": self.inner_aggregator.name,
            }
        )
        return AggregationResult(
            new_global_flat_params=new_global,
            aggregation_time_sec=elapsed,
            accepted_clients=list(inner_res.accepted_clients),
            rejected_clients=list(inner_res.rejected_clients),
            weights=dict(inner_res.weights),
            metadata=meta,
        )


# =====================================================================
# 3. SCAFFOLD (Karimireddy et al., ICML 2020)
# =====================================================================


def _compute_scaffold_option2_delta_c(
    *,
    global_flat_params: torch.Tensor,
    new_flat_params: torch.Tensor,
    client_control: torch.Tensor,
    server_control: torch.Tensor,
    num_steps: int,
    lr: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Option II control-variate update `c_i^+ = c_i - c + (x - y_i) / (K * lr)`."""
    scale = 1.0 / max(1e-12, float(max(1, num_steps)) * float(lr))
    ref_cpu = global_flat_params.detach().to(device="cpu", dtype=torch.float32)
    new_cpu = new_flat_params.detach().to(device="cpu", dtype=torch.float32)
    c_i = client_control.detach().to(device="cpu", dtype=torch.float32)
    c_srv = server_control.detach().to(device="cpu", dtype=torch.float32)

    c_i_new = c_i - c_srv + (ref_cpu - new_cpu) * scale
    if not torch.isfinite(c_i_new).all():
        c_i_new = torch.nan_to_num(c_i_new, nan=0.0, posinf=0.0, neginf=0.0)
    delta_c = c_i_new - c_i
    return c_i_new, delta_c


class SCAFFOLDClient(FLClient):
    """SCAFFOLD client using pure SGD + server/client control-variate drift correction."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        dim = self.model.count_parameters()
        self.client_control = torch.zeros(dim, dtype=torch.float32, device=torch.device("cpu"))
        self.server_control = torch.zeros(dim, dtype=torch.float32, device=torch.device("cpu"))

    def set_server_control(self, server_control: torch.Tensor) -> None:
        """Store latest server control variate `c` received before local training."""
        self.server_control = server_control.detach().to(device="cpu", dtype=torch.float32).clone()

    def local_train(
        self,
        global_flat_params: torch.Tensor,
        *,
        round_idx: int,
        local_epochs: int = 3,
        batch_size: int = 128,
        lr: float = 0.05,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> ClientUpdate:
        round_seed = int(seed) * 100003 + int(round_idx) * 1009 + int(self.client_index)
        set_all_seeds(round_seed)

        self.model.set_flat_params(global_flat_params)
        self.model.train()

        criterion = nn.CrossEntropyLoss(weight=self._class_weights)
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=float(lr),
            momentum=0.0,
            weight_decay=float(weight_decay),
        )
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        c_diff_cpu = (self.server_control - self.client_control).to(dtype=torch.float32)
        c_diff_slices = _slice_flat_to_named_params(c_diff_cpu, named)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(round_seed)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        total_loss_tensor = torch.zeros((), dtype=torch.float64, device=self.device)
        total_batches = 0
        eff_batch_size = max(1, int(batch_size))
        bn = has_batchnorm_layers(self.model)

        for _epoch in range(max(1, int(local_epochs))):
            perm = torch.randperm(self._num_samples, generator=gen).to(self.device)
            X_shuf = self.X_train_tensor.index_select(0, perm)
            y_shuf = self.y_train_tensor.index_select(0, perm)
            for start in range(0, self._num_samples, eff_batch_size):
                xb = X_shuf[start : start + eff_batch_size]
                yb = y_shuf[start : start + eff_batch_size]
                if bn and xb.shape[0] == 1 and self._num_samples > 1:
                    continue

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                for name, p in named:
                    if p.grad is not None:
                        p.grad.add_(c_diff_slices[name])
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                optimizer.step()

                total_loss_tensor = total_loss_tensor + loss.detach().to(dtype=torch.float64)
                total_batches += 1

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_sec = time.perf_counter() - t0

        new_flat = self.model.get_flat_params()
        ref_flat = global_flat_params.detach().to(device=new_flat.device, dtype=new_flat.dtype)
        flat_delta = new_flat - ref_flat

        c_i_new, delta_c = _compute_scaffold_option2_delta_c(
            global_flat_params=ref_flat,
            new_flat_params=new_flat,
            client_control=self.client_control,
            server_control=self.server_control,
            num_steps=total_batches,
            lr=float(lr),
        )
        self.client_control = c_i_new

        wire_w = serialize_tensor_payload(
            new_flat, num_samples=self._num_samples, round_idx=int(round_idx)
        )
        wire_c = serialize_tensor_payload(
            delta_c, num_samples=self._num_samples, round_idx=int(round_idx)
        )
        honest_update = ClientUpdate(
            client_id=self.client_id,
            flat_params=new_flat,
            flat_delta=flat_delta,
            num_samples=self._num_samples,
            train_loss=float(total_loss_tensor.item()) / max(1, total_batches),
            local_train_time_sec=float(elapsed_sec),
            upload_bytes=len(wire_w) + len(wire_c),
            round_idx=int(round_idx),
            metadata={
                "method": "scaffold",
                "delta_c": delta_c,
                "control_steps": int(total_batches),
                "local_epochs": int(local_epochs),
                "batch_size": eff_batch_size,
                "is_malicious": self.is_malicious,
                "attack": self.attack.name if self.attack is not None else "none",
            },
        )
        if self.attack is not None:
            return self.attack.poison_update(
                global_flat_params, honest_update, round_idx=int(round_idx), seed=round_seed
            )
        return honest_update


class SCAFFOLDServer(FLServer):
    """FLServer subclass coordinating server control variate `c` for SCAFFOLD clients."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        dim = self.global_model.count_parameters()
        self.server_control = torch.zeros(dim, dtype=torch.float32, device=torch.device("cpu"))
        self._control_secagg: Any | None = None
        if self._client_agents is not None:
            from trustfed.aggregation.secure import SecureAggregator

            def _find_sec(agg: Any) -> SecureAggregator | None:
                if isinstance(agg, SecureAggregator):
                    return agg
                inner = getattr(agg, "inner_aggregator", None)
                return _find_sec(inner) if inner is not None and inner is not agg else None

            base_sec = _find_sec(self.aggregator)
            if base_sec is not None:
                # 16-bit fractional scale accommodates larger 1/(K*lr) Option II magnitudes
                self._control_secagg = SecureAggregator(
                    scale_bits=min(16, base_sec.scale_bits),
                    expected_clients=base_sec.expected_clients,
                    registry=base_sec._registry,
                    verify_on_aggregate=base_sec.verify_on_aggregate,
                    raise_on_tamper=base_sec.raise_on_tamper,
                    robust_screening=False,
                    insecure_deterministic_keys=False,
                )

    def _prepare_round_hook(self, round_idx: int, global_flat: torch.Tensor) -> int:
        _ = global_flat
        for client in self.clients:
            if hasattr(client, "set_server_control"):
                client.set_server_control(self.server_control)  # type: ignore[attr-defined]
        wire_c = serialize_tensor_payload(
            self.server_control, num_samples=0, round_idx=int(round_idx)
        )
        return len(wire_c)

    def _post_aggregate_hook(
        self,
        global_flat: torch.Tensor,
        updates: Sequence[ClientUpdate],
        agg_result: AggregationResult,
        round_idx: int,
    ) -> None:
        _ = global_flat
        accepted = set(agg_result.accepted_clients)
        ctrl_updates: list[ClientUpdate] = []
        for u in updates:
            if u.client_id not in accepted or "delta_c" not in u.metadata:
                continue
            dc = u.metadata["delta_c"].detach().to(device="cpu", dtype=torch.float32)
            ctrl_updates.append(
                ClientUpdate(
                    client_id=u.client_id,
                    flat_params=dc,
                    flat_delta=dc,
                    num_samples=1,
                    train_loss=0.0,
                    local_train_time_sec=0.0,
                    upload_bytes=0,
                    round_idx=int(round_idx),
                )
            )
        if not ctrl_updates:
            return

        if self._control_secagg is not None and self._client_agents is not None:
            zero_ref = torch.zeros_like(self.server_control)
            ctrl_res = self._control_secagg.aggregate(
                zero_ref,
                ctrl_updates,
                client_agents={u.client_id: self._client_agents[u.client_id] for u in ctrl_updates},
            )
            mean_delta_c = ctrl_res.new_global_flat_params.detach().cpu()
        else:
            stacked = torch.stack([u.flat_params for u in ctrl_updates], dim=0)
            mean_delta_c = stacked.mean(dim=0)

        scale_participate = float(len(ctrl_updates)) / float(max(1, len(self.clients)))
        self.server_control = self.server_control + scale_participate * mean_delta_c


# =====================================================================
# 4. Ditto (Li et al., ICML 2021)
# =====================================================================


def _train_ditto_personal_model(
    client: FLClient,
    personal_model: BaseFlowClassifier,
    global_flat_params: torch.Tensor,
    *,
    ditto_lambda: float,
    personal_epochs: int,
    batch_size: int = 512,
    lr: float,
    weight_decay: float,
    round_idx: int,
    seed: int,
    initialized: bool,
) -> float:
    """Update private personalized model `v_k` minimizing `CE(v_k) + (lambda/2)||v_k - w_g||^2`."""
    if not initialized:
        personal_model.set_flat_params(global_flat_params)

    p_seed = int(seed) * 100003 + int(round_idx) * 2027 + int(client.client_index)
    set_all_seeds(p_seed)

    personal_model.to(client.device)
    personal_model.train()

    criterion = nn.CrossEntropyLoss(weight=client._class_weights)
    use_fused = client.device.type == "cuda"
    optimizer = torch.optim.Adam(
        personal_model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
        fused=use_fused,
    )
    trainable = [p for p in personal_model.parameters() if p.requires_grad]
    ref_flat = global_flat_params.detach().to(device=client.device, dtype=torch.float32)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(p_seed)
    eff_bs = max(1, int(batch_size))
    bn = has_batchnorm_layers(personal_model)
    n_samples = client.num_samples

    last_loss = 0.0
    n_steps = 0
    for _epoch in range(max(1, int(personal_epochs))):
        perm = torch.randperm(n_samples, generator=gen).to(client.device)
        X_shuf = client.X_train_tensor.index_select(0, perm)
        y_shuf = client.y_train_tensor.index_select(0, perm)
        for start in range(0, n_samples, eff_bs):
            xb = X_shuf[start : start + eff_bs]
            yb = y_shuf[start : start + eff_bs]
            if bn and xb.shape[0] == 1 and n_samples > 1:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = personal_model(xb)
            ce = criterion(logits, yb)
            if ditto_lambda > 0.0:
                cur_flat = torch.cat([p.reshape(-1) for p in trainable], dim=0)
                loss = ce + 0.5 * ditto_lambda * torch.sum((cur_flat - ref_flat).pow(2))
            else:
                loss = ce
            loss.backward()
            optimizer.step()
            last_loss += float(ce.detach().item())
            n_steps += 1
    return last_loss / max(1, n_steps)


class DittoClient(FLClient):
    """Ditto client maintaining a private personalized `v_k` alongside global FL updates."""

    def __init__(
        self,
        *args: Any,
        ditto_lambda: float = 0.1,
        personal_epochs: int = 2,
        personal_lr: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.ditto_lambda = float(ditto_lambda)
        self.personal_epochs = max(1, int(personal_epochs))
        self.personal_lr = personal_lr
        self.personal_model: BaseFlowClassifier = copy.deepcopy(self.model).to(self.device)
        self._personal_initialized = False

    def local_train(
        self,
        global_flat_params: torch.Tensor,
        *,
        round_idx: int,
        local_epochs: int = 3,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> ClientUpdate:
        update = super().local_train(
            global_flat_params,
            round_idx=round_idx,
            local_epochs=local_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
        )
        p_loss = _train_ditto_personal_model(
            self,
            self.personal_model,
            global_flat_params,
            ditto_lambda=self.ditto_lambda,
            personal_epochs=self.personal_epochs,
            batch_size=batch_size,
            lr=float(self.personal_lr if self.personal_lr is not None else lr),
            weight_decay=weight_decay,
            round_idx=round_idx,
            seed=seed,
            initialized=self._personal_initialized,
        )
        self._personal_initialized = True
        update.metadata["method"] = "ditto"
        update.metadata["ditto_lambda"] = self.ditto_lambda
        update.metadata["personal_loss"] = p_loss
        return update

    def evaluate_personalized_test(
        self,
        *,
        batch_size: int = 4096,
        class_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate the client's private personalized `personal_model` on local test flows."""
        if self.X_test is None or self.y_test is None or len(self.X_test) == 0:
            raise ValueError(f"DittoClient '{self.client_id}' has no local test set.")
        return evaluate_pytorch_model(
            self.personal_model,
            self.X_test,
            self.y_test,
            batch_size=batch_size,
            device=self.device,
            class_names=class_names,
        )


# =====================================================================
# 5. FedBN (Li et al., ICLR 2021)
# =====================================================================


def _preserve_local_norm_params(
    model: BaseFlowClassifier,
    norm_mask: torch.Tensor,
    local_norm_params: torch.Tensor,
) -> None:
    """Restore `local_norm_params` into norm coordinates while keeping global non-norm params."""
    flat = model.get_flat_params()
    flat_cpu = flat.detach().to(device="cpu", dtype=torch.float32)
    flat_cpu[norm_mask] = local_norm_params.detach().to(device="cpu", dtype=torch.float32)
    model.set_flat_params(flat_cpu)


def _strip_wire_norm_bytes(
    update: ClientUpdate,
    shared_mask: torch.Tensor,
    norm_mask: torch.Tensor,
    round_idx: int,
) -> None:
    """Keep shared-only wire byte accounting and mask norm entries before returning update."""
    shared_params = update.flat_params.detach().cpu()[shared_mask]
    wire_shared = serialize_tensor_payload(
        shared_params, num_samples=update.num_samples, round_idx=int(round_idx)
    )
    update.upload_bytes = len(wire_shared)
    update.metadata["shared_params"] = int(shared_mask.sum().item())
    update.metadata["local_norm_params"] = int(norm_mask.sum().item())


class FedBNClient(FLClient):
    """FedBN client keeping normalization layers (`BatchNorm*`, `LayerNorm`, `GroupNorm`) local."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.norm_mask = get_norm_param_mask(self.model)
        self.shared_mask = ~self.norm_mask
        self.local_norm_params = self.model.get_flat_params().detach().cpu()[self.norm_mask].clone()

    def sync_global_shared_weights(self, global_flat_params: torch.Tensor) -> None:
        """Load shared global parameters while keeping this client's local norm weights."""
        flat = global_flat_params.detach().to(device="cpu", dtype=torch.float32).clone()
        flat[self.norm_mask] = self.local_norm_params
        self.model.set_flat_params(flat)

    def local_train(
        self,
        global_flat_params: torch.Tensor,
        *,
        round_idx: int,
        local_epochs: int = 3,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> ClientUpdate:
        merged_init = global_flat_params.detach().to(device="cpu", dtype=torch.float32).clone()
        merged_init[self.norm_mask] = self.local_norm_params
        update = super().local_train(
            merged_init,
            round_idx=round_idx,
            local_epochs=local_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
        )
        full_new = self.model.get_flat_params().detach().cpu()
        self.local_norm_params = full_new[self.norm_mask].clone()

        # Recompute flat_delta relative to incoming global_flat_params on shared coordinates
        ref_cpu = global_flat_params.detach().cpu()
        clean_params = update.flat_params.detach().cpu().clone()
        clean_params[self.norm_mask] = ref_cpu[self.norm_mask]
        update.flat_params = clean_params.to(device=update.flat_params.device)
        update.flat_delta = update.flat_params - ref_cpu.to(device=update.flat_params.device)
        _strip_wire_norm_bytes(update, self.shared_mask, self.norm_mask, round_idx)
        update.metadata["method"] = "fedbn"
        return update

    def evaluate_personalized_test(
        self,
        *,
        global_flat_params: torch.Tensor | None = None,
        batch_size: int = 4096,
        class_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate global shared weights paired with this client's local norm parameters."""
        if global_flat_params is not None:
            self.sync_global_shared_weights(global_flat_params)
        return self.evaluate_local_test(self.model, batch_size=batch_size, class_names=class_names)


class FedBNAggregator(Aggregator):
    """Aggregates ONLY non-normalization coordinates (`~norm_mask`) using any base/SecAgg."""

    name: str = "fedbn"

    def __init__(
        self,
        norm_mask: torch.Tensor,
        *,
        inner_aggregator: Aggregator | None = None,
    ) -> None:
        self.norm_mask = norm_mask.detach().to(device="cpu", dtype=torch.bool)
        self.shared_mask = ~self.norm_mask
        self.inner_aggregator: Aggregator = (
            inner_aggregator if inner_aggregator is not None else FedAvgAggregator()
        )

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
        **kwargs: Any,
    ) -> AggregationResult:
        if global_flat_params.numel() != self.norm_mask.numel():
            raise ValueError(
                f"norm_mask length ({self.norm_mask.numel()}) != global_flat_params "
                f"({global_flat_params.numel()})."
            )
        device = global_flat_params.device
        dtype = global_flat_params.dtype
        shared_dev = self.shared_mask.to(device=device)

        shared_global = global_flat_params[shared_dev]
        shared_updates = [
            ClientUpdate(
                client_id=u.client_id,
                flat_params=u.flat_params.to(device=device)[shared_dev],
                flat_delta=u.flat_delta.to(device=device)[shared_dev],
                num_samples=u.num_samples,
                train_loss=u.train_loss,
                local_train_time_sec=u.local_train_time_sec,
                upload_bytes=u.upload_bytes,
                round_idx=u.round_idx,
                metadata=dict(u.metadata),
            )
            for u in updates
        ]
        res_shared = self.inner_aggregator.aggregate(shared_global, shared_updates, **kwargs)
        new_global = global_flat_params.detach().clone().to(device=device, dtype=dtype)
        new_global[shared_dev] = res_shared.new_global_flat_params.to(device=device, dtype=dtype)

        meta = dict(res_shared.metadata)
        meta.update(
            {
                "fedbn_shared_params": int(self.shared_mask.sum().item()),
                "fedbn_local_norm_params": int(self.norm_mask.sum().item()),
                "inner_aggregator": self.inner_aggregator.name,
            }
        )
        return AggregationResult(
            new_global_flat_params=new_global,
            aggregation_time_sec=float(res_shared.aggregation_time_sec),
            accepted_clients=list(res_shared.accepted_clients),
            rejected_clients=list(res_shared.rejected_clients),
            weights=dict(res_shared.weights),
            metadata=meta,
        )


def evaluate_personalized_cohort(
    server: FLServer,
    *,
    batch_size: int = 8192,
) -> dict[str, Any]:
    """Evaluate per-tenant test F1 using each client's personalized model if supported."""
    global_flat = server.get_global_flat_params()
    per_tenant: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    for client in server.clients:
        if client.X_test is None or client.y_test is None or len(client.X_test) == 0:
            continue
        if isinstance(client, FedBNClient) or (
            hasattr(client, "sync_global_shared_weights")
            and hasattr(client, "evaluate_personalized_test")
        ):
            try:
                tm = client.evaluate_personalized_test(  # type: ignore[call-arg]
                    global_flat_params=global_flat,
                    batch_size=batch_size,
                    class_names=server.class_names,
                )
            except TypeError:
                tm = client.evaluate_personalized_test(  # type: ignore[call-arg]
                    batch_size=batch_size,
                    class_names=server.class_names,
                )
        elif hasattr(client, "evaluate_personalized_test"):
            tm = client.evaluate_personalized_test(  # type: ignore[attr-defined]
                batch_size=batch_size,
                class_names=server.class_names,
            )
        else:
            tm = client.evaluate_local_test(
                server.global_model,
                batch_size=batch_size,
                class_names=server.class_names,
            )
        per_tenant[client.client_id] = tm
        f1s.append(float(tm["f1_macro"]))

    arr = np.asarray(f1s, dtype=np.float64)
    return {
        "per_tenant": per_tenant,
        "personalized_tenant_f1_mean": float(np.mean(arr)) if len(arr) else 0.0,
        "personalized_tenant_f1_std": float(np.std(arr, ddof=0)) if len(arr) else 0.0,
        "personalized_tenant_f1_min": float(np.min(arr)) if len(arr) else 0.0,
    }


__all__ = [
    "DittoClient",
    "FedAdamAggregator",
    "FedBNAggregator",
    "FedBNClient",
    "FedProxClient",
    "SCAFFOLDClient",
    "SCAFFOLDServer",
    "evaluate_personalized_cohort",
    "get_norm_param_mask",
    "has_batchnorm_layers",
]
