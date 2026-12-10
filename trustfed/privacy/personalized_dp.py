"""DP-SGD compatible personalized FL clients (`M-05`).

Combines record-level DP-SGD (`DPFLClient`) with:
  - `DPFedProxClient`: adds proximal gradient `(p - p0) * mu` strictly post-noise.
  - `DPSCAFFOLDClient`: adds `(c - c_i)` drift correction post-noise under pure SGD;
    Option II `delta_c` is computed as post-processing of the DP-privatized delta.
  - `DPDittoClient`: keeps private personalized `v_k` strictly local (never uploaded).
  - `DPFedBNClient`: keeps `LayerNorm`/`GroupNorm` local and forbids `BatchNorm` under DP-SGD.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from trustfed.fl.aggregator import ClientUpdate, serialize_tensor_payload
from trustfed.fl.personalized import (
    _compute_scaffold_option2_delta_c,
    _preserve_local_norm_params,
    _slice_flat_to_named_params,
    _strip_wire_norm_bytes,
    _train_ditto_personal_model,
    get_norm_param_mask,
    has_batchnorm_layers,
)
from trustfed.models.base import BaseFlowClassifier
from trustfed.models.trainer import evaluate_pytorch_model
from trustfed.privacy.dp_sgd import DPFLClient


class DPFedProxClient(DPFLClient):
    """DP-SGD + FedProx: applies proximal gradient post-noise so DP sensitivity is unchanged."""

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
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        ref_slices = _slice_flat_to_named_params(global_flat_params.detach(), named)

        def _add_prox_grad(cur_named: list[tuple[str, nn.Parameter]]) -> None:
            if self.prox_mu <= 0.0:
                return
            for name, p in cur_named:
                if p.grad is not None:
                    p.grad.add_(p.detach() - ref_slices[name], alpha=self.prox_mu)

        return self._run_dp_sgd_round(
            global_flat_params,
            round_idx=round_idx,
            local_epochs=local_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            post_noise_grad_hook=_add_prox_grad,
            extra_meta={"method": "dp_fedprox", "prox_mu": self.prox_mu},
        )


class DPSCAFFOLDClient(DPFLClient):
    """DP-SGD + SCAFFOLD: applies `(c - c_i)` post-noise under SGD; Option II `delta_c` is DP."""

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
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        c_diff_slices = _slice_flat_to_named_params(
            (self.server_control - self.client_control).to(dtype=torch.float32), named
        )

        def _add_scaffold_drift(cur_named: list[tuple[str, nn.Parameter]]) -> None:
            for name, p in cur_named:
                if p.grad is not None:
                    p.grad.add_(c_diff_slices[name])

        update = self._run_dp_sgd_round(
            global_flat_params,
            round_idx=round_idx,
            local_epochs=local_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            optimizer_kind="sgd",
            post_noise_grad_hook=_add_scaffold_drift,
            clip_grad_norm_after_hook=5.0,
            extra_meta={"method": "dp_scaffold"},
        )
        n_steps = int(update.metadata.get("dp_steps_round", 1))
        c_i_new, delta_c = _compute_scaffold_option2_delta_c(
            global_flat_params=global_flat_params,
            new_flat_params=update.flat_params,
            client_control=self.client_control,
            server_control=self.server_control,
            num_steps=n_steps,
            lr=float(lr),
        )
        self.client_control = c_i_new
        wire_c = serialize_tensor_payload(
            delta_c, num_samples=self.num_samples, round_idx=int(round_idx)
        )
        update.metadata["delta_c"] = delta_c
        update.upload_bytes += len(wire_c)
        return update


class DPDittoClient(DPFLClient):
    """DP-SGD + Ditto: global update trained under DP-SGD; private `v_k` never shared."""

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
        update.metadata["method"] = "dp_ditto"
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
            raise ValueError(f"DPDittoClient '{self.client_id}' has no local test set.")
        return evaluate_pytorch_model(
            self.personal_model,
            self.X_test,
            self.y_test,
            batch_size=batch_size,
            device=self.device,
            class_names=class_names,
        )


class DPFedBNClient(DPFLClient):
    """DP-safe FedBN keeping `LayerNorm`/`GroupNorm` local (strictly forbids `BatchNorm`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if has_batchnorm_layers(self.model):
            raise ValueError(
                "DPFedBNClient forbids BatchNorm layers under record-level DP-SGD because "
                "cross-record batch statistics invalidate Poisson RDP sensitivity. "
                "Use LayerNorm or GroupNorm instead."
            )
        self.norm_mask = get_norm_param_mask(self.model)
        self.shared_mask = ~self.norm_mask
        self.local_norm_params = self.model.get_flat_params().detach().cpu()[self.norm_mask].clone()

    def sync_global_shared_weights(self, global_flat_params: torch.Tensor) -> None:
        """Load shared global parameters while keeping this client's local LayerNorm weights."""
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
        def _presync(m: BaseFlowClassifier) -> None:
            _preserve_local_norm_params(m, self.norm_mask, self.local_norm_params)

        update = self._run_dp_sgd_round(
            global_flat_params,
            round_idx=round_idx,
            local_epochs=local_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            presync_fn=_presync,
            extra_meta={"method": "dp_fedbn_ln"},
        )
        full_new = self.model.get_flat_params().detach().cpu()
        self.local_norm_params = full_new[self.norm_mask].clone()

        ref_cpu = global_flat_params.detach().cpu()
        clean_params = update.flat_params.detach().cpu().clone()
        clean_params[self.norm_mask] = ref_cpu[self.norm_mask]
        update.flat_params = clean_params.to(device=update.flat_params.device)
        update.flat_delta = update.flat_params - ref_cpu.to(device=update.flat_params.device)
        _strip_wire_norm_bytes(update, self.shared_mask, self.norm_mask, round_idx)
        return update

    def evaluate_personalized_test(
        self,
        *,
        global_flat_params: torch.Tensor | None = None,
        batch_size: int = 4096,
        class_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate global shared weights paired with this client's local LayerNorm weights."""
        if global_flat_params is not None:
            self.sync_global_shared_weights(global_flat_params)
        return self.evaluate_local_test(self.model, batch_size=batch_size, class_names=class_names)


__all__ = [
    "DPDittoClient",
    "DPFedBNClient",
    "DPFedProxClient",
    "DPSCAFFOLDClient",
]
