"""Adaptive Differential Privacy, DP Scaling, LiRA & Gradient Inversion (`Step 05` + Step 4)."""

from __future__ import annotations

from trustfed.privacy.accountant import (
    DEFAULT_ORDERS,
    RDPAccountant,
    calibrate_noise_multiplier,
    calibrate_noise_multiplier_with_prior,
    compute_epsilon,
    rdp_sampled_gaussian,
    rdp_to_epsilon,
)
from trustfed.privacy.budget import (
    DOMAIN_PROFILE_DEFAULT,
    TenantSensitivity,
    allocate_budgets,
    compute_data_driven_sensitivity_scores,
    compute_sensitivity_scores,
    domain_profile_for,
    mean_budget,
    summarize_allocation,
)
from trustfed.privacy.dp_scaler import DPStandardScaler, signed_log1p
from trustfed.privacy.dp_sgd import (
    DPConfig,
    DPFLClient,
    add_gaussian_noise,
    calibrate_tenant_noise,
    clip_and_sum_per_sample_grads,
    compute_per_sample_grads,
    functional_gru_forward,
    steps_per_epoch,
    total_dp_steps,
)
from trustfed.privacy.inversion import (
    compute_single_batch_gradient,
    evaluate_gradient_inversion_defenses,
    run_gradient_inversion_attack,
)
from trustfed.privacy.lira import (
    logit_confidence_scores,
    run_lira_attack,
    train_shadow_classifier,
)
from trustfed.privacy.mia import (
    compute_membership_scores,
    evaluate_membership_inference,
)
from trustfed.privacy.personalized_dp import (
    DPDittoClient,
    DPFedBNClient,
    DPFedProxClient,
    DPSCAFFOLDClient,
)

__all__ = [
    "DEFAULT_ORDERS",
    "DOMAIN_PROFILE_DEFAULT",
    "DPConfig",
    "DPDittoClient",
    "DPFLClient",
    "DPFedBNClient",
    "DPFedProxClient",
    "DPSCAFFOLDClient",
    "DPStandardScaler",
    "RDPAccountant",
    "TenantSensitivity",
    "add_gaussian_noise",
    "allocate_budgets",
    "calibrate_noise_multiplier",
    "calibrate_noise_multiplier_with_prior",
    "calibrate_tenant_noise",
    "clip_and_sum_per_sample_grads",
    "compute_data_driven_sensitivity_scores",
    "compute_epsilon",
    "compute_membership_scores",
    "compute_per_sample_grads",
    "compute_sensitivity_scores",
    "compute_single_batch_gradient",
    "domain_profile_for",
    "evaluate_gradient_inversion_defenses",
    "evaluate_membership_inference",
    "functional_gru_forward",
    "logit_confidence_scores",
    "mean_budget",
    "rdp_sampled_gaussian",
    "rdp_to_epsilon",
    "run_gradient_inversion_attack",
    "run_lira_attack",
    "signed_log1p",
    "steps_per_epoch",
    "summarize_allocation",
    "total_dp_steps",
    "train_shadow_classifier",
]
