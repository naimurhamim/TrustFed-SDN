"""Poisoning attacks and backdoor evaluation utilities (`Step 04`)."""

from __future__ import annotations

from typing import Any

from trustfed.attacks.adaptive import (
    ALIEAttack,
    DBAAttack,
    IPMAttack,
    MinMaxAttack,
    MinSumAttack,
    NormBoundedReplacementAttack,
    SybilAttack,
)
from trustfed.attacks.backdoor import (
    BackdoorAttack,
    apply_backdoor_trigger,
    compute_backdoor_asr,
)
from trustfed.attacks.base import PoisoningAttack
from trustfed.attacks.label_flip import LabelFlipAttack
from trustfed.attacks.scaling import UpdateScalingAttack


def build_attack(name: str | None, **kwargs: Any) -> PoisoningAttack | None:
    """Instantiate a `PoisoningAttack` by name."""
    if name is None:
        return None
    norm = str(name).strip().lower()
    if norm in ("", "none", "clean", "honest"):
        return None
    if norm in ("label_flip", "labelflip", "label_flipping"):
        return LabelFlipAttack(**kwargs)
    if norm in ("backdoor", "model_replacement", "trigger"):
        return BackdoorAttack(**kwargs)
    if norm in ("scaling", "update_scaling", "sign_flip", "signflip"):
        return UpdateScalingAttack(**kwargs)
    if norm in ("alie", "a_little_is_enough"):
        return ALIEAttack(**kwargs)
    if norm in ("ipm", "inner_product_manipulation"):
        return IPMAttack(**kwargs)
    if norm in ("min_max", "minmax"):
        return MinMaxAttack(**kwargs)
    if norm in ("min_sum", "minsum"):
        return MinSumAttack(**kwargs)
    if norm in ("dba", "distributed_backdoor"):
        return DBAAttack(**kwargs)
    if norm in ("norm_bounded", "norm_bounded_replacement", "stealth_replacement"):
        return NormBoundedReplacementAttack(**kwargs)
    if norm in ("sybil", "sybil_clone"):
        return SybilAttack(**kwargs)
    raise ValueError(
        f"Unknown poisoning attack '{name}'. Choose from: 'none', 'label_flip', "
        "'backdoor', 'scaling', 'alie', 'ipm', 'min_max', 'min_sum', 'dba', "
        "'norm_bounded', 'sybil'."
    )


__all__ = [
    "ALIEAttack",
    "BackdoorAttack",
    "DBAAttack",
    "IPMAttack",
    "LabelFlipAttack",
    "MinMaxAttack",
    "MinSumAttack",
    "NormBoundedReplacementAttack",
    "PoisoningAttack",
    "SybilAttack",
    "UpdateScalingAttack",
    "apply_backdoor_trigger",
    "build_attack",
    "compute_backdoor_asr",
]
