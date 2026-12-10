"""Robust aggregation defenses and baselines (`Step 04` + `L-01` + `L-02`)."""

from __future__ import annotations

from typing import Any

from trustfed.aggregation.clustering import CosineClusteringAggregator
from trustfed.aggregation.secure import SecureAggregator
from trustfed.aggregation.secure_robust import (
    SCREEN_SCALE_BITS,
    MatrixBeaverShare,
    ScreeningServerA,
    ScreeningServerB,
    ScreeningShareA,
    ScreeningShareB,
    TwoServerScreenOutcome,
    TwoServerSecureScreener,
    create_screening_shares,
    generate_matrix_beaver_triples,
    screen_from_gram_matrix,
)
from trustfed.aggregation.sota import (
    BulyanAggregator,
    CenteredClippingAggregator,
    FLAMEAggregator,
    FLTrustAggregator,
    FoolsGoldAggregator,
    KrumAggregator,
    MultiKrumAggregator,
    RFAAggregator,
)
from trustfed.aggregation.static_weight import StaticWeightAggregator
from trustfed.aggregation.trimmed_mean import MedianAggregator, TrimmedMeanAggregator
from trustfed.fl.aggregator import AggregationResult, Aggregator, ClientUpdate, FedAvgAggregator
from trustfed.fl.personalized import FedAdamAggregator


def build_aggregator(name: str, **kwargs: Any) -> Aggregator:
    """Instantiate an `Aggregator` by name."""
    norm = str(name).strip().lower()
    if norm in ("fedavg", "fed_avg", "mean"):
        return FedAvgAggregator()
    if norm in ("fedadam", "fed_adam"):
        return FedAdamAggregator(**kwargs)
    if norm in ("static_weight", "static", "static_weights"):
        return StaticWeightAggregator(**kwargs)
    if norm in ("trimmed_mean", "trimmed_mean_b0.1", "trimmed_b0.1"):
        beta = float(kwargs.pop("beta", 0.1))
        return TrimmedMeanAggregator(beta=beta)
    if norm in ("trimmed_mean_b0.2", "trimmed_b0.2"):
        beta = float(kwargs.pop("beta", 0.2))
        return TrimmedMeanAggregator(beta=beta)
    if norm in ("trimmed_mean_b0", "trimmed_mean_b0.0"):
        return TrimmedMeanAggregator(beta=0.0)
    if norm in ("median", "coord_median", "coordinate_median"):
        return MedianAggregator()
    if norm in ("clustering", "cosine_clustering", "trustfed_robust"):
        return CosineClusteringAggregator(**kwargs)
    if norm in ("clustering_adaptive", "cosine_clustering_adaptive"):
        kwargs.setdefault("adaptive_threshold", True)
        kwargs.setdefault("ref_momentum", 0.5)
        return CosineClusteringAggregator(**kwargs)
    if norm == "krum":
        return KrumAggregator(**kwargs)
    if norm in ("multi_krum", "multikrum"):
        return MultiKrumAggregator(**kwargs)
    if norm == "bulyan":
        return BulyanAggregator(**kwargs)
    if norm in ("rfa", "geometric_median"):
        return RFAAggregator(**kwargs)
    if norm in ("centered_clipping", "centered_clip"):
        return CenteredClippingAggregator(**kwargs)
    if norm == "foolsgold":
        return FoolsGoldAggregator(**kwargs)
    if norm == "fltrust":
        return FLTrustAggregator(**kwargs)
    if norm == "flame":
        return FLAMEAggregator(**kwargs)
    if norm in ("secure", "secure_fedavg", "verifiable"):
        return SecureAggregator(**kwargs)
    if norm in ("secure_robust", "trustfed_full", "verifiable_robust"):
        return SecureAggregator(robust_screening=True, **kwargs)
    raise ValueError(
        f"Unknown aggregator '{name}'. Choose from: 'fedavg', 'static_weight', "
        "'trimmed_mean_b0.1', 'trimmed_mean_b0.2', 'median', 'clustering', "
        "'clustering_adaptive', 'krum', 'multi_krum', 'bulyan', 'rfa', "
        "'centered_clipping', 'foolsgold', 'fltrust', 'flame', 'secure_fedavg', 'secure_robust'."
    )


__all__ = [
    "AggregationResult",
    "Aggregator",
    "BulyanAggregator",
    "CenteredClippingAggregator",
    "ClientUpdate",
    "CosineClusteringAggregator",
    "FLAMEAggregator",
    "FLTrustAggregator",
    "FedAvgAggregator",
    "FoolsGoldAggregator",
    "FedAdamAggregator",
    "KrumAggregator",
    "MatrixBeaverShare",
    "MedianAggregator",
    "MultiKrumAggregator",
    "RFAAggregator",
    "SCREEN_SCALE_BITS",
    "ScreeningServerA",
    "ScreeningServerB",
    "ScreeningShareA",
    "ScreeningShareB",
    "SecureAggregator",
    "StaticWeightAggregator",
    "TrimmedMeanAggregator",
    "TwoServerScreenOutcome",
    "TwoServerSecureScreener",
    "build_aggregator",
    "create_screening_shares",
    "generate_matrix_beaver_triples",
    "screen_from_gram_matrix",
]
