"""Federated Learning simulation core and pluggable aggregators (`Step 03`)."""

from trustfed.fl.aggregator import (
    AggregationResult,
    Aggregator,
    ClientUpdate,
    FedAvgAggregator,
    deserialize_tensor_payload,
    serialize_tensor_payload,
)
from trustfed.fl.client import FLClient
from trustfed.fl.personalized import (
    DittoClient,
    FedAdamAggregator,
    FedBNAggregator,
    FedBNClient,
    FedProxClient,
    SCAFFOLDClient,
    SCAFFOLDServer,
    evaluate_personalized_cohort,
    get_norm_param_mask,
    has_batchnorm_layers,
)
from trustfed.fl.server import FLServer


def __getattr__(name: str) -> object:
    if name in ("DPDittoClient", "DPFedBNClient", "DPFedProxClient", "DPSCAFFOLDClient"):
        from trustfed.privacy import personalized_dp

        return getattr(personalized_dp, name)
    raise AttributeError(f"module 'trustfed.fl' has no attribute {name!r}")


__all__ = [
    "AggregationResult",
    "Aggregator",
    "ClientUpdate",
    "DittoClient",
    "FLClient",
    "FLServer",
    "FedAdamAggregator",
    "FedAvgAggregator",
    "FedBNAggregator",
    "FedBNClient",
    "FedProxClient",
    "SCAFFOLDClient",
    "SCAFFOLDServer",
    "deserialize_tensor_payload",
    "evaluate_personalized_cohort",
    "get_norm_param_mask",
    "has_batchnorm_layers",
    "serialize_tensor_payload",
]
