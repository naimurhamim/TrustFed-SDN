"""Neural network models and training utilities for TrustFed-SDN."""

from __future__ import annotations

from trustfed.models.base import (
    VALID_SEQ_MODES,
    BaseFlowClassifier,
    SequenceMode,
    compute_sequence_Dimensions,
    reshape_tabular_to_sequence,
)
from trustfed.models.calibration import (
    EXTENDED_THRESHOLD_GRID,
    OPENFLOW_COMPATIBLE_INSDN_FEATURES,
    OPENFLOW_NATIVE_COMMON_FEATURES,
    CalibrationResult,
    CoralDomainAligner,
    TemperatureCalibrator,
    compute_ece,
    compute_live_roc_curve,
    extract_model_logits,
    fit_temperature_and_threshold,
    wilson_ci,
)
from trustfed.models.cnn1d import CNN1DClassifier
from trustfed.models.dnn import DNNClassifier
from trustfed.models.gru import GRUClassifier
from trustfed.models.lstm import LSTMClassifier
from trustfed.models.openset import (
    calibrate_energy_threshold,
    compute_energy_scores,
    evaluate_zeroday_detection,
    predict_logits,
)
from trustfed.models.trainer import (
    build_model,
    evaluate_pytorch_model,
    get_default_device,
    predict_pytorch_model,
    select_best_model_by_spec,
    set_all_seeds,
    train_pytorch_model,
)

__all__ = [
    "BaseFlowClassifier",
    "CNN1DClassifier",
    "CalibrationResult",
    "CoralDomainAligner",
    "DNNClassifier",
    "EXTENDED_THRESHOLD_GRID",
    "GRUClassifier",
    "LSTMClassifier",
    "OPENFLOW_COMPATIBLE_INSDN_FEATURES",
    "OPENFLOW_NATIVE_COMMON_FEATURES",
    "SequenceMode",
    "TemperatureCalibrator",
    "VALID_SEQ_MODES",
    "build_model",
    "calibrate_energy_threshold",
    "compute_ece",
    "compute_energy_scores",
    "compute_live_roc_curve",
    "compute_sequence_Dimensions",
    "evaluate_pytorch_model",
    "evaluate_zeroday_detection",
    "extract_model_logits",
    "fit_temperature_and_threshold",
    "get_default_device",
    "predict_logits",
    "predict_pytorch_model",
    "reshape_tabular_to_sequence",
    "select_best_model_by_spec",
    "set_all_seeds",
    "train_pytorch_model",
    "wilson_ci",
]
