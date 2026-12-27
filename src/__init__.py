"""UNSW-NB15 anomaly detection utilities."""

from .data_loader import UNSWNB15Loader, get_data_summary, get_feature_types, load_unsw_data
from .model import DeepAutoencoder, get_reconstruction_error
from .preprocessing import (
    load_preprocessed_data,
    prepare_data,
    save_preprocessed_data,
    transform_features,
)

__version__ = "0.2.0"

__all__ = [
    "UNSWNB15Loader",
    "load_unsw_data",
    "get_feature_types",
    "get_data_summary",
    "prepare_data",
    "transform_features",
    "save_preprocessed_data",
    "load_preprocessed_data",
    "DeepAutoencoder",
    "get_reconstruction_error",
]
