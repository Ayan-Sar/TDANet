"""
TDANet Utils Module
===================
Shared utilities for metrics computation, visualization, reproducibility,
and structured logging.
"""

from .metrics import compute_oa, compute_aa, compute_kappa, compute_per_class_accuracy
from .visualization import (
    plot_classification_map,
    plot_confusion_matrix,
    plot_training_curves,
    plot_persistence_diagrams,
    plot_tsne,
)
from .reproducibility import set_seed, save_config, load_config
from .logging import get_logger, setup_logging

__all__ = [
    # Metrics
    "compute_oa",
    "compute_aa",
    "compute_kappa",
    "compute_per_class_accuracy",
    # Visualization
    "plot_classification_map",
    "plot_confusion_matrix",
    "plot_training_curves",
    "plot_persistence_diagrams",
    "plot_tsne",
    # Reproducibility
    "set_seed",
    "save_config",
    "load_config",
    # Logging
    "get_logger",
    "setup_logging",
]
