"""
Reproducibility Utilities
=========================
Functions to ensure fully reproducible experiments across Python,
NumPy, PyTorch (CPU and CUDA), and CuDNN.

Functions
---------
set_seed(seed)
    Sets all global random seeds + enables deterministic PyTorch mode.
save_config(config, path)
    Serialises a config dict to a YAML file.
load_config(path)
    Loads a YAML file and returns a nested dict.
save_checkpoint(model, optimizer, epoch, metrics, path)
    Saves model weights, optimiser state, epoch, and metrics.
load_checkpoint(path, model, optimizer)
    Restores a checkpoint and returns (epoch, metrics).
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import yaml

logger = logging.getLogger(__name__)


# ===========================================================================
# Seeding
# ===========================================================================


def set_seed(seed: int = 42) -> None:
    """Set all global random seeds for full reproducibility.

    Sets seeds for:
    - Python's built-in :mod:`random` module
    - :mod:`numpy` (legacy and new Generator interfaces)
    - :mod:`torch` (CPU and all CUDA devices)
    - CuDNN (deterministic mode + benchmark disabled)
    - Environment variable ``PYTHONHASHSEED``

    Parameters
    ----------
    seed : int, default 42
        The random seed value.  Use the same seed across training,
        evaluation, and ablation runs for reproducibility.

    Warns
    -----
    Enabling ``torch.use_deterministic_algorithms(True)`` may raise a
    :class:`RuntimeError` if a non-deterministic operation is called.
    The environment variable ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` is
    required for CUDA ≥ 10.2 deterministic CUBLAS operations; this
    function sets it automatically.

    Examples
    --------
    >>> set_seed(0)
    >>> x = torch.randn(3, 3)   # reproducible across runs
    """
    # ---- Python / OS -------------------------------------------------------
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    # ---- NumPy -------------------------------------------------------------
    np.random.seed(seed)

    # ---- PyTorch CPU -------------------------------------------------------
    torch.manual_seed(seed)

    # ---- PyTorch CUDA -------------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)   # multi-GPU

    # ---- CuDNN deterministic mode ------------------------------------------
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    # ---- CUBLAS workspace config for CUDA ≥ 10.2 ---------------------------
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    # ---- PyTorch deterministic algorithms ----------------------------------
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        # warn_only was added in PyTorch 1.11
        torch.use_deterministic_algorithms(True)

    logger.info("Global random seed set to %d.", seed)


# ===========================================================================
# Config I/O
# ===========================================================================


def save_config(
    config: Dict[str, Any],
    path: Union[str, Path],
) -> None:
    """Serialise a configuration dictionary to a YAML file.

    The YAML file is written with ``default_flow_style=False`` for
    human-readable multi-line output and ``sort_keys=False`` to preserve
    the insertion order of keys.

    Parameters
    ----------
    config : dict
        Nested configuration dictionary (JSON-serialisable values).
    path : str or Path
        Destination file path.  Parent directories are created
        automatically.

    Examples
    --------
    >>> cfg = {"dataset": {"name": "IndianPines"}, "seed": 42}
    >>> save_config(cfg, "configs/run_001.yaml")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    logger.info("Config saved to '%s'.", path)


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file and return it as a nested dict.

    Parameters
    ----------
    path : str or Path
        Path to the YAML file.

    Returns
    -------
    config : dict
        Nested configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at ``path``.

    Examples
    --------
    >>> cfg = load_config("configs/indian_pines.yaml")
    >>> cfg["dataset"]["name"]
    'IndianPines'
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info("Config loaded from '%s'.", path)
    return config or {}


# ===========================================================================
# Checkpoint I/O
# ===========================================================================


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, Any],
    path: Union[str, Path],
) -> None:
    """Save a training checkpoint to disk.

    The checkpoint contains:
    - Model state dict (weights and buffers)
    - Optimiser state dict (momentum, adaptive learning-rate buffers, …)
    - Current epoch number
    - Evaluation metrics dict
    - PyTorch version (for compatibility checks on load)

    Parameters
    ----------
    model : nn.Module
        Trained (or partially trained) model.
    optimizer : torch.optim.Optimizer
        Optimiser whose internal state should be preserved.
    epoch : int
        Current (just-completed) epoch index.
    metrics : dict
        Evaluation metrics at this checkpoint (e.g. ``{'OA': 0.92, …}``).
    path : str or Path
        File path for the ``.pth`` checkpoint.

    Examples
    --------
    >>> save_checkpoint(model, optimizer, epoch=50, metrics=val_metrics,
    ...                 path="checkpoints/epoch_050.pth")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Handle DataParallel / DistributedDataParallel wrappers
    model_state = (
        model.module.state_dict()
        if hasattr(model, "module")
        else model.state_dict()
    )

    checkpoint = {
        "epoch":          epoch,
        "model_state":    model_state,
        "optimizer_state": optimizer.state_dict(),
        "metrics":        metrics,
        "torch_version":  torch.__version__,
    }

    torch.save(checkpoint, str(path))
    logger.debug("Checkpoint saved to '%s' (epoch %d).", path, epoch)


def load_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Optional[Union[str, torch.device]] = None,
    strict: bool = True,
) -> Tuple[int, Dict[str, Any]]:
    """Load a checkpoint and restore model (and optionally optimiser) state.

    Parameters
    ----------
    path : str or Path
        Path to the ``.pth`` checkpoint file.
    model : nn.Module
        Model to restore weights into.
    optimizer : torch.optim.Optimizer or None, default None
        If provided, the optimiser state is also restored.
    map_location : str, torch.device, or None, default None
        Passed directly to :func:`torch.load` for device remapping.
        Set to ``'cpu'`` when loading a GPU checkpoint on a CPU machine.
    strict : bool, default True
        Whether to require that all keys in ``model_state`` match the
        model's current state dict exactly.

    Returns
    -------
    epoch : int
        The epoch at which the checkpoint was saved.
    metrics : dict
        The evaluation metrics stored in the checkpoint.

    Raises
    ------
    FileNotFoundError
        If the checkpoint file does not exist.

    Examples
    --------
    >>> epoch, metrics = load_checkpoint("checkpoints/best_model.pth", model)
    >>> print(f"Loaded from epoch {epoch}, OA={metrics['OA']:.4f}")
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    if map_location is None:
        map_location = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(str(path), map_location=map_location, weights_only=True)

    # Handle DataParallel / DistributedDataParallel wrappers
    target_model = model.module if hasattr(model, "module") else model
    target_model.load_state_dict(checkpoint["model_state"], strict=strict)

    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    epoch   = checkpoint.get("epoch", 0)
    metrics = checkpoint.get("metrics", {})

    logger.info(
        "Checkpoint loaded from '%s' (epoch %d, torch_version=%s).",
        path,
        epoch,
        checkpoint.get("torch_version", "unknown"),
    )
    return epoch, metrics
