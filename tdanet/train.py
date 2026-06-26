"""
TDANet Training Pipeline
========================
Provides the full training loop for TDANet (and any compatible model)
on hyperspectral image classification tasks.

Public API
----------
train_epoch(model, loader, optimizer, device, scaler=None)
    Single epoch of forward + backward pass with optional AMP.
validate(model, loader, device, num_classes)
    Inference pass returning OA, AA, κ and per-class accuracy.
train(config)
    Entry-point that wires up dataset, model, optimiser, scheduler,
    early stopping, checkpointing, and TensorBoard logging.

Usage
-----
::

    from tdanet.train import train

    history = train("configs/indian_pines.yaml")
    # or pass a pre-built dict directly:
    history = train({"dataset": {"name": "IndianPines", ...}, ...})
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable

from tdanet.data import (
    BotswanaDataset,
    HSIDataset,
    IndianPinesDataset,
    PaviaUniversityDataset,
    SalinasDataset,
)
from tdanet.evaluate import compute_metrics
from tdanet.utils.reproducibility import load_config, save_checkpoint, set_seed

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

_DATASET_REGISTRY: Dict[str, Any] = {
    "IndianPines":      IndianPinesDataset,
    "PaviaUniversity":  PaviaUniversityDataset,
    "Salinas":          SalinasDataset,
    "Botswana":         BotswanaDataset,
}

_NUM_CLASSES: Dict[str, int] = {
    "IndianPines":      16,
    "PaviaUniversity":  9,
    "Salinas":          16,
    "Botswana":         14,
}


# ===========================================================================
# train_epoch
# ===========================================================================


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
    scaler: Optional[GradScaler] = None,
    clip_grad_norm: Optional[float] = 5.0,
) -> Dict[str, float]:
    """Run one full training epoch.

    Supports **Automatic Mixed Precision (AMP)** via ``torch.cuda.amp``
    when a :class:`~torch.cuda.amp.GradScaler` is provided.  Gradient
    clipping is applied before the optimiser step when ``clip_grad_norm``
    is set.

    Parameters
    ----------
    model : nn.Module
        The model to train.  Must return a dict or a single tensor.
        If the model returns a dict, it should contain key ``'logits'``
        and optionally ``'topo_loss'`` for the topological regulariser.
    loader : DataLoader
        DataLoader for the training split.
    optimizer : torch.optim.Optimizer
        Optimiser (e.g. AdamW, SGD).
    device : torch.device
        Device to move data to.
    criterion : nn.Module or None
        Classification loss.  Defaults to :class:`~torch.nn.CrossEntropyLoss`
        when ``None``.
    scaler : GradScaler or None
        AMP gradient scaler.  Pass ``None`` to use full-precision (FP32)
        training.
    clip_grad_norm : float or None, default 5.0
        Max gradient norm for clipping.  Pass ``None`` to disable.

    Returns
    -------
    metrics : dict
        ``{'loss': float, 'cls_loss': float, 'topo_loss': float}``
        averaged over the epoch.
    """
    model.train()
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    total_loss  = 0.0
    total_cls   = 0.0
    total_topo  = 0.0
    n_batches   = 0

    pbar = tqdm(loader, desc="  Train", leave=False, dynamic_ncols=True)

    for patches, labels in pbar:
        patches = patches.to(device, non_blocking=True)
        labels  = labels.to(device,  non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # ---- Forward (AMP aware) -----------------------------------------
        if scaler is not None:
            with autocast():
                outputs = model(patches)
                logits, topo_loss = _unpack_outputs(outputs)
                cls_loss  = criterion(logits, labels)
                loss      = cls_loss + topo_loss
            scaler.scale(loss).backward()
            if clip_grad_norm is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs  = model(patches)
            logits, topo_loss = _unpack_outputs(outputs)
            cls_loss = criterion(logits, labels)
            loss     = cls_loss + topo_loss
            loss.backward()
            if clip_grad_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()

        # ---- Accumulate losses -------------------------------------------
        total_loss += loss.item()
        total_cls  += cls_loss.item()
        total_topo += topo_loss.item() if isinstance(topo_loss, torch.Tensor) else topo_loss
        n_batches  += 1

        pbar.set_postfix(
            loss=f"{total_loss / n_batches:.4f}",
            cls=f"{total_cls / n_batches:.4f}",
            topo=f"{total_topo / n_batches:.4f}",
        )

    avg = lambda x: x / max(n_batches, 1)  # noqa: E731
    return {
        "loss":      avg(total_loss),
        "cls_loss":  avg(total_cls),
        "topo_loss": avg(total_topo),
    }


# ===========================================================================
# validate
# ===========================================================================


def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    criterion: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Run inference on a validation / test loader and compute HSI metrics.

    Parameters
    ----------
    model : nn.Module
        Model in evaluation mode (set automatically inside this function).
    loader : DataLoader
        DataLoader for the validation / test split.
    device : torch.device
        Device to run inference on.
    num_classes : int
        Total number of classes (required for confusion matrix / AA).
    criterion : nn.Module or None
        If provided, validation loss is also computed and included.

    Returns
    -------
    metrics : dict
        Keys: ``'val_loss'`` (if criterion provided), ``'OA'``, ``'AA'``,
        ``'kappa'``, ``'per_class_acc'``, ``'confusion_matrix'``.

    Notes
    -----
    Overall Accuracy (OA):
        ``OA = (number of correctly classified pixels) / (total pixels)``

    Average Accuracy (AA):
        ``AA = mean(per-class recall)``

    Cohen's Kappa (κ):
        ``κ = (OA − p_e) / (1 − p_e)``
        where ``p_e`` is the expected chance agreement.
    """
    model.eval()

    all_preds:  List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    total_loss = 0.0
    n_batches  = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc="  Val  ", leave=False, dynamic_ncols=True)
        for patches, labels in pbar:
            patches = patches.to(device, non_blocking=True)
            labels  = labels.to(device,  non_blocking=True)

            outputs = model(patches)
            logits, _ = _unpack_outputs(outputs)

            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += loss.item()
                n_batches  += 1

            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    metrics = compute_metrics(y_true, y_pred, num_classes)

    if criterion is not None and n_batches > 0:
        metrics["val_loss"] = total_loss / n_batches

    return metrics


# ===========================================================================
# Main training entry-point
# ===========================================================================


def train(
    config: Union[str, Path, Dict[str, Any]],
) -> Tuple[nn.Module, Dict[str, List]]:
    """Full training pipeline for TDANet.

    Loads dataset, builds model, runs training loop with early stopping,
    saves checkpoints and best model, logs to TensorBoard.

    Parameters
    ----------
    config : str, Path, or dict
        Either a path to a YAML config file or a pre-built configuration
        dictionary.  Required top-level keys:

        .. code-block:: yaml

            dataset:
              name: IndianPines          # one of the _DATASET_REGISTRY keys
              data_dir: data/IndianPines
              patch_size: 25
              train_ratio: 0.1
              apply_pca: false
              n_components: 30
              normalization: standard
              augment: true

            model:
              # kwargs forwarded to the model constructor
              in_channels: 200
              num_classes: 16
              patch_size: 25

            training:
              epochs: 200
              batch_size: 64
              lr: 1e-3
              weight_decay: 1e-4
              clip_grad_norm: 5.0
              mixed_precision: true
              early_stopping_patience: 30
              scheduler: cosine         # 'cosine', 'step', or 'none'
              scheduler_kwargs: {}

            output:
              checkpoint_dir: checkpoints/
              log_dir: runs/
              experiment_name: tdanet_ip

            seed: 42

    Returns
    -------
    model : nn.Module
        The best model (lowest validation loss / highest OA) loaded from
        the saved checkpoint.
    history : dict
        Training history with lists keyed by metric name
        (``'train_loss'``, ``'val_OA'``, ``'val_AA'``, ``'val_kappa'``,
        ``'lr'``, …).

    Raises
    ------
    KeyError
        If ``config['dataset']['name']`` is not in the registry.
    RuntimeError
        If model construction fails.
    """
    # ---- Load config ------------------------------------------------------
    if isinstance(config, (str, Path)):
        cfg = load_config(config)
    else:
        cfg = config

    # ---- Seed ---------------------------------------------------------------
    seed = cfg.get("seed", 42)
    set_seed(seed)

    # ---- Device -------------------------------------------------------------
    device_str = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    logger.info("Training on device: %s", device)

    # ---- Dataset config -----------------------------------------------------
    ds_cfg    = cfg["dataset"]
    ds_name   = ds_cfg["name"]
    if ds_name not in _DATASET_REGISTRY:
        raise KeyError(
            f"Unknown dataset '{ds_name}'. "
            f"Available: {list(_DATASET_REGISTRY.keys())}"
        )

    DatasetCls = _DATASET_REGISTRY[ds_name]
    num_classes = cfg.get("model", {}).get("num_classes", _NUM_CLASSES[ds_name])

    ds_kwargs = dict(
        data_dir=ds_cfg["data_dir"],
        patch_size=ds_cfg.get("patch_size", 25),
        train_ratio=ds_cfg.get("train_ratio", 0.1),
        apply_pca=ds_cfg.get("apply_pca", False),
        n_components=ds_cfg.get("n_components", 30),
        normalization=ds_cfg.get("normalization", "standard"),
        random_state=seed,
    )

    logger.info("Loading dataset: %s …", ds_name)
    train_ds = DatasetCls(split="train", augment=ds_cfg.get("augment", False), **ds_kwargs)
    val_ds   = DatasetCls(split="test",  augment=False, **ds_kwargs)

    # ---- Training config ----------------------------------------------------
    tr_cfg        = cfg.get("training", {})
    batch_size    = tr_cfg.get("batch_size", 64)
    epochs        = tr_cfg.get("epochs", 200)
    lr            = tr_cfg.get("lr", 1e-3)
    weight_decay  = tr_cfg.get("weight_decay", 1e-4)
    clip_norm     = tr_cfg.get("clip_grad_norm", 5.0)
    use_amp       = tr_cfg.get("mixed_precision", True) and device.type == "cuda"
    patience      = tr_cfg.get("early_stopping_patience", 30)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=tr_cfg.get("num_workers", 4),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=tr_cfg.get("num_workers", 4),
        pin_memory=(device.type == "cuda"),
    )

    # ---- Model --------------------------------------------------------------
    model = _build_model(cfg, device)
    logger.info(
        "Model parameters: %d trainable",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    # ---- Criterion ----------------------------------------------------------
    criterion = nn.CrossEntropyLoss()

    # ---- Optimiser ----------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    # ---- Scheduler ----------------------------------------------------------
    scheduler = _build_scheduler(optimizer, tr_cfg, epochs)

    # ---- AMP ----------------------------------------------------------------
    scaler: Optional[GradScaler] = GradScaler() if use_amp else None
    if use_amp:
        logger.info("Automatic Mixed Precision (AMP) enabled.")

    # ---- Output dirs --------------------------------------------------------
    out_cfg    = cfg.get("output", {})
    exp_name   = out_cfg.get("experiment_name", "tdanet_experiment")
    ckpt_dir   = Path(out_cfg.get("checkpoint_dir", "checkpoints")) / exp_name
    log_dir    = Path(out_cfg.get("log_dir", "runs")) / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(log_dir))
    logger.info("TensorBoard logs → %s", log_dir)

    # ---- Training loop ------------------------------------------------------
    history: Dict[str, List] = {
        "train_loss": [], "train_cls_loss": [], "train_topo_loss": [],
        "val_loss":   [], "val_OA": [], "val_AA": [], "val_kappa": [],
        "lr": [],
    }

    best_oa     = -1.0
    best_epoch  = 0
    no_improve  = 0
    best_path   = ckpt_dir / "best_model.pth"

    logger.info("Starting training for %d epochs …", epochs)

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # ---- train -----------------------------------------------------------
        train_metrics = train_epoch(
            model, train_loader, optimizer, device,
            criterion=criterion, scaler=scaler, clip_grad_norm=clip_norm,
        )

        # ---- validate --------------------------------------------------------
        val_metrics = validate(model, val_loader, device, num_classes, criterion=criterion)

        # ---- scheduler step --------------------------------------------------
        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics.get("OA", 0.0))
            else:
                scheduler.step()

        elapsed = time.time() - t0

        # ---- log to TensorBoard ----------------------------------------------
        writer.add_scalar("Loss/train",      train_metrics["loss"],      epoch)
        writer.add_scalar("Loss/cls_train",  train_metrics["cls_loss"],  epoch)
        writer.add_scalar("Loss/topo_train", train_metrics["topo_loss"], epoch)
        writer.add_scalar("Loss/val",        val_metrics.get("val_loss", 0.0), epoch)
        writer.add_scalar("Metrics/OA",      val_metrics["OA"],    epoch)
        writer.add_scalar("Metrics/AA",      val_metrics["AA"],    epoch)
        writer.add_scalar("Metrics/kappa",   val_metrics["kappa"], epoch)
        writer.add_scalar("LR",              current_lr,           epoch)

        # ---- history ---------------------------------------------------------
        history["train_loss"].append(train_metrics["loss"])
        history["train_cls_loss"].append(train_metrics["cls_loss"])
        history["train_topo_loss"].append(train_metrics["topo_loss"])
        history["val_loss"].append(val_metrics.get("val_loss", 0.0))
        history["val_OA"].append(val_metrics["OA"])
        history["val_AA"].append(val_metrics["AA"])
        history["val_kappa"].append(val_metrics["kappa"])
        history["lr"].append(current_lr)

        # ---- console ---------------------------------------------------------
        logger.info(
            "Epoch %3d/%d | %.1fs | "
            "loss=%.4f cls=%.4f topo=%.4f | "
            "val_loss=%.4f OA=%.2f%% AA=%.2f%% κ=%.4f | "
            "lr=%.2e",
            epoch, epochs, elapsed,
            train_metrics["loss"], train_metrics["cls_loss"], train_metrics["topo_loss"],
            val_metrics.get("val_loss", 0.0),
            val_metrics["OA"] * 100, val_metrics["AA"] * 100, val_metrics["kappa"],
            current_lr,
        )

        # ---- checkpointing --------------------------------------------------
        # Save every 10 epochs
        if epoch % 10 == 0:
            ckpt_path = ckpt_dir / f"epoch_{epoch:04d}.pth"
            save_checkpoint(model, optimizer, epoch, val_metrics, str(ckpt_path))

        # ---- early stopping + best model ------------------------------------
        current_oa = val_metrics["OA"]
        if current_oa > best_oa:
            best_oa    = current_oa
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(model, optimizer, epoch, val_metrics, str(best_path))
            logger.info("  ✓ New best OA=%.4f — saved to %s", best_oa, best_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(
                    "Early stopping: no improvement for %d epochs (best OA=%.4f at epoch %d).",
                    patience, best_oa, best_epoch,
                )
                break

    writer.close()

    # ---- Load best model ---------------------------------------------------
    logger.info("Loading best model from '%s' (epoch %d, OA=%.4f).", best_path, best_epoch, best_oa)
    from tdanet.utils.reproducibility import load_checkpoint
    load_checkpoint(str(best_path), model)

    logger.info("Training complete. Best OA: %.2f%%", best_oa * 100)
    return model, history


# ===========================================================================
# Private helpers
# ===========================================================================


def _unpack_outputs(
    outputs: Union[torch.Tensor, Dict[str, torch.Tensor]],
) -> Tuple[torch.Tensor, Union[torch.Tensor, float]]:
    """Extract logits and optional topological loss from model output.

    Parameters
    ----------
    outputs : Tensor or dict
        Either a raw logit tensor ``(B, C)`` or a dict with keys
        ``'logits'`` and optionally ``'topo_loss'``.

    Returns
    -------
    logits : torch.Tensor, shape (B, C)
    topo_loss : torch.Tensor or float
        Scalar topological loss, or 0.0 if not present.
    """
    if isinstance(outputs, dict):
        logits    = outputs["logits"]
        topo_loss = outputs.get("topo_loss", 0.0)
    else:
        logits    = outputs
        topo_loss = 0.0
    return logits, topo_loss


def _build_model(cfg: Dict[str, Any], device: torch.device) -> nn.Module:
    """Instantiate the model from config.

    Tries to import ``tdanet.models.TDANet`` first; falls back to a
    configurable import path ``cfg['model']['class']`` if specified.
    """
    model_cfg = cfg.get("model", {})
    model_cls_path = model_cfg.get("class", "tdanet.models.TDANet")

    parts  = model_cls_path.rsplit(".", 1)
    module = __import__(parts[0], fromlist=[parts[1]])
    ModelCls = getattr(module, parts[1])

    # Pop the 'class' key before forwarding to constructor
    init_kwargs = {k: v for k, v in model_cfg.items() if k != "class"}
    model = ModelCls(**init_kwargs).to(device)
    return model


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    tr_cfg: Dict[str, Any],
    epochs: int,
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """Build a learning-rate scheduler from training config."""
    sched_name   = tr_cfg.get("scheduler", "cosine").lower()
    sched_kwargs = tr_cfg.get("scheduler_kwargs", {})

    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, **sched_kwargs
        )
    elif sched_name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=sched_kwargs.get("step_size", 50),
            gamma=sched_kwargs.get("gamma", 0.5),
        )
    elif sched_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=sched_kwargs.get("patience", 10),
            factor=sched_kwargs.get("factor", 0.5),
        )
    elif sched_name in ("none", ""):
        return None
    else:
        raise ValueError(
            f"Unknown scheduler '{sched_name}'. "
            "Choose from 'cosine', 'step', 'plateau', or 'none'."
        )
