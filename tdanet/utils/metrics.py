"""
Metrics Utilities
=================
Pure-NumPy implementations of standard HSI classification metrics.
All functions accept 0-based integer label arrays.

Functions
---------
compute_oa            Overall Accuracy
compute_aa            Average (per-class) Accuracy
compute_kappa         Cohen's Kappa coefficient
compute_per_class_accuracy  Per-class recall array
compute_f1_scores     Per-class F1 scores
compute_all_metrics   Aggregated dict of all metrics
format_results_table  Pretty ASCII / markdown table from results dict
"""

from __future__ import annotations

import textwrap
from typing import Dict, List, Optional

import numpy as np


# ===========================================================================
# Individual metric functions
# ===========================================================================


def compute_oa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Overall Accuracy (OA).

    .. math::
        \\text{OA} = \\frac{\\text{# correctly classified pixels}}
                           {\\text{total pixels}}

    Parameters
    ----------
    y_true : np.ndarray, shape (N,)
        Ground-truth class indices (0-based integers).
    y_pred : np.ndarray, shape (N,)
        Predicted class indices (0-based integers).

    Returns
    -------
    oa : float
        Overall accuracy in [0, 1].

    Examples
    --------
    >>> y_true = np.array([0, 1, 2, 1, 0])
    >>> y_pred = np.array([0, 1, 0, 1, 0])
    >>> compute_oa(y_true, y_pred)
    0.8
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) == 0:
        return 0.0
    return float((y_true == y_pred).sum() / len(y_true))


def compute_aa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: Optional[int] = None,
) -> float:
    """Compute Average Accuracy (AA) — mean of per-class recall.

    .. math::
        \\text{AA} = \\frac{1}{K} \\sum_{c=1}^{K}
                     \\frac{\\text{TP}_c}{n_c}

    Only classes present in ``y_true`` contribute to the average.

    Parameters
    ----------
    y_true : np.ndarray, shape (N,)
        Ground-truth class indices.
    y_pred : np.ndarray, shape (N,)
        Predicted class indices.
    num_classes : int or None
        Number of classes.  If ``None``, inferred as
        ``max(y_true.max(), y_pred.max()) + 1``.

    Returns
    -------
    aa : float
        Average accuracy in [0, 1].

    Examples
    --------
    >>> y_true = np.array([0, 0, 1, 1, 2, 2])
    >>> y_pred = np.array([0, 1, 1, 1, 2, 0])
    >>> round(compute_aa(y_true, y_pred), 4)
    0.6667
    """
    per_class = compute_per_class_accuracy(y_true, y_pred, num_classes)
    y_true = np.asarray(y_true).ravel()
    K = len(per_class)
    # Only average over classes that appear in y_true
    present = [c for c in range(K) if (y_true == c).any()]
    if not present:
        return 0.0
    return float(per_class[present].mean())


def compute_kappa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: Optional[int] = None,
) -> float:
    """Compute Cohen's Kappa coefficient (κ).

    .. math::
        \\kappa = \\frac{p_o - p_e}{1 - p_e}

    where :math:`p_o` = observed agreement (OA) and
    :math:`p_e` = expected chance agreement.

    Parameters
    ----------
    y_true : np.ndarray, shape (N,)
        Ground-truth class indices.
    y_pred : np.ndarray, shape (N,)
        Predicted class indices.
    num_classes : int or None
        Number of classes.  Inferred from data when ``None``.

    Returns
    -------
    kappa : float
        Cohen's κ ∈ [−1, 1].  A value near 1 indicates near-perfect
        agreement; near 0 indicates random agreement.

    Examples
    --------
    >>> y_true = np.array([0, 1, 2, 1, 0, 2])
    >>> y_pred = np.array([0, 1, 2, 1, 0, 2])
    >>> compute_kappa(y_true, y_pred)
    1.0
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    K = int(max(y_true.max(), y_pred.max())) + 1 if num_classes is None else num_classes
    N = len(y_true)

    cm = np.zeros((K, K), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < K and 0 <= p < K:
            cm[t, p] += 1

    po = cm.diagonal().sum() / N
    row_sums = cm.sum(axis=1).astype(np.float64)
    col_sums = cm.sum(axis=0).astype(np.float64)
    pe = (row_sums * col_sums).sum() / (N ** 2)

    if abs(1.0 - pe) < 1e-10:
        return 1.0 if abs(po - pe) < 1e-10 else 0.0
    return float((po - pe) / (1.0 - pe))


def compute_per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """Compute per-class recall (producer's accuracy).

    .. math::
        \\text{acc}_c = \\frac{n_{cc}}{n_c}

    where :math:`n_{cc}` = true positives for class *c* and
    :math:`n_c` = total ground-truth samples of class *c*.

    Parameters
    ----------
    y_true : np.ndarray, shape (N,)
        Ground-truth class indices.
    y_pred : np.ndarray, shape (N,)
        Predicted class indices.
    num_classes : int or None
        Number of classes.

    Returns
    -------
    per_class_acc : np.ndarray, shape (num_classes,)
        Recall per class.  Classes absent in ``y_true`` receive a value
        of 0.0.

    Examples
    --------
    >>> y_true = np.array([0, 0, 1, 1, 2, 2])
    >>> y_pred = np.array([0, 1, 1, 1, 2, 0])
    >>> compute_per_class_accuracy(y_true, y_pred)
    array([0.5, 1. , 0.5], dtype=float32)
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    K = int(max(y_true.max(), y_pred.max())) + 1 if num_classes is None else num_classes

    per_class_acc = np.zeros(K, dtype=np.float32)
    for c in range(K):
        mask = y_true == c
        if mask.sum() > 0:
            per_class_acc[c] = float((y_pred[mask] == c).sum() / mask.sum())
    return per_class_acc


def compute_f1_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """Compute per-class F1 (Dice) scores.

    .. math::
        F1_c = \\frac{2 \\cdot \\text{TP}_c}
                     {2 \\cdot \\text{TP}_c + \\text{FP}_c + \\text{FN}_c}

    Parameters
    ----------
    y_true : np.ndarray, shape (N,)
        Ground-truth class indices.
    y_pred : np.ndarray, shape (N,)
        Predicted class indices.
    num_classes : int or None
        Number of classes.

    Returns
    -------
    f1 : np.ndarray, shape (num_classes,)
        Per-class F1 scores (float32).  Classes with no predictions or
        no ground-truth samples receive 0.0.

    Examples
    --------
    >>> y_true = np.array([0, 0, 1, 1])
    >>> y_pred = np.array([0, 1, 1, 1])
    >>> compute_f1_scores(y_true, y_pred)
    array([0.6667, 0.8   ], dtype=float32)
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    K = int(max(y_true.max(), y_pred.max())) + 1 if num_classes is None else num_classes

    f1 = np.zeros(K, dtype=np.float32)
    for c in range(K):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1[c] = (2 * tp) / denom
    return f1


# ===========================================================================
# Aggregated metrics
# ===========================================================================


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: Optional[int] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Compute all HSI classification metrics in a single call.

    Aggregates OA, AA, κ, per-class accuracy, and per-class F1 into a
    single dictionary suitable for logging or result reporting.

    Parameters
    ----------
    y_true : np.ndarray, shape (N,)
        Ground-truth class indices.
    y_pred : np.ndarray, shape (N,)
        Predicted class indices.
    num_classes : int or None
        Number of classes.
    class_names : list of str or None
        Optional class name labels; used as keys for per-class results.

    Returns
    -------
    metrics : dict
        Keys: ``'OA'``, ``'AA'``, ``'kappa'``, ``'per_class_acc'``,
        ``'per_class_f1'``, ``'mean_f1'``.  When ``class_names`` is
        provided, also includes ``'per_class_acc_named'`` and
        ``'per_class_f1_named'`` dicts.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    K = int(max(y_true.max(), y_pred.max())) + 1 if num_classes is None else num_classes

    oa  = compute_oa(y_true, y_pred)
    aa  = compute_aa(y_true, y_pred, K)
    kap = compute_kappa(y_true, y_pred, K)
    pca = compute_per_class_accuracy(y_true, y_pred, K)
    f1  = compute_f1_scores(y_true, y_pred, K)

    present = [c for c in range(K) if (y_true == c).any()]
    mean_f1 = float(f1[present].mean()) if present else 0.0

    metrics: Dict[str, object] = {
        "OA":            oa,
        "AA":            aa,
        "kappa":         kap,
        "per_class_acc": pca,
        "per_class_f1":  f1,
        "mean_f1":       mean_f1,
    }

    if class_names is not None:
        metrics["per_class_acc_named"] = {
            name: float(pca[i]) for i, name in enumerate(class_names)
        }
        metrics["per_class_f1_named"] = {
            name: float(f1[i]) for i, name in enumerate(class_names)
        }

    return metrics


# ===========================================================================
# Pretty formatting
# ===========================================================================


def format_results_table(
    results_dict: Dict[str, object],
    title: str = "Classification Results",
    float_precision: int = 4,
) -> str:
    """Format a metrics dictionary as a pretty ASCII / markdown table.

    Scalar values are printed inline; array values (per-class) are
    formatted as sub-tables.

    Parameters
    ----------
    results_dict : dict
        Output of :func:`compute_all_metrics` or similar.
    title : str, default 'Classification Results'
        Header printed above the table.
    float_precision : int, default 4
        Number of decimal places for float values.

    Returns
    -------
    table : str
        Multi-line string with the formatted table.

    Examples
    --------
    >>> metrics = compute_all_metrics(y_true, y_pred, num_classes=16)
    >>> print(format_results_table(metrics))
    ╔══════════════════════════════╗
    ║   Classification Results    ║
    ╠══════════════════════════════╣
    ...
    """
    fmt = f"{{:.{float_precision}f}}"
    lines: List[str] = []

    # ---- Header -----------------------------------------------------------
    border_len = 44
    lines.append("╔" + "═" * border_len + "╗")
    header = f"  {title}  "
    lines.append("║" + header.center(border_len) + "║")
    lines.append("╠" + "═" * border_len + "╣")

    # ---- Scalar metrics ---------------------------------------------------
    scalar_keys = ["OA", "AA", "kappa", "mean_f1"]
    for key in scalar_keys:
        if key in results_dict:
            val = results_dict[key]
            val_str = fmt.format(float(val))
            row = f"  {key:<20} {val_str}"
            lines.append("║" + row.ljust(border_len) + "║")

    # ---- Per-class arrays -------------------------------------------------
    array_keys = [k for k in results_dict if "per_class" in k and isinstance(results_dict[k], np.ndarray)]
    for key in array_keys:
        arr = results_dict[key]
        lines.append("╠" + "─" * border_len + "╣")
        lines.append("║" + f"  {key}".ljust(border_len) + "║")
        for i, v in enumerate(arr):
            row = f"    Class {i:>3}:  {fmt.format(float(v))}"
            lines.append("║" + row.ljust(border_len) + "║")

    # ---- Footer -----------------------------------------------------------
    lines.append("╚" + "═" * border_len + "╝")

    return "\n".join(lines)
