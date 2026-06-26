"""
TDANet Evaluation Module
========================
Comprehensive evaluation utilities for Hyperspectral Image (HSI)
classification, including standard accuracy metrics, statistical
significance tests, computational profiling, and inference timing.

Public API
----------
compute_metrics(y_true, y_pred, num_classes)
    OA, AA, κ, per-class accuracy, confusion matrix.
evaluate_model(model, test_loader, device, num_classes)
    Full inference + metrics loop.
mcnemar_test(pred1, pred2, y_true)
    McNemar's χ² test for paired classifiers.
wilcoxon_test(oa_scores_model1, oa_scores_model2)
    Wilcoxon signed-rank test for repeated evaluations.
compute_flops(model, input_shape)
    FLOPs and parameter count via thop or fvcore.
measure_inference_time(model, patch, device, n_runs=100)
    Mean inference latency in milliseconds.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable

from scipy.stats import wilcoxon as scipy_wilcoxon

logger = logging.getLogger(__name__)


# ===========================================================================
# compute_metrics
# ===========================================================================


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> Dict[str, Any]:
    """Compute standard HSI classification metrics.

    Metric Definitions
    ------------------
    **Overall Accuracy (OA)**:

    .. math::
        \\text{OA} = \\frac{\\sum_{c} n_{cc}}{N}

    where :math:`n_{cc}` = correctly classified samples of class *c*,
    :math:`N` = total samples.

    **Average Accuracy (AA)**:

    .. math::
        \\text{AA} = \\frac{1}{K} \\sum_{c=1}^{K} \\frac{n_{cc}}{n_c}

    where :math:`n_c` = total samples of class *c*, :math:`K` = classes.

    **Cohen's Kappa (κ)**:

    .. math::
        \\kappa = \\frac{\\text{OA} - p_e}{1 - p_e}, \\quad
        p_e = \\frac{1}{N^2} \\sum_{c} (\\text{row}_c \\cdot \\text{col}_c)

    where :math:`p_e` is the chance agreement probability.

    Parameters
    ----------
    y_true : np.ndarray, shape (N,)
        Ground-truth class indices (0-based).
    y_pred : np.ndarray, shape (N,)
        Predicted class indices (0-based).
    num_classes : int
        Total number of classes (required for fixed-size confusion matrix).

    Returns
    -------
    metrics : dict
        Keys:
        - ``'OA'`` : float  Overall Accuracy ∈ [0, 1]
        - ``'AA'`` : float  Average Accuracy ∈ [0, 1]
        - ``'kappa'`` : float  Cohen's Kappa ∈ [−1, 1]
        - ``'per_class_acc'`` : np.ndarray, shape (num_classes,)
        - ``'confusion_matrix'`` : np.ndarray, shape (num_classes, num_classes)

    Examples
    --------
    >>> y_true = np.array([0, 0, 1, 1, 2, 2])
    >>> y_pred = np.array([0, 1, 1, 1, 2, 0])
    >>> m = compute_metrics(y_true, y_pred, num_classes=3)
    >>> round(m['OA'], 4)
    0.6667
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    # ---- Confusion matrix --------------------------------------------------
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    N = cm.sum()
    if N == 0:
        raise ValueError("Confusion matrix is empty — y_true and y_pred may be mismatched.")

    # ---- Overall Accuracy --------------------------------------------------
    oa = cm.diagonal().sum() / N

    # ---- Per-class Accuracy ------------------------------------------------
    per_class_acc = np.zeros(num_classes, dtype=np.float64)
    row_sums = cm.sum(axis=1)
    for c in range(num_classes):
        if row_sums[c] > 0:
            per_class_acc[c] = cm[c, c] / row_sums[c]

    # ---- Average Accuracy --------------------------------------------------
    present_classes = np.where(row_sums > 0)[0]
    aa = per_class_acc[present_classes].mean() if len(present_classes) > 0 else 0.0

    # ---- Cohen's Kappa ------------------------------------------------------
    row_sums_f = cm.sum(axis=1).astype(np.float64)
    col_sums_f = cm.sum(axis=0).astype(np.float64)
    p_e = (row_sums_f * col_sums_f).sum() / (N ** 2)
    kappa = (oa - p_e) / (1.0 - p_e) if (1.0 - p_e) > 1e-10 else 0.0

    return {
        "OA":              float(oa),
        "AA":              float(aa),
        "kappa":           float(kappa),
        "per_class_acc":   per_class_acc.astype(np.float32),
        "confusion_matrix": cm,
    }


# ===========================================================================
# evaluate_model
# ===========================================================================


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """Run full inference on a test DataLoader and compute all HSI metrics.

    Parameters
    ----------
    model : nn.Module
        Trained model.  Will be set to ``eval()`` mode internally.
    test_loader : DataLoader
        DataLoader for the test split.
    device : torch.device
        Device to run inference on.
    num_classes : int
        Total number of classes.
    return_predictions : bool, default False
        If ``True``, include raw ``'y_pred'`` and ``'y_true'`` arrays in
        the returned dict.

    Returns
    -------
    results : dict
        All keys from :func:`compute_metrics` plus:
        - ``'inference_time_ms'`` : mean per-batch inference time (ms)
        - ``'y_pred'`` : np.ndarray (only when ``return_predictions=True``)
        - ``'y_true'`` : np.ndarray (only when ``return_predictions=True``)
    """
    model.eval()

    all_preds:  List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    batch_times: List[float] = []

    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Evaluating", dynamic_ncols=True)
        for patches, labels in pbar:
            patches = patches.to(device, non_blocking=True)
            labels  = labels.to(device,  non_blocking=True)

            t_start = time.perf_counter()
            outputs = model(patches)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_end = time.perf_counter()

            batch_times.append((t_end - t_start) * 1000.0)  # ms

            logits = outputs["logits"] if isinstance(outputs, dict) else outputs
            preds  = logits.argmax(dim=1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    results = compute_metrics(y_true, y_pred, num_classes)
    results["inference_time_ms"] = float(np.mean(batch_times))

    if return_predictions:
        results["y_pred"] = y_pred
        results["y_true"] = y_true

    logger.info(
        "Evaluation complete → OA=%.2f%%  AA=%.2f%%  κ=%.4f  "
        "mean_batch_time=%.2f ms",
        results["OA"] * 100, results["AA"] * 100, results["kappa"],
        results["inference_time_ms"],
    )
    return results


# ===========================================================================
# Statistical tests
# ===========================================================================


def mcnemar_test(
    pred1: np.ndarray,
    pred2: np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, float]:
    """McNemar's test for statistical significance between two classifiers.

    Tests whether two models make *significantly different* errors on the
    same test set.  Uses the corrected McNemar statistic:

    .. math::
        \\chi^2 = \\frac{(|b - c| - 1)^2}{b + c}

    where *b* = samples correct by model 1, wrong by model 2; and
    *c* = samples wrong by model 1, correct by model 2.

    Under H₀ (the two classifiers perform equally), χ² follows a
    chi-squared distribution with 1 degree of freedom.

    Parameters
    ----------
    pred1 : np.ndarray, shape (N,)
        Predicted labels from classifier 1.
    pred2 : np.ndarray, shape (N,)
        Predicted labels from classifier 2.
    y_true : np.ndarray, shape (N,)
        Ground-truth labels.

    Returns
    -------
    result : dict
        - ``'chi2'``   : float  McNemar χ² statistic
        - ``'p_value'``: float  p-value (two-tailed)
        - ``'b'``      : int    correct-1 / wrong-2 count
        - ``'c'``      : int    wrong-1 / correct-2 count

    Notes
    -----
    A p-value < 0.05 indicates that the performance difference is
    statistically significant at the 5% level.

    References
    ----------
    McNemar, Q. (1947). *Note on the sampling error of the difference
    between correlated proportions or percentages.*
    Psychometrika, 12(2), 153–157.
    """
    from scipy.stats import chi2

    correct1 = (pred1 == y_true)
    correct2 = (pred2 == y_true)

    # Contingency table cells
    b = int(( correct1 & ~correct2).sum())   # model1 right, model2 wrong
    c = int((~correct1 &  correct2).sum())   # model1 wrong, model2 right

    denom = b + c
    if denom == 0:
        logger.warning("McNemar test: b+c=0 — classifiers make identical errors.")
        return {"chi2": 0.0, "p_value": 1.0, "b": b, "c": c}

    # Corrected McNemar statistic (Edwards continuity correction)
    chi2_stat = (abs(b - c) - 1.0) ** 2 / denom
    p_value   = 1.0 - chi2.cdf(chi2_stat, df=1)

    logger.info(
        "McNemar test: χ²=%.4f, p=%.4f, b=%d, c=%d",
        chi2_stat, p_value, b, c,
    )
    return {
        "chi2":    float(chi2_stat),
        "p_value": float(p_value),
        "b":       b,
        "c":       c,
    }


def wilcoxon_test(
    oa_scores_model1: Union[List[float], np.ndarray],
    oa_scores_model2: Union[List[float], np.ndarray],
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """Wilcoxon signed-rank test for repeated evaluation scores.

    Non-parametric test for the null hypothesis that two related paired
    samples come from the same distribution.  Suitable for comparing
    OA scores across multiple random seeds or data splits.

    .. math::
        W = \\sum_{i: d_i \\neq 0} \\text{sgn}(d_i) \\cdot R_i

    where :math:`d_i = x_{1i} - x_{2i}` and :math:`R_i` is the rank
    of :math:`|d_i|`.

    Parameters
    ----------
    oa_scores_model1 : array-like, shape (n_runs,)
        OA scores (or any scalar metric) from model 1 across *n_runs*.
    oa_scores_model2 : array-like, shape (n_runs,)
        OA scores from model 2 (must be same length).
    alternative : {'two-sided', 'greater', 'less'}, default 'two-sided'
        Defines the alternative hypothesis.

    Returns
    -------
    result : dict
        - ``'statistic'`` : float  Wilcoxon W statistic
        - ``'p_value'``   : float  p-value

    Raises
    ------
    ValueError
        If the two score arrays have different lengths.

    References
    ----------
    Wilcoxon, F. (1945). *Individual comparisons by ranking methods.*
    Biometrics Bulletin, 1(6), 80–83.
    """
    s1 = np.asarray(oa_scores_model1, dtype=np.float64)
    s2 = np.asarray(oa_scores_model2, dtype=np.float64)

    if len(s1) != len(s2):
        raise ValueError(
            f"Score arrays must have the same length; "
            f"got {len(s1)} and {len(s2)}."
        )

    stat, p_value = scipy_wilcoxon(s1, s2, alternative=alternative)

    logger.info(
        "Wilcoxon signed-rank test (%s): W=%.4f, p=%.4f",
        alternative, stat, p_value,
    )
    return {"statistic": float(stat), "p_value": float(p_value)}


# ===========================================================================
# Computational profiling
# ===========================================================================


def compute_flops(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Compute FLOPs and parameter count for the model.

    Tries ``thop`` (ptflops) first, then ``fvcore`` as a fallback.
    If neither is installed, returns approximate parameter counts only.

    Parameters
    ----------
    model : nn.Module
        Model to profile.
    input_shape : tuple
        Shape of a **single** input tensor, e.g. ``(C, H, W)`` for a
        single patch (batch dimension is added automatically).
    device : torch.device or None
        Device to run the dummy forward pass on.  Defaults to CPU.

    Returns
    -------
    profile : dict
        - ``'flops'``       : int   Total multiply-accumulate operations
        - ``'params'``      : int   Total trainable parameters
        - ``'flops_str'``   : str   Human-readable FLOPs (e.g. '1.23 GMac')
        - ``'params_str'``  : str   Human-readable params (e.g. '1.23 M')
        - ``'backend'``     : str   Which library was used
    """
    if device is None:
        device = torch.device("cpu")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # ---- Try thop -----------------------------------------------------------
    try:
        from thop import profile as thop_profile, clever_format

        dummy = torch.zeros(1, *input_shape).to(device)
        model_cpu = model.to(device)
        flops, _ = thop_profile(model_cpu, inputs=(dummy,), verbose=False)
        flops_str, params_str = clever_format([flops, total_params], "%.3f")
        return {
            "flops":      int(flops),
            "params":     total_params,
            "flops_str":  flops_str,
            "params_str": params_str,
            "backend":    "thop",
        }
    except ImportError:
        pass

    # ---- Try fvcore ---------------------------------------------------------
    try:
        from fvcore.nn import FlopCountAnalysis, flop_count_str, parameter_count

        dummy  = torch.zeros(1, *input_shape).to(device)
        flops  = FlopCountAnalysis(model.to(device), dummy)
        total_flops = flops.total()

        def _human(n: int) -> str:
            for unit, scale in [("G", 1e9), ("M", 1e6), ("K", 1e3)]:
                if n >= scale:
                    return f"{n / scale:.3f} {unit}"
            return str(n)

        return {
            "flops":      total_flops,
            "params":     total_params,
            "flops_str":  _human(total_flops),
            "params_str": _human(total_params),
            "backend":    "fvcore",
        }
    except ImportError:
        pass

    # ---- Fallback -----------------------------------------------------------
    logger.warning(
        "Neither 'thop' nor 'fvcore' is installed. "
        "Install one for FLOPs analysis: pip install thop  OR  pip install fvcore"
    )
    return {
        "flops":      -1,
        "params":     total_params,
        "flops_str":  "N/A (install thop or fvcore)",
        "params_str": f"{total_params / 1e6:.3f} M",
        "backend":    "none",
    }


# ===========================================================================
# Inference timing
# ===========================================================================


def measure_inference_time(
    model: nn.Module,
    patch: torch.Tensor,
    device: torch.device,
    n_runs: int = 100,
    n_warmup: int = 10,
) -> Dict[str, float]:
    """Measure mean single-sample inference latency.

    Performs ``n_warmup`` warm-up passes (not timed) followed by
    ``n_runs`` timed forward passes.  On CUDA, GPU events are used for
    accurate timing; on CPU, :func:`time.perf_counter` is used.

    Parameters
    ----------
    model : nn.Module
        Model to benchmark.
    patch : torch.Tensor, shape (C, H, W) or (1, C, H, W)
        Representative input patch.  A batch dimension is added if
        missing.
    device : torch.device
        Device to benchmark on.
    n_runs : int, default 100
        Number of timed forward passes.
    n_warmup : int, default 10
        Number of untimed warm-up passes.

    Returns
    -------
    timing : dict
        - ``'mean_ms'``   : float  Mean latency (milliseconds)
        - ``'std_ms'``    : float  Standard deviation of latency
        - ``'min_ms'``    : float  Minimum latency
        - ``'max_ms'``    : float  Maximum latency
        - ``'n_runs'``    : int    Number of timed runs

    Examples
    --------
    >>> patch  = torch.randn(200, 25, 25)
    >>> device = torch.device("cuda")
    >>> timing = measure_inference_time(model, patch, device, n_runs=200)
    >>> print(f"Mean: {timing['mean_ms']:.3f} ms")
    """
    model = model.to(device)
    model.eval()

    # Add batch dim if needed
    if patch.dim() == 3:
        patch = patch.unsqueeze(0)
    patch = patch.to(device)

    latencies: List[float] = []

    with torch.no_grad():
        # Warm-up
        for _ in range(n_warmup):
            _ = model(patch)
            if device.type == "cuda":
                torch.cuda.synchronize()

        # Timed runs
        for _ in range(n_runs):
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event   = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = model(patch)
                end_event.record()
                torch.cuda.synchronize()
                latencies.append(start_event.elapsed_time(end_event))
            else:
                t0 = time.perf_counter()
                _ = model(patch)
                latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies)
    result = {
        "mean_ms": float(arr.mean()),
        "std_ms":  float(arr.std()),
        "min_ms":  float(arr.min()),
        "max_ms":  float(arr.max()),
        "n_runs":  n_runs,
    }

    logger.info(
        "Inference time (%d runs): %.3f ± %.3f ms  [min=%.3f, max=%.3f]",
        n_runs, result["mean_ms"], result["std_ms"],
        result["min_ms"], result["max_ms"],
    )
    return result
