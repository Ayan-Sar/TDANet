"""
Visualization utilities for TDANet.

Provides functions to generate all paper figures:
  - Classification maps (RGB composite, GT, prediction, error map)
  - Confusion matrix heatmaps (normalized, annotated)
  - Persistence diagram scatter plots per class
  - Persistence landscape function plots
  - Training convergence curves (loss + accuracy)
  - t-SNE feature space visualizations
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# Optional imports
try:
    from sklearn.manifold import TSNE
    _TSNE_AVAILABLE = True
except ImportError:
    _TSNE_AVAILABLE = False

# ---------------------------------------------------------------------------
# Color palette for HSI classification maps
# ---------------------------------------------------------------------------
_CLASS_COLORS_16 = [
    '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231',
    '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabed4',
    '#469990', '#dcbeff', '#9A6324', '#fffac8', '#800000', '#aaffc3',
]

_CLASS_COLORS_14 = _CLASS_COLORS_16[:14]
_CLASS_COLORS_9  = _CLASS_COLORS_16[:9]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_color_palette(n_classes: int) -> List[str]:
    """Return a list of n_classes distinct hex colors."""
    if n_classes <= 16:
        return _CLASS_COLORS_16[:n_classes]
    # Fall back to matplotlib tab20 + tab20b
    cmap = plt.get_cmap('tab20', n_classes)
    return [mcolors.to_hex(cmap(i)) for i in range(n_classes)]


def _make_rgb_label_image(
    label_map: np.ndarray,
    colors: List[str],
    background: int = 0,
) -> np.ndarray:
    """Convert integer label map to RGB image.

    Args:
        label_map: (H, W) array of integer labels (0 = background).
        colors: list of hex color strings, one per class (1-indexed).
        background: label value for background pixels (rendered as black).

    Returns:
        (H, W, 3) uint8 RGB array.
    """
    H, W = label_map.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    for c_idx, hex_color in enumerate(colors):
        label_val = c_idx + 1  # labels are 1-indexed
        r, g, b = mcolors.to_rgb(hex_color)
        mask = label_map == label_val
        rgb[mask, 0] = int(r * 255)
        rgb[mask, 1] = int(g * 255)
        rgb[mask, 2] = int(b * 255)
    return rgb


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_classification_map(
    hsi_data: np.ndarray,
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
    class_names: List[str],
    rgb_bands: Tuple[int, int, int] = (29, 19, 9),
    save_path: Optional[Union[str, Path]] = None,
    title: str = "TDANet Classification Results",
    figsize: Tuple[int, int] = (20, 5),
    dpi: int = 150,
) -> plt.Figure:
    """Generate a 4-panel classification map figure.

    Panels:
        1. False Color RGB composite
        2. Ground Truth label map
        3. TDANet prediction map
        4. Error map (correct=white, wrong=red)

    Args:
        hsi_data: (H, W, B) hyperspectral image.
        gt_labels: (H, W) ground truth integer labels (0=background).
        pred_labels: (H, W) predicted integer labels (0=background).
        class_names: list of class name strings.
        rgb_bands: tuple of (R, G, B) band indices for false color composite.
        save_path: if given, saves figure to this path.
        title: overall figure title.
        figsize: figure size in inches.
        dpi: figure resolution.

    Returns:
        matplotlib Figure object.
    """
    n_classes = len(class_names)
    colors = _get_color_palette(n_classes)

    # --- False color RGB composite ---
    rgb = hsi_data[:, :, list(rgb_bands)].copy().astype(float)
    for i in range(3):
        band = rgb[:, :, i]
        band = (band - band.min()) / (band.max() - band.min() + 1e-8)
        rgb[:, :, i] = band

    # --- Label images ---
    gt_rgb   = _make_rgb_label_image(gt_labels,   colors)
    pred_rgb = _make_rgb_label_image(pred_labels, colors)

    # --- Error map ---
    mask = gt_labels > 0
    correct = (gt_labels == pred_labels) & mask
    error_map = np.zeros((*gt_labels.shape, 3), dtype=np.uint8)
    error_map[correct]  = [200, 200, 200]  # grey = correct
    error_map[mask & ~correct] = [220, 50, 50]  # red = wrong

    fig, axes = plt.subplots(1, 4, figsize=figsize, dpi=dpi)
    fig.suptitle(title, fontsize=14, fontweight='bold')

    panels = [
        (rgb.clip(0, 1),     "False Color Composite"),
        (gt_rgb,              "Ground Truth"),
        (pred_rgb,            "TDANet Prediction"),
        (error_map,           "Error Map"),
    ]
    for ax, (img, lbl) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(lbl, fontsize=11)
        ax.axis('off')

    # Add class legend
    patches = [
        mpatches.Patch(color=colors[i], label=f"{i+1}. {class_names[i]}")
        for i in range(n_classes)
    ]
    fig.legend(
        handles=patches,
        loc='lower center',
        ncol=min(n_classes, 8),
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.05),
    )

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight', dpi=dpi)
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    normalize: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Confusion Matrix",
    figsize: Optional[Tuple[int, int]] = None,
    dpi: int = 150,
) -> plt.Figure:
    """Plot a styled confusion matrix heatmap.

    Args:
        cm: (C, C) integer confusion matrix.
        class_names: list of class name strings.
        normalize: if True, normalize rows to [0, 1].
        save_path: optional path to save figure.
        title: figure title.
        figsize: figure size; auto-computed if None.
        dpi: figure resolution.

    Returns:
        matplotlib Figure object.
    """
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = cm.astype(float) / (row_sums + 1e-8)
        fmt = '.2f'
    else:
        cm_plot = cm
        fmt = 'd'

    n = len(class_names)
    if figsize is None:
        sz = max(8, n * 0.6)
        figsize = (sz, sz)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    sns.heatmap(
        cm_plot, annot=True, fmt=fmt, cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5, linecolor='gray',
        vmin=0, vmax=1 if normalize else None,
        cbar_kws={'shrink': 0.8},
    )
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Predicted Class', fontsize=11)
    ax.set_ylabel('True Class', fontsize=11)
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.tick_params(axis='y', rotation=0,  labelsize=8)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight', dpi=dpi)
    return fig


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Training Curves",
    figsize: Tuple[int, int] = (15, 4),
    dpi: int = 150,
) -> plt.Figure:
    """Plot training loss components and validation accuracy curves.

    Args:
        history: dict with keys 'train_loss', 'train_ce', 'train_betti',
                 'val_oa', 'val_aa', 'val_kappa', 'betti_error'.
        save_path: optional save path.
        title: overall figure title.
        figsize: figure size.
        dpi: resolution.

    Returns:
        matplotlib Figure object.
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=dpi)
    fig.suptitle(title, fontsize=13, fontweight='bold')

    epochs = range(1, len(history.get('train_loss', [])) + 1)

    # Panel 1: Training losses
    ax = axes[0]
    if 'train_loss' in history:
        ax.plot(epochs, history['train_loss'], label='Total Loss', color='#1f77b4', lw=2)
    if 'train_ce' in history:
        ax.plot(epochs, history['train_ce'],   label='CE Loss',    color='#ff7f0e', lw=1.5, ls='--')
    if 'train_betti' in history:
        ax.plot(epochs, history['train_betti'],label='Betti Loss', color='#2ca02c', lw=1.5, ls=':')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Training Losses')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # Panel 2: Validation metrics
    ax = axes[1]
    if 'val_oa' in history:
        ax.plot(epochs[:len(history['val_oa'])], [v*100 for v in history['val_oa']],
                label='OA (%)', color='#1f77b4', lw=2)
    if 'val_aa' in history:
        ax.plot(epochs[:len(history['val_aa'])], [v*100 for v in history['val_aa']],
                label='AA (%)', color='#ff7f0e', lw=1.5, ls='--')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy (%)')
    ax.set_title('Validation Accuracy')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # Panel 3: Betti error evolution
    ax = axes[2]
    if 'betti_error' in history:
        be = history['betti_error']
        ax.plot(range(1, len(be)+1), be, color='#d62728', lw=2)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Betti Error')
        ax.set_title('Topological Consistency Error')
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Betti error\nnot recorded',
                ha='center', va='center', transform=ax.transAxes, fontsize=11, color='gray')
        ax.set_title('Topological Consistency Error')

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight', dpi=dpi)
    return fig


def plot_persistence_diagrams(
    diagrams_per_class: Dict[str, Dict[str, np.ndarray]],
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Persistence Diagrams by Class",
    max_classes: int = 6,
    figsize_per_row: Tuple[int, int] = (4, 3),
    dpi: int = 120,
) -> plt.Figure:
    """Plot persistence diagrams (birth-death scatter) for multiple classes.

    Args:
        diagrams_per_class: dict mapping class_name -> {'H0': (N,2), 'H1': (N,2)} arrays.
        save_path: optional save path.
        title: figure title.
        max_classes: max number of classes to plot.
        figsize_per_row: size per subplot.
        dpi: resolution.

    Returns:
        matplotlib Figure object.
    """
    class_names = list(diagrams_per_class.keys())[:max_classes]
    n = len(class_names)
    n_rows = 2  # H0 and H1
    fig, axes = plt.subplots(
        n_rows, n,
        figsize=(figsize_per_row[0]*n, figsize_per_row[1]*n_rows),
        dpi=dpi,
    )
    fig.suptitle(title, fontsize=13, fontweight='bold')

    if n == 1:
        axes = axes[:, np.newaxis]

    for col, cls_name in enumerate(class_names):
        diags = diagrams_per_class[cls_name]
        for row, dim in enumerate(['H0', 'H1']):
            ax = axes[row, col]
            dgm = diags.get(dim, np.zeros((0, 2)))
            # Diagonal reference line
            ax_min = min(dgm[:, 0].min(), 0) if len(dgm) > 0 else 0
            ax_max = max(dgm[:, 1].max(), 1) if len(dgm) > 0 else 1
            ax.plot([ax_min, ax_max], [ax_min, ax_max], 'k--', lw=0.8, alpha=0.5)
            if len(dgm) > 0:
                persistence = dgm[:, 1] - dgm[:, 0]
                sc = ax.scatter(
                    dgm[:, 0], dgm[:, 1],
                    c=persistence, cmap='viridis', s=20, alpha=0.7,
                    vmin=0, vmax=persistence.max() + 1e-8,
                )
                plt.colorbar(sc, ax=ax, shrink=0.7, label='Persistence')
            ax.set_xlabel('Birth', fontsize=8)
            ax.set_ylabel('Death', fontsize=8)
            if row == 0:
                ax.set_title(cls_name, fontsize=9, fontweight='bold')
            ax.set_aspect('equal', adjustable='box')
            ax.tick_params(labelsize=7)
            ax.text(0.02, 0.96, f'$H_{row}$', transform=ax.transAxes,
                    fontsize=9, va='top', color='navy')

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight', dpi=dpi)
    return fig


def plot_landscape_functions(
    landscapes: Dict[str, np.ndarray],
    t_grid: np.ndarray,
    n_landscapes: int = 3,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Persistence Landscape Functions",
    figsize: Tuple[int, int] = (14, 4),
    dpi: int = 120,
) -> plt.Figure:
    """Plot persistence landscape functions λ_k(t) for multiple classes.

    Args:
        landscapes: dict mapping class_name -> (K, N_t) landscape array.
        t_grid: (N_t,) sampling points.
        n_landscapes: number of landscape functions to show (k=1..n_landscapes).
        save_path: optional save path.
        title: figure title.
        figsize: figure size.
        dpi: resolution.

    Returns:
        matplotlib Figure object.
    """
    class_names = list(landscapes.keys())
    n = len(class_names)
    fig, axes = plt.subplots(1, n, figsize=figsize, dpi=dpi, sharey=False)
    fig.suptitle(title, fontsize=13, fontweight='bold')
    if n == 1:
        axes = [axes]

    colors = plt.cm.cool(np.linspace(0.1, 0.9, n_landscapes))
    for ax, cls_name in zip(axes, class_names):
        lnds = landscapes[cls_name]  # (K, N_t)
        K = min(n_landscapes, lnds.shape[0])
        for k in range(K):
            ax.fill_between(t_grid, lnds[k], alpha=0.3, color=colors[k])
            ax.plot(t_grid, lnds[k], lw=1.5, color=colors[k], label=f'λ_{k+1}')
        ax.set_title(cls_name, fontsize=9, fontweight='bold')
        ax.set_xlabel('t', fontsize=8)
        ax.set_ylabel('λ(t)', fontsize=8)
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight', dpi=dpi)
    return fig


def plot_tsne(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    save_path: Optional[Union[str, Path]] = None,
    title: str = "t-SNE Feature Visualization",
    figsize: Tuple[int, int] = (8, 7),
    dpi: int = 120,
    perplexity: float = 30.0,
    n_iter: int = 1000,
    sample_n: int = 3000,
) -> plt.Figure:
    """Plot t-SNE 2D embedding of feature vectors colored by class.

    Args:
        features: (N, D) feature matrix.
        labels: (N,) integer class labels (0-indexed).
        class_names: list of class name strings.
        save_path: optional save path.
        title: figure title.
        figsize: figure size.
        dpi: resolution.
        perplexity: t-SNE perplexity.
        n_iter: t-SNE optimization iterations.
        sample_n: max samples to use (subsampled for speed).

    Returns:
        matplotlib Figure object.
    """
    if not _TSNE_AVAILABLE:
        raise ImportError("scikit-learn is required for t-SNE visualization.")

    # Subsample if needed
    if len(features) > sample_n:
        idx = np.random.choice(len(features), sample_n, replace=False)
        features = features[idx]
        labels = labels[idx]

    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter,
                random_state=42, n_jobs=-1)
    emb = tsne.fit_transform(features)

    n_classes = len(class_names)
    colors = _get_color_palette(n_classes)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    for c_idx, cls_name in enumerate(class_names):
        mask = labels == c_idx
        if mask.sum() == 0:
            continue
        ax.scatter(
            emb[mask, 0], emb[mask, 1],
            c=colors[c_idx], s=8, alpha=0.7, label=cls_name,
        )
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('t-SNE dim 1', fontsize=10)
    ax.set_ylabel('t-SNE dim 2', fontsize=10)
    ax.legend(
        markerscale=2, fontsize=7,
        loc='upper right', framealpha=0.8,
        ncol=2 if n_classes > 8 else 1,
    )
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.2)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight', dpi=dpi)
    return fig


def plot_ablation_bars(
    ablation_results: Dict[str, Dict[str, float]],
    metric: str = 'OA',
    datasets: Optional[List[str]] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Ablation Study",
    figsize: Tuple[int, int] = (14, 5),
    dpi: int = 120,
) -> plt.Figure:
    """Bar chart comparing ablation variants across datasets.

    Args:
        ablation_results: dict mapping variant_name -> {dataset_name -> metric_value}.
        metric: metric label (for y-axis).
        datasets: list of dataset names to include (all if None).
        save_path: optional save path.
        title: figure title.
        figsize: figure size.
        dpi: resolution.

    Returns:
        matplotlib Figure object.
    """
    if datasets is None:
        # Collect all dataset names
        all_ds: set = set()
        for v in ablation_results.values():
            all_ds.update(v.keys())
        datasets = sorted(all_ds)

    variants = list(ablation_results.keys())
    n_variants = len(variants)
    n_ds = len(datasets)
    x = np.arange(n_ds)
    width = 0.8 / n_variants

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    cmap = plt.cm.tab10
    for i, variant in enumerate(variants):
        values = [ablation_results[variant].get(ds, 0.0) for ds in datasets]
        offset = (i - n_variants / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=variant,
                      color=cmap(i / n_variants), edgecolor='white', lw=0.5)
        # Value labels on bars
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=7, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=10)
    ax.set_ylabel(f'{metric} (%)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(min([v for d in ablation_results.values() for v in d.values()]) - 2, 100)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight', dpi=dpi)
    return fig
