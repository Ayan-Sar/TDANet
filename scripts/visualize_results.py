"""
TDANet Visualization Script
============================
Generate all paper figures from a trained TDANet checkpoint:
  1. Classification maps  (false-colour RGB | GT | prediction | error map)
  2. Confusion matrix heatmaps
  3. Persistence diagram examples per class
  4. Training convergence curves (loss + accuracy)
  5. t-SNE feature space visualizations
  6. Persistence landscape functions per class

All figures are saved as high-DPI PNG (300 dpi) and PDF to --output_dir.

Example usage
-------------
    python scripts/visualize_results.py \
        --checkpoint experiments/indian_pines/TDANet_IP_seed42/checkpoints/best.pth \
        --dataset Indian_Pines \
        --data_dir data/raw \
        --output_dir figures/indian_pines
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; must be set before pyplot import
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate all TDANet paper figures.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        metavar="PATH",
        help="Path to trained TDANet checkpoint (.pth).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Indian_Pines",
        choices=["Indian_Pines", "Pavia_University", "Salinas", "Botswana"],
        help="Hyperspectral dataset.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/raw",
        metavar="DIR",
        help="Root directory containing raw .mat files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="figures",
        metavar="DIR",
        help="Directory where all figures will be saved.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for t-SNE and data split.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output resolution in dots per inch.",
    )
    parser.add_argument(
        "--fmt",
        type=str,
        nargs="+",
        default=["png", "pdf"],
        choices=["png", "pdf", "svg", "eps"],
        help="Output file format(s).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    root.addHandler(ch)
    return logging.getLogger("tdanet.visualize")


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save_fig(fig: plt.Figure, output_dir: Path, name: str, fmts: list, dpi: int) -> None:
    """Save a matplotlib figure in multiple formats."""
    for fmt in fmts:
        out_path = output_dir / f"{name}.{fmt}"
        fig.savefig(str(out_path), dpi=dpi, bbox_inches="tight", format=fmt)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Classification Maps
# ---------------------------------------------------------------------------

def plot_classification_maps(
    hsi: np.ndarray,
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
    num_classes: int,
    class_names: list,
    output_dir: Path,
    fmts: list,
    dpi: int,
    logger: logging.Logger,
) -> None:
    """Four-panel figure: False-colour RGB | GT | Prediction | Error map."""
    logger.info("Generating classification map figure ...")

    H, W, C = hsi.shape
    cmap = plt.get_cmap("tab20", num_classes + 1)

    # --- False-colour composite (bands chosen for visual clarity) ----------
    r_idx = min(29, C - 1)
    g_idx = min(19, C - 1)
    b_idx = min(9,  C - 1)
    rgb   = hsi[:, :, [r_idx, g_idx, b_idx]]
    rgb   = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-10)

    # --- Prediction map (only labelled pixels have colour) -----------------
    pred_map = np.zeros_like(gt_labels)
    labelled = gt_labels > 0
    pred_map[labelled] = pred_labels[labelled] + 1  # offset 0 = background

    error_map = np.zeros_like(gt_labels)
    error_map[labelled] = (pred_labels[labelled] != (gt_labels[labelled] - 1)).astype(int)

    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    titles = ["False-Colour RGB", "Ground Truth", "Prediction", "Error Map"]

    axes[0].imshow(rgb)
    axes[0].set_title(titles[0], fontsize=13, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(gt_labels, cmap=cmap, vmin=0, vmax=num_classes)
    axes[1].set_title(titles[1], fontsize=13, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(pred_map, cmap=cmap, vmin=0, vmax=num_classes)
    axes[2].set_title(titles[2], fontsize=13, fontweight="bold")
    axes[2].axis("off")

    axes[3].imshow(error_map, cmap="RdYlGn_r", vmin=0, vmax=1)
    axes[3].set_title(titles[3], fontsize=13, fontweight="bold")
    axes[3].axis("off")

    # Shared colourbar for GT and Prediction panels
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, num_classes))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[1:3], fraction=0.02, pad=0.04, aspect=30)
    cbar.set_ticks(np.arange(0.5, num_classes + 1.5))
    cbar.set_ticklabels(["BG"] + [n[:12] for n in class_names], fontsize=7)

    fig.suptitle("TDANet Classification Results", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig(fig, output_dir, "classification_maps", fmts, dpi)
    logger.info(f"  Saved: classification_maps.{fmts}")


# ---------------------------------------------------------------------------
# Figure 2: Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
    num_classes: int,
    class_names: list,
    output_dir: Path,
    fmts: list,
    dpi: int,
    logger: logging.Logger,
) -> None:
    """Normalised confusion matrix heatmap."""
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    logger.info("Generating confusion matrix figure ...")

    labelled   = gt_labels > 0
    y_true     = gt_labels[labelled] - 1
    y_pred     = pred_labels[labelled]

    cm         = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_norm    = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    fig, ax = plt.subplots(figsize=(max(9, num_classes), max(7, num_classes)))
    tick_lbl = [n[:14] for n in class_names]
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        ax=ax,
        xticklabels=tick_lbl,
        yticklabels=tick_lbl,
        linewidths=0.4,
        cbar_kws={"label": "Fraction of True Class"},
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Normalised Confusion Matrix – TDANet", fontsize=14, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    plt.tight_layout()
    save_fig(fig, output_dir, "confusion_matrix", fmts, dpi)
    logger.info(f"  Saved: confusion_matrix.{fmts}")


# ---------------------------------------------------------------------------
# Figure 3: Persistence Diagrams per class
# ---------------------------------------------------------------------------

def plot_persistence_diagrams(
    hsi: np.ndarray,
    gt_labels: np.ndarray,
    num_classes: int,
    class_names: list,
    output_dir: Path,
    fmts: list,
    dpi: int,
    logger: logging.Logger,
    n_points_per_class: int = 100,
) -> None:
    """One persistence diagram per class (H0 and H1 overlaid)."""
    try:
        import gudhi
    except ImportError:
        logger.warning("gudhi not installed – skipping persistence diagram figures.")
        return

    logger.info("Generating persistence diagram figures ...")

    n_cols = min(4, num_classes)
    n_rows = (num_classes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows))
    axes_flat = np.array(axes).flatten()

    H, W, C = hsi.shape
    pixels  = hsi.reshape(-1, C)
    flat_gt = gt_labels.flatten()

    for cls_idx in range(num_classes):
        ax       = axes_flat[cls_idx]
        cls_mask = flat_gt == (cls_idx + 1)
        cls_pix  = pixels[cls_mask]

        if len(cls_pix) == 0:
            ax.axis("off")
            continue

        # Sub-sample for speed
        n = min(n_points_per_class, len(cls_pix))
        idx     = np.random.choice(len(cls_pix), n, replace=False)
        pts     = cls_pix[idx]

        # Run Rips persistence
        rips = gudhi.RipsComplex(points=pts, max_edge_length=1.0)
        st   = rips.create_simplex_tree(max_dimension=2)
        st.compute_persistence()

        for dim_val, (birth, death) in st.persistence():
            if np.isinf(death):
                death = 1.0  # cap infinite classes
            colour = "#1f77b4" if dim_val == 0 else "#d62728"
            ax.scatter(birth, death, c=colour, s=10, alpha=0.6)

        # Diagonal
        lim = 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=0.8, alpha=0.5)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Birth", fontsize=8)
        ax.set_ylabel("Death", fontsize=8)
        ax.set_title(class_names[cls_idx], fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markersize=8, label="H\u2080"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markersize=8, label="H\u2081"),
    ]
    fig.legend(handles=legend_elements, loc="upper right", fontsize=10, title="Homology dim")

    # Turn off unused axes
    for idx in range(num_classes, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Persistence Diagrams per Class – TDANet", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, output_dir, "persistence_diagrams", fmts, dpi)
    logger.info(f"  Saved: persistence_diagrams.{fmts}")


# ---------------------------------------------------------------------------
# Figure 4: Training Convergence Curves
# ---------------------------------------------------------------------------

def plot_convergence_curves(
    history_path: str,
    output_dir: Path,
    fmts: list,
    dpi: int,
    logger: logging.Logger,
) -> None:
    """Plot training / validation loss and accuracy curves from a JSON history file."""
    import json

    logger.info("Generating convergence curve figure ...")

    if not Path(history_path).exists():
        logger.warning(f"History file not found: {history_path} – skipping convergence plot.")
        return

    with open(history_path, "r") as f:
        history = json.load(f)

    epochs       = history.get("epochs",        [])
    train_loss   = history.get("train_loss",    [])
    val_loss     = history.get("val_loss",      [])
    train_acc    = history.get("train_acc",     [])
    val_acc      = history.get("val_acc",       [])
    topo_loss    = history.get("topo_loss",     [])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- Panel 1: Total loss
    ax = axes[0]
    ax.plot(epochs, train_loss, label="Train Loss", color="#1f77b4", lw=1.5)
    ax.plot(epochs, val_loss,   label="Val Loss",   color="#ff7f0e", lw=1.5, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss",  fontsize=12)
    ax.set_title("Total Loss",  fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Accuracy
    ax = axes[1]
    ax.plot(epochs, train_acc, label="Train OA", color="#2ca02c", lw=1.5)
    ax.plot(epochs, val_acc,   label="Val OA",   color="#d62728", lw=1.5, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Overall Accuracy", fontsize=12)
    ax.set_title("Classification Accuracy", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Panel 3: Topological regularisation loss
    ax = axes[2]
    if topo_loss:
        ax.plot(epochs, topo_loss, label="Topo Loss (\u03bb\u2022L_Betti)", color="#9467bd", lw=1.5)
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Topological Loss", fontsize=12)
        ax.set_title("Betti Regularisation Loss", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "No topology\nloss history", ha="center", va="center", fontsize=12)

    fig.suptitle("TDANet Training Convergence", fontsize=15, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, output_dir, "convergence_curves", fmts, dpi)
    logger.info(f"  Saved: convergence_curves.{fmts}")


# ---------------------------------------------------------------------------
# Figure 5: t-SNE Feature Space
# ---------------------------------------------------------------------------

def plot_tsne(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    class_names: list,
    output_dir: Path,
    fmts: list,
    dpi: int,
    logger: logging.Logger,
    seed: int = 42,
    max_samples: int = 3000,
) -> None:
    """2-D t-SNE projection of learned feature embeddings, coloured by class."""
    logger.info("Generating t-SNE figure (this may take a minute) ...")

    try:
        from sklearn.manifold import TSNE
    except ImportError:
        logger.warning("scikit-learn not found – skipping t-SNE figure.")
        return

    # Sub-sample for manageable runtime
    if len(features) > max_samples:
        idx      = np.random.RandomState(seed).choice(len(features), max_samples, replace=False)
        features = features[idx]
        labels   = labels[idx]

    tsne    = TSNE(n_components=2, random_state=seed, perplexity=40, n_iter=1000, n_jobs=-1)
    emb_2d  = tsne.fit_transform(features)

    cmap  = plt.get_cmap("tab20", num_classes)
    fig, ax = plt.subplots(figsize=(10, 8))

    for cls_idx in range(num_classes):
        mask = labels == cls_idx
        if mask.sum() == 0:
            continue
        ax.scatter(
            emb_2d[mask, 0],
            emb_2d[mask, 1],
            c=[cmap(cls_idx)],
            label=class_names[cls_idx],
            s=10,
            alpha=0.7,
        )

    ax.set_title("t-SNE Feature Space – TDANet", fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1", fontsize=11)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=11)
    legend = ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.28, 1.0),
        fontsize=8,
        markerscale=2,
        title="Class",
    )
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    save_fig(fig, output_dir, "tsne_features", fmts, dpi)
    logger.info(f"  Saved: tsne_features.{fmts}")


# ---------------------------------------------------------------------------
# Figure 6: Persistence Landscape Functions
# ---------------------------------------------------------------------------

def plot_persistence_landscapes(
    hsi: np.ndarray,
    gt_labels: np.ndarray,
    num_classes: int,
    class_names: list,
    output_dir: Path,
    fmts: list,
    dpi: int,
    logger: logging.Logger,
    n_landscapes: int = 5,
    landscape_samples: int = 100,
    n_points_per_class: int = 150,
) -> None:
    """Plot n_landscapes persistence landscape curves for each class."""
    try:
        import gudhi
    except ImportError:
        logger.warning("gudhi not installed – skipping persistence landscape figures.")
        return

    logger.info("Generating persistence landscape figure ...")

    H, W, C  = hsi.shape
    pixels   = hsi.reshape(-1, C)
    flat_gt  = gt_labels.flatten()
    t_vals   = np.linspace(0.0, 1.0, landscape_samples)

    n_cols = min(4, num_classes)
    n_rows = (num_classes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes_flat = np.array(axes).flatten()

    palette = plt.get_cmap("viridis", n_landscapes)

    for cls_idx in range(num_classes):
        ax       = axes_flat[cls_idx]
        cls_mask = flat_gt == (cls_idx + 1)
        cls_pix  = pixels[cls_mask]

        if len(cls_pix) == 0:
            ax.axis("off")
            continue

        n   = min(n_points_per_class, len(cls_pix))
        idx = np.random.choice(len(cls_pix), n, replace=False)
        pts = cls_pix[idx]

        rips = gudhi.RipsComplex(points=pts, max_edge_length=1.0)
        st   = rips.create_simplex_tree(max_dimension=2)
        st.compute_persistence()

        # H1 pairs (most informative for loop topology)
        dgm_pairs = [
            (b, d)
            for dim_val, (b, d) in st.persistence()
            if dim_val == 1 and not np.isinf(d)
        ]

        for k in range(1, n_landscapes + 1):
            landscape = []
            for t in t_vals:
                vals = [max(0.0, (d - b) / 2 - abs(t - (b + d) / 2)) for b, d in dgm_pairs]
                vals.sort(reverse=True)
                landscape.append(vals[k - 1] if k <= len(vals) else 0.0)
            ax.plot(t_vals, landscape, color=palette(k - 1), lw=1.2, label=f"$\\lambda_{k}$")

        ax.set_xlabel("t", fontsize=8)
        ax.set_ylabel("$\\lambda_k(t)$", fontsize=8)
        ax.set_title(class_names[cls_idx], fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)

    axes_flat[0].legend(fontsize=7, loc="upper right")

    for idx in range(num_classes, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Persistence Landscape Functions (H\u2081) per Class – TDANet", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, output_dir, "persistence_landscapes", fmts, dpi)
    logger.info(f"  Saved: persistence_landscapes.{fmts}")


# ---------------------------------------------------------------------------
# Feature extraction helper
# ---------------------------------------------------------------------------

def extract_features_and_predictions(model, data_loader, device: str):
    """Run the model in feature-extraction mode; return (features, preds, labels)."""
    import torch

    all_features = []
    all_preds    = []
    all_labels   = []

    model.eval()
    with torch.no_grad():
        for batch in data_loader:
            patches, labels = batch
            patches = patches.to(device)
            # Assume model has a `get_features` method; fallback to logit embedding
            if hasattr(model, "get_features"):
                feats  = model.get_features(patches)
                logits = model(patches)
            else:
                logits = model(patches)
                feats  = logits  # use logit space as proxy embedding
            preds = logits.argmax(dim=1)
            all_features.append(feats.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.numpy())

    features = np.concatenate(all_features, axis=0)
    preds    = np.concatenate(all_preds,    axis=0)
    labels   = np.concatenate(all_labels,   axis=0)
    return features, preds, labels


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args    = parse_args()
    out_dir = Path(args.output_dir)
    logger  = setup_logging(out_dir)

    logger.info("TDANet Visualisation Script")
    logger.info(f"Checkpoint : {args.checkpoint}")
    logger.info(f"Dataset    : {args.dataset}")
    logger.info(f"Output dir : {out_dir.resolve()}")
    logger.info(f"Formats    : {args.fmt}")
    logger.info(f"DPI        : {args.dpi}")

    np.random.seed(args.seed)

    # ---- Imports ----------------------------------------------------------
    try:
        import torch
        from tdanet.models.tdanet import TDANet
        from tdanet.data.datasets import get_dataset, get_dataloader
    except ImportError as exc:
        logger.error(f"Import error: {exc}")
        sys.exit(1)

    # ---- Load checkpoint --------------------------------------------------
    logger.info("Loading checkpoint ...")
    ckpt = torch.load(args.checkpoint, map_location=args.device if hasattr(args, "device") else "cpu")
    cfg  = ckpt.get("config", {})
    dataset_cfg = cfg.get("dataset", {})
    model_cfg   = cfg.get("model",   {})

    num_classes = dataset_cfg.get("num_classes", 16)
    class_names = dataset_cfg.get("class_names", [f"Class_{i}" for i in range(num_classes)])

    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    model = TDANet(
        in_channels  = model_cfg.get("in_channels",  200),
        num_classes  = num_classes,
        topo_dim     = model_cfg.get("topo_dim",     180),
        ss_dim       = model_cfg.get("ss_dim",       128),
        fusion_dim   = model_cfg.get("fusion_dim",   256),
        n_scales     = model_cfg.get("n_scales",       3),
        n_landscapes = model_cfg.get("n_landscapes",   5),
        dropout      = model_cfg.get("dropout",      0.3),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device_str)
    model.eval()

    # ---- Load dataset -----------------------------------------------------
    logger.info("Loading dataset ...")
    dataset_obj = get_dataset(
        name=args.dataset, data_dir=args.data_dir, seed=args.seed,
    )
    test_loader = get_dataloader(
        dataset=dataset_obj, split="test", batch_size=128, num_workers=0,
    )

    # Raw HSI and GT for spatial figures
    import scipy.io as sio
    data_dir = Path(args.data_dir)
    _files = {
        "Indian_Pines":    ("Indian_pines_corrected.mat", "indian_pines_corrected", "Indian_pines_gt.mat", "indian_pines_gt"),
        "Pavia_University":("PaviaU.mat", "paviaU",       "PaviaU_gt.mat",          "paviaU_gt"),
        "Salinas":         ("Salinas_corrected.mat", "salinas_corrected", "Salinas_gt.mat", "salinas_gt"),
        "Botswana":        ("Botswana.mat", "Botswana",   "Botswana_gt.mat",         "Botswana_gt"),
    }
    df, dk, lf, lk = _files[args.dataset]
    hsi    = sio.loadmat(str(data_dir / df))[dk].astype(np.float32)
    labels = sio.loadmat(str(data_dir / lf))[lk].astype(np.int32)
    hsi    = (hsi - hsi.min()) / (hsi.max() - hsi.min() + 1e-10)

    # ---- Run inference ----------------------------------------------------
    logger.info("Running inference for feature extraction ...")
    features, pred_flat, label_flat = extract_features_and_predictions(
        model, test_loader, device_str
    )

    # Reconstruct spatial prediction map
    H, W, _ = hsi.shape
    pred_spatial = np.zeros(H * W, dtype=np.int32)
    test_indices = dataset_obj.test_indices  # expected attribute
    pred_spatial[test_indices] = pred_flat
    pred_map = pred_spatial.reshape(H, W)

    # ---- Generate all figures ---------------------------------------------
    plot_classification_maps(
        hsi, labels, pred_map, num_classes, class_names,
        out_dir, args.fmt, args.dpi, logger,
    )

    plot_confusion_matrix(
        labels, pred_map, num_classes, class_names,
        out_dir, args.fmt, args.dpi, logger,
    )

    plot_persistence_diagrams(
        hsi, labels, num_classes, class_names,
        out_dir, args.fmt, args.dpi, logger,
    )

    # Convergence curves – look for history JSON next to checkpoint
    ckpt_dir    = Path(args.checkpoint).parent
    history_dir = ckpt_dir.parent / "logs"
    history_candidates = list(history_dir.glob("*history*.json")) + list(ckpt_dir.glob("*history*.json"))
    if history_candidates:
        plot_convergence_curves(
            str(history_candidates[0]), out_dir, args.fmt, args.dpi, logger,
        )
    else:
        logger.warning("No training history JSON found – skipping convergence curves.")

    plot_tsne(
        features, label_flat, num_classes, class_names,
        out_dir, args.fmt, args.dpi, logger, seed=args.seed,
    )

    plot_persistence_landscapes(
        hsi, labels, num_classes, class_names,
        out_dir, args.fmt, args.dpi, logger,
    )

    logger.info(f"All figures saved to: {out_dir.resolve()}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
