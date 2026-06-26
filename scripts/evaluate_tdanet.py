"""
TDANet Evaluation Script
========================
Evaluate a trained TDANet checkpoint on a hyperspectral dataset with
multi-run statistics and optional McNemar's significance testing.

Example usage
-------------
# Basic evaluation (10 runs, default output dir):
    python scripts/evaluate_tdanet.py \
        --checkpoint experiments/indian_pines/TDANet_IP_seed42/checkpoints/best.pth \
        --dataset Indian_Pines \
        --data_dir data/raw

# Save maps + compare two models:
    python scripts/evaluate_tdanet.py \
        --checkpoint experiments/indian_pines/tdanet/best.pth \
        --compare    experiments/indian_pines/baseline/best.pth \
        --dataset Indian_Pines \
        --data_dir data/raw \
        --n_runs 10 \
        --output_dir results/ip_comparison
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a TDANet checkpoint over multiple seeds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        metavar="PATH",
        help="Path to the trained TDANet checkpoint (.pth).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Indian_Pines",
        choices=["Indian_Pines", "Pavia_University", "Salinas", "Botswana"],
        help="Hyperspectral dataset to evaluate on.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/raw",
        metavar="DIR",
        help="Root directory containing raw .mat dataset files.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="Compute device.",
    )
    parser.add_argument(
        "--n_runs",
        type=int,
        default=10,
        help="Number of independent evaluation runs with different seeds.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/evaluation",
        metavar="DIR",
        help="Directory where evaluation outputs (maps, matrices, JSON) are saved.",
    )
    parser.add_argument(
        "--compare",
        type=str,
        default=None,
        metavar="CHECKPOINT",
        help=(
            "Optional path to a second checkpoint. "
            "If provided, runs McNemar's test between the two models."
        ),
    )
    parser.add_argument(
        "--seed_base",
        type=int,
        default=0,
        help="Base offset for generating per-run seeds (run i uses seed base+i).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "evaluation.log"
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    return logging.getLogger("tdanet.evaluate")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_checkpoint(checkpoint_path: str, device: str):
    """Load a TDANet checkpoint and return (model, config) tuple."""
    import torch
    from tdanet.models.tdanet import TDANet  # adjust import as needed

    ckpt = torch.load(checkpoint_path, map_location=device)

    cfg  = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})

    model = TDANet(
        in_channels  = model_cfg.get("in_channels",       200),
        num_classes  = model_cfg.get("num_classes",        16),
        topo_dim     = model_cfg.get("topo_dim",          180),
        ss_dim       = model_cfg.get("ss_dim",            128),
        fusion_dim   = model_cfg.get("fusion_dim",        256),
        n_scales     = model_cfg.get("n_scales",            3),
        n_landscapes = model_cfg.get("n_landscapes",        5),
        dropout      = model_cfg.get("dropout",           0.3),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, cfg


# ---------------------------------------------------------------------------
# Per-run evaluation
# ---------------------------------------------------------------------------

def evaluate_single_run(model, data_loader, device: str, num_classes: int):
    """Run inference and return predictions + ground truth arrays."""
    import torch

    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            patches, labels = batch
            patches = patches.to(device)
            logits  = model(patches)
            preds   = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())

    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return all_preds, all_labels


def compute_metrics(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> dict:
    """Compute OA, AA, Kappa, and per-class F1 from predictions."""
    from sklearn.metrics import (
        accuracy_score,
        cohen_kappa_score,
        f1_score,
    )

    # Overall Accuracy
    oa = accuracy_score(labels, preds)

    # Average Accuracy (mean per-class recall)
    per_class_acc = []
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() == 0:
            continue
        per_class_acc.append(accuracy_score(labels[mask], preds[mask]))
    aa = float(np.mean(per_class_acc))

    # Cohen's Kappa
    kappa = cohen_kappa_score(labels, preds)

    # Per-class F1
    f1_per_class = f1_score(labels, preds, average=None, labels=list(range(num_classes)), zero_division=0)

    return {
        "OA":           float(oa),
        "AA":           float(aa),
        "Kappa":        float(kappa),
        "Per_class_F1": f1_per_class.tolist(),
    }


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def save_confusion_matrix(
    preds: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    output_path: Path,
    class_names=None,
) -> None:
    """Compute and save a normalised confusion matrix as a PNG heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    fig, ax = plt.subplots(figsize=(max(8, num_classes), max(6, num_classes)))
    tick_labels = class_names if class_names else [f"C{i}" for i in range(num_classes)]
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        ax=ax,
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Normalised Confusion Matrix", fontsize=14)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Classification map
# ---------------------------------------------------------------------------

def save_classification_map(
    preds: np.ndarray,
    spatial_shape: tuple,
    test_indices: np.ndarray,
    output_path: Path,
    num_classes: int,
) -> None:
    """Project 1-D predictions back to 2-D and save as a colour PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    h, w = spatial_shape
    pred_map = np.zeros(h * w, dtype=int)
    pred_map[test_indices] = preds + 1  # 0 = unlabelled

    pred_map = pred_map.reshape(h, w)

    cmap = plt.get_cmap("tab20", num_classes + 1)
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(pred_map, cmap=cmap, vmin=0, vmax=num_classes)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Classification Map", fontsize=14)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# McNemar's test
# ---------------------------------------------------------------------------

def mcnemar_test(preds_a: np.ndarray, preds_b: np.ndarray, labels: np.ndarray) -> dict:
    """Perform McNemar's test comparing two classifiers.

    Returns a dict with statistic, p_value, and significance flag.
    """
    from scipy.stats import chi2

    correct_a = preds_a == labels
    correct_b = preds_b == labels

    # Discordant counts
    n01 = int(np.sum(~correct_a &  correct_b))  # A wrong, B right
    n10 = int(np.sum( correct_a & ~correct_b))  # A right, B wrong

    # McNemar's chi-squared with continuity correction
    if (n01 + n10) == 0:
        statistic = 0.0
        p_value   = 1.0
    else:
        statistic = float((abs(n01 - n10) - 1) ** 2 / (n01 + n10))
        p_value   = float(1 - chi2.cdf(statistic, df=1))

    return {
        "n01":          n01,
        "n10":          n10,
        "statistic":    statistic,
        "p_value":      p_value,
        "significant":  p_value < 0.05,
    }


# ---------------------------------------------------------------------------
# Multi-run summary
# ---------------------------------------------------------------------------

def aggregate_runs(run_results: list[dict]) -> dict:
    """Compute mean and std across runs for scalar metrics."""
    aggregated = {}
    scalar_keys = ["OA", "AA", "Kappa"]
    for key in scalar_keys:
        vals = [r[key] for r in run_results]
        aggregated[f"{key}_mean"] = float(np.mean(vals))
        aggregated[f"{key}_std"]  = float(np.std(vals))
    return aggregated


def print_summary_table(summary: dict, logger: logging.Logger) -> None:
    border = "=" * 55
    logger.info(border)
    logger.info("  MULTI-RUN EVALUATION SUMMARY")
    logger.info(border)
    logger.info(f"  {'Metric':<25} {'Mean':>10} {'Std':>10}")
    logger.info("-" * 55)
    metrics = ["OA", "AA", "Kappa"]
    for m in metrics:
        mean = summary.get(f"{m}_mean", float("nan"))
        std  = summary.get(f"{m}_std",  float("nan"))
        logger.info(f"  {m:<25} {mean:>10.4f} {std:>10.4f}")
    logger.info(border)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    logger  = setup_logging(out_dir)

    logger.info("TDANet Evaluation Script")
    logger.info(f"Checkpoint  : {args.checkpoint}")
    logger.info(f"Dataset     : {args.dataset}")
    logger.info(f"Runs        : {args.n_runs}")
    logger.info(f"Output dir  : {out_dir.resolve()}")

    # ---- Import dataset utilities ----------------------------------------
    try:
        from tdanet.data.datasets import get_dataset, get_dataloader
    except ImportError as exc:
        logger.error(f"Could not import data utilities: {exc}")
        sys.exit(1)

    # ---- Load primary model ----------------------------------------------
    logger.info("Loading checkpoint ...")
    try:
        import torch
        model, cfg = load_checkpoint(args.checkpoint, args.device)
    except Exception as exc:
        logger.error(f"Failed to load checkpoint: {exc}")
        sys.exit(1)

    num_classes = cfg.get("dataset", {}).get("num_classes", 16)
    class_names = cfg.get("dataset", {}).get("class_names", None)

    # ---- Optional: load comparison model ---------------------------------
    compare_model = None
    if args.compare:
        logger.info(f"Loading comparison checkpoint: {args.compare}")
        compare_model, _ = load_checkpoint(args.compare, args.device)

    # ---- Multi-run evaluation loop --------------------------------------
    run_results     = []
    compare_results = []
    all_preds_last  = None
    all_labels_last = None

    PAPER_SEEDS = [42, 1, 7, 13, 21, 37, 99, 123, 256, 512]

    for run_idx in range(args.n_runs):
        seed = PAPER_SEEDS[run_idx] if run_idx < len(PAPER_SEEDS) else args.seed_base + run_idx
        logger.info(f"Run {run_idx + 1}/{args.n_runs}  (seed={seed})")

        torch.manual_seed(seed)
        np.random.seed(seed)

        # Build data loader for this seed's train/test split
        dataset_obj = get_dataset(
            name=args.dataset,
            data_dir=args.data_dir,
            seed=seed,
        )
        test_loader = get_dataloader(
            dataset=dataset_obj,
            split="test",
            batch_size=128,
            num_workers=0,
        )

        preds, labels = evaluate_single_run(model, test_loader, args.device, num_classes)
        metrics = compute_metrics(preds, labels, num_classes)
        run_results.append(metrics)

        logger.info(
            f"  OA={metrics['OA']:.4f}  "
            f"AA={metrics['AA']:.4f}  "
            f"Kappa={metrics['Kappa']:.4f}"
        )

        if compare_model is not None:
            c_preds, _ = evaluate_single_run(
                compare_model, test_loader, args.device, num_classes
            )
            c_metrics = compute_metrics(c_preds, labels, num_classes)
            compare_results.append(c_metrics)

        # Save confusion matrix and map for the last run
        if run_idx == args.n_runs - 1:
            all_preds_last  = preds
            all_labels_last = labels

    # ---- Aggregate -------------------------------------------------------
    summary = aggregate_runs(run_results)
    print_summary_table(summary, logger)

    # Save JSON summary
    results_path = out_dir / "results_summary.json"
    with open(results_path, "w") as f:
        json.dump(
            {
                "per_run": run_results,
                "summary": summary,
                "args":    vars(args),
            },
            f,
            indent=2,
        )
    logger.info(f"Results saved to {results_path}")

    # ---- Confusion matrix ------------------------------------------------
    if all_preds_last is not None:
        cm_path = out_dir / "confusion_matrix.png"
        save_confusion_matrix(
            all_preds_last,
            all_labels_last,
            num_classes,
            cm_path,
            class_names=class_names,
        )
        logger.info(f"Confusion matrix saved to {cm_path}")

    # ---- McNemar's test --------------------------------------------------
    if compare_model is not None and all_preds_last is not None:
        import torch
        # Re-run comparison model on last seed for aligned predictions
        test_loader_last = get_dataloader(
            dataset=get_dataset(args.dataset, args.data_dir, seed=PAPER_SEEDS[args.n_runs - 1]),
            split="test",
            batch_size=128,
            num_workers=0,
        )
        compare_preds_last, _ = evaluate_single_run(
            compare_model, test_loader_last, args.device, num_classes
        )
        mcnemar = mcnemar_test(all_preds_last, compare_preds_last, all_labels_last)
        logger.info("McNemar's Test Results:")
        logger.info(f"  n01 (A wrong, B right) : {mcnemar['n01']}")
        logger.info(f"  n10 (A right, B wrong) : {mcnemar['n10']}")
        logger.info(f"  Statistic              : {mcnemar['statistic']:.4f}")
        logger.info(f"  p-value                : {mcnemar['p_value']:.4e}")
        logger.info(f"  Significant (p<0.05)   : {mcnemar['significant']}")

        mcnemar_path = out_dir / "mcnemar_test.json"
        with open(mcnemar_path, "w") as f:
            json.dump(mcnemar, f, indent=2)
        logger.info(f"McNemar results saved to {mcnemar_path}")

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
