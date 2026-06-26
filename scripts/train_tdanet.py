"""
TDANet Training Script
======================
Train the TDANet model for Hyperspectral Image Classification with
Persistent Homology-based topological regularisation.

Example usage
-------------
# Train with a YAML config file (recommended):
    python scripts/train_tdanet.py --config configs/indian_pines.yaml

# Train with CLI arguments only:
    python scripts/train_tdanet.py \
        --dataset Indian_Pines \
        --data_dir data/raw \
        --epochs 300 \
        --batch_size 64 \
        --lr 0.001 \
        --lambda_betti 0.10 \
        --seed 42 \
        --device cuda \
        --exp_name TDANet_IP_run1

# Resume an interrupted run:
    python scripts/train_tdanet.py \
        --config configs/indian_pines.yaml \
        --resume experiments/indian_pines/TDANet_IP_run1/checkpoints/last.pth

# Multi-seed sweep (10 runs as in paper):
    for seed in 42 1 7 13 21 37 99 123 256 512; do
        python scripts/train_tdanet.py --config configs/indian_pines.yaml --seed $seed
    done
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Ensure project root is importable regardless of CWD
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Argument Parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    CLI arguments take precedence over YAML config values so that quick
    overrides do not require editing config files.
    """
    parser = argparse.ArgumentParser(
        description="Train TDANet on a hyperspectral dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- Config file -------------------------------------------------------
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to a YAML config file. CLI args override values in the file.",
    )

    # ---- Dataset -----------------------------------------------------------
    parser.add_argument(
        "--dataset",
        type=str,
        default="Indian_Pines",
        choices=["Indian_Pines", "Pavia_University", "Salinas", "Botswana"],
        help="Name of the hyperspectral dataset to use.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/raw",
        metavar="DIR",
        help="Root directory that contains raw .mat files.",
    )

    # ---- Training hyper-parameters ----------------------------------------
    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="Total number of training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Mini-batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--lambda_betti",
        type=float,
        default=0.10,
        help="Weight of the Betti-number topological regularisation loss (lambda).",
    )

    # ---- Reproducibility ---------------------------------------------------
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed for reproducibility.",
    )

    # ---- Hardware ----------------------------------------------------------
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="Compute device ('cuda' recommended).",
    )

    # ---- Experiment management --------------------------------------------
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help=(
            "Experiment name used for output directory naming. "
            "Defaults to '<dataset>_seed<seed>'."
        ),
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="CHECKPOINT",
        help="Path to a checkpoint (.pth) to resume training from.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_yaml_config(path: str) -> dict:
    """Load a YAML configuration file and return it as a nested dict."""
    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def merge_config_with_args(cfg: dict, args: argparse.Namespace) -> dict:
    """Flatten the nested YAML config and overlay any explicitly set CLI args.

    Precedence order (highest to lowest):
        CLI explicit args  >  YAML config  >  parser defaults
    """
    flat: dict = {}

    if "dataset" in cfg:
        d = cfg["dataset"]
        flat["dataset"]  = d.get("name",      flat.get("dataset"))
        flat["data_dir"] = d.get("data_path", flat.get("data_dir"))

    if "training" in cfg:
        t = cfg["training"]
        flat["epochs"]     = t.get("epochs",        flat.get("epochs"))
        flat["batch_size"] = t.get("batch_size",    flat.get("batch_size"))
        flat["lr"]         = t.get("learning_rate", flat.get("lr"))

    if "model" in cfg:
        m = cfg["model"]
        flat["lambda_betti"] = m.get("lambda_betti", flat.get("lambda_betti"))

    if "experiment" in cfg:
        e = cfg["experiment"]
        flat["exp_name"] = e.get("name", flat.get("exp_name"))

    # Override with any non-None CLI args
    for key, val in vars(args).items():
        if val is not None:
            flat[key] = val

    cfg["_flat"] = flat
    return cfg


def build_train_config(args: argparse.Namespace, yaml_cfg) -> dict:
    """Produce the final unified training configuration dict."""
    if yaml_cfg is not None:
        cfg = merge_config_with_args(yaml_cfg, args)
    else:
        cfg = {
            "dataset": {
                "name":      args.dataset,
                "data_path": args.data_dir,
            },
            "training": {
                "epochs":        args.epochs,
                "batch_size":    args.batch_size,
                "learning_rate": args.lr,
            },
            "model": {
                "lambda_betti": args.lambda_betti,
            },
            "experiment": {
                "name":       args.exp_name or f"{args.dataset}_seed{args.seed}",
                "output_dir": f"experiments/{args.dataset.lower()}",
            },
            "_flat": vars(args),
        }

    flat = cfg.get("_flat", {})
    if not flat.get("exp_name"):
        seed = flat.get("seed", args.seed)
        dset = flat.get("dataset", args.dataset)
        flat["exp_name"] = f"{dset}_seed{seed}"
        cfg["experiment"]["name"] = flat["exp_name"]

    return cfg


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_dir: Path, exp_name: str) -> logging.Logger:
    """Configure root logger to write to both console and a rotating log file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{exp_name}.log"

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Console handler – INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # File handler – DEBUG and above (full detail)
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    return logging.getLogger("tdanet.train_script")


# ---------------------------------------------------------------------------
# Results printing
# ---------------------------------------------------------------------------

def print_results_table(results: dict, logger: logging.Logger) -> None:
    """Pretty-print a final results table to the logger."""
    border = "=" * 60
    logger.info(border)
    logger.info("  FINAL RESULTS SUMMARY")
    logger.info(border)
    logger.info(f"  {'Metric':<30} {'Value':>12}")
    logger.info("-" * 60)
    for metric, value in results.items():
        if isinstance(value, float):
            logger.info(f"  {metric:<30} {value:>11.4f}")
        else:
            logger.info(f"  {metric:<30} {str(value):>12}")
    logger.info(border)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()

    # ---- Load YAML config if provided ------------------------------------
    yaml_cfg = None
    if args.config is not None:
        config_path = Path(args.config)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        yaml_cfg = load_yaml_config(str(config_path))

    cfg = build_train_config(args, yaml_cfg)
    flat = cfg["_flat"]

    # ---- Resolve output directories -------------------------------------
    exp_name = flat.get("exp_name", "tdanet_experiment")
    out_root = Path(cfg.get("experiment", {}).get("output_dir", "experiments"))
    exp_dir  = out_root / exp_name
    log_dir  = exp_dir / "logs"
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(log_dir, exp_name)
    logger.info("TDANet Training Script starting ...")
    logger.info(f"Experiment  : {exp_name}")
    logger.info(f"Output dir  : {exp_dir.resolve()}")
    logger.info(f"Config file : {args.config or 'CLI args only'}")

    # ---- Lazy import training module ------------------------------------
    try:
        from tdanet.train import train  # noqa: E402
    except ImportError as exc:
        logger.error(
            "Could not import tdanet.train. "
            "Make sure the package is installed (`pip install -e .`) "
            f"and all dependencies are available.\n  {exc}"
        )
        sys.exit(1)

    # ---- Log full config ------------------------------------------------
    logger.debug("Full configuration:\n%s", yaml.dump(cfg, default_flow_style=False))

    # ---- Call core training routine -------------------------------------
    logger.info("Launching training ...")
    results = train(
        config=cfg,
        seed=flat.get("seed", args.seed),
        device=flat.get("device", args.device),
        resume=flat.get("resume", args.resume),
        checkpoint_dir=str(ckpt_dir),
        logger=logger,
    )

    # ---- Report ---------------------------------------------------------
    elapsed = time.perf_counter() - t_start
    logger.info(f"Training completed in {elapsed / 60:.1f} min.")

    if results:
        print_results_table(results, logger)
    else:
        logger.warning("train() returned no results dict — check your train module.")

    logger.info("Done.")


if __name__ == "__main__":
    main()
