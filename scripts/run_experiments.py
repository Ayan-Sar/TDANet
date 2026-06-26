"""
Run multi-seed experiments and aggregate results.

Usage:
    python scripts/run_experiments.py --config configs/indian_pines.yaml
    python scripts/run_experiments.py --config configs/indian_pines.yaml --seeds 42 1 7 13 21
    python scripts/run_experiments.py --all_datasets --data_dir data/raw
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

# Allow importing from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from tdanet.utils.reproducibility import set_seed, load_config, save_config
from tdanet.utils.logging import setup_logging
from tdanet.utils.metrics import compute_all_metrics, format_results_table
from tdanet.train import train
from tdanet.evaluate import evaluate_model


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def aggregate_runs(
    all_results: List[Dict],
    keys: List[str] = ("OA", "AA", "Kappa"),
) -> Dict[str, Dict[str, float]]:
    """Compute mean ± std across multiple runs.

    Args:
        all_results: List of metric dicts, one per run.
        keys: Metric keys to aggregate.

    Returns:
        Dict mapping metric_name -> {'mean': float, 'std': float}.
    """
    agg: Dict[str, Dict[str, float]] = {}
    for key in keys:
        values = [r[key] for r in all_results if key in r]
        if values:
            agg[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return agg


def print_aggregated(agg: Dict[str, Dict[str, float]], dataset_name: str) -> None:
    """Pretty-print aggregated multi-run results."""
    sep = "=" * 60
    print(sep)
    print(f"  {dataset_name} — Aggregated Results ({len(agg)} metrics)")
    print(sep)
    for metric, stats in agg.items():
        print(f"  {metric:<10s}: {stats['mean']:.2f} ± {stats['std']:.2f}")
    print(sep)


# ---------------------------------------------------------------------------
# Single experiment
# ---------------------------------------------------------------------------

def run_single_experiment(config: Dict, seed: int, output_dir: Path) -> Dict:
    """Run one training + evaluation cycle for a given seed.

    Args:
        config: Full experiment configuration dictionary.
        seed: Random seed for this run.
        output_dir: Directory to save per-run artefacts.

    Returns:
        Dictionary of evaluation metrics for this run.
    """
    run_dir = output_dir / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Inject seed into config
    config["training"]["random_seeds"] = [seed]
    config["experiment"]["output_dir"] = str(run_dir)

    set_seed(seed)
    logger = setup_logging(run_dir / "logs", log_name="run.log")
    logger.info(f"Starting run with seed {seed}")

    # Train
    model, history = train(config)

    # Evaluate  (function expected to return metrics dict)
    results = evaluate_model(model, config, device=config.get("device", "cuda"))

    # Save results
    results_path = run_dir / "results.json"
    with open(results_path, "w") as fh:
        json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                   for k, v in results.items()
                   if not isinstance(v, np.ndarray) or v.ndim == 0}, fh, indent=2)

    logger.info(format_results_table(results))
    return results


# ---------------------------------------------------------------------------
# Multi-seed experiment loop
# ---------------------------------------------------------------------------

def run_multi_seed(config: Dict, seeds: List[int], output_dir: Path) -> None:
    """Run the full multi-seed experiment protocol.

    Args:
        config: Experiment configuration.
        seeds: List of integer seeds.
        output_dir: Root directory for this experiment.
    """
    all_results: List[Dict] = []
    dataset_name = config.get("dataset", {}).get("name", "Unknown")

    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"  Running {dataset_name} | Seed {seed}")
        print(f"{'='*60}\n")
        try:
            results = run_single_experiment(config, seed, output_dir)
            all_results.append(results)
        except Exception as exc:
            print(f"[ERROR] Seed {seed} failed: {exc}")

    if all_results:
        agg = aggregate_runs(all_results)
        print_aggregated(agg, dataset_name)

        # Save aggregated results
        agg_path = output_dir / "aggregated_results.json"
        with open(agg_path, "w") as fh:
            json.dump(agg, fh, indent=2)
        print(f"\nAggregated results saved to: {agg_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TDANet multi-seed experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, required=False,
        help="Path to YAML config file (e.g. configs/indian_pines.yaml)."
    )
    parser.add_argument(
        "--data_dir", type=str, default="data/raw",
        help="Root directory containing dataset .mat files.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+",
        default=[42, 1, 7, 13, 21, 37, 99, 123, 256, 512],
        help="List of random seeds for multi-run evaluation.",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory (overrides config).",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Compute device: 'cuda' or 'cpu'.",
    )
    parser.add_argument(
        "--all_datasets", action="store_true",
        help="Run experiments on all 4 standard HSI datasets.",
    )
    return parser.parse_args()


DATASET_CONFIGS = [
    "configs/indian_pines.yaml",
    "configs/pavia_university.yaml",
    "configs/salinas.yaml",
    "configs/botswana.yaml",
]


def main() -> None:
    args = parse_args()

    configs_to_run = []
    if args.all_datasets:
        for cfg_path in DATASET_CONFIGS:
            if Path(cfg_path).exists():
                configs_to_run.append(cfg_path)
            else:
                print(f"[WARN] Config not found: {cfg_path}")
    elif args.config:
        configs_to_run = [args.config]
    else:
        print("[ERROR] Provide --config <path> or --all_datasets")
        sys.exit(1)

    for cfg_path in configs_to_run:
        config = load_config(cfg_path)

        # Override data dir
        if args.data_dir:
            config.setdefault("dataset", {})["data_root"] = args.data_dir

        # Override device
        config["device"] = args.device

        # Determine output directory
        out_dir = Path(
            args.output_dir
            or config.get("experiment", {}).get("output_dir", "experiments/default")
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save config snapshot
        save_config(config, out_dir / "config.yaml")

        run_multi_seed(config, args.seeds, out_dir)


if __name__ == "__main__":
    main()
