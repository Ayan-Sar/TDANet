"""
TDANet Topology Precomputation Script
======================================
Precompute Multi-Scale Topological Entropy (MSTE) / persistence features for
every patch in a hyperspectral dataset and cache them as .pt files.

Cached features dramatically reduce training time by avoiding repeated TDA
computations.  The cache is indexed by a deterministic hash of the patch
position and dataset name.

Example usage
-------------
# Precompute for Indian Pines (single-threaded):
    python scripts/precompute_topology.py \
        --dataset Indian_Pines \
        --data_dir data/raw \
        --patch_size 25 \
        --output_dir data/topology_cache/indian_pines

# Use 8 worker processes for speed:
    python scripts/precompute_topology.py \
        --dataset Pavia_University \
        --data_dir data/raw \
        --patch_size 25 \
        --output_dir data/topology_cache/pavia \
        --n_workers 8
"""

import argparse
import hashlib
import logging
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute MSTE topology features for a hyperspectral dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["Indian_Pines", "Pavia_University", "Salinas", "Botswana"],
        help="Hyperspectral dataset name.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/raw",
        metavar="DIR",
        help="Directory containing the raw .mat dataset files.",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=25,
        help="Spatial patch size (square: patch_size x patch_size).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/topology_cache",
        metavar="DIR",
        help="Output directory for cached .pt topology feature files.",
    )
    parser.add_argument(
        "--n_workers",
        type=int,
        default=1,
        help=(
            "Number of parallel worker processes. "
            "Set to 1 for single-threaded (safer on Windows). "
            "Use os.cpu_count() for maximum parallelism."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Recompute and overwrite existing cached files.",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level_str: str) -> logging.Logger:
    level = getattr(logging, level_str.upper(), logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(level)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)
    root.addHandler(ch)
    return logging.getLogger("tdanet.precompute")


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_hyperspectral_image(dataset: str, data_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load the raw HSI cube and ground-truth label map from .mat files.

    Returns
    -------
    hsi   : np.ndarray, shape (H, W, C) – float32 in [0, 1]
    labels: np.ndarray, shape (H, W)    – int, 0 = background
    """
    import scipy.io as sio

    data_dir = Path(data_dir)

    dataset_files = {
        "Indian_Pines": (
            "Indian_pines_corrected.mat",
            "indian_pines_corrected",
            "Indian_pines_gt.mat",
            "indian_pines_gt",
        ),
        "Pavia_University": (
            "PaviaU.mat",
            "paviaU",
            "PaviaU_gt.mat",
            "paviaU_gt",
        ),
        "Salinas": (
            "Salinas_corrected.mat",
            "salinas_corrected",
            "Salinas_gt.mat",
            "salinas_gt",
        ),
        "Botswana": (
            "Botswana.mat",
            "Botswana",
            "Botswana_gt.mat",
            "Botswana_gt",
        ),
    }

    data_file, data_key, label_file, label_key = dataset_files[dataset]

    hsi_mat = sio.loadmat(str(data_dir / data_file))
    lbl_mat = sio.loadmat(str(data_dir / label_file))

    hsi    = hsi_mat[data_key].astype(np.float32)
    labels = lbl_mat[label_key].astype(np.int32)

    # Normalise to [0, 1]
    hsi = (hsi - hsi.min()) / (hsi.max() - hsi.min() + 1e-10)

    return hsi, labels


# ---------------------------------------------------------------------------
# Patch extraction
# ---------------------------------------------------------------------------

def extract_patch(hsi: np.ndarray, row: int, col: int, patch_size: int) -> np.ndarray:
    """Extract a spatial patch centred at (row, col) with zero-padding."""
    H, W, C = hsi.shape
    half = patch_size // 2

    # Pad image to handle border pixels
    padded = np.pad(hsi, ((half, half), (half, half), (0, 0)), mode="reflect")
    patch = padded[row: row + patch_size, col: col + patch_size, :]   # (P, P, C)
    return patch.astype(np.float32)


def patch_hash(dataset: str, row: int, col: int, patch_size: int) -> str:
    """Compute a short deterministic hex hash for a patch position."""
    key = f"{dataset}_{row}_{col}_{patch_size}"
    return hashlib.md5(key.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Topology computation
# ---------------------------------------------------------------------------

def compute_mste_features(patch: np.ndarray, n_landscapes: int = 5, landscape_samples: int = 100) -> np.ndarray:
    """Compute Multi-Scale Topological Entropy features for one patch.

    Parameters
    ----------
    patch            : np.ndarray, shape (P, P, C)
    n_landscapes     : number of persistence landscape functions to retain
    landscape_samples: discretisation resolution for landscape functions

    Returns
    -------
    features : np.ndarray, shape (n_landscapes * landscape_samples,) – float32
               Concatenated persistence landscape vectors for H0 and H1.
    """
    try:
        import gudhi
    except ImportError:
        raise ImportError(
            "gudhi is required for topology precomputation.  "
            "Install with: pip install gudhi"
        )

    P, _, C = patch.shape
    # Flatten spatial dims; use spectral vectors as point cloud (P*P points in R^C)
    points = patch.reshape(-1, C)

    # Build Vietoris-Rips complex (alpha complex is faster for Euclidean data)
    # We subsample if the patch is large to keep runtime bounded
    MAX_POINTS = 200
    if len(points) > MAX_POINTS:
        idx    = np.random.choice(len(points), MAX_POINTS, replace=False)
        points = points[idx]

    rips = gudhi.RipsComplex(points=points, max_edge_length=1.0)
    st   = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()

    def persistence_landscape(dgm_pairs, k: int, t_vals: np.ndarray) -> np.ndarray:
        """Compute the k-th persistence landscape function sampled at t_vals."""
        funcs = []
        for birth, death in dgm_pairs:
            if np.isinf(death):
                continue
            mid  = (birth + death) / 2.0
            half = (death - birth) / 2.0
            funcs.append((mid, half))

        landscape = np.zeros(len(t_vals), dtype=np.float32)
        for t_idx, t in enumerate(t_vals):
            vals = [max(0.0, h - abs(t - m)) for m, h in funcs]
            vals.sort(reverse=True)
            if k <= len(vals):
                landscape[t_idx] = vals[k - 1]
        return landscape

    t_vals = np.linspace(0.0, 1.0, landscape_samples)

    feature_parts = []
    for dim in [0, 1]:
        dgm = [
            (b, d)
            for dim_val, (b, d) in st.persistence()
            if dim_val == dim
        ]
        for k in range(1, n_landscapes + 1):
            lk = persistence_landscape(dgm, k, t_vals)
            feature_parts.append(lk)

    features = np.concatenate(feature_parts, axis=0).astype(np.float32)
    return features


# ---------------------------------------------------------------------------
# Worker function
# ---------------------------------------------------------------------------

def _worker_init():
    """Ignore SIGINT in worker processes so Ctrl-C kills only the parent."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def compute_and_save(args_tuple) -> Optional[str]:
    """Top-level function suitable for multiprocessing.Pool.map.

    Parameters packed into a tuple to allow Pool.imap usage:
        (dataset, data_dir, row, col, patch_size,
         output_dir, overwrite, n_landscapes, landscape_samples)

    Returns the hash string if successful, None on error.
    """
    (
        dataset,
        data_dir,
        row,
        col,
        patch_size,
        hsi_shared,     # we pass the numpy array directly (not via shared memory)
        output_dir,
        overwrite,
        n_landscapes,
        landscape_samples,
    ) = args_tuple

    import torch

    ph = patch_hash(dataset, row, col, patch_size)
    out_path = Path(output_dir) / f"{ph}.pt"

    if out_path.exists() and not overwrite:
        return ph

    try:
        patch    = extract_patch(hsi_shared, row, col, patch_size)
        features = compute_mste_features(patch, n_landscapes, landscape_samples)
        torch.save(
            {
                "features":   torch.from_numpy(features),
                "dataset":    dataset,
                "row":        row,
                "col":        col,
                "patch_size": patch_size,
            },
            out_path,
        )
        return ph
    except Exception as exc:
        logging.getLogger("tdanet.precompute.worker").error(
            f"Error at row={row}, col={col}: {exc}"
        )
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    logger = setup_logging(args.log_level)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("TDANet Topology Precomputation")
    logger.info(f"Dataset     : {args.dataset}")
    logger.info(f"Data dir    : {args.data_dir}")
    logger.info(f"Patch size  : {args.patch_size}")
    logger.info(f"Output dir  : {out_dir.resolve()}")
    logger.info(f"Workers     : {args.n_workers}")
    logger.info(f"Overwrite   : {args.overwrite}")

    # ---- Load HSI ---------------------------------------------------------
    logger.info("Loading hyperspectral image ...")
    hsi, labels = load_hyperspectral_image(args.dataset, args.data_dir)
    H, W, C = hsi.shape
    logger.info(f"HSI shape : {H} x {W} x {C}")

    # ---- Build task list --------------------------------------------------
    total = H * W
    task_args = [
        (
            args.dataset,
            args.data_dir,
            r,
            c,
            args.patch_size,
            hsi,
            str(out_dir),
            args.overwrite,
            5,    # n_landscapes
            100,  # landscape_samples
        )
        for r in range(H)
        for c in range(W)
    ]

    logger.info(f"Total patches to process: {total:,}")

    # ---- Process ----------------------------------------------------------
    try:
        from tqdm import tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False
        logger.warning("tqdm not found; progress bar disabled.")

    n_success = 0
    n_error   = 0

    if args.n_workers <= 1:
        # Single-threaded (safer on Windows, easier to debug)
        iter_obj = task_args
        if use_tqdm:
            iter_obj = tqdm(task_args, desc="Precomputing topology", unit="patch")
        for task in iter_obj:
            result = compute_and_save(task)
            if result is not None:
                n_success += 1
            else:
                n_error += 1
    else:
        # Multi-process with Pool
        ctx = mp.get_context("spawn")  # 'spawn' is safe on Windows
        with ctx.Pool(processes=args.n_workers, initializer=_worker_init) as pool:
            mapper = pool.imap_unordered(compute_and_save, task_args, chunksize=32)
            if use_tqdm:
                mapper = tqdm(mapper, total=total, desc="Precomputing topology", unit="patch")
            for result in mapper:
                if result is not None:
                    n_success += 1
                else:
                    n_error += 1

    # ---- Summary ----------------------------------------------------------
    logger.info("=" * 50)
    logger.info(f"Precomputation complete!")
    logger.info(f"  Successful : {n_success:,} / {total:,}")
    logger.info(f"  Errors     : {n_error:,}")
    logger.info(f"  Cache dir  : {out_dir.resolve()}")
    logger.info("=" * 50)

    # Save an index file mapping (row, col) -> hash for quick lookup
    index_path = out_dir / "index.npy"
    index = {
        (r, c): patch_hash(args.dataset, r, c, args.patch_size)
        for r in range(H)
        for c in range(W)
    }
    np.save(str(index_path), index)
    logger.info(f"Index saved to {index_path}")


if __name__ == "__main__":
    main()
