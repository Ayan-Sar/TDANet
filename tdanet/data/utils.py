"""
Data Utilities
==============
Low-level helper functions used by :mod:`tdanet.data.preprocessor` and
:mod:`tdanet.data.datasets`.  All functions are deliberately stateless so
they can be imported independently.

Functions
---------
stratified_split
    Returns train / test index arrays preserving per-class proportions.
create_patches
    Vectorised (NumPy) patch extraction with symmetric mirror padding.
compute_class_weights
    Computes inverse-frequency weights for imbalanced class distributions.
load_mat_dataset
    Loads HSI data and labels from a ``.mat`` file.
save_splits / load_splits
    Persist and restore split index arrays to / from ``.npy`` files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import scipy.io as sio

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stratified split
# ---------------------------------------------------------------------------


def stratified_split(
    labels: np.ndarray,
    train_ratio: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified train / test split that preserves per-class proportions.

    For each class, exactly ``ceil(n_class * train_ratio)`` samples
    (minimum 1) are drawn **without replacement** for training.  The
    remainder becomes the test set.

    Parameters
    ----------
    labels : np.ndarray, shape (N,)
        1-D array of integer class labels (background value 0 should
        already be excluded before calling this function).
    train_ratio : float, default 0.1
        Fraction of labelled pixels *per class* to include in training.
        Must be in (0, 1).
    random_state : int, default 42
        Seed for the NumPy random number generator.

    Returns
    -------
    train_idx : np.ndarray, shape (N_train,)
        Indices into ``labels`` for the training split.
    test_idx : np.ndarray, shape (N_test,)
        Indices into ``labels`` for the test split.

    Raises
    ------
    ValueError
        If any class has fewer than 2 samples (cannot form both splits).

    Examples
    --------
    >>> labels = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 3])
    >>> train_idx, test_idx = stratified_split(labels, train_ratio=0.3)
    >>> labels[train_idx], labels[test_idx]
    (array([1, 2, 3]), array([1, 1, 2, 2, 3, 3, 3]))
    """
    rng = np.random.default_rng(random_state)

    classes = np.unique(labels)
    train_indices: list[np.ndarray] = []
    test_indices:  list[np.ndarray] = []

    for cls in classes:
        cls_idx = np.where(labels == cls)[0]
        n_cls = len(cls_idx)

        if n_cls < 2:
            raise ValueError(
                f"Class {cls} has only {n_cls} sample(s); "
                "need at least 2 for a meaningful split."
            )

        n_train = max(1, int(np.ceil(n_cls * train_ratio)))
        # Guarantee at least 1 sample in test
        n_train = min(n_train, n_cls - 1)

        shuffled = rng.permutation(cls_idx)
        train_indices.append(shuffled[:n_train])
        test_indices.append(shuffled[n_train:])

    train_idx = np.concatenate(train_indices)
    test_idx  = np.concatenate(test_indices)

    logger.debug(
        "stratified_split: %d train, %d test across %d classes.",
        len(train_idx), len(test_idx), len(classes),
    )
    return train_idx, test_idx


# ---------------------------------------------------------------------------
# Vectorised patch extraction
# ---------------------------------------------------------------------------


def create_patches(
    data: np.ndarray,
    coords: np.ndarray,
    patch_size: int = 25,
) -> np.ndarray:
    """Extract spatial patches centred on given pixel coordinates.

    The HSI cube is mirror-padded so that every pixel—including those at
    the image border—yields a full ``patch_size × patch_size`` patch.

    This implementation pre-allocates the output array and performs one
    NumPy indexing call per patch, which is faster than looping over
    individual slices when ``N`` is large.

    Parameters
    ----------
    data : np.ndarray, shape (H, W, C)
        Preprocessed hyperspectral cube (float32 recommended).
    coords : np.ndarray, shape (N, 2)
        Row / column pixel coordinates of patch centres.
    patch_size : int, default 25
        Spatial size (height == width) of each extracted patch.
        Should be an **odd** integer for symmetric context.

    Returns
    -------
    patches : np.ndarray, shape (N, C, patch_size, patch_size)
        Extracted patches in PyTorch channel-first format (float32).

    Examples
    --------
    >>> data   = np.random.rand(145, 145, 200).astype(np.float32)
    >>> coords = np.array([[0, 0], [72, 72], [144, 144]])
    >>> patches = create_patches(data, coords, patch_size=11)
    >>> patches.shape
    (3, 200, 11, 11)
    """
    pad = patch_size // 2
    H, W, C = data.shape

    padded = np.pad(
        data,
        pad_width=((pad, pad), (pad, pad), (0, 0)),
        mode="reflect",
    )                                   # (H + 2*pad, W + 2*pad, C)

    N = len(coords)
    patches = np.empty((N, C, patch_size, patch_size), dtype=np.float32)

    for i, (r, c) in enumerate(coords):
        rp = int(r) + pad
        cp = int(c) + pad
        patch = padded[rp - pad : rp + pad + 1, cp - pad : cp + pad + 1, :]
        patches[i] = patch.transpose(2, 0, 1)

    return patches


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------


def compute_class_weights(
    labels: np.ndarray,
    method: str = "inverse_freq",
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """Compute per-class weights for imbalanced HSI datasets.

    Two weighting strategies are supported:

    * **inverse_freq** (default):
      ``w_c = N / (K * n_c)``
      where ``N`` = total samples, ``K`` = number of classes,
      ``n_c`` = samples in class ``c``.  Weights are normalised so that
      their *mean* equals 1.

    * **sqrt_inverse_freq**:
      Same as above but with ``sqrt(n_c)`` in the denominator, giving a
      softer weighting that avoids extremely large weights for very rare
      classes.

    Parameters
    ----------
    labels : np.ndarray, shape (N,)
        Flat array of class indices (0-based).
    method : {'inverse_freq', 'sqrt_inverse_freq'}, default 'inverse_freq'
        Weighting strategy.
    num_classes : int or None
        Total number of classes.  If ``None``, inferred as
        ``labels.max() + 1``.

    Returns
    -------
    weights : np.ndarray, shape (num_classes,)
        Per-class weight array (float32).  Suitable for passing to
        ``torch.nn.CrossEntropyLoss(weight=…)``.

    Examples
    --------
    >>> labels  = np.array([0, 0, 0, 1, 1, 2])
    >>> weights = compute_class_weights(labels)
    >>> weights
    array([0.5, 1. , 1.5], dtype=float32)   # (not exact, illustrative)
    """
    K = (labels.max() + 1) if num_classes is None else num_classes
    N = len(labels)

    counts = np.bincount(labels, minlength=K).astype(np.float64)
    # Avoid division-by-zero for classes absent in the split
    counts = np.where(counts == 0, 1, counts)

    if method == "inverse_freq":
        raw_weights = N / (K * counts)
    elif method == "sqrt_inverse_freq":
        raw_weights = N / (K * np.sqrt(counts))
    else:
        raise ValueError(
            f"Unknown method '{method}'. "
            "Choose from 'inverse_freq' or 'sqrt_inverse_freq'."
        )

    # Normalise: mean == 1
    weights = raw_weights / raw_weights.mean()
    logger.debug("Class weights (method='%s'): %s", method, np.round(weights, 3))
    return weights.astype(np.float32)


# ---------------------------------------------------------------------------
# .mat file loader
# ---------------------------------------------------------------------------


def load_mat_dataset(
    mat_path: Union[str, Path],
    data_key: str,
    label_key: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load an HSI cube and its ground-truth labels from a ``.mat`` file.

    Handles both MATLAB v5 (``.mat``) and v7.3 (HDF5) formats via
    ``scipy.io.loadmat`` with a fallback to ``h5py``.

    Parameters
    ----------
    mat_path : str or Path
        Path to the ``.mat`` file containing the HSI cube.
    data_key : str
        Variable name of the hyperspectral data inside the file.
    label_key : str
        Variable name of the ground-truth label map inside the file.

    Returns
    -------
    data : np.ndarray, shape (H, W, C)
        Hyperspectral cube, dtype float32.
    labels : np.ndarray, shape (H, W)
        Integer label map (0 = unlabelled background).

    Raises
    ------
    FileNotFoundError
        If ``mat_path`` does not exist.
    KeyError
        If ``data_key`` or ``label_key`` are not found in the file.
    """
    mat_path = Path(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {mat_path}")

    try:
        mat = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        data   = mat[data_key].astype(np.float32)
        labels = mat[label_key].astype(np.int32)
    except NotImplementedError:
        # MATLAB v7.3 (HDF5) format
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "The file appears to be in MATLAB v7.3 (HDF5) format. "
                "Install 'h5py' to load it: pip install h5py"
            ) from exc

        with h5py.File(mat_path, "r") as f:
            data   = np.array(f[data_key],   dtype=np.float32).T
            labels = np.array(f[label_key],  dtype=np.int32).T

    # Ensure 3-D cube (H, W, C)
    if data.ndim == 2:
        data = data[:, :, np.newaxis]

    logger.info(
        "Loaded '%s': data=%s labels=%s  classes=%s",
        mat_path.name, data.shape, labels.shape, np.unique(labels),
    )
    return data, labels


# ---------------------------------------------------------------------------
# Split persistence
# ---------------------------------------------------------------------------


def save_splits(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    save_path: Union[str, Path],
) -> None:
    """Save train / test split indices to disk as NumPy ``.npy`` files.

    Two files are created:
      - ``<save_path>_train.npy``
      - ``<save_path>_test.npy``

    Parameters
    ----------
    train_idx : np.ndarray, shape (N_train,)
        Training sample indices.
    test_idx : np.ndarray, shape (N_test,)
        Test sample indices.
    save_path : str or Path
        Base path (without extension).  Suffixes ``_train.npy`` and
        ``_test.npy`` are appended automatically.

    Examples
    --------
    >>> save_splits(train_idx, test_idx, "data/splits/ip_split")
    # Creates: data/splits/ip_split_train.npy
    #          data/splits/ip_split_test.npy
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(save_path) + "_train.npy", train_idx)
    np.save(str(save_path) + "_test.npy",  test_idx)
    logger.info(
        "Saved split indices to '%s_train.npy' and '%s_test.npy'.",
        save_path, save_path,
    )


def load_splits(
    save_path: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load train / test split indices previously saved by :func:`save_splits`.

    Parameters
    ----------
    save_path : str or Path
        Base path used when calling :func:`save_splits` (without suffix).

    Returns
    -------
    train_idx : np.ndarray
        Training sample indices.
    test_idx : np.ndarray
        Test sample indices.

    Raises
    ------
    FileNotFoundError
        If the expected ``.npy`` files do not exist.
    """
    save_path = Path(save_path)
    train_file = Path(str(save_path) + "_train.npy")
    test_file  = Path(str(save_path) + "_test.npy")

    for f in (train_file, test_file):
        if not f.exists():
            raise FileNotFoundError(f"Split file not found: {f}")

    train_idx = np.load(str(train_file))
    test_idx  = np.load(str(test_file))
    logger.info(
        "Loaded splits: %d train, %d test from '%s'.",
        len(train_idx), len(test_idx), save_path,
    )
    return train_idx, test_idx
