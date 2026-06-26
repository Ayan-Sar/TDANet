"""
HSI Dataset Classes
===================
PyTorch ``Dataset`` implementations for four standard Hyperspectral Image
classification benchmarks:

| Dataset          | Spatial     | Bands | Classes |
|------------------|-------------|-------|---------|
| Indian Pines     | 145 × 145   | 200   | 16      |
| Pavia University | 610 × 340   | 103   | 9       |
| Salinas          | 512 × 217   | 204   | 16      |
| Botswana         | 1476 × 256  | 145   | 14      |

Each dataset class:
 - Loads the raw ``.mat`` file.
 - Removes noisy / water-absorption bands (where applicable).
 - Calls :class:`~tdanet.data.preprocessor.HSIPreprocessor` for
   normalization, optional PCA, and patch extraction.
 - Persists split indices to disk for reproducibility across runs.
 - Supports online augmentation (random horizontal / vertical flips).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Literal, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessor import HSIPreprocessor
from .utils import load_mat_dataset, load_splits, save_splits

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
Split = Literal["train", "test", "all"]


# ===========================================================================
# Base Dataset
# ===========================================================================


class HSIDataset(Dataset):
    """Base PyTorch Dataset for hyperspectral image patches.

    Wraps a pre-extracted patch array and its corresponding labels,
    optionally applying online augmentation.

    Parameters
    ----------
    patches : np.ndarray, shape (N, C, H, W)
        Extracted spectral–spatial patches in channel-first format.
    labels : np.ndarray, shape (N,)
        Class indices (0-based or 1-based depending on dataset).  Labels
        are converted to ``torch.long`` internally.
    augment : bool, default False
        If ``True``, each patch is randomly flipped horizontally and/or
        vertically with probability 0.5.  Only applied at training time.
    transform : callable, optional
        Additional transform applied to the patch *after* built-in
        augmentation.  Receives a ``torch.Tensor`` and must return a
        ``torch.Tensor``.

    Examples
    --------
    >>> patches = np.random.randn(1000, 30, 25, 25).astype(np.float32)
    >>> labels  = np.random.randint(0, 16, size=1000)
    >>> ds = HSIDataset(patches, labels, augment=True)
    >>> patch, label = ds[0]
    >>> patch.shape, label
    (torch.Size([30, 25, 25]), tensor(…))
    """

    def __init__(
        self,
        patches: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        transform: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        self.patches = torch.from_numpy(patches.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.augment = augment
        self.transform = transform

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        patch = self.patches[idx].clone()   # (C, H, W)
        label = self.labels[idx]

        if self.augment:
            patch = self._random_flip(patch)

        if self.transform is not None:
            patch = self.transform(patch)

        return patch, label

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _random_flip(patch: torch.Tensor) -> torch.Tensor:
        """Randomly flip patch horizontally and/or vertically."""
        if torch.rand(1).item() < 0.5:
            patch = torch.flip(patch, dims=[2])     # horizontal
        if torch.rand(1).item() < 0.5:
            patch = torch.flip(patch, dims=[1])     # vertical
        return patch

    def __repr__(self) -> str:  # pragma: no cover
        C, H, W = self.patches.shape[1:]
        return (
            f"{self.__class__.__name__}("
            f"n_samples={len(self)}, "
            f"channels={C}, "
            f"patch_size={H}×{W}, "
            f"augment={self.augment})"
        )


# ===========================================================================
# Shared factory helper
# ===========================================================================


def _build_dataset(
    data_dir: str | Path,
    split: Split,
    data_key: str,
    label_key: str,
    mat_filename: str,
    dataset_name: str,
    bad_bands: Optional[list[int]] = None,
    patch_size: int = 25,
    train_ratio: float = 0.1,
    apply_pca: bool = False,
    n_components: int = 30,
    normalization: str = "standard",
    augment: bool = False,
    random_state: int = 42,
    transform: Optional[Callable] = None,
) -> HSIDataset:
    """Internal factory: loads a .mat file and returns an :class:`HSIDataset`.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing the ``.mat`` files and cached split indices.
    split : {'train', 'test', 'all'}
        Which subset to return.
    data_key : str
        Key of the HSI cube inside the ``.mat`` file.
    label_key : str
        Key of the ground-truth labels inside the ``.mat`` file.
    mat_filename : str
        Name of the ``.mat`` file (e.g. ``'Indian_pines_corrected.mat'``).
    dataset_name : str
        Short name used for logging and split-cache filenames.
    bad_bands : list of int or None
        0-based band indices to **remove** before preprocessing.
    patch_size : int
        Spatial size of extracted patches.
    train_ratio : float
        Fraction of labelled pixels used for training.
    apply_pca : bool
        Whether to apply PCA after normalization.
    n_components : int
        Number of PCA components (only used when ``apply_pca=True``).
    normalization : str
        Normalization strategy (``'standard'``, ``'minmax'``, ``'none'``).
    augment : bool
        Enable online data augmentation (flips).
    random_state : int
        Random seed passed to :meth:`HSIPreprocessor.stratified_split`.
    transform : callable or None
        Extra transform applied to patches after augmentation.

    Returns
    -------
    HSIDataset
        Ready-to-use PyTorch dataset for the requested split.
    """
    data_dir = Path(data_dir)
    mat_path = data_dir / mat_filename
    split_cache_dir = data_dir / "splits"
    split_cache_dir.mkdir(parents=True, exist_ok=True)
    split_cache = split_cache_dir / f"{dataset_name}_ratio{train_ratio}_seed{random_state}"

    # ---- load raw data ---------------------------------------------------
    logger.info("[%s] Loading '%s' …", dataset_name, mat_path)
    data, labels = load_mat_dataset(mat_path, data_key, label_key)
    logger.info("[%s] Raw cube shape: %s  |  Labels shape: %s", dataset_name, data.shape, labels.shape)

    # ---- remove bad bands ------------------------------------------------
    if bad_bands:
        all_bands = np.arange(data.shape[2])
        keep = np.setdiff1d(all_bands, bad_bands)
        data = data[:, :, keep]
        logger.info("[%s] Removed %d bad bands → %d remaining.", dataset_name, len(bad_bands), data.shape[2])

    # ---- preprocessor ----------------------------------------------------
    preprocessor = HSIPreprocessor(
        patch_size=patch_size,
        train_ratio=train_ratio,
        apply_pca=apply_pca,
        n_components=n_components,
        normalization=normalization,
    )

    # ---- split: load from cache or recompute -----------------------------
    train_coords_path = split_cache.with_suffix(".train_coords.npy")
    test_coords_path  = split_cache.with_suffix(".test_coords.npy")
    train_y_path      = split_cache.with_suffix(".train_y.npy")
    test_y_path       = split_cache.with_suffix(".test_y.npy")

    if all(p.exists() for p in (train_coords_path, test_coords_path, train_y_path, test_y_path)):
        logger.info("[%s] Loading cached split from '%s'.", dataset_name, split_cache)
        train_coords = np.load(train_coords_path)
        test_coords  = np.load(test_coords_path)
        train_y      = np.load(train_y_path)
        test_y       = np.load(test_y_path)
    else:
        logger.info("[%s] Computing stratified split (train_ratio=%.2f) …", dataset_name, train_ratio)
        # Fit preprocessor temporarily using all labelled pixels, then redo with train indices
        train_coords, test_coords, train_y, test_y = preprocessor.stratified_split(
            labels, random_state=random_state
        )
        # Save to disk
        np.save(train_coords_path, train_coords)
        np.save(test_coords_path,  test_coords)
        np.save(train_y_path,      train_y)
        np.save(test_y_path,       test_y)
        logger.info("[%s] Split cached to '%s'.", dataset_name, split_cache)

    # ---- fit on training pixels only ------------------------------------
    preprocessor.fit(data, labels, train_indices=train_coords)
    data_t = preprocessor.transform(data)               # (H, W, C')

    # ---- choose split coordinates ----------------------------------------
    if split == "train":
        sel_coords, sel_y = train_coords, train_y
    elif split == "test":
        sel_coords, sel_y = test_coords, test_y
    elif split == "all":
        sel_coords = np.concatenate([train_coords, test_coords], axis=0)
        sel_y      = np.concatenate([train_y, test_y], axis=0)
    else:
        raise ValueError(f"split must be 'train', 'test', or 'all'; got '{split}'.")

    # ---- extract patches -------------------------------------------------
    pad = patch_size // 2
    H, W, C = data_t.shape
    padded = np.pad(
        data_t,
        pad_width=((pad, pad), (pad, pad), (0, 0)),
        mode="reflect",
    )

    N = len(sel_coords)
    patches = np.empty((N, C, patch_size, patch_size), dtype=np.float32)
    for i, (r, c) in enumerate(sel_coords):
        rp, cp = r + pad, c + pad
        patch = padded[rp - pad : rp + pad + 1, cp - pad : cp + pad + 1, :]
        patches[i] = patch.transpose(2, 0, 1)

    logger.info(
        "[%s] %s set → %d patches, shape %s.",
        dataset_name, split.upper(), N, patches.shape[1:],
    )

    # Convert 1-based labels to 0-based class indices
    labels_0based = sel_y - sel_y.min()

    return HSIDataset(patches, labels_0based, augment=augment, transform=transform)


# ===========================================================================
# Concrete dataset classes
# ===========================================================================


class IndianPinesDataset(HSIDataset):
    """Indian Pines Hyperspectral Dataset.

    Acquired by the AVIRIS sensor over agricultural land in Indiana, USA.
    Spatial resolution: 145 × 145 pixels at 20 m/pixel.

    After removing water absorption bands (0-based indices listed below),
    200 bands are reduced to **180 spectral bands**.

    Water absorption bands removed (0-based):
        104–108, 150–163, 219

    Mat file expectations
    ---------------------
    ``Indian_pines_corrected.mat`` → key ``'indian_pines_corrected'``
    ``Indian_pines_gt.mat``        → key ``'indian_pines_gt'``

    Parameters
    ----------
    data_dir : str or Path
        Directory containing the ``.mat`` files.
    split : {'train', 'test', 'all'}, default 'train'
        Dataset split to return.
    patch_size : int, default 25
        Spatial size of each patch.
    train_ratio : float, default 0.1
        Fraction of labelled pixels for training.
    apply_pca : bool, default False
        Apply PCA to reduce spectral dimension.
    n_components : int, default 30
        Number of PCA components.
    normalization : str, default 'standard'
        Normalization method.
    augment : bool, default False
        Enable online augmentation.
    random_state : int, default 42
        Random seed for split reproducibility.
    transform : callable, optional
        Additional tensor transform.
    """

    # Water absorption bands to remove (0-based indices)
    _BAD_BANDS: list[int] = (
        list(range(104, 109))   # 104–108
        + list(range(150, 164)) # 150–163
        + [219]
    )

    def __new__(
        cls,
        data_dir: str | Path,
        split: Split = "train",
        patch_size: int = 25,
        train_ratio: float = 0.1,
        apply_pca: bool = False,
        n_components: int = 30,
        normalization: str = "standard",
        augment: bool = False,
        random_state: int = 42,
        transform: Optional[Callable] = None,
    ) -> HSIDataset:
        return _build_dataset(
            data_dir=data_dir,
            split=split,
            data_key="indian_pines_corrected",
            label_key="indian_pines_gt",
            mat_filename="Indian_pines_corrected.mat",
            dataset_name="IndianPines",
            bad_bands=cls._BAD_BANDS,
            patch_size=patch_size,
            train_ratio=train_ratio,
            apply_pca=apply_pca,
            n_components=n_components,
            normalization=normalization,
            augment=augment,
            random_state=random_state,
            transform=transform,
        )


class PaviaUniversityDataset(HSIDataset):
    """Pavia University Hyperspectral Dataset.

    Acquired by the ROSIS sensor over Pavia, Italy.
    Spatial resolution: 610 × 340 pixels at 1.3 m/pixel, 103 bands,
    9 urban land-cover classes.

    Mat file expectations
    ---------------------
    ``PaviaU.mat`` → key ``'paviaU'``
    ``PaviaU_gt.mat`` → key ``'paviaU_gt'``

    Parameters
    ----------
    data_dir : str or Path
        Directory containing the ``.mat`` files.
    split : {'train', 'test', 'all'}, default 'train'
    patch_size : int, default 25
    train_ratio : float, default 0.1
    apply_pca : bool, default False
    n_components : int, default 30
    normalization : str, default 'standard'
    augment : bool, default False
    random_state : int, default 42
    transform : callable, optional
    """

    def __new__(
        cls,
        data_dir: str | Path,
        split: Split = "train",
        patch_size: int = 25,
        train_ratio: float = 0.1,
        apply_pca: bool = False,
        n_components: int = 30,
        normalization: str = "standard",
        augment: bool = False,
        random_state: int = 42,
        transform: Optional[Callable] = None,
    ) -> HSIDataset:
        return _build_dataset(
            data_dir=data_dir,
            split=split,
            data_key="paviaU",
            label_key="paviaU_gt",
            mat_filename="PaviaU.mat",
            dataset_name="PaviaUniversity",
            bad_bands=None,
            patch_size=patch_size,
            train_ratio=train_ratio,
            apply_pca=apply_pca,
            n_components=n_components,
            normalization=normalization,
            augment=augment,
            random_state=random_state,
            transform=transform,
        )


class SalinasDataset(HSIDataset):
    """Salinas Hyperspectral Dataset.

    Acquired by the AVIRIS sensor over Salinas Valley, California, USA.
    Spatial resolution: 512 × 217 pixels at 3.7 m/pixel, 204 bands,
    16 vegetation / soil / vineyard classes.

    Mat file expectations
    ---------------------
    ``Salinas_corrected.mat`` → key ``'salinas_corrected'``
    ``Salinas_gt.mat``        → key ``'salinas_gt'``

    Parameters
    ----------
    data_dir : str or Path
        Directory containing the ``.mat`` files.
    split : {'train', 'test', 'all'}, default 'train'
    patch_size : int, default 25
    train_ratio : float, default 0.1
    apply_pca : bool, default False
    n_components : int, default 30
    normalization : str, default 'standard'
    augment : bool, default False
    random_state : int, default 42
    transform : callable, optional
    """

    def __new__(
        cls,
        data_dir: str | Path,
        split: Split = "train",
        patch_size: int = 25,
        train_ratio: float = 0.1,
        apply_pca: bool = False,
        n_components: int = 30,
        normalization: str = "standard",
        augment: bool = False,
        random_state: int = 42,
        transform: Optional[Callable] = None,
    ) -> HSIDataset:
        return _build_dataset(
            data_dir=data_dir,
            split=split,
            data_key="salinas_corrected",
            label_key="salinas_gt",
            mat_filename="Salinas_corrected.mat",
            dataset_name="Salinas",
            bad_bands=None,
            patch_size=patch_size,
            train_ratio=train_ratio,
            apply_pca=apply_pca,
            n_components=n_components,
            normalization=normalization,
            augment=augment,
            random_state=random_state,
            transform=transform,
        )


class BotswanaDataset(HSIDataset):
    """Botswana Hyperspectral Dataset.

    Acquired by the NASA EO-1 satellite's Hyperion sensor over the
    Okavango Delta, Botswana.  Spatial resolution: 1476 × 256 pixels
    at 30 m/pixel, 145 bands (noisy bands already removed by NASA),
    14 land-cover classes.

    Mat file expectations
    ---------------------
    ``Botswana.mat``    → key ``'Botswana'``
    ``Botswana_gt.mat`` → key ``'Botswana_gt'``

    Parameters
    ----------
    data_dir : str or Path
        Directory containing the ``.mat`` files.
    split : {'train', 'test', 'all'}, default 'train'
    patch_size : int, default 25
    train_ratio : float, default 0.1
    apply_pca : bool, default False
    n_components : int, default 30
    normalization : str, default 'standard'
    augment : bool, default False
    random_state : int, default 42
    transform : callable, optional
    """

    def __new__(
        cls,
        data_dir: str | Path,
        split: Split = "train",
        patch_size: int = 25,
        train_ratio: float = 0.1,
        apply_pca: bool = False,
        n_components: int = 30,
        normalization: str = "standard",
        augment: bool = False,
        random_state: int = 42,
        transform: Optional[Callable] = None,
    ) -> HSIDataset:
        return _build_dataset(
            data_dir=data_dir,
            split=split,
            data_key="Botswana",
            label_key="Botswana_gt",
            mat_filename="Botswana.mat",
            dataset_name="Botswana",
            bad_bands=None,
            patch_size=patch_size,
            train_ratio=train_ratio,
            apply_pca=apply_pca,
            n_components=n_components,
            normalization=normalization,
            augment=augment,
            random_state=random_state,
            transform=transform,
        )
