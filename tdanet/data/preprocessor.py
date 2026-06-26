"""
HSI Preprocessor
================
Fits normalization (StandardScaler / MinMaxScaler) and optional PCA dimensionality
reduction **exclusively on training pixels**, then applies the learned transform to
any split.  Also handles patch extraction with mirror-padding.

Example
-------
>>> preprocessor = HSIPreprocessor(patch_size=25, apply_pca=True, n_components=30)
>>> preprocessor.fit(data, labels, train_indices)
>>> data_pca = preprocessor.transform(data)          # (H, W, C') normalized + PCA
>>> patches, coords = preprocessor.create_patches(data_pca, labels)
>>> train_coords, test_coords, tr_y, te_y = preprocessor.stratified_split(labels)
"""

from __future__ import annotations

import logging
from typing import Literal, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)


class HSIPreprocessor:
    """End-to-end preprocessing pipeline for Hyperspectral Image (HSI) cubes.

    The pipeline performs the following steps in order:

    1. **Normalization** – fits a scaler on *training pixels only*, then
       applies it globally so no test-set statistics leak into training.
    2. **Optional PCA** – projects the spectral axis down to
       ``n_components`` dimensions, again fitted on training pixels.
    3. **Patch extraction** – crops a spatial window of size
       ``patch_size × patch_size`` around every labelled pixel using
       mirror-padding at the borders.
    4. **Stratified split** – divides labelled pixels into train / test
       subsets while preserving per-class proportions.

    Parameters
    ----------
    patch_size : int, default 25
        Spatial size of each extracted patch (must be odd for symmetric
        context around the centre pixel).
    train_ratio : float, default 0.1
        Fraction of labelled pixels per class used for training.
    apply_pca : bool, default False
        If ``True`` apply PCA after normalization.
    n_components : int, default 30
        Number of PCA components retained when ``apply_pca=True``.
    normalization : {'standard', 'minmax', 'none'}, default 'standard'
        Normalization strategy.  ``'none'`` skips scaling entirely.
    """

    def __init__(
        self,
        patch_size: int = 25,
        train_ratio: float = 0.1,
        apply_pca: bool = False,
        n_components: int = 30,
        normalization: Literal["standard", "minmax", "none"] = "standard",
    ) -> None:
        if patch_size % 2 == 0:
            raise ValueError(
                f"patch_size must be odd for symmetric context; got {patch_size}."
            )
        if not (0.0 < train_ratio < 1.0):
            raise ValueError(
                f"train_ratio must be in (0, 1); got {train_ratio}."
            )

        self.patch_size = patch_size
        self.train_ratio = train_ratio
        self.apply_pca = apply_pca
        self.n_components = n_components
        self.normalization = normalization

        self._scaler: Optional[StandardScaler | MinMaxScaler] = None
        self._pca: Optional[PCA] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        train_indices: Optional[np.ndarray] = None,
    ) -> "HSIPreprocessor":
        """Fit scaler (and optionally PCA) on training pixels **only**.

        Parameters
        ----------
        data : np.ndarray, shape (H, W, C)
            Raw hyperspectral cube.
        labels : np.ndarray, shape (H, W)
            Ground-truth label map; unlabelled pixels have value 0.
        train_indices : np.ndarray of shape (N, 2) or None
            Row/col coordinates of training pixels.  When ``None``,
            all labelled pixels (``labels > 0``) are used for fitting.

        Returns
        -------
        self : HSIPreprocessor
            The fitted preprocessor (enables method chaining).
        """
        H, W, C = data.shape
        logger.info(
            "Fitting preprocessor on data of shape %s with normalization='%s', "
            "apply_pca=%s, n_components=%d.",
            data.shape,
            self.normalization,
            self.apply_pca,
            self.n_components,
        )

        if train_indices is not None:
            rows, cols = train_indices[:, 0], train_indices[:, 1]
            train_pixels = data[rows, cols, :]          # (N_train, C)
        else:
            mask = labels > 0
            train_pixels = data[mask]                   # (N_labelled, C)

        # ---- normalization -----------------------------------------------
        if self.normalization == "standard":
            self._scaler = StandardScaler()
        elif self.normalization == "minmax":
            self._scaler = MinMaxScaler()
        elif self.normalization == "none":
            self._scaler = None
        else:
            raise ValueError(
                f"Unknown normalization '{self.normalization}'. "
                "Choose from 'standard', 'minmax', or 'none'."
            )

        if self._scaler is not None:
            self._scaler.fit(train_pixels)
            logger.debug("Scaler fitted on %d training pixels.", len(train_pixels))

        # ---- optional PCA ------------------------------------------------
        if self.apply_pca:
            if self._scaler is not None:
                scaled_train = self._scaler.transform(train_pixels)
            else:
                scaled_train = train_pixels

            actual_components = min(self.n_components, C, len(train_pixels))
            if actual_components < self.n_components:
                logger.warning(
                    "Requested n_components=%d but only %d are available; "
                    "using %d.",
                    self.n_components,
                    actual_components,
                    actual_components,
                )
            self._pca = PCA(n_components=actual_components, whiten=False)
            self._pca.fit(scaled_train)
            explained = self._pca.explained_variance_ratio_.sum()
            logger.info(
                "PCA fitted: %d components explain %.2f%% of variance.",
                actual_components,
                explained * 100,
            )

        self._is_fitted = True
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Apply normalization + optional PCA to the full HSI cube.

        Parameters
        ----------
        data : np.ndarray, shape (H, W, C)
            Raw (or band-removed) hyperspectral cube.

        Returns
        -------
        transformed : np.ndarray, shape (H, W, C')
            Preprocessed cube where ``C'`` equals ``n_components`` when
            ``apply_pca=True``, otherwise ``C``.

        Raises
        ------
        RuntimeError
            If :meth:`fit` has not been called yet.
        """
        self._check_fitted()
        H, W, C = data.shape
        pixels = data.reshape(-1, C)                    # (H*W, C)

        if self._scaler is not None:
            pixels = self._scaler.transform(pixels)

        if self._pca is not None:
            pixels = self._pca.transform(pixels)

        C_out = pixels.shape[1]
        return pixels.reshape(H, W, C_out)

    def create_patches(
        self,
        data: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract spatial patches centred on every labelled pixel.

        Border pixels are handled with **symmetric (mirror) padding** so
        that every labelled pixel yields a full ``patch_size × patch_size``
        neighbourhood.

        Parameters
        ----------
        data : np.ndarray, shape (H, W, C)
            Preprocessed hyperspectral cube (output of :meth:`transform`).
        labels : np.ndarray, shape (H, W)
            Ground-truth label map; background pixels (value 0) are
            excluded.

        Returns
        -------
        patches : np.ndarray, shape (N, C, patch_size, patch_size)
            Extracted patch tensor in PyTorch channel-first format.
        coords : np.ndarray, shape (N, 2)
            Row/col coordinates of the centre pixel for each patch.
        """
        pad = self.patch_size // 2
        H, W, C = data.shape

        # Mirror-pad spatial dimensions
        padded = np.pad(
            data,
            pad_width=((pad, pad), (pad, pad), (0, 0)),
            mode="reflect",
        )                                               # (H+2p, W+2p, C)

        labelled_mask = labels > 0
        rows, cols = np.where(labelled_mask)
        N = len(rows)

        patches = np.empty((N, C, self.patch_size, self.patch_size), dtype=np.float32)
        coords = np.stack([rows, cols], axis=1)         # (N, 2)

        for i, (r, c) in enumerate(zip(rows, cols)):
            # Shift by pad because padded array is larger
            rp, cp = r + pad, c + pad
            patch = padded[
                rp - pad : rp + pad + 1,
                cp - pad : cp + pad + 1,
                :,
            ]                                           # (patch_size, patch_size, C)
            patches[i] = patch.transpose(2, 0, 1)      # (C, patch_size, patch_size)

        logger.info(
            "Extracted %d patches of shape %s.",
            N,
            patches.shape[1:],
        )
        return patches, coords

    def stratified_split(
        self,
        labels: np.ndarray,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Stratified train / test split preserving per-class proportions.

        Parameters
        ----------
        labels : np.ndarray, shape (H, W)
            Ground-truth label map; background pixels (value 0) are
            excluded from both splits.
        random_state : int, default 42
            Random seed for reproducibility.

        Returns
        -------
        train_coords : np.ndarray, shape (N_train, 2)
            Row/col coordinates of training pixels.
        test_coords : np.ndarray, shape (N_test, 2)
            Row/col coordinates of test pixels.
        train_y : np.ndarray, shape (N_train,)
            Labels for training pixels.
        test_y : np.ndarray, shape (N_test,)
            Labels for test pixels.
        """
        from .utils import stratified_split as _stratified_split

        rows, cols = np.where(labels > 0)
        all_labels = labels[rows, cols]
        coords = np.stack([rows, cols], axis=1)

        train_idx, test_idx = _stratified_split(
            all_labels,
            train_ratio=self.train_ratio,
            random_state=random_state,
        )

        train_coords = coords[train_idx]
        test_coords = coords[test_idx]
        train_y = all_labels[train_idx]
        test_y = all_labels[test_idx]

        logger.info(
            "Stratified split: %d train, %d test pixels.",
            len(train_idx),
            len(test_idx),
        )
        return train_coords, test_coords, train_y, test_y

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise if the preprocessor has not been fitted yet."""
        if not self._is_fitted:
            raise RuntimeError(
                "HSIPreprocessor is not fitted yet. Call fit() before transform()."
            )

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"HSIPreprocessor("
            f"patch_size={self.patch_size}, "
            f"train_ratio={self.train_ratio}, "
            f"normalization='{self.normalization}', "
            f"apply_pca={self.apply_pca}, "
            f"n_components={self.n_components})"
        )
