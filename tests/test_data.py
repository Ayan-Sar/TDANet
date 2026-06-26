"""
Tests for data loading and preprocessing.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch


class TestHSIPreprocessor:
    """Tests for HSIPreprocessor."""

    @pytest.fixture
    def dummy_data(self):
        np.random.seed(0)
        H, W, B = 30, 30, 50
        data = np.random.rand(H, W, B).astype(np.float32)
        labels = np.zeros((H, W), dtype=np.int64)
        # Assign classes to some pixels
        labels[5:15, 5:15] = 1
        labels[15:25, 5:15] = 2
        labels[5:15, 15:25] = 3
        return data, labels

    def test_fit_transform(self, dummy_data):
        from tdanet.data.preprocessor import HSIPreprocessor
        data, labels = dummy_data
        preprocessor = HSIPreprocessor(patch_size=7, train_ratio=0.5, normalization="standard")
        train_coords, test_coords, _, _ = preprocessor.stratified_split(labels)
        preprocessor.fit(data, labels, train_coords)
        transformed = preprocessor.transform(data)
        assert transformed.shape == data.shape
        # After standard normalization, mean ~ 0, std ~ 1 per band
        flat = transformed.reshape(-1, data.shape[-1])
        band_means = flat.mean(axis=0)
        assert np.allclose(band_means, 0.0, atol=0.5)

    def test_create_patches(self, dummy_data):
        from tdanet.data.preprocessor import HSIPreprocessor
        data, labels = dummy_data
        patch_size = 7
        preprocessor = HSIPreprocessor(patch_size=patch_size)
        patches, patch_labels = preprocessor.create_patches(data, labels)
        n_labeled = (labels > 0).sum()
        assert len(patches) == n_labeled
        assert patches.shape[1:] == (data.shape[-1], patch_size, patch_size)

    def test_split_ratio(self, dummy_data):
        from tdanet.data.preprocessor import HSIPreprocessor
        data, labels = dummy_data
        preprocessor = HSIPreprocessor(train_ratio=0.3)
        train_coords, test_coords, y_tr, y_te = preprocessor.stratified_split(labels)
        total = len(train_coords) + len(test_coords)
        train_frac = len(train_coords) / total
        assert 0.25 <= train_frac <= 0.40  # Approximate due to stratification rounding


class TestHSIDataset:
    """Tests for HSIDataset base class."""

    def test_len_and_getitem(self):
        from tdanet.data.datasets import HSIDataset
        patches = np.random.rand(20, 50, 7, 7).astype(np.float32)
        labels  = np.random.randint(0, 5, 20).astype(np.int64)
        ds = HSIDataset(patches, labels)
        assert len(ds) == 20
        x, y = ds[0]
        assert isinstance(x, torch.Tensor)
        assert x.shape == (50, 7, 7)
        assert isinstance(y, torch.Tensor)

    def test_augmentation(self):
        from tdanet.data.datasets import HSIDataset
        patches = np.random.rand(10, 50, 7, 7).astype(np.float32)
        labels  = np.zeros(10, dtype=np.int64)
        ds = HSIDataset(patches, labels, augment=True)
        # Should not raise
        for i in range(len(ds)):
            x, y = ds[i]
            assert x.shape == (50, 7, 7)
