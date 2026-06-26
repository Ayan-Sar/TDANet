"""
TDANet Data Module
==================
Provides PyTorch Dataset classes and preprocessing utilities for
Hyperspectral Image (HSI) classification benchmarks.

Supported datasets:
    - Indian Pines (IP)       : 145×145, 200→200 bands, 16 classes
    - Pavia University (PU)   : 610×340, 103 bands, 9 classes
    - Salinas (SA)            : 512×217, 204 bands, 16 classes
    - Botswana (BO)           : 1476×256, 145 bands, 14 classes
"""

from .datasets import (
    IndianPinesDataset,
    PaviaUniversityDataset,
    SalinasDataset,
    BotswanaDataset,
    HSIDataset,
)
from .preprocessor import HSIPreprocessor
from .utils import stratified_split, create_patches, compute_class_weights

__all__ = [
    "IndianPinesDataset",
    "PaviaUniversityDataset",
    "SalinasDataset",
    "BotswanaDataset",
    "HSIDataset",
    "HSIPreprocessor",
    "stratified_split",
    "create_patches",
    "compute_class_weights",
]
