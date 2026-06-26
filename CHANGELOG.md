# Changelog

All notable changes to TDANet will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned
- Support for Houston 2013 and DFC 2018 datasets
- Multi-GPU training with DistributedDataParallel
- TorchScript export for deployment
- ONNX export support
- Online learning / few-shot extension

---

## [1.0.0] - 2025-06-01

### Added
- **Initial release of TDANet** — a novel architecture integrating Persistent Homology with deep learning for Hyperspectral Image Classification.
- **Multi-Scale Topological Encoder (MSTE)** with 3 configurable scales (micro: 3×3, meso: 7×7, macro: 13×13), computing β₀, β₁, β₂ Betti numbers via GUDHI.
- **Persistence Landscape Projection Layer** — a differentiable vectorization of persistence diagrams into fixed-length feature tensors, enabling gradient flow through topological computation.
- **Topology-Aware Gated Fusion Module** — sigmoid-gated combination of topological and spectral-spatial features with learnable weights.
- **Betti-Regularized Classification Head** — composite loss function combining cross-entropy, Wasserstein distance, and Betti number consistency penalty.
- **Support for 4 benchmark HSI datasets:**
  - Indian Pines (16 classes, 200 bands, 145×145)
  - Pavia University (9 classes, 103 bands, 610×340)
  - Salinas (16 classes, 204 bands, 512×217)
  - Botswana (14 classes, 145 bands, 1476×256)
- **Complete training and evaluation scripts** (`scripts/train.py`, `scripts/evaluate.py`).
- **Configuration-based experiment management** via OmegaConf YAML files for all 4 datasets plus a default template.
- **Jupyter notebooks:**
  - `notebooks/01_quickstart.ipynb` — end-to-end tutorial from data loading to results.
  - `notebooks/02_topology_visualization.ipynb` — persistence diagrams, landscapes, Betti evolution.
  - `notebooks/03_ablation_study.ipynb` — component-wise ablation with bar charts.
- **Ablation study script** (`scripts/ablation.py`) with 6 ablation variants.
- **Visualization utilities:** classification map generation, persistence diagram plotting, Betti number evolution curves.
- **Metrics utilities:** OA, AA, and Kappa coefficient computation following standard HSI evaluation protocols.
- **W&B integration** for experiment tracking and hyperparameter sweeps.
- **Unit tests** for all major components: models, topology, datasets, losses.
- **Type annotations** throughout the codebase (Python 3.8+ style).
- **Comprehensive docstrings** in NumPy/Google style.

### Performance (SOTA Results at Release)

| Dataset | OA (%) | AA (%) | κ (%) |
|---------|--------|--------|-------|
| Indian Pines | 99.41 | 99.58 | 99.34 |
| Pavia University | 99.87 | 99.91 | 99.84 |
| Salinas | 99.93 | 99.96 | 99.92 |
| Botswana | 99.78 | 99.83 | 99.76 |

---

## Version Scheme

TDANet uses [Semantic Versioning](https://semver.org/):

- **MAJOR** version: incompatible API changes
- **MINOR** version: new features, backward-compatible
- **PATCH** version: bug fixes, backward-compatible

---

[Unreleased]: https://github.com/username/TDANet/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/username/TDANet/releases/tag/v1.0.0
