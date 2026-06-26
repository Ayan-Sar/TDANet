# Contributing to TDANet

Thank you for considering contributing to TDANet! We welcome contributions from the remote sensing, topological data analysis, and deep learning communities. This document provides guidelines for contributing effectively.

---

## 📋 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How to Open Issues](#how-to-open-issues)
- [Development Setup](#development-setup)
- [Code Style](#code-style)
- [Writing Tests](#writing-tests)
- [Pull Request Process](#pull-request-process)
- [Commit Message Convention](#commit-message-convention)
- [Documentation](#documentation)
- [Release Process](#release-process)

---

## 🤝 Code of Conduct

This project adheres to the [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). By participating, you are expected to uphold this code. Please report unacceptable behavior to the repository maintainers.

**TL;DR:** Be respectful, constructive, and inclusive. Harassment of any kind is not tolerated.

---

## 🐛 How to Open Issues

### Bug Reports

Before opening a bug report, please:
1. Search [existing issues](https://github.com/username/TDANet/issues) to avoid duplicates.
2. Reproduce the bug with the **latest version** from `main` branch.

Use the **Bug Report** issue template and include:

```markdown
**Environment:**
- OS: (e.g., Ubuntu 22.04, Windows 11)
- Python version: (e.g., 3.10.12)
- PyTorch version: (e.g., 2.1.0+cu121)
- TDANet version: (e.g., 1.0.0)
- GUDHI version: (e.g., 3.8.0)

**Minimal Reproducible Example:**
```python
# Paste code here
```

**Expected Behavior:**
What you expected to happen.

**Actual Behavior:**
What actually happened. Include full traceback if applicable.

**Additional Context:**
Screenshots, dataset info, etc.
```

### Feature Requests

Use the **Feature Request** template:
- Describe the **motivation** and use case clearly.
- Explain the **expected API** or behavior.
- Note if you are willing to implement it yourself.

### Questions

For general questions, please use [GitHub Discussions](https://github.com/username/TDANet/discussions) rather than Issues.

---

## 🛠️ Development Setup

### 1. Fork and Clone

```bash
# Fork the repository on GitHub, then:
git clone https://github.com/YOUR_USERNAME/TDANet.git
cd TDANet

# Add upstream remote
git remote add upstream https://github.com/username/TDANet.git
```

### 2. Create Conda Environment

```bash
conda create -n tdanet-dev python=3.10
conda activate tdanet-dev
```

### 3. Install in Development Mode

```bash
# Install PyTorch first (choose your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install TDANet in editable mode with dev extras
pip install -e ".[dev]"
```

This installs all development dependencies defined in `pyproject.toml`:
- `pytest`, `pytest-cov` — testing
- `black`, `isort`, `flake8` — code formatting/linting
- `mypy` — type checking
- `pre-commit` — git hooks
- `sphinx`, `sphinx-rtd-theme` — documentation

### 4. Set Up Pre-Commit Hooks

```bash
pre-commit install
```

This automatically runs linting and formatting checks before each commit.

### 5. Verify Setup

```bash
# Run the test suite
pytest tests/ -v

# Check formatting
black --check tdanet/ tests/
isort --check tdanet/ tests/
flake8 tdanet/ tests/

# Type checking
mypy tdanet/
```

---

## 🎨 Code Style

We enforce a consistent code style across the project. All checks run automatically via pre-commit hooks.

### Formatter: Black

We use [Black](https://black.readthedocs.io/) for Python code formatting with a line length of **88 characters**.

```bash
# Format all files
black tdanet/ tests/ scripts/ notebooks/

# Check without formatting
black --check tdanet/ tests/
```

Configuration in `pyproject.toml`:
```toml
[tool.black]
line-length = 88
target-version = ["py38", "py39", "py310", "py311"]
```

### Import Sorting: isort

We use [isort](https://pycqa.github.io/isort/) with Black-compatible settings.

```bash
# Sort imports
isort tdanet/ tests/

# Check without sorting
isort --check tdanet/ tests/
```

Configuration in `pyproject.toml`:
```toml
[tool.isort]
profile = "black"
line_length = 88
```

### Linting: Flake8

```bash
flake8 tdanet/ tests/ --max-line-length=88 --extend-ignore=E203,W503
```

### Type Annotations

All public functions and methods must have **type annotations**:

```python
# Good
def compute_betti_numbers(
    patch: torch.Tensor,
    max_dim: int = 2,
    threshold: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Compute Betti numbers from a hyperspectral patch.

    Args:
        patch: Input tensor of shape (B, H, W) where B is bands.
        max_dim: Maximum homology dimension to compute.
        threshold: Distance threshold for filtration.

    Returns:
        Dictionary mapping 'beta_0', 'beta_1', 'beta_2' to tensors.
    """
    ...

# Bad — no type annotations
def compute_betti_numbers(patch, max_dim=2, threshold=0.5):
    ...
```

### Docstrings

Use **NumPy-style** docstrings for all public API functions, classes, and methods:

```python
class MultiScaleTopologicalEncoder(nn.Module):
    """Multi-Scale Topological Encoder (MSTE) module.

    Computes persistent homology features at multiple spatial scales
    and projects them into a unified topological feature vector.

    Parameters
    ----------
    num_bands : int
        Number of spectral bands in the input.
    scales : list[int]
        Spatial window sizes for multi-scale analysis.
    max_betti_dim : int, optional
        Maximum Betti number dimension (0, 1, or 2). Default: 2.
    output_dim : int, optional
        Dimension of the output feature vector. Default: 128.

    Examples
    --------
    >>> encoder = MultiScaleTopologicalEncoder(num_bands=200, scales=[3, 7, 13])
    >>> patch = torch.randn(8, 200, 9, 9)  # (batch, bands, H, W)
    >>> features = encoder(patch)
    >>> features.shape
    torch.Size([8, 384])
    """
```

---

## 🧪 Writing Tests

All new features and bug fixes **must** include tests. We use [pytest](https://docs.pytest.org/).

### Test Structure

```
tests/
├── test_models.py        # Model forward pass, output shapes, gradients
├── test_topology.py      # Persistent homology, landscapes, Betti numbers
├── test_datasets.py      # Dataset loading, preprocessing, augmentation
├── test_losses.py        # Loss computation, backward pass
└── conftest.py           # Shared fixtures (sample data, models)
```

### Writing a Test

```python
import pytest
import torch
from tdanet.models import TDANet
from tdanet.topology import compute_persistence_landscape


class TestTDANet:
    """Tests for the TDANet main model."""

    @pytest.fixture
    def model(self):
        return TDANet(num_classes=16, num_bands=200, patch_size=9)

    @pytest.fixture
    def sample_batch(self):
        return torch.randn(4, 200, 9, 9)  # (batch, bands, H, W)

    def test_forward_output_shape(self, model, sample_batch):
        """Output should have shape (batch_size, num_classes)."""
        output = model(sample_batch)
        assert output.shape == (4, 16), f"Expected (4, 16), got {output.shape}"

    def test_gradients_flow(self, model, sample_batch):
        """All parameters should receive gradients."""
        output = model(sample_batch)
        loss = output.sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    @pytest.mark.parametrize("num_classes", [9, 14, 16])
    def test_different_class_counts(self, num_classes, sample_batch):
        """Model should work with different class counts."""
        model = TDANet(num_classes=num_classes, num_bands=200, patch_size=9)
        output = model(sample_batch)
        assert output.shape == (4, num_classes)
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=tdanet --cov-report=term-missing

# Run a specific test file
pytest tests/test_topology.py -v

# Run a specific test
pytest tests/test_models.py::TestTDANet::test_forward_output_shape -v

# Run tests matching a keyword
pytest tests/ -k "topology" -v
```

**Coverage requirement:** New code must maintain **≥80% test coverage**.

---

## 🔀 Pull Request Process

### Before Submitting

1. **Sync with upstream:**
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. **Create a feature branch:**
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b fix/issue-123-bug-description
   ```

3. **Make your changes** following the code style guidelines above.

4. **Add tests** for all new functionality.

5. **Update documentation:**
   - Update docstrings for any changed public API.
   - Update `README.md` if adding major features.
   - Add entry to `CHANGELOG.md` under `[Unreleased]`.

6. **Run the full test suite:**
   ```bash
   pytest tests/ -v --cov=tdanet
   black --check tdanet/ tests/
   isort --check tdanet/ tests/
   flake8 tdanet/ tests/
   mypy tdanet/
   ```

7. **Push and open PR:**
   ```bash
   git push origin feature/your-feature-name
   ```
   Then open a Pull Request on GitHub.

### PR Template

Your PR description should include:

```markdown
## Summary
Brief description of the change and motivation.

## Changes
- Added ...
- Fixed ...
- Refactored ...

## Testing
- [ ] All existing tests pass
- [ ] New tests added for new functionality
- [ ] Coverage maintained ≥80%

## Related Issues
Closes #123

## Checklist
- [ ] Code follows style guidelines (black, isort, flake8)
- [ ] Type annotations added
- [ ] Docstrings added/updated
- [ ] CHANGELOG.md updated
- [ ] README.md updated (if applicable)
```

### Review Process

- A maintainer will review your PR within **5 business days**.
- Address all review comments in subsequent commits.
- Squash commits before merging if requested.
- Once approved, a maintainer will merge the PR.

---

## 📝 Commit Message Convention

We follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

```
<type>(<scope>): <short description>

[optional body]

[optional footer]
```

**Types:**
| Type | Description |
|:-----|:------------|
| `feat` | New feature |
| `fix` | Bug fix |
| `docs` | Documentation only |
| `style` | Formatting (no logic change) |
| `refactor` | Code refactoring |
| `test` | Adding/updating tests |
| `perf` | Performance improvement |
| `chore` | Build system, CI, deps |

**Examples:**
```
feat(mste): add configurable filtration type for Rips/Cubical complexes

fix(datasets): handle missing bands in Indian Pines corrected version

docs(readme): add hardware requirements table

test(topology): add edge cases for empty persistence diagrams

perf(persistence_layer): vectorize landscape computation with einsum
```

---

## 📚 Documentation

Documentation is built with [Sphinx](https://www.sphinx-doc.org/) and hosted on Read the Docs.

```bash
# Build docs locally
cd docs/
make html

# View at docs/_build/html/index.html
```

When adding new modules or classes, ensure they are:
1. Added to `docs/api_reference.md`
2. Have complete NumPy-style docstrings
3. Include a usage example in the docstring

---

## 🚀 Release Process

*(For maintainers only)*

1. Update version in `tdanet/__init__.py` and `pyproject.toml`.
2. Update `CHANGELOG.md` — move `[Unreleased]` items to the new version section.
3. Create a git tag: `git tag -a v1.1.0 -m "Release v1.1.0"`
4. Push: `git push origin main --tags`
5. GitHub Actions automatically publishes to PyPI.
6. Create a GitHub Release with release notes from CHANGELOG.

---

## ❤️ Thank You

Every contribution, no matter how small, makes TDANet better for the entire community. We appreciate your time and effort!
