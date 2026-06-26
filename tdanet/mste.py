"""
tdanet.mste
===========

Multi-Scale Topological Encoder (MSTE).

The encoder extracts three *types* of topological features from a
hyperspectral patch at three spatial scales:

* **Type A – 2-D spatial**:  Persistent homology (H₀, H₁) computed on the
  2-D PCA-reduced spatial map at each scale window.
* **Type B – 1-D spectral**:  PH (H₀) computed on the spectral signature
  averaged inside the scale window.
* **Type C – 3-D joint**:    PH (H₀, H₁, H₂) computed on the full
  spectral-spatial sub-cube at each scale.

Scale definitions
-----------------
* **Micro**  – 7 × 7 centre crop
* **Meso**   – 15 × 15 centre crop (or full patch if smaller)
* **Macro**  – full patch as-is

Per-scale feature dimensions
-----------------------------
* Type A: 20 (statistics from H₀ + H₁ birth/death/persistence)
* Type B: 10 (statistics from H₀ spectral)
* Type C: 30 (statistics from H₀ + H₁ + H₂)
Total per scale: 60 → n_scales × 60 raw features → MLP → ``out_dim``

Dependencies
------------
* ``gudhi``  – persistent homology via ``CubicalComplex``
* ``numpy``  – intermediate array maths
* ``torch``  – learnable projections
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Attempt to import gudhi; fall back gracefully so the module can be imported
# even without gudhi (useful for CPU-only CI).
# ---------------------------------------------------------------------------
try:
    import gudhi  # type: ignore
    _GUDHI_AVAILABLE = True
except ImportError:  # pragma: no cover
    gudhi = None  # type: ignore
    _GUDHI_AVAILABLE = False
    logger.warning(
        "gudhi is not installed. MultiScaleTopologicalEncoder will return "
        "zero feature vectors. Install via: pip install gudhi"
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SCALE_SIZES: Dict[str, Optional[int]] = {
    "micro": 7,
    "meso": 15,
    "macro": None,   # full patch
}

_TYPE_A_DIM = 20   # 2-D spatial PH statistics
_TYPE_B_DIM = 10   # 1-D spectral PH statistics
_TYPE_C_DIM = 30   # 3-D joint PH statistics
_PER_SCALE_DIM = _TYPE_A_DIM + _TYPE_B_DIM + _TYPE_C_DIM  # 60


# ---------------------------------------------------------------------------
# Utility: persistence diagram → statistics
# ---------------------------------------------------------------------------

def _diagram_to_stats(
    pairs: List[Tuple[float, float]],
    n_stats: int = 10,
) -> np.ndarray:
    """Convert a persistence diagram to a fixed-length statistics vector.

    For each pair ``(birth, death)`` the persistence is ``death - birth``.
    The function returns:

    * mean, std, max, min, sum of births  (5 values)
    * mean, std, max, min, sum of persistences  (5 values)

    If no pairs are present, a zero vector is returned.

    Parameters
    ----------
    pairs : list of (float, float)
        Persistence diagram: list of (birth, death) tuples.  Infinite-death
        pairs are silently dropped.
    n_stats : int
        Expected output length.  Currently fixed at 10.

    Returns
    -------
    stats : np.ndarray, shape (n_stats,)
    """
    if n_stats != 10:
        raise ValueError("_diagram_to_stats only supports n_stats=10")

    # Filter out infinite deaths
    finite = [(b, d) for b, d in pairs if math.isfinite(d) and math.isfinite(b)]

    if not finite:
        return np.zeros(n_stats, dtype=np.float32)

    births = np.array([b for b, _ in finite], dtype=np.float32)
    pers = np.array([d - b for b, d in finite], dtype=np.float32)

    def _stats5(arr: np.ndarray) -> np.ndarray:
        return np.array(
            [arr.mean(), arr.std(), arr.max(), arr.min(), arr.sum()],
            dtype=np.float32,
        )

    return np.concatenate([_stats5(births), _stats5(pers)])


# ---------------------------------------------------------------------------
# Core PH computation helpers
# ---------------------------------------------------------------------------

def _compute_ph_2d(patch_2d: np.ndarray) -> np.ndarray:
    """Compute Type-A (2-D spatial) persistent homology statistics.

    PH is computed using a CubicalComplex on a 2-D image obtained by taking
    the first PCA component of the spectral cube (or the mean band if PCA
    fails).  H₀ and H₁ statistics are each represented by 10 values, giving
    a total of 20 numbers.

    Parameters
    ----------
    patch_2d : np.ndarray, shape (H, W)
        2-D intensity map (e.g. first principal component).

    Returns
    -------
    feat : np.ndarray, shape (20,)
    """
    if not _GUDHI_AVAILABLE:
        return np.zeros(_TYPE_A_DIM, dtype=np.float32)

    # Normalise to [0, 1]
    mn, mx = patch_2d.min(), patch_2d.max()
    if mx - mn < 1e-9:
        return np.zeros(_TYPE_A_DIM, dtype=np.float32)
    img = (patch_2d - mn) / (mx - mn)

    cc = gudhi.CubicalComplex(
        dimensions=list(img.shape),
        top_dimensional_cells=img.flatten().tolist(),
    )
    cc.compute_persistence()

    h0 = cc.persistence_pairs_in_dimension(0)   # list of (birth, death)
    h1 = cc.persistence_pairs_in_dimension(1)

    feat = np.concatenate([
        _diagram_to_stats(h0, 10),
        _diagram_to_stats(h1, 10),
    ])
    return feat.astype(np.float32)


def _compute_ph_1d(spectral_sig: np.ndarray) -> np.ndarray:
    """Compute Type-B (1-D spectral) persistent homology statistics.

    PH (H₀) is applied to the spectral signature treated as a 1-D function.

    Parameters
    ----------
    spectral_sig : np.ndarray, shape (B,)
        Mean spectral signature of the patch window.

    Returns
    -------
    feat : np.ndarray, shape (10,)
    """
    if not _GUDHI_AVAILABLE:
        return np.zeros(_TYPE_B_DIM, dtype=np.float32)

    mn, mx = spectral_sig.min(), spectral_sig.max()
    if mx - mn < 1e-9:
        return np.zeros(_TYPE_B_DIM, dtype=np.float32)
    sig = (spectral_sig - mn) / (mx - mn)

    cc = gudhi.CubicalComplex(
        dimensions=[len(sig)],
        top_dimensional_cells=sig.tolist(),
    )
    cc.compute_persistence()
    h0 = cc.persistence_pairs_in_dimension(0)
    return _diagram_to_stats(h0, 10).astype(np.float32)


def _compute_ph_3d(cube: np.ndarray) -> np.ndarray:
    """Compute Type-C (3-D joint) persistent homology statistics.

    The spectral-spatial cube is down-sampled in the spectral dimension to at
    most 10 bands (uniform stride) before calling CubicalComplex, keeping
    memory use tractable.  H₀, H₁, H₂ are each represented by 10 statistics.

    Parameters
    ----------
    cube : np.ndarray, shape (H, W, B_sub)
        Sub-sampled spectral-spatial cube.

    Returns
    -------
    feat : np.ndarray, shape (30,)
    """
    if not _GUDHI_AVAILABLE:
        return np.zeros(_TYPE_C_DIM, dtype=np.float32)

    mn, mx = cube.min(), cube.max()
    if mx - mn < 1e-9:
        return np.zeros(_TYPE_C_DIM, dtype=np.float32)
    vol = (cube - mn) / (mx - mn)

    cc = gudhi.CubicalComplex(
        dimensions=list(vol.shape),
        top_dimensional_cells=vol.flatten().tolist(),
    )
    cc.compute_persistence()

    h0 = cc.persistence_pairs_in_dimension(0)
    h1 = cc.persistence_pairs_in_dimension(1)
    h2 = cc.persistence_pairs_in_dimension(2)

    feat = np.concatenate([
        _diagram_to_stats(h0, 10),
        _diagram_to_stats(h1, 10),
        _diagram_to_stats(h2, 10),
    ])
    return feat.astype(np.float32)


# ---------------------------------------------------------------------------
# Per-scale feature extractor (runs on CPU / numpy)
# ---------------------------------------------------------------------------

def _extract_scale_features(
    patch: np.ndarray,
    size: Optional[int],
    spectral_stride: int = 5,
) -> np.ndarray:
    """Extract the 60-d topological feature vector for one scale window.

    Parameters
    ----------
    patch : np.ndarray, shape (C, H, W)
        Single hyperspectral patch (spectral-first).
    size : int or None
        Centre-crop size.  ``None`` means use the full patch.
    spectral_stride : int
        Down-sampling stride in the spectral dimension for the 3-D PH.

    Returns
    -------
    feat : np.ndarray, shape (60,)
    """
    C, H, W = patch.shape

    # ── centre crop ───────────────────────────────────────────────────────
    if size is not None and (H > size or W > size):
        h_start = (H - size) // 2
        w_start = (W - size) // 2
        window = patch[:, h_start:h_start + size, w_start:w_start + size]
    else:
        window = patch                             # (C, h, w)

    C_, h, w = window.shape

    # ── Type A: first principal spatial map ───────────────────────────────
    flat = window.reshape(C_, -1).T               # (h*w, C_)
    flat_centered = flat - flat.mean(axis=0, keepdims=True)
    try:
        _, _, Vt = np.linalg.svd(flat_centered, full_matrices=False)
        pc1 = (flat_centered @ Vt[0]).reshape(h, w)
    except np.linalg.LinAlgError:
        pc1 = window.mean(axis=0)                 # fall back to band mean
    feat_a = _compute_ph_2d(pc1)                  # (20,)

    # ── Type B: mean spectral signature ───────────────────────────────────
    spectral_sig = window.reshape(C_, -1).mean(axis=1)  # (C_,)
    feat_b = _compute_ph_1d(spectral_sig)              # (10,)

    # ── Type C: 3-D joint cube (sub-sampled spectrally) ───────────────────
    bands_idx = list(range(0, C_, spectral_stride)) or [0]
    cube = window[bands_idx].transpose(1, 2, 0)   # (h, w, B_sub)
    feat_c = _compute_ph_3d(cube)                  # (30,)

    return np.concatenate([feat_a, feat_b, feat_c]).astype(np.float32)


# ---------------------------------------------------------------------------
# Scale-specific learnable transform (nn.Module)
# ---------------------------------------------------------------------------

class _ScaleTransform(nn.Module):
    """Learnable linear projection for a single scale's raw feature vector.

    Applies: Linear → LayerNorm → ReLU → Linear → LayerNorm → ReLU

    Parameters
    ----------
    in_dim : int
        Raw feature dimensionality (default 60).
    out_dim : int
        Projected dimensionality.
    """

    def __init__(self, in_dim: int = _PER_SCALE_DIM, out_dim: int = 64) -> None:
        super().__init__()
        hidden = max(in_dim, out_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.net(x)


# ---------------------------------------------------------------------------
# Main encoder
# ---------------------------------------------------------------------------

class MultiScaleTopologicalEncoder(nn.Module):
    """Multi-Scale Topological Encoder (MSTE).

    Extracts and projects persistent-homology features across three spatial
    scales (micro, meso, macro) and three feature types (2-D spatial, 1-D
    spectral, 3-D joint) into a compact topological feature vector.

    The encoder operates on **CPU / NumPy** for the PH computation step (which
    uses gudhi) and returns a GPU-compatible PyTorch tensor.

    Parameters
    ----------
    in_channels : int
        Number of spectral bands ``C``.
    out_dim : int
        Output feature dimensionality.  Default ``180``.
    n_scales : int
        Number of active scales (1–3).  Scales are always applied in the order
        micro → meso → macro.  Default ``3``.
    n_landscapes : int
        Number of persistence landscapes (passed through; not used directly in
        MSTE but kept for API consistency).
    landscape_samples : int
        Landscape sample points (passed through; API consistency).
    spectral_stride : int
        Spectral down-sampling for 3-D PH.  Default ``5``.
    scale_proj_dim : int
        Hidden dimensionality for each scale's projection MLP.  Default ``64``.

    Attributes
    ----------
    scale_transforms : nn.ModuleList
        One :class:`_ScaleTransform` per active scale.
    aggregation_mlp : nn.Sequential
        Final MLP that maps concatenated scale projections → ``out_dim``.
    _cache : dict or None
        Populated by :py:meth:`precompute_and_cache`.

    Examples
    --------
    >>> encoder = MultiScaleTopologicalEncoder(in_channels=200, out_dim=180)
    >>> patch = torch.randn(4, 200, 15, 15)
    >>> feat = encoder(patch)
    >>> feat.shape
    torch.Size([4, 180])
    """

    def __init__(
        self,
        in_channels: int,
        out_dim: int = 180,
        n_scales: int = 3,
        n_landscapes: int = 5,
        landscape_samples: int = 100,
        spectral_stride: int = 5,
        scale_proj_dim: int = 64,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_dim = out_dim
        self.n_scales = min(max(n_scales, 1), 3)
        self.n_landscapes = n_landscapes
        self.landscape_samples = landscape_samples
        self.spectral_stride = spectral_stride
        self.scale_proj_dim = scale_proj_dim

        # Active scale names
        _all_scales = list(_SCALE_SIZES.keys())        # micro, meso, macro
        self.active_scales: List[str] = _all_scales[: self.n_scales]

        # Per-scale learnable projections
        self.scale_transforms = nn.ModuleList(
            [_ScaleTransform(_PER_SCALE_DIM, scale_proj_dim) for _ in self.active_scales]
        )

        # Aggregation MLP: concat of all scale projections → out_dim
        agg_in = scale_proj_dim * self.n_scales
        self.aggregation_mlp = nn.Sequential(
            nn.Linear(agg_in, agg_in),
            nn.LayerNorm(agg_in),
            nn.ReLU(inplace=True),
            nn.Linear(agg_in, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )

        # Pre-computation cache
        self._cache: Optional[Dict[int, np.ndarray]] = None

    # ------------------------------------------------------------------
    # Caching
    # ------------------------------------------------------------------

    def precompute_and_cache(
        self,
        patches: np.ndarray,
        indices: Optional[List[int]] = None,
    ) -> None:
        """Pre-compute raw topological features for all patches and cache them.

        This is recommended for training to avoid redundant PH computations
        across epochs.

        Parameters
        ----------
        patches : np.ndarray, shape (N, C, H, W)
            All training patches (NumPy array, CPU).
        indices : list of int, optional
            Positional indices to use as cache keys.  When ``None``,
            ``range(len(patches))`` is used.

        Notes
        -----
        The cache stores **raw** (pre-projection) feature vectors as
        ``np.ndarray``.  The learnable projections are still applied during
        :py:meth:`forward`.
        """
        if indices is None:
            indices = list(range(len(patches)))

        logger.info(
            "Pre-computing topological features for %d patches …", len(patches)
        )
        self._cache = {}
        for idx, patch in zip(indices, patches):
            self._cache[idx] = self._compute_raw_features(patch)  # (n_scales * 60,)
        logger.info("Cache populated (%d entries).", len(self._cache))

    def clear_cache(self) -> None:
        """Clear the pre-computation cache."""
        self._cache = None

    # ------------------------------------------------------------------
    # Raw feature computation (numpy / CPU)
    # ------------------------------------------------------------------

    def _compute_raw_features(self, patch: np.ndarray) -> np.ndarray:
        """Compute the concatenated raw per-scale features for one patch.

        Parameters
        ----------
        patch : np.ndarray, shape (C, H, W)

        Returns
        -------
        raw : np.ndarray, shape (n_scales * 60,)
        """
        parts = []
        for scale_name in self.active_scales:
            size = _SCALE_SIZES[scale_name]
            feat = _extract_scale_features(patch, size, self.spectral_stride)
            parts.append(feat)
        return np.concatenate(parts).astype(np.float32)  # (n_scales * 60,)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        cache_indices: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """Compute the topological feature vector for a batch of patches.

        Parameters
        ----------
        x : torch.Tensor, shape (B, C, H, W)
            Batch of hyperspectral patches on any device.
        cache_indices : list of int, optional
            When provided (and cache is populated via
            :py:meth:`precompute_and_cache`), raw features are looked up from
            the cache instead of being re-computed.

        Returns
        -------
        feat : torch.Tensor, shape (B, out_dim)
        """
        device = x.device
        batch_size = x.shape[0]

        # ── obtain raw features ───────────────────────────────────────────
        if cache_indices is not None and self._cache is not None:
            raw_list = [self._cache[i] for i in cache_indices]
        else:
            x_np = x.detach().cpu().numpy()
            raw_list = [self._compute_raw_features(x_np[i]) for i in range(batch_size)]

        # raw_list: list of (n_scales * 60,) arrays
        # Stack and split per scale
        raw_all = np.stack(raw_list, axis=0)             # (B, n_scales * 60)
        raw_t = torch.from_numpy(raw_all).to(device)     # (B, n_scales * 60)

        scale_feats = torch.chunk(raw_t, self.n_scales, dim=-1)  # n_scales × (B, 60)

        # ── per-scale learnable transforms ────────────────────────────────
        projected = [
            transform(scale_feat)
            for transform, scale_feat in zip(self.scale_transforms, scale_feats)
        ]                                                # n_scales × (B, scale_proj_dim)

        # ── aggregation ───────────────────────────────────────────────────
        concat = torch.cat(projected, dim=-1)            # (B, n_scales * scale_proj_dim)
        out = self.aggregation_mlp(concat)               # (B, out_dim)
        return out

    # ------------------------------------------------------------------
    # Public helpers exposed for testing / analysis
    # ------------------------------------------------------------------

    @staticmethod
    def compute_ph_2d(patch_2d: np.ndarray) -> np.ndarray:
        """Public wrapper for the 2-D spatial PH helper."""
        return _compute_ph_2d(patch_2d)

    @staticmethod
    def compute_ph_1d(spectral_sig: np.ndarray) -> np.ndarray:
        """Public wrapper for the 1-D spectral PH helper."""
        return _compute_ph_1d(spectral_sig)

    @staticmethod
    def compute_ph_3d(cube: np.ndarray) -> np.ndarray:
        """Public wrapper for the 3-D joint PH helper."""
        return _compute_ph_3d(cube)

    @staticmethod
    def diagram_to_stats(
        pairs: List[Tuple[float, float]],
        n_stats: int = 10,
    ) -> np.ndarray:
        """Public wrapper for the persistence-diagram statistics helper."""
        return _diagram_to_stats(pairs, n_stats)
