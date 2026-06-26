"""
tdanet.loss
===========

Betti-Regularised Loss for TDANet.

The loss combines two terms:

.. math::

    \\mathcal{L} = \\mathcal{L}_{\\text{CE}} + λ_{β}\\,\\mathcal{L}_{β}

where

* :math:`\\mathcal{L}_{\\text{CE}}` is the standard (class-balanced)
  cross-entropy loss;
* :math:`\\mathcal{L}_{β}` is a topological regulariser based on the
  *sliced Wasserstein distance* between the persistence diagrams of the
  predicted segmentation and the ground-truth label map.

Topological Regulariser
-----------------------
For each sample in the batch the regulariser:

1. Converts the ground-truth label mask to a binary indicator image (one
   vs. rest, averaged over classes present in the batch).
2. Computes its H₀ and H₁ persistence diagram via ``gudhi.CubicalComplex``.
3. Computes the corresponding diagram for the *predicted* soft probability
   map (argmax converted to binary masks).
4. Measures the sliced Wasserstein distance (SWD) between the two diagrams
   along ``n_directions`` random projection angles, approximating the true
   Wasserstein distance efficiently in O(n log n) per direction.

Sliced Wasserstein Distance
---------------------------
For a single projection direction :math:`θ`:

.. math::

    \\text{SWD}_{θ}(D_1, D_2)
    = W_1\\!\\left(
        \\pi_θ(D_1 \\cup \\Delta),\\;
        \\pi_θ(D_2 \\cup \\Delta)
      \\right)

where :math:`\\pi_θ` projects each point onto the line defined by :math:`θ`
and :math:`\\Delta` is the diagonal (added for equal cardinality).  The
one-dimensional :math:`W_1` distance reduces to the L1 distance between
sorted projections.  The final SWD is averaged over all directions.

Reference
---------
Carrière, M., Cuturi, M., & Oudot, S. (2017).  Sliced Wasserstein Kernel for
Persistence Diagrams. *ICML 2017*.

Dependencies
------------
* ``gudhi`` – CubicalComplex for PH computation
* ``torch`` – CE loss and SWD via sorted projections
* ``numpy`` – intermediate array operations
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

try:
    import gudhi  # type: ignore
    _GUDHI_AVAILABLE = True
except ImportError:  # pragma: no cover
    gudhi = None  # type: ignore
    _GUDHI_AVAILABLE = False
    logger.warning(
        "gudhi is not installed. BettiRegularizedLoss will skip the "
        "topological regularisation term.  Install via: pip install gudhi"
    )


# ---------------------------------------------------------------------------
# Persistence diagram helper
# ---------------------------------------------------------------------------

def _mask_to_diagram(
    binary_mask: np.ndarray,
) -> List[Tuple[float, float]]:
    """Compute the H₀ + H₁ persistence diagram of a binary mask.

    The mask is treated as a filtration function (0/1 valued) and passed to
    ``gudhi.CubicalComplex``.  Only finite-death pairs are returned.

    Parameters
    ----------
    binary_mask : np.ndarray, shape (H, W), dtype float32
        Binary or soft 2-D mask with values in ``[0, 1]``.

    Returns
    -------
    pairs : list of (float, float)
        Persistence pairs ``(birth, death)`` from both H₀ and H₁.
    """
    if not _GUDHI_AVAILABLE:
        return []

    h, w = binary_mask.shape
    cc = gudhi.CubicalComplex(
        dimensions=[h, w],
        top_dimensional_cells=binary_mask.flatten().tolist(),
    )
    cc.compute_persistence()
    pairs: List[Tuple[float, float]] = []
    for dim in (0, 1):
        for b, d in cc.persistence_pairs_in_dimension(dim):
            if math.isfinite(b) and math.isfinite(d):
                pairs.append((float(b), float(d)))
    return pairs


def compute_persistence_diagram(
    binary_mask: np.ndarray,
) -> List[Tuple[float, float]]:
    """Public API wrapper for :func:`_mask_to_diagram`.

    Parameters
    ----------
    binary_mask : np.ndarray, shape (H, W)
        Binary 2-D mask with values in ``[0, 1]``.

    Returns
    -------
    pairs : list of (float, float)
        H₀ + H₁ persistence pairs with finite death.
    """
    return _mask_to_diagram(binary_mask)


# ---------------------------------------------------------------------------
# Sliced Wasserstein Distance
# ---------------------------------------------------------------------------

def sliced_wasserstein_distance(
    dgm1: List[Tuple[float, float]],
    dgm2: List[Tuple[float, float]],
    n_directions: int = 50,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Approximate Wasserstein distance between two persistence diagrams.

    The sliced Wasserstein distance (SWD) is computed by:

    1. Augmenting each diagram with the *diagonal projections* of the other
       diagram's points (so that the two point sets have the same cardinality
       after augmentation).
    2. Projecting all augmented points onto ``n_directions`` unit vectors
       drawn uniformly from the upper semi-circle.
    3. Computing the L1 distance between sorted 1-D projections for each
       direction.
    4. Averaging over all directions.

    Parameters
    ----------
    dgm1, dgm2 : list of (float, float)
        Persistence diagrams as lists of ``(birth, death)`` tuples.
    n_directions : int
        Number of projection directions.  Default ``50``.
    device : torch.device
        Target device for computation.

    Returns
    -------
    swd : torch.Tensor
        Scalar SWD value (differentiable w.r.t. inputs if they are tensors).

    Notes
    -----
    Empty diagrams are represented as a single point at the diagonal
    ``(0, 0)`` so that the SWD is always well-defined.
    """
    # Convert to tensors – fall back to single diagonal point if empty
    def _to_tensor(dgm: List[Tuple[float, float]]) -> torch.Tensor:
        if not dgm:
            return torch.zeros(1, 2, device=device)
        return torch.tensor(dgm, dtype=torch.float32, device=device)  # (N, 2)

    pts1 = _to_tensor(dgm1)   # (N1, 2)
    pts2 = _to_tensor(dgm2)   # (N2, 2)

    # ── Augment with diagonal projections ─────────────────────────────────
    # Diagonal projection of point (b, d):  ((b+d)/2, (b+d)/2)
    def _diag_proj(pts: torch.Tensor) -> torch.Tensor:
        mid = pts.mean(dim=-1, keepdim=True).expand_as(pts)   # (N, 2)
        return mid

    # Augment pts1 with diagonal of pts2 and vice versa
    aug1 = torch.cat([pts1, _diag_proj(pts2)], dim=0)  # (N1+N2, 2)
    aug2 = torch.cat([pts2, _diag_proj(pts1)], dim=0)  # (N2+N1, 2)

    # Now aug1 and aug2 have the same length  N = N1+N2
    assert aug1.shape[0] == aug2.shape[0], "Augmented diagrams must be equal length"

    # ── Random projection directions (upper semi-circle) ──────────────────
    # Angles in [0, π)
    angles = torch.linspace(0.0, math.pi, steps=n_directions + 1)[:-1].to(device)
    dirs = torch.stack([angles.cos(), angles.sin()], dim=-1)  # (D, 2)

    # ── Project points ────────────────────────────────────────────────────
    # proj1: (D, N)
    proj1 = aug1 @ dirs.T    # (N, D) → transpose → (D, N)
    proj2 = aug2 @ dirs.T

    # Sort along the N axis
    proj1_sorted, _ = proj1.sort(dim=1)   # (D, N)
    proj2_sorted, _ = proj2.sort(dim=1)   # (D, N)

    # L1 distance per direction, averaged
    swd = (proj1_sorted - proj2_sorted).abs().mean(dim=1).mean()  # scalar
    return swd


# ---------------------------------------------------------------------------
# Main loss module
# ---------------------------------------------------------------------------

class BettiRegularizedLoss(nn.Module):
    """Cross-entropy loss with topological (Betti) regularisation.

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    lambda_betti : float
        Weight of the topological regularisation term.  Default ``0.1``.
    n_directions : int
        Number of SWD projection directions.  Default ``50``.
    label_smoothing : float
        Label smoothing applied to the cross-entropy loss.  Default ``0.0``.

    Examples
    --------
    >>> criterion = BettiRegularizedLoss(num_classes=16, lambda_betti=0.1)
    >>> logits = torch.randn(8, 16)
    >>> labels = torch.randint(0, 16, (8,))
    >>> total, ce, betti = criterion(logits, labels)
    """

    def __init__(
        self,
        num_classes: int,
        lambda_betti: float = 0.1,
        n_directions: int = 50,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.lambda_betti = lambda_betti
        self.n_directions = n_directions

        self.ce_loss = nn.CrossEntropyLoss(
            reduction="none",
            label_smoothing=label_smoothing,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _class_balanced_ce(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute class-balanced cross-entropy.

        Each per-sample loss is normalised by the frequency of its ground-truth
        class in the current batch, so rare classes receive higher weight.

        Parameters
        ----------
        logits : torch.Tensor, shape (B, C)
        labels : torch.Tensor, shape (B,)

        Returns
        -------
        loss : torch.Tensor  scalar
        """
        per_sample = self.ce_loss(logits, labels)     # (B,)

        # Count class frequencies in this batch
        unique, counts = labels.unique(return_counts=True)
        freq = torch.zeros(self.num_classes, device=logits.device)
        freq[unique] = counts.float()

        # Weight = 1 / freq  for present classes, 0 otherwise
        weight_map = torch.where(freq > 0, 1.0 / freq.clamp(min=1.0), torch.zeros_like(freq))
        weights = weight_map[labels]                  # (B,)

        # Normalise so total weight == 1
        total_weight = weights.sum().clamp(min=1e-8)
        loss = (per_sample * weights / total_weight).sum()
        return loss

    def _betti_loss_for_sample(
        self,
        pred_probs: torch.Tensor,
        gt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the SWD-based topological loss for a single sample.

        Parameters
        ----------
        pred_probs : torch.Tensor, shape (C, H, W)
            Soft predicted probabilities (after softmax).
        gt_mask : torch.Tensor, shape (H, W)
            Ground-truth integer label map.

        Returns
        -------
        loss : torch.Tensor  scalar
        """
        device = pred_probs.device
        present_classes = gt_mask.unique()
        if len(present_classes) == 0:
            return torch.tensor(0.0, device=device)

        total_swd = torch.tensor(0.0, device=device)
        count = 0

        for cls in present_classes:
            cls_int = int(cls.item())
            if cls_int >= self.num_classes:
                continue

            # Ground-truth binary mask for this class
            gt_binary = (gt_mask == cls).float().cpu().numpy()      # (H, W)
            # Predicted soft mask for this class
            pred_binary = pred_probs[cls_int].detach().cpu().numpy()  # (H, W)

            dgm_gt = _mask_to_diagram(gt_binary)
            dgm_pred = _mask_to_diagram(pred_binary)

            swd = sliced_wasserstein_distance(
                dgm_gt, dgm_pred,
                n_directions=self.n_directions,
                device=device,
            )
            total_swd = total_swd + swd
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=device)
        return total_swd / count

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        pred_logits: torch.Tensor,
        gt_labels: torch.Tensor,
        binary_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the Betti-regularised loss.

        Parameters
        ----------
        pred_logits : torch.Tensor, shape (B, num_classes)
            Raw (un-normalised) class scores.
        gt_labels : torch.Tensor, shape (B,)
            Ground-truth class indices.
        binary_mask : torch.Tensor, optional, shape (B, H, W)
            Ground-truth label maps for the Betti regulariser.  When ``None``
            (or when ``gudhi`` is not installed), the Betti term is 0.

        Returns
        -------
        total_loss : torch.Tensor  scalar
            Weighted sum: CE + λ_β × Betti.
        ce_loss : torch.Tensor  scalar
            Class-balanced cross-entropy component.
        betti_loss : torch.Tensor  scalar
            Topological regularisation component.
        """
        # ── Cross-entropy ────────────────────────────────────────────────
        ce = self._class_balanced_ce(pred_logits, gt_labels)

        # ── Betti regularisation ──────────────────────────────────────────
        betti = torch.tensor(0.0, device=pred_logits.device)

        if binary_mask is not None and _GUDHI_AVAILABLE and self.lambda_betti > 0:
            B = pred_logits.shape[0]
            pred_probs = F.softmax(pred_logits, dim=-1)  # (B, C)

            # binary_mask is (B, H, W); pred_probs is (B, C) – patch-level
            # For patch-level classification, broadcast pred to patch shape
            H, W = binary_mask.shape[1], binary_mask.shape[2]
            # Expand pred_probs to a (B, C, H, W) soft map by repeating spatially
            pred_map = pred_probs.unsqueeze(-1).unsqueeze(-1).expand(B, -1, H, W)

            sample_losses = []
            for i in range(B):
                swd_i = self._betti_loss_for_sample(
                    pred_map[i],         # (C, H, W)
                    binary_mask[i],      # (H, W)
                )
                sample_losses.append(swd_i)

            betti = torch.stack(sample_losses).mean()

        total = ce + self.lambda_betti * betti
        return total, ce, betti

    def extra_repr(self) -> str:  # noqa: D105
        return (
            f"num_classes={self.num_classes}, "
            f"lambda_betti={self.lambda_betti}, "
            f"n_directions={self.n_directions}"
        )
