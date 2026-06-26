"""
tdanet.landscape
================

Differentiable Persistence Landscape Layer.

Background – Persistence Landscapes
-------------------------------------
Given a persistence diagram ``D = {(b_i, d_i)}``, the *k-th persistence
landscape function* is defined as:

.. math::

    λ_k(t) = k\\text{-th largest value of } \\{Λ_i(t)\\}_i

where the *tent function* for the *i*-th pair is:

.. math::

    Λ_i(t) = \\begin{cases}
        t - b_i        & b_i \\le t \\le m_i \\\\
        d_i - t        & m_i < t \\le d_i    \\\\
        0              & \\text{otherwise}
    \\end{cases}

with :math:`m_i = \\tfrac{b_i + d_i}{2}`.

The key property is that the mapping ``D → (λ_1, …, λ_K)`` is **stable**
(Lipschitz w.r.t. the bottleneck distance) and, when discretised over a
fixed grid, produces a fixed-length vector suitable for neural-network
input.

Implementation notes
--------------------
* All arithmetic is done in PyTorch so gradients flow back through the
  diagram coordinates (birth / death) when they are the output of a
  differentiable PH layer (e.g. ``TopLayer`` from ``pytorch-topological``).
* Diagrams in a batch may have different numbers of points; they are
  padded internally and a mask prevents padded entries from contributing
  to the landscape values.
* The sampling grid is registered as a non-trainable buffer so it moves
  with the module to the correct device automatically.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PersistenceLandscapeLayer(nn.Module):
    """Convert a batch of persistence diagrams to discretised landscape vectors.

    Parameters
    ----------
    n_samples : int
        Number of equally-spaced grid points ``t_1, …, t_S`` at which the
        landscape functions are evaluated.  Default ``100``.
    n_landscapes : int
        Number of landscape functions ``K`` to retain.  The output for each
        diagram is ``K × S`` values (flattened to ``K*S``).  Default ``5``.
    min_birth : float
        Left endpoint of the sampling grid.  Should be ≤ the smallest
        expected birth value.  Default ``-0.1``.
    max_death : float
        Right endpoint of the sampling grid.  Should be ≥ the largest
        expected death value.  Default ``1.1``.

    Attributes
    ----------
    grid : torch.Tensor, shape (n_samples,)
        Registered buffer holding the sampling grid.

    Examples
    --------
    >>> layer = PersistenceLandscapeLayer(n_samples=50, n_landscapes=3)
    >>> # diagrams: list of (n_i, 2) tensors (birth, death) per sample
    >>> diagrams = [torch.rand(10, 2), torch.rand(7, 2)]
    >>> out = layer(diagrams)
    >>> out.shape         # (2, 3 * 50) = (2, 150)
    torch.Size([2, 150])
    """

    def __init__(
        self,
        n_samples: int = 100,
        n_landscapes: int = 5,
        min_birth: float = -0.1,
        max_death: float = 1.1,
    ) -> None:
        super().__init__()

        if n_samples < 1:
            raise ValueError(f"n_samples must be ≥ 1, got {n_samples}")
        if n_landscapes < 1:
            raise ValueError(f"n_landscapes must be ≥ 1, got {n_landscapes}")
        if min_birth >= max_death:
            raise ValueError(
                f"min_birth ({min_birth}) must be strictly less than "
                f"max_death ({max_death})"
            )

        self.n_samples = n_samples
        self.n_landscapes = n_landscapes
        self.min_birth = min_birth
        self.max_death = max_death

        # Register grid as a buffer so it moves to the correct device
        # automatically when .to(device) is called.
        grid = torch.linspace(min_birth, max_death, steps=n_samples)
        self.register_buffer("grid", grid)        # (S,)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_tent_function(
        self,
        births: torch.Tensor,
        deaths: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate all tent functions at all grid points simultaneously.

        The computation is fully vectorised via broadcasting:
        - ``births``  shape ``(N,)``   – birth values for N diagram points
        - ``deaths``  shape ``(N,)``   – death values for N diagram points
        - ``t``       shape ``(S,)``   – grid sample points

        Returns
        -------
        tent : torch.Tensor, shape (N, S)
            ``tent[i, j] = Λ_i(t_j)``

        Mathematical detail
        -------------------
        ::

            m_i = (b_i + d_i) / 2

            Λ_i(t) = clamp(t - b_i, 0, m_i - b_i)   for t ≤ m_i
                   + clamp(d_i - t, 0, d_i - m_i)   for t > m_i
                   = min(t - b_i, d_i - t, (d_i - b_i)/2)  ∩ [0, ∞)

        The compact form used here:
            Λ_i(t) = max(0, min(t - b_i, d_i - t))
        """
        # births: (N,), deaths: (N,), t: (S,)
        # Expand dims for broadcasting  →  (N, S)
        b = births.unsqueeze(1)   # (N, 1)
        d = deaths.unsqueeze(1)   # (N, 1)
        t_ = t.unsqueeze(0)       # (1, S)

        # Λ_i(t) = max(0, min(t - b_i, d_i - t))
        tent = torch.clamp(torch.minimum(t_ - b, d - t_), min=0.0)
        return tent                # (N, S)

    def _diagram_to_landscape(
        self,
        diagram: torch.Tensor,
    ) -> torch.Tensor:
        """Convert a single persistence diagram to a landscape vector.

        Parameters
        ----------
        diagram : torch.Tensor, shape (N, 2)
            Rows are (birth, death) pairs.  May be empty (shape (0, 2)).

        Returns
        -------
        landscape : torch.Tensor, shape (n_landscapes, n_samples)
        """
        grid: torch.Tensor = self.grid            # (S,)  type: ignore[assignment]
        K = self.n_landscapes
        S = self.n_samples

        if diagram.numel() == 0 or diagram.shape[0] == 0:
            return torch.zeros(K, S, device=grid.device, dtype=grid.dtype)

        births = diagram[:, 0]                    # (N,)
        deaths = diagram[:, 1]                    # (N,)

        # Filter out degenerate pairs (birth >= death or non-finite)
        valid = (births < deaths) & torch.isfinite(births) & torch.isfinite(deaths)
        if valid.sum() == 0:
            return torch.zeros(K, S, device=grid.device, dtype=grid.dtype)

        births = births[valid]
        deaths = deaths[valid]

        tent = self._compute_tent_function(births, deaths, grid)  # (N_valid, S)

        # Sort descending at each grid point, take top K
        # topk on dim=0 (over diagram points)
        N_valid = tent.shape[0]
        k_actual = min(K, N_valid)

        top_k, _ = torch.topk(tent, k=k_actual, dim=0)           # (k_actual, S)

        # Pad to exactly K if we have fewer than K points
        if k_actual < K:
            pad = torch.zeros(K - k_actual, S, device=grid.device, dtype=grid.dtype)
            top_k = torch.cat([top_k, pad], dim=0)                # (K, S)

        return top_k                              # (K, S)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        diagrams: list[torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        """Convert a batch of persistence diagrams to landscape vectors.

        Parameters
        ----------
        diagrams : list of torch.Tensor or torch.Tensor
            Either a Python list of ``(N_i, 2)`` tensors (one per sample,
            where ``N_i`` may differ across samples), **or** a pre-padded
            tensor of shape ``(B, N_max, 2)`` where padding rows should have
            ``birth == death == 0``.

        Returns
        -------
        out : torch.Tensor, shape (B, n_landscapes * n_samples)
            Flattened discretised landscape vectors.
        """
        if isinstance(diagrams, torch.Tensor):
            # Convert padded batch tensor to list
            diagrams = [diagrams[i] for i in range(diagrams.shape[0])]

        landscapes = [
            self._diagram_to_landscape(dgm) for dgm in diagrams
        ]                                         # list of (K, S)
        stacked = torch.stack(landscapes, dim=0)  # (B, K, S)
        return stacked.view(stacked.shape[0], -1) # (B, K*S)

    # ------------------------------------------------------------------
    # Extra utilities
    # ------------------------------------------------------------------

    def landscape_norm(self, landscapes: torch.Tensor) -> torch.Tensor:
        """Compute the L2 norm of each landscape vector (for regularisation).

        Parameters
        ----------
        landscapes : torch.Tensor, shape (B, K*S)

        Returns
        -------
        norms : torch.Tensor, shape (B,)
        """
        return landscapes.norm(dim=-1)

    def extra_repr(self) -> str:  # noqa: D105
        return (
            f"n_samples={self.n_samples}, n_landscapes={self.n_landscapes}, "
            f"grid=[{self.min_birth:.3f}, {self.max_death:.3f}]"
        )
