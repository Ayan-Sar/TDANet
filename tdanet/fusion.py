"""
tdanet.fusion
=============

Topology-Aware Fusion Module.

This module combines the topological feature vector from
:class:`~tdanet.mste.MultiScaleTopologicalEncoder` with the
spectral-spatial feature vector from
:class:`~tdanet.encoder.SpectralSpatialEncoder` via a learned soft gate.

Fusion strategy
---------------
A **gated additive fusion** is used:

.. math::

    \\mathbf{g}   &= \\sigma\\!\\left(W_g\\,
                     [\\mathbf{p}_t \\| \\mathbf{p}_s \\| \\mathbf{e}_{β}]
                     + \\mathbf{b}_g\\right)             \\\\
    \\mathbf{f}   &= \\mathbf{g} \\odot \\mathbf{p}_t
                   + (1 - \\mathbf{g}) \\odot \\mathbf{p}_s

where

* :math:`\\mathbf{p}_t = \\text{ReLU}(\\text{BN}(W_t\\,\\mathbf{t}))`
  is the projected topological feature,
* :math:`\\mathbf{p}_s = \\text{ReLU}(\\text{BN}(W_s\\,\\mathbf{s}))`
  is the projected spectral-spatial feature,
* :math:`\\mathbf{e}_β` is a learned embedding of the global Betti number
  (discretised to 0–19),
* :math:`\\sigma` is the element-wise sigmoid function, and
* :math:`\\odot` denotes element-wise multiplication.

The gate :math:`\\mathbf{g}` weights the topological projection and its
complement :math:`1-\\mathbf{g}` weights the spectral-spatial projection,
so the module can fully suppress one branch if needed.

Interpretability
----------------
The forward pass returns the gate tensor alongside the fused representation
so that callers can inspect which branch dominates for each sample.

Notes
-----
When ``betti_numbers`` is ``None`` (the common case at inference time), the
embedding defaults to Betti-number class 0 (a learned "unknown" bias).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class TopologyAwareFusionModule(nn.Module):
    """Gated fusion of topological and spectral-spatial feature vectors.

    Parameters
    ----------
    topo_dim : int
        Dimensionality of the topological feature vector.  Default ``180``.
    ss_dim : int
        Dimensionality of the spectral-spatial feature vector.  Default ``128``.
    fusion_dim : int
        Common projection dimensionality (also the output dim).  Default ``256``.
    n_betti_classes : int
        Number of discrete Betti-number classes supported by the embedding
        table.  Default ``20`` (covers Betti numbers 0–19).
    betti_embed_dim : int
        Dimensionality of each Betti-number embedding vector.  Default ``4``.

    Attributes
    ----------
    topo_proj : nn.Sequential
        Projects ``topo_dim → fusion_dim``.
    ss_proj : nn.Sequential
        Projects ``ss_dim → fusion_dim``.
    beta_embedding : nn.Embedding
        Looks up a ``betti_embed_dim``-dimensional vector for each Betti
        number class.
    gate_net : nn.Sequential
        Maps the concatenation of both projections and the Betti embedding
        to a sigmoid gate of shape ``(B, fusion_dim)``.

    Examples
    --------
    >>> fusion = TopologyAwareFusionModule(topo_dim=180, ss_dim=128, fusion_dim=256)
    >>> t = torch.randn(4, 180)
    >>> s = torch.randn(4, 128)
    >>> fused, gate = fusion(t, s)
    >>> fused.shape, gate.shape
    (torch.Size([4, 256]), torch.Size([4, 256]))
    """

    def __init__(
        self,
        topo_dim: int = 180,
        ss_dim: int = 128,
        fusion_dim: int = 256,
        n_betti_classes: int = 20,
        betti_embed_dim: int = 4,
    ) -> None:
        super().__init__()

        self.topo_dim = topo_dim
        self.ss_dim = ss_dim
        self.fusion_dim = fusion_dim
        self.n_betti_classes = n_betti_classes
        self.betti_embed_dim = betti_embed_dim

        # ── Topological projection: Linear → BN → ReLU ───────────────────
        self.topo_proj = nn.Sequential(
            nn.Linear(topo_dim, fusion_dim, bias=False),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
        )

        # ── Spectral-spatial projection: Linear → BN → ReLU ──────────────
        self.ss_proj = nn.Sequential(
            nn.Linear(ss_dim, fusion_dim, bias=False),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
        )

        # ── Global Betti-number embedding ─────────────────────────────────
        # index 0 is reserved for "unknown / not provided"
        self.beta_embedding = nn.Embedding(
            num_embeddings=n_betti_classes,
            embedding_dim=betti_embed_dim,
        )

        # ── Gate network: (2*fusion_dim + betti_embed_dim) → fusion_dim ──
        gate_in = fusion_dim * 2 + betti_embed_dim
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in, fusion_dim),
            nn.Sigmoid(),
        )

        # ── Optional layer norm on the fused output ───────────────────────
        self.out_norm = nn.LayerNorm(fusion_dim)

        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Initialise weights to encourage balanced initial gating (~0.5)."""
        # Bias the gate linear to output ~0 before sigmoid → gate ≈ 0.5
        nn.init.zeros_(self.gate_net[0].bias)
        nn.init.normal_(self.gate_net[0].weight, std=0.01)
        # Embedding
        nn.init.normal_(self.beta_embedding.weight, std=0.1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        topo_feat: torch.Tensor,
        ss_feat: torch.Tensor,
        betti_numbers: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Perform gated fusion of both feature branches.

        Parameters
        ----------
        topo_feat : torch.Tensor, shape (B, topo_dim)
            Topological feature vector from MSTE.
        ss_feat : torch.Tensor, shape (B, ss_dim)
            Spectral-spatial feature vector from the CNN encoder.
        betti_numbers : torch.Tensor, optional
            Integer Betti-number class indices, shape ``(B,)`` or ``(B, 1)``.
            Values should be in ``[0, n_betti_classes - 1]``.  When ``None``,
            all samples default to class 0.

        Returns
        -------
        fused : torch.Tensor, shape (B, fusion_dim)
            Gated fused representation.
        gate : torch.Tensor, shape (B, fusion_dim)
            Sigmoid gate values in ``[0, 1]``.  Values close to 1 indicate
            the topological branch dominates; values close to 0 indicate the
            spectral-spatial branch dominates.
        """
        B = topo_feat.shape[0]
        device = topo_feat.device

        # ── Project each branch ───────────────────────────────────────────
        p_t = self.topo_proj(topo_feat)           # (B, fusion_dim)
        p_s = self.ss_proj(ss_feat)               # (B, fusion_dim)

        # ── Betti embedding ───────────────────────────────────────────────
        if betti_numbers is None:
            betti_idx = torch.zeros(B, dtype=torch.long, device=device)
        else:
            betti_idx = betti_numbers.view(B).long().clamp(
                0, self.n_betti_classes - 1
            )
        e_beta = self.beta_embedding(betti_idx)   # (B, betti_embed_dim)

        # ── Compute gate ──────────────────────────────────────────────────
        gate_input = torch.cat([p_t, p_s, e_beta], dim=-1)   # (B, 2*F + E)
        gate = self.gate_net(gate_input)                       # (B, fusion_dim)

        # ── Gated combination ─────────────────────────────────────────────
        fused = gate * p_t + (1.0 - gate) * p_s              # (B, fusion_dim)
        fused = self.out_norm(fused)

        return fused, gate

    # ------------------------------------------------------------------
    # Interpretability helpers
    # ------------------------------------------------------------------

    def branch_dominance(self, gate: torch.Tensor) -> torch.Tensor:
        """Compute a scalar dominance score: +1 = topo, -1 = ss.

        Parameters
        ----------
        gate : torch.Tensor, shape (B, fusion_dim)
            Gate tensor returned by :py:meth:`forward`.

        Returns
        -------
        dominance : torch.Tensor, shape (B,)
            Per-sample dominance in ``[-1, +1]``.
        """
        # mean gate per sample; map [0,1] → [-1,+1]
        return 2.0 * gate.mean(dim=-1) - 1.0

    def extra_repr(self) -> str:  # noqa: D105
        return (
            f"topo_dim={self.topo_dim}, ss_dim={self.ss_dim}, "
            f"fusion_dim={self.fusion_dim}, "
            f"n_betti_classes={self.n_betti_classes}, "
            f"betti_embed_dim={self.betti_embed_dim}"
        )
