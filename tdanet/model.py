"""
tdanet.model
============

Top-level TDANet model that wires together the topological branch, the
spectral-spatial branch, the fusion module, and the regularised loss.

Architecture overview
---------------------
::

    Input patch (B, C, H, W)
           │
    ┌──────┴────────────────────────────────┐
    │  MultiScaleTopologicalEncoder          │  SpectralSpatialEncoder
    │  (micro / meso / macro PH)             │  (3-block 3-D CNN)
    │  → topo_feat  (B, topo_dim)           │  → ss_feat  (B, ss_dim)
    └──────────────┬────────────────────────┘
                   │
           TopologyAwareFusionModule
           → fused  (B, fusion_dim), gate  (B, fusion_dim)
                   │
            Linear → num_classes
                   │
                logits

Loss = CrossEntropy + λ · BettiRegularised
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .mste import MultiScaleTopologicalEncoder
from .encoder import SpectralSpatialEncoder
from .fusion import TopologyAwareFusionModule
from .loss import BettiRegularizedLoss

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class TDANet(nn.Module):
    """Topological Data Analysis Network for Hyperspectral Image Classification.

    TDANet combines persistent-homology features extracted at multiple spatial
    scales with a conventional 3-D CNN spectral-spatial encoder.  A gated
    fusion module adaptively weights the two branches before the final linear
    classifier.

    Parameters
    ----------
    in_channels : int
        Number of spectral bands in the input hyperspectral cube.
    num_classes : int
        Number of land-cover / land-use classes to predict.
    topo_dim : int, optional
        Output dimensionality of the topological branch.  Default ``180``.
    ss_dim : int, optional
        Output dimensionality of the spectral-spatial branch.  Default ``128``.
    fusion_dim : int, optional
        Hidden dimensionality used inside the fusion module.  Default ``256``.
    n_scales : int, optional
        Number of spatial scales for the topological encoder.  Default ``3``.
    n_landscapes : int, optional
        Number of persistence-landscape functions retained per scale.
        Default ``5``.
    landscape_samples : int, optional
        Number of discretisation points for each landscape function.
        Default ``100``.
    lambda_betti : float, optional
        Weight of the Betti regularisation term in the loss.  Default ``0.1``.
    dropout : float, optional
        Dropout probability applied before the classifier head.  Default ``0.3``.

    Examples
    --------
    >>> model = TDANet(in_channels=200, num_classes=16)
    >>> patch = torch.randn(4, 200, 9, 9)
    >>> logits, aux = model(patch)
    >>> logits.shape
    torch.Size([4, 16])
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        topo_dim: int = 180,
        ss_dim: int = 128,
        fusion_dim: int = 256,
        n_scales: int = 3,
        n_landscapes: int = 5,
        landscape_samples: int = 100,
        lambda_betti: float = 0.1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        # ── store hyper-parameters for serialisation ──────────────────────
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.topo_dim = topo_dim
        self.ss_dim = ss_dim
        self.fusion_dim = fusion_dim
        self.n_scales = n_scales
        self.n_landscapes = n_landscapes
        self.landscape_samples = landscape_samples
        self.lambda_betti = lambda_betti
        self.dropout_p = dropout

        # ── topological branch ────────────────────────────────────────────
        self.topo_encoder = MultiScaleTopologicalEncoder(
            in_channels=in_channels,
            out_dim=topo_dim,
            n_scales=n_scales,
            n_landscapes=n_landscapes,
            landscape_samples=landscape_samples,
        )

        # ── spectral-spatial branch ───────────────────────────────────────
        self.ss_encoder = SpectralSpatialEncoder(
            in_channels=in_channels,
            out_dim=ss_dim,
        )

        # ── fusion ────────────────────────────────────────────────────────
        self.fusion = TopologyAwareFusionModule(
            topo_dim=topo_dim,
            ss_dim=ss_dim,
            fusion_dim=fusion_dim,
        )

        # ── classifier head ───────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fusion_dim, num_classes),
        )

        # ── loss ──────────────────────────────────────────────────────────
        self.criterion = BettiRegularizedLoss(
            num_classes=num_classes,
            lambda_betti=lambda_betti,
        )

        # ── weight initialisation ─────────────────────────────────────────
        self._init_weights()
        logger.info(
            "TDANet initialised — %s parameters",
            f"{sum(p.numel() for p in self.parameters() if p.requires_grad):,}",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Apply He / Xavier initialisation to linear and conv layers."""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        betti_numbers: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward pass through TDANet.

        Parameters
        ----------
        x : torch.Tensor
            Hyperspectral patches of shape ``(B, C, H, W)`` where ``C`` is the
            number of spectral bands and ``H × W`` is the spatial patch size.
        betti_numbers : torch.Tensor, optional
            Pre-computed global Betti numbers of shape ``(B,)`` or ``(B, 20)``.
            When ``None``, the fusion module uses a default embedding.

        Returns
        -------
        logits : torch.Tensor
            Class log-probabilities of shape ``(B, num_classes)``.
        aux : dict
            Auxiliary tensors for computing the regularised loss and for
            interpretability:

            ``"topo_feat"``   – topological feature vector ``(B, topo_dim)``
            ``"ss_feat"``     – spectral-spatial feature vector ``(B, ss_dim)``
            ``"gate"``        – fusion gate values ``(B, fusion_dim)``
            ``"fused"``       – fused representation ``(B, fusion_dim)``
        """
        # ── topological branch ────────────────────────────────────────────
        topo_feat = self.topo_encoder(x)          # (B, topo_dim)

        # ── spectral-spatial branch ───────────────────────────────────────
        ss_feat = self.ss_encoder(x)              # (B, ss_dim)

        # ── gated fusion ──────────────────────────────────────────────────
        fused, gate = self.fusion(
            topo_feat,
            ss_feat,
            betti_numbers=betti_numbers,
        )                                          # (B, fusion_dim), (B, fusion_dim)

        # ── classification ────────────────────────────────────────────────
        logits = self.classifier(fused)            # (B, num_classes)

        aux: Dict[str, torch.Tensor] = {
            "topo_feat": topo_feat,
            "ss_feat": ss_feat,
            "gate": gate,
            "fused": fused,
        }
        return logits, aux

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        aux: Dict[str, torch.Tensor],
        binary_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the combined Betti-regularised loss.

        Parameters
        ----------
        logits : torch.Tensor
            Raw class scores from :py:meth:`forward`, shape ``(B, num_classes)``.
        labels : torch.Tensor
            Ground-truth class indices, shape ``(B,)``.
        aux : dict
            Auxiliary dict returned by :py:meth:`forward`.
        binary_mask : torch.Tensor, optional
            Binary segmentation mask ``(B, H, W)`` used for the topological
            regulariser.  When ``None``, the Betti term is skipped.

        Returns
        -------
        total_loss : torch.Tensor   scalar
        ce_loss    : torch.Tensor   scalar – cross-entropy component
        betti_loss : torch.Tensor   scalar – Betti regularisation component
        """
        total, ce, betti = self.criterion(
            logits,
            labels,
            binary_mask=binary_mask,
        )
        return total, ce, betti

    # ------------------------------------------------------------------
    # Interpretability
    # ------------------------------------------------------------------

    def get_feature_importance(
        self,
        aux: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Return feature-importance scores derived from the gate and embeddings.

        The method computes the L2 magnitude of each sub-feature vector weighted
        by the corresponding gate activation, providing a per-sample importance
        breakdown.

        Parameters
        ----------
        aux : dict
            Auxiliary dict returned by :py:meth:`forward` (must contain
            ``"gate"``, ``"topo_feat"``, ``"ss_feat"``).

        Returns
        -------
        importance : dict
            ``"topo_importance"``  – scalar per sample (B,)
            ``"ss_importance"``    – scalar per sample (B,)
            ``"gate_mean"``        – mean gate activation  scalar
            ``"gate_entropy"``     – per-sample gate entropy (B,)
        """
        gate = aux["gate"]                        # (B, fusion_dim)  in [0,1]
        topo = aux["topo_feat"]                   # (B, topo_dim)
        ss = aux["ss_feat"]                       # (B, ss_dim)

        # Weighted L2 norm of each branch projection (approximate)
        topo_importance = topo.norm(dim=-1)       # (B,)
        ss_importance = ss.norm(dim=-1)           # (B,)

        # Gate statistics
        gate_mean = gate.mean()
        # Entropy:  -p log p - (1-p) log(1-p)  per gate unit, then averaged
        eps = 1e-8
        gate_entropy = -(
            gate * (gate + eps).log() + (1 - gate) * (1 - gate + eps).log()
        ).mean(dim=-1)                            # (B,)

        return {
            "topo_importance": topo_importance,
            "ss_importance": ss_importance,
            "gate_mean": gate_mean,
            "gate_entropy": gate_entropy,
        }

    # ------------------------------------------------------------------
    # Utility class methods
    # ------------------------------------------------------------------

    @classmethod
    def count_parameters(cls, model: "TDANet") -> Dict[str, int]:
        """Count learnable parameters, broken down by sub-module.

        Parameters
        ----------
        model : TDANet
            An instantiated TDANet.

        Returns
        -------
        counts : dict
            Keys: ``"topo_encoder"``, ``"ss_encoder"``, ``"fusion"``,
            ``"classifier"``, ``"total"``.

        Examples
        --------
        >>> model = TDANet(200, 16)
        >>> TDANet.count_parameters(model)
        {'topo_encoder': ..., 'ss_encoder': ..., ...}
        """
        def _count(module: nn.Module) -> int:
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        counts = {
            "topo_encoder": _count(model.topo_encoder),
            "ss_encoder": _count(model.ss_encoder),
            "fusion": _count(model.fusion),
            "classifier": _count(model.classifier),
        }
        counts["total"] = sum(counts.values())
        return counts

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "TDANet":
        """Construct a TDANet from a flat configuration dictionary.

        Parameters
        ----------
        cfg : dict
            Must contain ``"in_channels"`` and ``"num_classes"``.  All other
            keys are optional and fall back to the constructor defaults.

        Returns
        -------
        model : TDANet

        Raises
        ------
        KeyError
            If ``"in_channels"`` or ``"num_classes"`` is absent from *cfg*.

        Examples
        --------
        >>> cfg = {"in_channels": 200, "num_classes": 16, "dropout": 0.4}
        >>> model = TDANet.from_config(cfg)
        """
        required = ("in_channels", "num_classes")
        for key in required:
            if key not in cfg:
                raise KeyError(f"TDANet.from_config: missing required key '{key}'")

        return cls(
            in_channels=cfg["in_channels"],
            num_classes=cfg["num_classes"],
            topo_dim=cfg.get("topo_dim", 180),
            ss_dim=cfg.get("ss_dim", 128),
            fusion_dim=cfg.get("fusion_dim", 256),
            n_scales=cfg.get("n_scales", 3),
            n_landscapes=cfg.get("n_landscapes", 5),
            landscape_samples=cfg.get("landscape_samples", 100),
            lambda_betti=cfg.get("lambda_betti", 0.1),
            dropout=cfg.get("dropout", 0.3),
        )

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def get_config(self) -> Dict[str, Any]:
        """Return a plain-dict config that can reconstruct this model.

        Returns
        -------
        cfg : dict
        """
        return {
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "topo_dim": self.topo_dim,
            "ss_dim": self.ss_dim,
            "fusion_dim": self.fusion_dim,
            "n_scales": self.n_scales,
            "n_landscapes": self.n_landscapes,
            "landscape_samples": self.landscape_samples,
            "lambda_betti": self.lambda_betti,
            "dropout": self.dropout_p,
        }

    def __repr__(self) -> str:  # noqa: D105
        cfg = self.get_config()
        params = TDANet.count_parameters(self)
        return (
            f"TDANet(\n"
            f"  in_channels={cfg['in_channels']}, num_classes={cfg['num_classes']},\n"
            f"  topo_dim={cfg['topo_dim']}, ss_dim={cfg['ss_dim']}, "
            f"fusion_dim={cfg['fusion_dim']},\n"
            f"  n_scales={cfg['n_scales']}, lambda_betti={cfg['lambda_betti']},\n"
            f"  dropout={cfg['dropout']}\n"
            f"  — total params: {params['total']:,}\n"
            f")"
        )
