"""
TDANet: Topological Data Analysis Neural Network
for Hyperspectral Image Classification

Paper: TDANet - Persistent Homology Encoder for HSI Classification
Venue: IEEE Geoscience and Remote Sensing Letters (GRSL)
Authors: [Your Name]

Overview
--------
TDANet fuses two complementary representations of a hyperspectral patch:

1. **Multi-Scale Topological Branch** (``MultiScaleTopologicalEncoder``):
   Computes persistent homology (PH) across three spatial scales (micro /
   meso / macro) and three feature types (2-D spatial, 1-D spectral, 3-D
   joint).  The resulting Betti curves and persistence statistics are
   projected to a compact topological feature vector.

2. **Spectral-Spatial Branch** (``SpectralSpatialEncoder``):
   A three-block 3-D CNN that captures local spectral-spatial correlations
   inside the patch, producing a dense feature embedding.

Both branches are combined by ``TopologyAwareFusionModule``, which learns a
soft gate conditioned on global Betti numbers so that the network can
up-weight topological evidence whenever the spectral signal is ambiguous.

Training uses ``BettiRegularizedLoss`` — a cross-entropy loss augmented with
a Wasserstein-based regulariser that encourages predicted class boundaries to
respect the topological structure of the ground-truth label map.

Typical Usage
-------------
>>> from tdanet import TDANet
>>> model = TDANet(in_channels=200, num_classes=16)
>>> logits, aux = model(patch)          # patch: (B, 200, 9, 9)
>>> loss, ce, betti = model.compute_loss(logits, labels, aux)
"""

from .model import TDANet
from .mste import MultiScaleTopologicalEncoder
from .landscape import PersistenceLandscapeLayer
from .encoder import SpectralSpatialEncoder
from .fusion import TopologyAwareFusionModule
from .loss import BettiRegularizedLoss

__version__ = "1.0.0"
__author__ = "TDANet Authors"
__license__ = "MIT"

__all__ = [
    "TDANet",
    "MultiScaleTopologicalEncoder",
    "PersistenceLandscapeLayer",
    "SpectralSpatialEncoder",
    "TopologyAwareFusionModule",
    "BettiRegularizedLoss",
]
