"""
tdanet.encoder
==============

Spectral-Spatial Encoder for hyperspectral patches.

Two variants are provided:

1. :class:`SpectralSpatialEncoder` – **3-D CNN** operating on a patch of
   shape ``(B, C, H, W)``.  Internally inserts a channel dimension to obtain
   ``(B, 1, C, H, W)`` for 3-D convolutions that jointly model spectral and
   spatial structure.

2. :class:`SpectralSpatialEncoder2D` – **2-D CNN** fallback that transposes
   the input to ``(B, C, H, W)`` and treats spectral bands as channels.
   Lighter-weight; useful for ablation experiments or very thin patches.

Architecture (3-D variant)
--------------------------
::

    Input  (B, 1, C, H, W)
    │
    ├── Block 1: Conv3d(1,  32, (7,3,3), pad=same) + BN3d + ReLU
    │           MaxPool3d((2,1,1))
    ├── Block 2: Conv3d(32, 64, (5,3,3), pad=same) + BN3d + ReLU
    │           MaxPool3d((2,1,1))
    ├── Block 3: Conv3d(64,128, (3,3,3), pad=same) + BN3d + ReLU
    │
    ├── AdaptiveAvgPool3d((1,1,1))
    ├── Flatten → (B, 128)
    └── FC: Linear(128, ss_dim) + LayerNorm(ss_dim) + ReLU

Architecture (2-D variant)
--------------------------
::

    Input  (B, C, H, W)    [bands treated as channels]
    │
    ├── Block 1: Conv2d(C,  64, 3, pad=1) + BN2d + ReLU + MaxPool2d(2)
    ├── Block 2: Conv2d(64,128, 3, pad=1) + BN2d + ReLU + MaxPool2d(2)
    ├── Block 3: Conv2d(128,256,3, pad=1) + BN2d + ReLU
    │
    ├── AdaptiveAvgPool2d((1,1))
    ├── Flatten → (B, 256)
    └── FC: Linear(256, ss_dim) + LayerNorm(ss_dim) + ReLU
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helper: single conv block
# ---------------------------------------------------------------------------

def _conv3d_block(
    in_ch: int,
    out_ch: int,
    kernel: tuple[int, int, int],
    pool_kernel: Optional[tuple[int, int, int]] = None,
) -> nn.Sequential:
    """Return Conv3d + BN + ReLU [+ MaxPool3d]."""
    # Compute symmetric padding to keep spatial dims unchanged
    pad = tuple(k // 2 for k in kernel)
    layers: list[nn.Module] = [
        nn.Conv3d(in_ch, out_ch, kernel_size=kernel, padding=pad, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if pool_kernel is not None:
        layers.append(nn.MaxPool3d(kernel_size=pool_kernel))
    return nn.Sequential(*layers)


def _conv2d_block(
    in_ch: int,
    out_ch: int,
    kernel: int = 3,
    pool: bool = True,
) -> nn.Sequential:
    """Return Conv2d + BN + ReLU [+ MaxPool2d]."""
    layers: list[nn.Module] = [
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# 3-D CNN variant (primary)
# ---------------------------------------------------------------------------

class SpectralSpatialEncoder(nn.Module):
    """3-D CNN that jointly models spectral and spatial structure.

    The encoder treats the spectral axis as the *depth* dimension so that 3-D
    convolutions can capture correlations across adjacent bands and pixels
    simultaneously.

    Parameters
    ----------
    in_channels : int
        Number of spectral bands ``C``.
    out_dim : int
        Dimensionality of the output feature vector.  Default ``128``.

    Input shape
    -----------
    ``(B, C, H, W)`` – the encoder inserts a singleton channel dimension
    internally to obtain ``(B, 1, C, H, W)`` for 3-D convolutions.

    Output shape
    ------------
    ``(B, out_dim)``

    Examples
    --------
    >>> enc = SpectralSpatialEncoder(in_channels=200, out_dim=128)
    >>> x = torch.randn(4, 200, 9, 9)
    >>> enc(x).shape
    torch.Size([4, 128])
    """

    def __init__(self, in_channels: int, out_dim: int = 128) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_dim = out_dim

        # ── Block 1: (1, 32) kernel=(7spec, 3h, 3w) → pool=(2,1,1) ───────
        # The large spectral kernel (7) captures band correlations.
        self.block1 = _conv3d_block(
            in_ch=1,
            out_ch=32,
            kernel=(7, 3, 3),
            pool_kernel=(2, 1, 1),
        )

        # ── Block 2: (32, 64) kernel=(5,3,3) → pool=(2,1,1) ──────────────
        self.block2 = _conv3d_block(
            in_ch=32,
            out_ch=64,
            kernel=(5, 3, 3),
            pool_kernel=(2, 1, 1),
        )

        # ── Block 3: (64, 128) kernel=(3,3,3) ─────────────────────────────
        self.block3 = _conv3d_block(
            in_ch=64,
            out_ch=128,
            kernel=(3, 3, 3),
            pool_kernel=None,
        )

        # ── Global pooling + FC ───────────────────────────────────────────
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Sequential(
            nn.Linear(128, out_dim, bias=False),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of hyperspectral patches.

        Parameters
        ----------
        x : torch.Tensor, shape (B, C, H, W)

        Returns
        -------
        feat : torch.Tensor, shape (B, out_dim)
        """
        # Insert singleton channel dim: (B, C, H, W) → (B, 1, C, H, W)
        # Interpretation: 1 input channel, depth=C (spectral), H, W spatial.
        h = x.unsqueeze(1)          # (B, 1, C, H, W)
        h = self.block1(h)          # (B, 32, C//2, H, W)  approx
        h = self.block2(h)          # (B, 64, C//4, H, W)  approx
        h = self.block3(h)          # (B, 128, C//4, H, W) approx
        h = self.pool(h)            # (B, 128, 1, 1, 1)
        h = h.flatten(1)            # (B, 128)
        return self.fc(h)           # (B, out_dim)

    def extra_repr(self) -> str:  # noqa: D105
        return f"in_channels={self.in_channels}, out_dim={self.out_dim}"


# ---------------------------------------------------------------------------
# 2-D CNN variant (lightweight fallback)
# ---------------------------------------------------------------------------

class SpectralSpatialEncoder2D(nn.Module):
    """2-D CNN that treats spectral bands as input channels.

    This lighter-weight variant is useful for ablation studies or when the
    spatial patch is very small (e.g. 5 × 5), where 3-D pooling would
    collapse spatial resolution too aggressively.

    Parameters
    ----------
    in_channels : int
        Number of spectral bands ``C`` (used as the number of 2-D channels).
    out_dim : int
        Output feature dimensionality.  Default ``128``.

    Input shape
    -----------
    ``(B, C, H, W)``

    Output shape
    ------------
    ``(B, out_dim)``

    Examples
    --------
    >>> enc = SpectralSpatialEncoder2D(in_channels=200, out_dim=128)
    >>> x = torch.randn(4, 200, 9, 9)
    >>> enc(x).shape
    torch.Size([4, 128])
    """

    def __init__(self, in_channels: int, out_dim: int = 128) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_dim = out_dim

        # Three 2-D convolutional blocks
        self.block1 = _conv2d_block(in_channels, 64, kernel=3, pool=True)
        self.block2 = _conv2d_block(64, 128, kernel=3, pool=True)
        self.block3 = _conv2d_block(128, 256, kernel=3, pool=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(256, out_dim, bias=False),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of hyperspectral patches.

        Parameters
        ----------
        x : torch.Tensor, shape (B, C, H, W)

        Returns
        -------
        feat : torch.Tensor, shape (B, out_dim)
        """
        h = self.block1(x)          # (B, 64, H//2, W//2)
        h = self.block2(h)          # (B, 128, H//4, W//4)
        h = self.block3(h)          # (B, 256, H//4, W//4)
        h = self.pool(h)            # (B, 256, 1, 1)
        h = h.flatten(1)            # (B, 256)
        return self.fc(h)           # (B, out_dim)

    def extra_repr(self) -> str:  # noqa: D105
        return f"in_channels={self.in_channels}, out_dim={self.out_dim}"
