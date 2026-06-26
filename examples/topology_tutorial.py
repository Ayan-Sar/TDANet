"""
Persistence Homology Tutorial for TDANet.

This script demonstrates how TDANet's topological features work:
  1. Compute persistence diagrams for HSI patches
  2. Visualize H0 and H1 diagrams per land-cover class
  3. Show persistence landscapes
  4. Explain Betti numbers through visual examples

Usage:
    python examples/topology_tutorial.py --data_dir data/raw
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))


def demo_betti_numbers():
    """Demonstrate Betti number computation on simple shapes."""
    print("=" * 60)
    print("  Betti Number Demonstration")
    print("=" * 60)

    try:
        import gudhi
    except ImportError:
        print("[WARN] gudhi not installed. Skipping PH demo.")
        return

    # Create a ring-shaped binary image (β₀=1, β₁=1)
    H, W = 20, 20
    ring_img = np.zeros((H, W), dtype=float)
    center = (H // 2, W // 2)
    for i in range(H):
        for j in range(W):
            dist = np.sqrt((i - center[0]) ** 2 + (j - center[1]) ** 2)
            if 4 <= dist <= 7:
                ring_img[i, j] = 1.0  # Ring pixels have value 1

    # Invert for sublevel set filtration (ring = low values)
    inv = 1.0 - ring_img
    cc = gudhi.CubicalComplex(top_dimensional_cells=inv.flatten())
    cc.compute_persistence()
    dgm0 = cc.persistence_intervals_in_dimension(0)
    dgm1 = cc.persistence_intervals_in_dimension(1)

    print(f"\n  Ring-shaped image:")
    print(f"    H0 features (components): {len(dgm0)}")
    print(f"    H1 features (loops):      {len(dgm1)}")
    if len(dgm1) > 0:
        print(f"    Main loop persistence: {dgm1[:, 1] - dgm1[:, 0]}")

    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].imshow(ring_img, cmap='gray')
    axes[0].set_title('Ring-shaped field\n(β₀=1, β₁=1)')
    axes[0].axis('off')

    # H0 diagram
    ax = axes[1]
    if len(dgm0) > 0:
        fin = dgm0[dgm0[:, 1] < np.inf]
        if len(fin) > 0:
            ax.scatter(fin[:, 0], fin[:, 1], c='blue', s=30, label='H₀')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel('Birth'); ax.set_ylabel('Death')
    ax.set_title('H₀ Persistence Diagram\n(Connected Components)')
    ax.legend()

    # H1 diagram
    ax = axes[2]
    if len(dgm1) > 0:
        fin = dgm1[dgm1[:, 1] < np.inf]
        if len(fin) > 0:
            ax.scatter(fin[:, 0], fin[:, 1], c='red', s=30, label='H₁')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel('Birth'); ax.set_ylabel('Death')
    ax.set_title('H₁ Persistence Diagram\n(Loops/Holes)')
    ax.legend()

    plt.suptitle('Persistent Homology: Ring-shaped Agricultural Field',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()

    out_path = Path("examples/topology_demo.png")
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    print(f"\n  Figure saved to: {out_path}")
    plt.show()


def demo_landscape_layer():
    """Demonstrate PersistenceLandscapeLayer on a simple diagram."""
    print("\n" + "=" * 60)
    print("  Persistence Landscape Demonstration")
    print("=" * 60)

    import torch
    from tdanet.landscape import PersistenceLandscapeLayer

    layer = PersistenceLandscapeLayer(n_samples=100, n_landscapes=3, min_birth=0.0, max_death=1.0)

    # Two example diagrams representing different land-cover classes
    # Class A: one large loop (agricultural ring field)
    dgm_classA = torch.tensor([[0.1, 0.9]], dtype=torch.float32)

    # Class B: many small components (gravel/rocky terrain)
    dgm_classB = torch.tensor([
        [0.1, 0.25], [0.2, 0.35], [0.3, 0.45],
        [0.4, 0.55], [0.5, 0.65], [0.6, 0.75],
    ], dtype=torch.float32)

    with torch.no_grad():
        landscapes = layer([dgm_classA, dgm_classB])

    t_grid = np.linspace(0.0, 1.0, 100)
    lA = landscapes[0].numpy().reshape(3, 100)
    lB = landscapes[1].numpy().reshape(3, 100)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for k in range(3):
        axes[0].fill_between(t_grid, lA[k], alpha=0.3, color=colors[k])
        axes[0].plot(t_grid, lA[k], lw=2, color=colors[k], label=f'λ_{k+1}')
    axes[0].set_title('Class A: Ring Field\n(1 large persistent loop)', fontweight='bold')
    axes[0].set_xlabel('t'); axes[0].set_ylabel('λ(t)')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    for k in range(3):
        axes[1].fill_between(t_grid, lB[k], alpha=0.3, color=colors[k])
        axes[1].plot(t_grid, lB[k], lw=2, color=colors[k], label=f'λ_{k+1}')
    axes[1].set_title('Class B: Gravel Terrain\n(many small components)', fontweight='bold')
    axes[1].set_xlabel('t'); axes[1].set_ylabel('λ(t)')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle('Persistence Landscapes: Distinguishing Land Cover by Topology',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()

    out_path = Path("examples/landscape_demo.png")
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    print(f"  Figure saved to: {out_path}")
    plt.show()


if __name__ == "__main__":
    demo_betti_numbers()
    demo_landscape_layer()
