#!/usr/bin/env python
"""
Minimal demo: Train TDANet on Indian Pines for 5 epochs to verify the setup works.

Usage:
    python examples/demo_training.py --data_dir data/raw

Prerequisites:
    pip install -e .
    # Download Indian Pines dataset and place in data/raw/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from tdanet.model import TDANet
from tdanet.loss import BettiRegularizedLoss
from tdanet.utils.reproducibility import set_seed
from tdanet.utils.metrics import compute_all_metrics, format_results_table


def parse_args():
    parser = argparse.ArgumentParser(description="TDANet Demo")
    parser.add_argument("--data_dir", default="data/raw", help="Path to dataset .mat files")
    parser.add_argument("--epochs", type=int, default=5,   help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    print(f"\n{'='*60}")
    print("  TDANet Demo Training (Indian Pines)")
    print(f"{'='*60}")
    print(f"  Device : {device}")
    print(f"  Epochs : {args.epochs}")
    print(f"  Seed   : {args.seed}")
    print()

    # ---- Data loading ----
    try:
        from tdanet.data.datasets import IndianPinesDataset
        from tdanet.data.preprocessor import HSIPreprocessor
        import scipy.io as sio

        data_path  = Path(args.data_dir) / "Indian_pines_corrected.mat"
        label_path = Path(args.data_dir) / "Indian_pines_gt.mat"

        if not data_path.exists():
            print(f"[WARN] Dataset not found at {data_path}")
            print("  Using random synthetic data for demonstration...")
            import numpy as np
            data   = np.random.rand(145, 145, 200).astype("float32")
            labels = np.random.randint(0, 17, (145, 145)).astype("int64")
        else:
            data   = sio.loadmat(str(data_path))["indian_pines_corrected"].astype("float32")
            labels = sio.loadmat(str(label_path))["indian_pines_gt"].astype("int64")

    except ImportError:
        import numpy as np
        print("[WARN] scipy not available; using random synthetic data.")
        data   = np.random.rand(50, 50, 30).astype("float32")
        labels = np.random.randint(0, 5, (50, 50)).astype("int64")

    # ---- Preprocessing ----
    from tdanet.data.preprocessor import HSIPreprocessor
    preprocessor = HSIPreprocessor(patch_size=25, train_ratio=0.1, normalization="standard")
    train_coords, test_coords, train_y, test_y = preprocessor.stratified_split(labels)
    preprocessor.fit(data, labels, train_coords)
    data_norm = preprocessor.transform(data)
    train_patches, train_patch_labels = preprocessor.create_patches(data_norm, labels)

    import numpy as np
    # Filter to train only
    valid = np.isin(np.arange(len(train_patch_labels)), np.arange(len(train_y)))
    X_train = torch.from_numpy(train_patches[:len(train_y)]).float()
    y_train = torch.from_numpy(train_y).long()

    n_bands    = data_norm.shape[-1]
    n_classes  = int(labels.max())

    print(f"  Bands     : {n_bands}")
    print(f"  Classes   : {n_classes}")
    print(f"  Train size: {len(X_train)}")
    print()

    # ---- Model ----
    model = TDANet(
        in_channels=n_bands,
        num_classes=n_classes,
        topo_dim=60,           # Reduced for demo speed
        ss_dim=64,
        fusion_dim=128,
        n_scales=1,
        n_landscapes=2,
        landscape_samples=20,
        lambda_betti=0.1,
    ).to(device)

    n_params = model.count_parameters()
    print(f"  Parameters: {n_params:,}")
    print()

    # ---- Training ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    model.train()
    for epoch in range(1, args.epochs + 1):
        # Mini-batch
        perm = torch.randperm(len(X_train))
        total_loss_sum = 0.0
        n_batches = 0
        for i in range(0, len(X_train), args.batch_size):
            idx = perm[i:i + args.batch_size]
            bx  = X_train[idx].to(device)
            by  = y_train[idx].to(device)

            optimizer.zero_grad()
            logits = model(bx)
            total_loss, ce_loss, betti_loss = model.compute_loss(logits, by)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss_sum += total_loss.item()
            n_batches += 1

        avg_loss = total_loss_sum / max(n_batches, 1)
        print(f"  Epoch [{epoch:>3}/{args.epochs}] | Loss: {avg_loss:.4f}")

    print(f"\n{'='*60}")
    print("  Demo completed successfully!")
    print(f"  Model with {n_params:,} parameters trained for {args.epochs} epochs.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
