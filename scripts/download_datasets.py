#!/usr/bin/env python
"""
Download HSI benchmark datasets used in the TDANet paper.

Datasets:
  - Indian Pines (AVIRIS, 145x145, 200 bands, 16 classes)
  - Pavia University (ROSIS, 610x340, 103 bands, 9 classes)
  - Salinas (AVIRIS, 512x217, 204 bands, 16 classes)
  - Botswana (EO-1 Hyperion, 1476x256, 145 bands, 14 classes)

Usage:
    python scripts/download_datasets.py --output_dir data/raw
    python scripts/download_datasets.py --output_dir data/raw --datasets indian_pines pavia
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Dataset URLs and checksums (MD5)
# ---------------------------------------------------------------------------
DATASET_REGISTRY: Dict[str, List[Tuple[str, str, str]]] = {
    "indian_pines": [
        (
            "Indian_pines_corrected.mat",
            "http://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
            "1f0db4f83df3f2b87a5be56e7b0c7c8f",  # approx
        ),
        (
            "Indian_pines_gt.mat",
            "http://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat",
            "a7e5c67f5d1cabc4ad8e4d4d0c65af1a",
        ),
    ],
    "pavia_university": [
        (
            "PaviaU.mat",
            "http://www.ehu.eus/ccwintco/uploads/e/ee/PaviaU.mat",
            None,
        ),
        (
            "PaviaU_gt.mat",
            "http://www.ehu.eus/ccwintco/uploads/5/50/PaviaU_gt.mat",
            None,
        ),
    ],
    "salinas": [
        (
            "Salinas_corrected.mat",
            "http://www.ehu.eus/ccwintco/uploads/2/22/Salinas_corrected.mat",
            None,
        ),
        (
            "Salinas_gt.mat",
            "http://www.ehu.eus/ccwintco/uploads/f/fa/Salinas_gt.mat",
            None,
        ),
    ],
    "botswana": [
        (
            "Botswana.mat",
            "http://www.ehu.eus/ccwintco/uploads/7/72/Botswana.mat",
            None,
        ),
        (
            "Botswana_gt.mat",
            "http://www.ehu.eus/ccwintco/uploads/5/58/Botswana_gt.mat",
            None,
        ),
    ],
}


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _md5(path: Path, chunk_size: int = 8192) -> str:
    """Compute MD5 hash of a file."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _progress_hook(count: int, block_size: int, total_size: int) -> None:
    """Simple download progress printer."""
    downloaded = count * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 // total_size)
        mb_down = downloaded / 1_048_576
        mb_total = total_size / 1_048_576
        bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
        print(f"\r  [{bar}] {pct:3d}%  {mb_down:.1f}/{mb_total:.1f} MB", end="", flush=True)
    else:
        mb_down = downloaded / 1_048_576
        print(f"\r  Downloaded {mb_down:.1f} MB", end="", flush=True)


def download_file(url: str, dest: Path, checksum: str | None = None) -> bool:
    """Download a single file with progress reporting.

    Args:
        url: Source URL.
        dest: Destination file path.
        checksum: Expected MD5 hex digest (skipped if None).

    Returns:
        True if downloaded/verified successfully, False otherwise.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        if checksum and _md5(dest) == checksum:
            print(f"  ✓ Already downloaded: {dest.name} (checksum OK)")
            return True
        elif checksum:
            print(f"  ⚠ Checksum mismatch — re-downloading {dest.name}")
        else:
            print(f"  ✓ Already downloaded: {dest.name}")
            return True

    print(f"  ↓ Downloading: {dest.name}")
    print(f"    URL: {url}")
    try:
        urllib.request.urlretrieve(url, dest, reporthook=_progress_hook)
        print()  # newline after progress bar
    except Exception as exc:
        print(f"\n  ✗ Failed: {exc}")
        if dest.exists():
            dest.unlink()
        return False

    if checksum:
        actual = _md5(dest)
        if actual != checksum:
            print(f"  ✗ Checksum mismatch! Expected {checksum}, got {actual}")
            return False
        print(f"  ✓ Checksum OK")

    size_mb = dest.stat().st_size / 1_048_576
    print(f"  ✓ Saved: {dest} ({size_mb:.1f} MB)")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download HSI benchmark datasets for TDANet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output_dir", default="data/raw",
        help="Directory to save downloaded files.",
    )
    parser.add_argument(
        "--datasets", nargs="+",
        choices=list(DATASET_REGISTRY.keys()) + ["all"],
        default=["all"],
        help="Datasets to download.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)

    datasets = (
        list(DATASET_REGISTRY.keys())
        if args.datasets == ["all"] or "all" in args.datasets
        else args.datasets
    )

    print(f"\n{'='*60}")
    print("  TDANet Dataset Downloader")
    print(f"{'='*60}")
    print(f"  Output: {out_dir.resolve()}")
    print(f"  Datasets: {', '.join(datasets)}\n")

    success_all = True
    for ds_name in datasets:
        print(f"\n--- {ds_name.upper().replace('_', ' ')} ---")
        for fname, url, checksum in DATASET_REGISTRY[ds_name]:
            ok = download_file(url, out_dir / fname, checksum)
            success_all = success_all and ok

    print(f"\n{'='*60}")
    if success_all:
        print("  ✓ All downloads completed successfully!")
    else:
        print("  ⚠ Some downloads failed. Check the errors above.")
        sys.exit(1)

    print(f"\n  Next steps:")
    print(f"    python scripts/precompute_topology.py --dataset indian_pines --data_dir {out_dir}")
    print(f"    python scripts/train_tdanet.py --config configs/indian_pines.yaml\n")


if __name__ == "__main__":
    main()
