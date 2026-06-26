# Data Directory

This directory contains the HSI datasets used for training and evaluation.

## Expected Structure

```
data/
├── raw/                    # Raw dataset .mat files (download separately)
│   ├── Indian_pines_corrected.mat
│   ├── Indian_pines_gt.mat
│   ├── PaviaU.mat
│   ├── PaviaU_gt.mat
│   ├── Salinas_corrected.mat
│   ├── Salinas_gt.mat
│   ├── Botswana.mat
│   └── Botswana_gt.mat
├── splits/                 # Train/test split indices (auto-generated)
│   ├── indian_pines_seed42.npz
│   └── ...
└── topo_cache/             # Pre-computed topological features (auto-generated)
    ├── indian_pines_topo.pt
    └── ...
```

## Download Instructions

All datasets are available from the Grupo de Inteligencia Computacional (GIC), UPV/EHU:

🔗 **Direct Link**: https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes

| Dataset | Files to download |
|---------|------------------|
| Indian Pines | `Indian_pines_corrected.mat`, `Indian_pines_gt.mat` |
| Pavia University | `PaviaU.mat`, `PaviaU_gt.mat` |
| Salinas | `Salinas_corrected.mat`, `Salinas_gt.mat` |
| Botswana | `Botswana.mat`, `Botswana_gt.mat` |

## Quick Download (Python)

```python
import urllib.request
from pathlib import Path

BASE_URL = "http://www.ehu.eus/ccwintco/uploads"
FILES = {
    "Indian_pines_corrected.mat": f"{BASE_URL}/6/67/Indian_pines_corrected.mat",
    "Indian_pines_gt.mat":        f"{BASE_URL}/c/c4/Indian_pines_gt.mat",
    "PaviaU.mat":                 f"{BASE_URL}/e/ee/PaviaU.mat",
    "PaviaU_gt.mat":              f"{BASE_URL}/5/50/PaviaU_gt.mat",
}

raw_dir = Path("data/raw")
raw_dir.mkdir(parents=True, exist_ok=True)
for fname, url in FILES.items():
    target = raw_dir / fname
    if not target.exists():
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(url, target)
```

> **Note**: Raw data files are **not** tracked by git (see `.gitignore`).
> Pre-computed splits and topology caches are also excluded to keep the repo lightweight.
