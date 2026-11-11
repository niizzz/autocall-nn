"""Generate the neural-network training and test sets (GPU, ~15 min on an RTX 3070).

    python scripts/make_dataset.py
Train: 2^17 Sobol points x 16,384 paths (noisy labels; the network averages the noise out).
Test : 4,096 independent Sobol points x 262,144 paths (4x more precise, used only for evaluation).
"""
import time
from pathlib import Path

import numpy as np

from autocall.dataset import label, sobol_features

OUT = Path(__file__).resolve().parents[1] / "data" / "training"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, n, paths, batch, seed in [("test", 4096, 262_144, 8, 2), ("train", 2**17, 16_384, 128, 1)]:
        t0 = time.time()
        x = sobol_features(n, seed=seed)
        y, a_se = label(x, paths, batch, seed=seed)
        np.savez(OUT / f"{name}.npz", x=x, y=y, a_se=a_se, paths=paths)
        print(f"{name}: {n} sets x {paths} paths in {time.time() - t0:.0f}s, median SE(A) {np.median(a_se):.5f}", flush=True)
