"""Step 2: generate differentially private synthetic genotype data.

Method: class-conditional noisy histograms (a simple marginal-based synthesizer).
  - Count the cohort size per class (control / case).
  - For each class and variant, count genotypes 0/1/2.
  - Add Laplace noise to ALL counts in ONE release, clip negatives, normalize.
  - Sample synthetic individuals: draw class, then draw each variant independently
    given class.

Privacy guarantee (add/remove-one-person neighboring datasets):
  One person changes 1 class count and exactly m genotype counts (one per
  variant, all in their own class), so the L1 sensitivity of the whole count
  vector is m + 1. Laplace(scale = (m + 1) / epsilon) gives epsilon-DP.
  Sampling is post-processing, so it costs no extra privacy.

Limitations (state these in the write-up):
  - Variants are modeled independently within a class, so correlations between
    variants (linkage) are lost. Class-conditional structure is kept.
  - Rare subgroups have small counts, so the same noise hurts them most. That
    is the effect this project measures.

Usage:
    python src/dp_synth.py --cohort data/cohort.csv --eps 0.5 1 4 8 --reps 5
"""
import argparse
import os
import numpy as np
import pandas as pd


def dp_synthesize(df, epsilon, n_out=None, seed=0, label="case"):
    rng = np.random.default_rng(seed)
    var_cols = [c for c in df.columns if c != label]
    m = len(var_cols)
    scale = (m + 1) / epsilon

    y = df[label].to_numpy()
    X = df[var_cols].to_numpy()

    # True counts
    class_counts = np.array([(y == 0).sum(), (y == 1).sum()], dtype=float)
    geno_counts = np.zeros((2, m, 3))
    for c in (0, 1):
        Xc = X[y == c]
        for g in range(3):
            geno_counts[c, :, g] = (Xc == g).sum(axis=0)

    # One noisy release of everything
    class_noisy = class_counts + rng.laplace(0, scale, size=class_counts.shape)
    geno_noisy = geno_counts + rng.laplace(0, scale, size=geno_counts.shape)

    # Post-processing: clip + normalize
    class_noisy = np.clip(class_noisy, 0, None)
    if class_noisy.sum() == 0:
        class_noisy = np.ones(2)
    p_class = class_noisy / class_noisy.sum()

    geno_noisy = np.clip(geno_noisy, 0, None)
    denom = geno_noisy.sum(axis=2, keepdims=True)
    p_geno = np.where(denom > 0, geno_noisy / np.where(denom > 0, denom, 1), 1 / 3)

    # Sample synthetic data
    n_out = n_out or len(df)
    y_syn = rng.choice(2, size=n_out, p=p_class)
    X_syn = np.zeros((n_out, m), dtype=int)
    for c in (0, 1):
        idx = np.where(y_syn == c)[0]
        if len(idx) == 0:
            continue
        u = rng.random((len(idx), m))
        cum = np.cumsum(p_geno[c], axis=1)  # shape (m, 3)
        X_syn[idx] = (u[:, :, None] > cum[None, :, :2]).sum(axis=2)

    out = pd.DataFrame(X_syn, columns=var_cols)
    out[label] = y_syn
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", default="data/cohort.csv")
    p.add_argument("--eps", type=float, nargs="+", default=[0.5, 1, 4, 8])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--outdir", default="data/synthetic")
    a = p.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    real = pd.read_csv(a.cohort)
    for eps in a.eps:
        for r in range(a.reps):
            syn = dp_synthesize(real, eps, seed=1000 * r + int(eps * 10))
            syn.to_csv(f"{a.outdir}/syn_eps{eps}_rep{r}.csv", index=False)
        print(f"eps={eps}: wrote {a.reps} synthetic datasets")
