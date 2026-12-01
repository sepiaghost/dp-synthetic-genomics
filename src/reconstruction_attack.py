"""Step 4: reconstruction attack on the DP synthetic release.

Threat model
  - Attacker sees ONLY the released synthetic dataset.
  - For a target person, attacker knows genotypes at a random subset of variants
    (default 50%) and wants to reconstruct the hidden attribute: case / control.
  - Attack: estimate class-conditional genotype frequencies from the synthetic
    data (Laplace-smoothed), then compute naive-Bayes posterior log-odds of
    "case" from the known variants.
  - Baseline without the release: only the prior, so AUC = 0.5 (no ranking
    information about who is a case).

Targets
  - MEMBERS: people in the real train split (their data fed the synthesizer).
  - NON-MEMBERS: people in the held-out real split.
  If the attack works equally well on both, the release leaks population-level
  signal. A gap in favor of members means it leaks about the specific people
  in the data (extra privacy loss).

Reps where noise erased the case class from the release are scored as chance
(AUC 0.5, TPR@5%FPR = 0.05) and counted in n_class_lost, not dropped.

Metrics
  - AUC of the log-odds score for identifying cases (members, non-members).
  - TPR at 5% FPR: fraction of true cases flagged when only 5% of controls are
    wrongly flagged. This is the right metric for a rare group.
  - Member-vs-non-member AUC gap.

epsilon = 1e9 is shown as "no noise" (essentially no DP protection).

Usage:
    python src/reconstruction_attack.py --reps 30
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from dp_synth import dp_synthesize

warnings.filterwarnings("ignore")


def class_conditional_freqs(syn, label="case", alpha=1.0):
    cols = [c for c in syn.columns if c != label]
    p = np.zeros((2, len(cols), 3))
    for c in (0, 1):
        Xc = syn.loc[syn[label] == c, cols].to_numpy()
        for g in range(3):
            p[c, :, g] = (Xc == g).sum(axis=0) + alpha
        p[c] /= p[c].sum(axis=1, keepdims=True)
    return p, cols


def attack_scores(targets, p, cols, known_mask):
    X = targets[cols].to_numpy()
    m = X.shape[1]
    idx = np.arange(m)
    # log p(g_j | case) - log p(g_j | control) for each person and variant
    llr = np.log(p[1][idx, X]) - np.log(p[0][idx, X])
    return (llr * known_mask).sum(axis=1)


def tpr_at_fpr(y, s, fpr_target=0.05):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m, se = x.mean(), stats.sem(x)
    h = se * stats.t.ppf(0.975, n - 1)
    return m, max(0.0, m - h), min(1.0, m + h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/cohort.csv")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.5, 1, 4, 8, 1e9])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--known-frac", type=float, default=0.5)
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--out", default="results/reconstruction.csv")
    a = ap.parse_args()

    real = pd.read_csv(a.cohort)
    m = real.shape[1] - 1
    rows = []
    for r in range(a.reps):
        rng = np.random.default_rng(500 + r)
        train, test = train_test_split(
            real, test_size=a.test_size, stratify=real["case"], random_state=r)
        known = np.zeros(m)
        known[rng.choice(m, size=int(a.known_frac * m), replace=False)] = 1
        for eps in a.eps:
            syn = dp_synthesize(train, eps, seed=20_000 * r + int(min(eps, 1e4) * 10))
            res = dict(eps=eps, rep=r)
            if syn["case"].nunique() < 2:
                # Noise erased the rare class from the release: attacker learns
                # nothing (chance-level scores). Counted, not dropped.
                for name in ("member", "nonmember"):
                    res[f"auc_{name}"] = 0.5
                    res[f"tpr5_{name}"] = 0.05
                res["auc_gap"] = 0.0
                res["class_lost"] = 1
                rows.append(res)
                continue
            res["class_lost"] = 0
            p, cols = class_conditional_freqs(syn)
            for name, tg in (("member", train), ("nonmember", test)):
                s = attack_scores(tg, p, cols, known)
                y = tg["case"].to_numpy()
                res[f"auc_{name}"] = roc_auc_score(y, s)
                res[f"tpr5_{name}"] = tpr_at_fpr(y, s)
            res["auc_gap"] = res["auc_member"] - res["auc_nonmember"]
            rows.append(res)

    raw = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    raw.to_csv(a.out.replace(".csv", "_raw.csv"), index=False)

    out = []
    for eps, g in raw.groupby("eps"):
        row = dict(eps=eps, n_reps=len(g), n_class_lost=int(g["class_lost"].sum()))
        for k in ("auc_member", "auc_nonmember", "tpr5_member", "tpr5_nonmember", "auc_gap"):
            mu, lo, hi = mean_ci(g[k]) if k != "auc_gap" else (
                g[k].mean(),
                g[k].mean() - stats.sem(g[k]) * stats.t.ppf(0.975, len(g) - 1),
                g[k].mean() + stats.sem(g[k]) * stats.t.ppf(0.975, len(g) - 1))
            row[k], row[k + "_lo"], row[k + "_hi"] = mu, lo, hi
        out.append(row)
    summ = pd.DataFrame(out).sort_values("eps")
    summ.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print(summ[["eps", "n_reps", "n_class_lost", "auc_member", "auc_nonmember", "auc_gap",
                "auc_gap_lo", "auc_gap_hi", "tpr5_member", "tpr5_nonmember"]]
          .round(3).to_string(index=False))
