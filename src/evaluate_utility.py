"""Step 3: utility of DP synthetic data, overall and for the rare subgroup.

For each repetition:
  1. Stratified split of the REAL cohort into train / test.
  2. Generate DP synthetic data from the TRAIN split only (never the test split).
  3. Train a classifier on the synthetic data; test on the real held-out data.
  4. Also train on the real train data (non-private baseline).

Metrics (accuracy is not reported: with ~2% cases it is almost meaningless):
  - AUC: ranking quality over everyone.
  - Case recall (sensitivity): fraction of true cases found. This is the
    rare-subgroup metric.
  - Control specificity: fraction of controls correctly cleared.

Results are averaged over repetitions with a 95% confidence interval
(t-interval across repetitions). Repetitions vary the split and the DP noise,
so the interval reflects both.

Usage:
    python src/evaluate_utility.py --cohort data/cohort.csv --reps 30
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from dp_synth import dp_synthesize

warnings.filterwarnings("ignore")


def fit_and_score(train, test, label="case"):
    cols = [c for c in train.columns if c != label]
    ytr = train[label].to_numpy()
    yte = test[label].to_numpy()
    if len(set(ytr)) < 2:  # synthetic data has no cases (or no controls)
        return dict(auc=0.5, case_recall=0.0 if ytr[0] == 0 else 1.0,
                    control_spec=1.0 if ytr[0] == 0 else 0.0)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(train[cols], ytr)
    prob = clf.predict_proba(test[cols])[:, 1]
    pred = (prob >= 0.5).astype(int)
    return dict(
        auc=roc_auc_score(yte, prob),
        case_recall=(pred[yte == 1] == 1).mean(),
        control_spec=(pred[yte == 0] == 0).mean(),
    )


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return x.mean(), np.nan, np.nan
    m, se = x.mean(), stats.sem(x)
    h = se * stats.t.ppf(0.975, n - 1)
    return m, max(0.0, m - h), min(1.0, m + h)  # clipped: metrics live in [0, 1]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", default="data/cohort.csv")
    p.add_argument("--eps", type=float, nargs="+", default=[0.5, 1, 4, 8])
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--out", default="results/utility.csv")
    a = p.parse_args()

    real = pd.read_csv(a.cohort)
    rows = []
    for r in range(a.reps):
        train, test = train_test_split(
            real, test_size=a.test_size, stratify=real["case"], random_state=r)
        base = fit_and_score(train, test)
        rows.append(dict(method="real (non-private)", eps=np.inf, rep=r, **base))
        for eps in a.eps:
            syn = dp_synthesize(train, eps, seed=10_000 * r + int(eps * 10))
            rows.append(dict(method="dp_synth", eps=eps, rep=r,
                             **fit_and_score(syn, test)))

    raw = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    raw.to_csv(a.out.replace(".csv", "_raw.csv"), index=False)

    summary = []
    for (method, eps), g in raw.groupby(["method", "eps"]):
        row = dict(method=method, eps=eps, n_reps=len(g))
        for metric in ("auc", "case_recall", "control_spec"):
            m, lo, hi = mean_ci(g[metric])
            row[metric] = m
            row[metric + "_lo"] = lo
            row[metric + "_hi"] = hi
        summary.append(row)
    summary = pd.DataFrame(summary).sort_values(["method", "eps"])
    summary.to_csv(a.out, index=False)

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
