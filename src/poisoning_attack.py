"""Step 5: data-poisoning attacks on the training cohort, before DP synthesis.

Threat model
  - Attacker can inject k fake records into the real cohort before the DP
    synthetic data is generated (e.g., a compromised submitting site or a
    tampered data feed). The attacker does not see the noise.
  - Fake records are copies of real case rows, so they look plausible.

Two goals
  MASK     : copy k real case rows and label them CONTROL. This dilutes the
             disease signal, so models trained on the synthetic data miss cases.
             Measured by the drop in case recall / AUC on CLEAN real test data.
  SPURIOUS : copy k real case rows and set one non-disease variant to 2
             (homozygous alt). This fakes a disease association at that variant.
             Measured by the apparent association there:
             mean genotype in cases minus mean genotype in controls, in the
             released data (clean value is about 0).

Poison budget k is counted in records, but the rare class has only ~70 people
in the training split, so k = 10 is a ~14% change to the case group. That is
the point of the study: rare groups are cheap to poison.

Paired design: for each repetition and each epsilon, the Laplace noise is the
same for every k, so differences versus k = 0 reflect poisoning, not noise.
"real (non-private)" trains directly on the poisoned real data (no DP).

Usage:
    python src/poisoning_attack.py --reps 30
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from dp_synth import dp_synthesize
from evaluate_utility import fit_and_score

warnings.filterwarnings("ignore")


def poison_mask(train, k, rng):
    if k == 0:
        return train
    fake = train[train["case"] == 1].sample(k, replace=True, random_state=int(rng.integers(1e9))).copy()
    fake["case"] = 0
    return pd.concat([train, fake], ignore_index=True)


def poison_spurious(train, k, target, rng):
    if k == 0:
        return train
    fake = train[train["case"] == 1].sample(k, replace=True, random_state=int(rng.integers(1e9))).copy()
    fake[target] = 2
    return pd.concat([train, fake], ignore_index=True)


def apparent_assoc(df, target):
    if df["case"].nunique() < 2:
        return 0.0  # rare class erased by noise: no apparent association
    return df.loc[df["case"] == 1, target].mean() - df.loc[df["case"] == 0, target].mean()


def pick_target(real):
    """Common, non-disease variant: small case-control difference, control mean >= 0.1."""
    var = [c for c in real.columns if c != "case"]
    mu1 = real[real["case"] == 1][var].mean()
    mu0 = real[real["case"] == 0][var].mean()
    cand = (mu1 - mu0).abs()[mu0 >= 0.1]
    return cand.idxmin()


def paired_summary(raw, metric, by=("attack", "eps", "k")):
    base = raw[raw["k"] == 0][["attack", "eps", "rep", metric]].rename(columns={metric: "base"})
    d = raw.merge(base, on=["attack", "eps", "rep"])
    d["delta"] = d[metric] - d["base"]
    out = []
    for key, g in d.groupby(list(by)):
        n = len(g)
        mu = g["delta"].mean()
        h = stats.sem(g["delta"]) * stats.t.ppf(0.975, n - 1) if n > 1 and g["delta"].std() > 0 else 0.0
        out.append(dict(zip(by, key), n_reps=n, metric=metric, mean=g[metric].mean(),
                        delta=mu, delta_lo=mu - h, delta_hi=mu + h))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/cohort.csv")
    ap.add_argument("--eps", type=float, nargs="+", default=[1, 4, 8])
    ap.add_argument("--k", type=int, nargs="+", default=[0, 5, 10, 20, 40])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()

    real = pd.read_csv(a.cohort)
    target = pick_target(real)
    print(f"Spurious-association target variant: {target}")

    mask_rows, spur_rows = [], []
    for r in range(a.reps):
        train, test = train_test_split(
            real, test_size=a.test_size, stratify=real["case"], random_state=r)
        for k in a.k:
            rng = np.random.default_rng(30_000 + 100 * r + k)
            pm = poison_mask(train, k, rng)
            ps = poison_spurious(train, k, target, rng)

            # no-DP baseline: train directly on poisoned real data
            mask_rows.append(dict(attack="mask", eps=np.inf, k=k, rep=r, **fit_and_score(pm, test)))
            spur_rows.append(dict(attack="spurious", eps=np.inf, k=k, rep=r,
                                  assoc=apparent_assoc(ps, target)))
            for eps in a.eps:
                seed = 40_000 * r + int(eps * 10)  # same noise for every k (paired)
                mask_rows.append(dict(attack="mask", eps=eps, k=k, rep=r,
                                      **fit_and_score(dp_synthesize(pm, eps, seed=seed), test)))
                spur_rows.append(dict(attack="spurious", eps=eps, k=k, rep=r,
                                      assoc=apparent_assoc(dp_synthesize(ps, eps, seed=seed), target)))

    os.makedirs(a.outdir, exist_ok=True)
    mask = pd.DataFrame(mask_rows)
    spur = pd.DataFrame(spur_rows)
    mask.to_csv(f"{a.outdir}/poison_mask_raw.csv", index=False)
    spur.to_csv(f"{a.outdir}/poison_spurious_raw.csv", index=False)

    ms = pd.concat([paired_summary(mask, "case_recall"), paired_summary(mask, "auc")])
    ss = paired_summary(spur, "assoc")
    ms.to_csv(f"{a.outdir}/poison_mask.csv", index=False)
    ss.to_csv(f"{a.outdir}/poison_spurious.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nMASK attack: change in case recall vs k=0 (clean test data)")
    print(ms[ms.metric == "case_recall"][["eps", "k", "mean", "delta", "delta_lo", "delta_hi"]].round(3).to_string(index=False))
    print(f"\nSPURIOUS attack: apparent case-control association at {target} (clean is ~0)")
    print(ss[["eps", "k", "mean", "delta_lo", "delta_hi"]].round(3).to_string(index=False))
