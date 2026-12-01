"""Step 1: simulate a genotype cohort with a rare-disease subgroup.

Genotypes are coded 0/1/2 (copies of the alternate allele), drawn under
Hardy-Weinberg equilibrium from per-variant allele frequencies.

IMPORTANT: by default the allele frequencies are PLACEHOLDERS drawn from a
Beta distribution. To use real population frequencies, pass a CSV with a
column named "af" (e.g. built from the public KOVA allele-frequency download)
via --freq-csv. Do not describe results as "KOVA-based" unless you did that.

Usage:
    python src/simulate_cohort.py --n 5000 --m 40 --prevalence 0.02 --seed 7
    python src/simulate_cohort.py --freq-csv data/kova_af.csv
"""
import argparse
import numpy as np
import pandas as pd


def load_or_draw_freqs(m, freq_csv, rng):
    if freq_csv:
        af = pd.read_csv(freq_csv)["af"].to_numpy(dtype=float)
        if len(af) < m:
            raise ValueError(f"{freq_csv} has {len(af)} rows, need at least {m}")
        af = rng.choice(af, size=m, replace=False)
    else:
        # Placeholder: skewed toward rare variants, like real data.
        af = rng.beta(0.5, 5.0, size=m)
    return np.clip(af, 0.005, 0.5)


def simulate(n=5000, m=40, prevalence=0.02, n_causal=5, effect=4.0,
             freq_csv=None, seed=7):
    """Return (DataFrame of genotypes + 'case' label, list of causal variant names).

    Cases (the rare subgroup) get a boosted alternate-allele frequency at the
    causal variants: af_case = min(0.5, af * effect).
    """
    rng = np.random.default_rng(seed)
    af = load_or_draw_freqs(m, freq_csv, rng)
    causal = rng.choice(m, size=n_causal, replace=False)

    case = rng.random(n) < prevalence
    af_matrix = np.tile(af, (n, 1))
    af_matrix[np.ix_(case, causal)] = np.minimum(0.5, af[causal] * effect)

    geno = rng.binomial(2, af_matrix)  # Hardy-Weinberg: 2 draws per variant
    cols = [f"v{i:03d}" for i in range(m)]
    df = pd.DataFrame(geno, columns=cols)
    df["case"] = case.astype(int)
    return df, [cols[i] for i in causal]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--m", type=int, default=40)
    p.add_argument("--prevalence", type=float, default=0.02)
    p.add_argument("--n-causal", type=int, default=5)
    p.add_argument("--effect", type=float, default=4.0)
    p.add_argument("--freq-csv", default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="data/cohort.csv")
    a = p.parse_args()

    df, causal = simulate(a.n, a.m, a.prevalence, a.n_causal, a.effect,
                          a.freq_csv, a.seed)
    df.to_csv(a.out, index=False)
    print(f"Saved {a.out}: {len(df)} individuals, {a.m} variants, "
          f"{int(df['case'].sum())} cases ({df['case'].mean():.1%})")
    print("Causal variants:", ", ".join(causal))
