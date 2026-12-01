"""Build data/kova_af.csv (column "af") from a KOVA allele-frequency download.

Usage:
    python src/build_kova_freqs.py --in KOVA_download.tsv --m 40 --seed 7

Picks m random common variants (MAF between --min-maf and 0.5) so the cohort
has realistic frequencies. Auto-detects the frequency column (a header
containing "AF", "freq" or "frequency"); override with --col.
Variants are sampled at random (fixed seed), not chosen for any trait.
"""
import argparse
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--col", default=None)
    p.add_argument("--m", type=int, default=40)
    p.add_argument("--min-maf", type=float, default=0.05)
    p.add_argument("--an-col", default=None, help="allele-number column, e.g. kova_AN")
    p.add_argument("--min-an", type=int, default=3000,
                   help="drop variants called in fewer than this many alleles (low coverage)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="data/kova_af.csv")
    a = p.parse_args()

    sep = "\t" if a.inp.endswith((".tsv", ".txt", ".tsv.gz", ".txt.gz")) else ","
    df = pd.read_csv(a.inp, sep=sep, comment="#", low_memory=False)
    col = a.col
    if col is None:
        cands = [c for c in df.columns if any(k in c.lower() for k in ("_af", "af_", "freq", "allele_f")) or c.lower() == "af"]
        if not cands:
            raise SystemExit(f"No frequency column found. Columns: {list(df.columns)}. Use --col.")
        col = cands[0]
        print("Using column:", col)
    an_col = a.an_col or next((c for c in df.columns if c.lower() == col.lower().replace("af", "an")), None)
    if an_col:
        df = df[pd.to_numeric(df[an_col], errors="coerce") >= a.min_an]
        print(f"Using {an_col} >= {a.min_an}: {len(df)} variants kept")
    af = pd.to_numeric(df[col], errors="coerce").dropna()
    maf = af.where(af <= 0.5, 1 - af)
    pool = af[(maf >= a.min_maf)]
    if len(pool) < a.m:
        raise SystemExit(f"Only {len(pool)} variants pass MAF >= {a.min_maf}")
    # Fold to minor-allele frequency: the simulator codes the minor allele (cap 0.5).
    pool = pool.where(pool <= 0.5, 1 - pool)
    out = pool.sample(a.m, random_state=a.seed).reset_index(drop=True).rename("af").to_frame()
    out.to_csv(a.out, index=False)
    print(f"Wrote {a.out}: {len(out)} variants, af range {out.af.min():.3f}-{out.af.max():.3f}")


if __name__ == "__main__":
    main()
