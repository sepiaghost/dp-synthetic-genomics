# Differentially Private Synthetic Genomic Data: Privacy vs. Utility for Rare Subgroups

**Question:** when genotype data is released as differentially private (DP) synthetic data,
how much do rare-disease subgroups lose in accuracy, and how much privacy protection do
they gain? Can an attacker poison the data before release?

![Main figure](results/main_figure.png)

## Key findings (simulated genotypes, KOVA allele frequencies; see Data and Limitations)
Setup: 5,000 people, 40 variants, 2% cases, 30 repetitions, 95% confidence intervals.

| Epsilon | AUC | Case recall (rare subgroup) |
|---|---|---|
| 0.5 | 0.66 | 0.00 |
| 1 | 0.71 | 0.01 |
| 4 | 0.82 | 0.33 |
| 8 | 0.87 | 0.55 |
| No privacy | 0.92 | 0.76 |

1. **Rare subgroups pay first.** Overall AUC degrades gradually, but case recall is zero at
   epsilon 0.5 and 1. The noise swamps the 2% case class. In 3/30 (eps 0.5) and 5/30
   (eps 1) runs the case class vanished from the synthetic data entirely.
2. **Reconstruction attack gains little.** A naive-Bayes attacker who knows half of
   a person's variants and sees only the synthetic release separates members from
   non-members by an AUC gap of 0.01 to 0.04 at every epsilon, about the same with and
   without privacy. The gap is small, though some intervals exclude zero, so this is
   a weak signal, not proof of safety.
3. **Poisoning survives privacy.** Adding 40 fake records (copies of cases with one
   non-disease variant set to 2) creates an apparent association of about 0.37 at
   epsilon 4, 0.41 at epsilon 8 and 0.40 with no privacy (0.29 at epsilon 1, with a wide
   interval). DP protects individuals, not the release's integrity. The simpler "mask"
   attack (copy cases, relabel as control) had no reliable effect.

## Pipeline
1. `src/simulate_cohort.py`: simulate genotypes (0/1/2, Hardy-Weinberg) with a rare-disease subgroup.
2. `src/dp_synth.py`: DP synthetic data via class-conditional noisy histograms (Laplace noise,
   L1 sensitivity m+1, add/remove-one neighbors), then clip, normalize and sample.
3. `src/evaluate_utility.py`: train on synthetic data, test on real held-out data; AUC and case recall.
   Accuracy is deliberately not reported (2% prevalence makes it misleading).
4. `src/reconstruction_attack.py`: infer case status from partial knowledge, members vs non-members.
   Runs where noise erased the case class are scored as chance and counted, not dropped.
5. `src/poisoning_attack.py`: inject fake records before synthesis; paired by noise seed.
6. `src/plot_results.py`: build `results/main_figure.png`.

## Run
```
pip install -r requirements.txt
python src/dp_synth.py
python src/evaluate_utility.py
python src/reconstruction_attack.py
python src/poisoning_attack.py
python src/plot_results.py
```

## Data
Genotypes are simulated (Hardy-Weinberg); no real person's genotype is used. Allele
frequencies come from KOVA v2 (GRCh38): `src/build_kova_freqs.py` read the first 20,000
variants of chr1 (positions 10,480 to 1,373,333), kept variants called in at least 3,000
alleles with minor allele frequency of at least 0.05, folded to the minor allele, and
sampled 40 at random (seed 7). Earlier placeholder-frequency results are in
`results_simulated_backup/`.
```
python src/build_kova_freqs.py --in kova_sample.tsv --col kova_AF
python src/simulate_cohort.py --freq-csv data/kova_af.csv --n 5000 --m 40 --prevalence 0.02 --seed 7
```
KOVA data is downloaded from kobic.re.kr/kova (not redistributed here); cite Lee et al.
2022, Exp Mol Med, and check KOVA's terms before publishing.

## Limitations
- Frequencies come from one 1.4 Mb stretch near the start of chr1, not genome-wide.
- Genotypes are simulated, so there are no real linkage patterns; variants are
  independent within a class in the synthesizer.
- Poisoning: label flipping of real cases and defenses are not yet tested.
- The attacker is a simple naive-Bayes inference, not a full membership-inference attack.
