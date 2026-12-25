# Validation report

## Acceptance gates

| Gate | Status | Basis |
|---|---|---|
| G01 Observations traceable to ancient sources | Met, with exceptions | All testimony about Marcion and the evidence for 24 of the 28 comparison people were read in the original wording. Terentianus, Tiberianus and Abercius rest on catalogue descriptions, and Lucian on a modern quotation. Inscription counts come from modern catalogues, partly through search extracts. |
| G02 Original Greek and Latin preserved | Partly met | Three comparison people and six of 31 geographic records (G08, G09, G11, G13, G22, G23) have a description or inventory number instead of wording. The TPSulp 78 line is cut off at its start. |
| G03 No fabricated individuals | Met | Every person has a source. Two are anonymous in their sources. |
| G04 Models independently derived | Met | `mathematics/`. |
| G05 Implementations executed and tested | Met | 42 tests run, 0 failed. |
| G06 Convergence and calibration evaluated | Met | See below. One sensitivity run diverged. |
| G07 Dependencies modelled | Met | Model D, and double-counting tests in `results/sensitivity_summary.csv`. |
| G08 Missingness and preservation bias evaluated | Met | Model E and the documentation-slope grid. |
| G09 Competing hypotheses tested | Met for H01–H05 | H06 has no evidence and is not estimated. |
| G10 Estimates carry uncertainty | Met | `results/probability_report.csv`. |
| G11 Non-identifiable quantities documented | Met | `mathematics/identifiability.md`. |
| G12 Complete runnable archive | Met, with one caveat | Every step was executed, but in stages and not in one unbroken run of `run_all.py`. Two fits were repeated and reproduced exactly. |

## Convergence of the main fits

| Model | Worst R-hat | Lowest bulk ESS | Lowest tail ESS | Divergences |
|---|---|---|---|---|
| C. Hierarchical | 1.026 | 15,291 | 11,647 | 0 |
| C. Hierarchical, interval likelihood | 1.002 | 2,809 | 1,824 | 0 |
| B. Logistic (8 people) | 1.001 | 12,148 | 7,286 | 0 |
| E. Observation model (primary) | 1.021 | 17,549 | 18,250 | 0 |
| E. Observation model, interval likelihood | 1.002 | 2,064 | 1,714 | 0 |
| C. Ordinal | 1.021 | 26,330 | 20,064 | 0 |
| C. Ordinal, interval likelihood | 1.002 | 2,970 | 1,539 | 0 |

Fixed-weight fits run two chains on each of 30 to 40 completed data sets. R-hat is the worst of several hundred short-block values, so it runs higher than in the single long fits. The effective sample sizes are totals over blocks. The reported primary estimate comes from a larger run of 150 completions with a Monte Carlo error of 0.0036 on P(L2+).

## Simulation-based calibration

Three models were each fitted to 200 data sets simulated from their priors. Ranks of the true values were tested for uniformity on 22 quantities. The smallest unadjusted p-value was 0.091, and no Holm-adjusted value fell below 0.05. Coverage of the 90% intervals ranged from 87.0% to 92.0%.

This shows that the code fits the stated models correctly. It says nothing about whether the historical assumptions are right.

## Posterior predictive checks, primary model

| Statistic | Observed | Replicated mean | 95% range | Predictive p |
|---|---|---|---|---|
| People with evidence | 16.0 | 15.7 | 9–22 | 0.47 |
| Prominent people with evidence | 9.0 | 9.7 | 4–15 | 0.60 |
| Authors with evidence | 7.0 | 8.0 | 3–13 | 0.65 |
| People with evidence at L2 or above | 10.8 | 10.3 | 4–17 | 0.44 |

## Independent numerical check

| Prior | Importance sampling, P(L2+) | Sampler, P(L2+) | Smallest effective sample |
|---|---|---|---|
| neutral | 0.718 ± 0.034 | 0.734 ± 0.004 | 80 |
| sceptical | 0.724 ± 0.022 | 0.710 ± 0.008 | 27 |

The two methods agree, but the effective samples are small, so this is a weak check.

## Known numerical problem

The sceptical-prior sensitivity run had 69 divergent transitions in 3,840 draws, even with a stricter setting. The cause is an unbounded prior density when a level's Dirichlet weight is below 1. Importance sampling gives a similar answer. Treat that row with caution.

## Reproducibility

All random streams derive from seed 20261224. Checksums and package versions are in `evidence/environment_manifest.json`.
