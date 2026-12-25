# What the evidence can and cannot identify

## The share of proficient people is not identified

Let p = P(Y = 1), r₁ = P(D = 1 | Y = 1) and r₀ = P(D = 1 | Y = 0). Only documented people are seen, so the data reveal

- A = P(D = 1, Y = 1) = p r₁
- B = P(D = 1, Y = 0) = (1 − p) r₀

Take any p with A ≤ p ≤ 1 − B and set r₁ = A/p and r₀ = B/(1 − p). Both lie in [0, 1] and reproduce A and B exactly. Every such p therefore fits the data equally well, and more data of the same kind cannot choose between them.

In this comparison group A = 6/28 and B = 2/28, so the limits are 6/28 = 0.21 and 26/28 = 0.93.

## One extra assumption identifies it

Let ρ = r₁/r₀. Then

p/(1 − p) = (A/B)/ρ = 3/ρ.

| How much likelier documentation is for proficient people (ρ) | Share at L2 or above |
|---|---|
| 1/3 | 0.90 |
| 1 | 0.75 |
| 3 | 0.50 |
| 8 | 0.27 |

There is no data on ρ. The observation model puts a prior on it through the documentation slope. Fitting moves the slope from mean 0 and standard deviation 1 to −0.15 and 0.85. That small shift comes from the assumed logistic shape and the priors, because no direct observation bears on the slope.

## Marcion needs a further assumption

The limits above describe the comparison group. Applying them to Marcion assumes he resembles that group once his circumstances are allowed for. If the comparison share, the likelihood ratios, their dependence and the documentation ratio all vary over their stated ranges, the limits for P(L_M ≥ 2) are 0.003 and 1.000.

`results/bound_width_contributions.csv` divides that width between the assumptions using Shapley values. The largest part, 34%, comes from the comparison share. The documentation ratio adds 16%.

## Levels above L2

Level 3 lies inside 14 of the 16 informative ranges, and Level 2 inside 12. An interval likelihood is therefore largest when nearly all the mass sits on Level 3, whatever the true levels were. The rise in P(L ≥ 3) from 0.61 under fixed weights to 0.67 under the interval likelihood is caused by this overlap and not by evidence that people read Latin literature.

P(L_M ≥ 3) and P(L_M = 4) are reported because the assignment asks for them. They should be read as consequences of the prior and the coding.

## Predictors

Held-out scores show no measurable gain from any predictor set over a model with none. The data reduce the prior variance of the five coefficients by 21% to 34%, and every 95% interval still includes zero (`results/parameter_learning.csv`).
