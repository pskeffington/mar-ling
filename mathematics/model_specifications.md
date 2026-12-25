# Model specifications

## Quantities

Each person *i* has a latent Latin level L_i in {0, 1, 2, 3, 4}. The evidence about a person is a range [a_i, b_i] of levels it allows. A person with no evidence has the range [0, 4]. Marcion is not in the comparison group. He is the prediction target.

Y_i = 1 when L_i ≥ 2.

## Model A. Evidence aggregation

Posterior odds = prior odds × (product of likelihood ratios)^λ.

| Evidence group | Likelihood ratio comes from |
|---|---|
| Roman colonial exposure | Odds ratio of Latin-bearing private inscriptions, Sinope against Ephesus, raised to a transfer exponent κ ~ Uniform(0, 1). Set to 1 when the draw says he was not exposed. |
| Shipping, authorship, Rome residence, Roman post | Shares of the 16 documented people with the feature, above and below L2. |
| Silence about his Latin | Log-uniform between 0.5 and 1.1. This is an assumption. |

For the second row, Y_i is drawn from its range in each Monte Carlo draw, then the two shares are drawn from Beta(count + 0.5, count + 0.5). One million draws are used.

## Model B. Logistic regression

Y_i ~ Bernoulli(p_i), logit(p_i) = α + X_i β, with α ~ Normal(0, 1.5) and β_j ~ Normal(0, 1). Only the 8 people who can be placed above or below L2 enter.

## Model C. Ordinal regression

P(L_i ≤ k) = logit⁻¹(τ_k − η_i).

- Non-hierarchical version: η_i = X_i β with five predictors.
- Hierarchical version: η_i = X_i β + u_region + v_occupation, with three predictors and group standard deviations ~ HalfNormal(0.5).

The cut-points have an induced Dirichlet prior with concentration 5. Its mean is the prior distribution of levels at η = 0. The neutral prior is (0.25, 0.25, 1/6, 1/6, 1/6), which puts half its mass at L2 or above.

## Model D. Dependency network

Seven binary nodes: colonial exposure, shipping, wealth, travel, education, Rome residence and L ≥ 2. The figure `dependency_graph.png` shows the arrows. All node probabilities have Beta priors. The Latin node is logistic in its four parents, with effects ~ Normal(0.5, 0.6). The prior therefore leans towards each exposure helping. The 8 classified people enter through importance weights.

## Model E. Observation model (primary)

Model C, non-hierarchical, plus

P(D_i = 1 | L_i = k) = logit⁻¹(a₀ + a₁(k − 2) + a₂ · prominence_i),

where D_i = 1 means that some evidence about the person's Latin survives. Priors: a₀ ~ Normal(0, 1.5), a₁ ~ Normal(0, 1), a₂ ~ Normal(0, 1). Marcion is treated as a prominent person with D = 0.

a₁ is called the documentation slope. exp(a₁) is the factor by which one step up in level multiplies the odds that evidence survives.

## Model F. Partial identification

Limits are found without a prior, by letting the unknown quantities range freely. See `identifiability.md`.

## Two treatments of the ranges

| Treatment | Rule |
|---|---|
| Fixed weights (used for the primary results) | A level is drawn from each range with weights proportional to the prior, and the model is fitted to each completed data set. Results are averaged over 150 stratified completions. |
| Interval likelihood | The likelihood of a range is the sum of the level probabilities inside it. |

The second treatment assumes the width of a range is unrelated to the level inside it. That is hard to defend here. See `identifiability.md`.

## Predictors used

The assignment lists twelve predictors. With 8 classified people, five are used: colonial exposure, shipping or trade, authorship or teaching, Rome residence, and a Roman post. The rest are recorded in the data but not fitted.

## Sampler

No-U-Turn sampler written for this archive, with dual averaging and a diagonal mass matrix. PyMC and Stan were not available. The sampler is tested against a known Gaussian, against grid integration, by simulation-based calibration, and by importance sampling from the prior.
