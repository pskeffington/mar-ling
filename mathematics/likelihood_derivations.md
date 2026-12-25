# Likelihood derivations

## Ordinal likelihood

With F(x) = 1/(1 + e^(−x)), c_k = τ_k and c_(−1) = −∞, c_4 = ∞:

p_ik = P(L_i = k) = F(c_k − η_i) − F(c_(k−1) − η_i).

For a range [a_i, b_i]: S_i = Σ_(k=a_i..b_i) p_ik. For a completed level, a_i = b_i. For a person with no evidence, S_i = 1, so that person adds nothing unless documentation is modelled.

## Observation likelihood

Let π_ik = P(D_i = 1 | L_i = k).

- Documented person: S_i = Σ_(k=a_i..b_i) p_ik π_ik.
- Undocumented person: S_i = Σ_k p_ik (1 − π_ik).

Undocumented people now carry information, but only through π.

## Gradient

Let f_ik = F(c_k − η_i)(1 − F(c_k − η_i)), let w_ik be the weight on p_ik in S_i, and r_ik = w_ik / S_i. Then

- ∂ log S_i / ∂c_k = f_ik (r_ik − r_i,k+1)
- ∂ log S_i / ∂η_i = −Σ_k f_ik (r_ik − r_i,k+1)

The code uses these with the chain rule for ordered cut-points. The unit tests compare them with finite differences.

## Induced Dirichlet prior

Let q_k = F(c_k) − F(c_(k−1)) be the level probabilities at η = 0. If q ~ Dirichlet(α), then

log prior(c) = Σ_k (α_k − 1) log q_k + Σ_k log f(c_k) + constant,

because the Jacobian of q with respect to c is triangular with diagonal f(c_k). If some α_k < 1 the density is unbounded near q_k = 0. This happens under the sceptical prior, where α_4 = 0.15, and it explains the divergent transitions in that run.

## Marcion's predictive distribution

For parameter draw θ and covariate draw x:

P(L_M = k | D_M = 0, x, θ) = p_k(x, θ)(1 − π_k(θ)) / Σ_j p_j(x, θ)(1 − π_j(θ)).

Covariates are redrawn for every θ from the probabilities in `data/marcion_predictors.json`. The reported estimate is the mean over draws. The 95% interval describes uncertainty about the probability itself.

## Likelihood ratios in the network

For evidence set E with all members present,

LR(E) = P(E | L ≥ 2) / P(E | L < 2),

found by summing over all 64 states of the six evidence nodes. Given the four parents of the Latin node, wealth and travel are independent of Latin, so LR(six) = LR(four). Multiplying six separate ratios therefore counts some evidence twice. The dependence exponent is

λ* = E[log LR(joint)] / E[Σ log LR(single)].

## Expected information gain

For *m* further people with known level who resemble Marcion, the gain about L_M is

H(E_θ p(θ)) − E_data[H(E_(θ|data) p(θ))],

estimated by simulating data from posterior draws and reweighting. For a direct statement with reliability *r* about whether L ≥ 2, Bayes' rule gives the two updated probabilities in closed form.
