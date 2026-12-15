# BayesianWorkflowDHMCPlutoSupport.jl

[![CI](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl/actions/workflows/CI.yml)

> **Status:** not yet registered. It supports all 110 BayesianWorkflowDHMCPluto notebooks.

Support functions and datasets for the
BayesianWorkflowDHMCPluto.jl notebooks,
which work through *Bayesian Workflow* (Gelman, Vehtari et al.) with Pluto, using
[DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl) for the models. The models are
translations of the Stan models in
[BayesianWorkflowCmdStanPluto.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPluto.jl);
Stan (through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl) v7) remains available to
check a translation against the original: CmdStan.jl is a weak dependency, loaded only
when a notebook compares with Stan (`using CmdStan`).

The datasets are those of
[BayesianWorkflowCmdStanPlutoSupport.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPlutoSupport.jl)
(see `data/README.md` for their sources). The package is modelled on
[RegressionAndOtherStoriesDHMCPlutoSupport.jl](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesDHMCPlutoSupport.jl)
(the DynamicHMC.jl helpers), with the sampler-independent diagnostics, LOO and SBC
functions of BayesianWorkflowCmdStanPlutoSupport.jl added.
Collecting only what the notebooks use in one package keeps their dependency tree small.

The overview of all Bayesian Workflow projects is in [BayesianWorkflow.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflow.jl).

## Installation

The package is not registered yet. The BayesianWorkflowDHMCPluto notebooks use a
clone in `~/.julia/dev` next to that project, which finds it there through `[sources]`:

```
$ cd ~/.julia/dev
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl.git BayesianWorkflowDHMCPlutoSupport
```

This package needs Julia 1.11 or later. Running the Stan version of a model also needs
CmdStan.jl in the active environment, `using CmdStan`, and a CmdStan installation (≥ 2.40);
see the CmdStan.jl README. The DynamicHMC.jl models need neither.

## Contents

Always available after `using BayesianWorkflowDHMCPlutoSupport`:

* Data: `bw_datadir` (`bw_datadir("bioassay", "bioassay.csv")` is `data/bioassay/bioassay.csv`).
* Summaries and intervals: `model_summary`, `hpdi`, `PI`, `estimparam`, `meanlowerupper`.
* Posterior helpers: `link`, `lin`, `simulate`, `logprob`, `lppd`, `scale!` / `scale_df_cols!`.
* Model checking and comparison: `psisloo`, `pk_qualify`, `waic`, `var2`, `psis_weights`, `loo_pit`,
  `importance_weights` (e.g. power-scaling a prior), `pit_ecdf_band`, `loo_compare` (with `p_better`),
  `stacking_weights` and `compare_models`.
* Convergence diagnostics as in the R `posterior` package, on an iterations × chains matrix
  (`draws_matrix(r, "b.1")` for a DynamicHMC result): `rhat`, `rhat_basic`, `rank_normalize`,
  `ess_bulk`, `ess_tail`, `ess_basic` / `ess_mean`, `ess_quantile`, `mcse_mean`, `mcse_quantile`,
  `draws_summary`.
* Simulation-based calibration checking: `sbc_rank`, `sbc_gamma`, `sbc_gamma_threshold`,
  `sbc_ecdf_band` (plotted with `sbc_plot`, see the Makie extension).
* `logistic` (from StatsFuns) and `default_figure_resolution`.
* Translated models, on top of DynamicHMC.jl:

  | Function | Does | Stan counterpart |
  |---|---|---|
  | `dhmc_sample(model, t; ndraws, nchains, rng, warmup_stages, init, ad)` | NUTS on a callable model with TransformVariables.jl transformation `t`, several chains; `ad = :ReverseDiff` (compiled tape) for models with hundreds of parameters | `stan(m, Sample(); data, init)` |
  | `dhmc_quap(model, t; init)` | quadratic approximation: posterior mode and covariance; `distr(q)`, `posterior_df(q; draws)`, `quap_summary(q)` | `stan_glm(..., algorithm = "optimizing")`, CmdStan's `laplace` |
  | `Regression(y, (b1 = x1, …), a_sd, b_sd)`, `transformation(m)` | a Gaussian linear regression model and its transformation; the priors can also be given as `Normal` distributions | `stan_glm` with a Gaussian family |
  | `posterior_df(r)` | draws as a DataFrame with Stan-style column names (`mu`, `b.1`, `S.1.2`) | `posterior_df(fit)` |
  | `draws_array(r)` | draws × chains × parameter elements, e.g. for MCMCChains | |
  | `draws_matrix(r, name)` | iterations × chains of one parameter element, for `rhat`, `ess_bulk`, … | `draws_matrix(fit, name)` |
  | `dhmc_summary(r)` | mean, sd, bulk ESS and R̂ per parameter element | `fit_summary(fit)` |
  | `dhmc_summary(post)` | the same for a table of draws, including columns computed from them | |
  | `tree_summary(r)` | acceptance rate, tree depth, divergences | CmdStan's diagnostics |
  | `pointwise_loglik(f, r)`, `pointwise_loglik(f, q; draws, rng)` | draws × observations log likelihood, of a NUTS result `r` or of draws from a quadratic approximation `q`, for `compare_models`, `psisloo`, `waic` | `log_lik` in `generated quantities` |
  | `binomial_logit_lpmf`, `poisson_log_lpmf`, `categorical_logit_lpmf`, `neg_binomial_2_log_lpmf`, `ordered_logistic_lpmf` | numerically stable log probabilities on the scale of the linear predictor | the Stan functions of the same name |
  | `OrderedVector(n)` | TransformVariables transformation to an increasing vector | Stan's `ordered[n]` |
  | `compare_posteriors(post, post_stan)` | means and sds of two posteriors side by side | |
  | `compare_with_stan(name, prog, data, post; method, params, kwargs...)` | (needs `using CmdStan`) compiles and runs the Stan program, compares with `post`; also returns the elapsed times (`dhmc_s`, `stan_s`, `stan_chains_s`, `stan_compile_s`) | |
  | `dhmc_elapsed(r)`, `dhmc_elapsed(post)` | elapsed time of a DynamicHMC run (kept as metadata of `posterior_df(r)`) | |

  Also exported: `logsumexp`, `log1pexp` and `softmax` (from StatsFuns).

* Helpers that several translated notebooks share:

  | Function | Does | Stan / CmdStan counterpart |
  |---|---|---|
  | `post_summary(post, pars)`, `post_means(post, t)` | mean, sd, 5/50/95% quantiles of the draws of `pars`; the posterior means in the shape of transformation `t` (e.g. as `init`) | `fit_summary(fit, pars)` |
  | `diagnostics(r, vars)`, `divergences(r)`, `divergent_draws(r)` | R̂, bulk and tail ESS, divergences and maximum tree depth hits; the number of divergent transitions; which draws diverged | CmdStan's diagnostics |
  | `stan_init(rng, t; fixed...)`, `dhmc_sample_inits(model, t, inits)`, `dhmc_sample_stan_inits(model, t; radius)` | Stan's default initial values; one chain per initial value; chains from Stan's random inits, redrawn while the density is zero, failed chains reported | `init` |
  | `lp_draws(r, model)` | the log density of each draw | `lp__` |
  | `ManualGradient(ℓ, f)`, `manual_logdensity_and_gradient`, `dhmc_sample_gradient(∇ℓ, t)` | a hand-written gradient, for `dhmc_sample(...; ad = :manual)` or sampling a LogDensityProblems object directly | |
  | `optim_runs(model, t; starts)`, `optim_init(model, t)` | L-BFGS from Stan's random inits: all runs, or the best end point | `optimize`, Pathfinder for inits |
  | `dhmc_laplace(model, t)`, `laplace_pareto_k(model, t, θ̂)` | a Laplace approximation on the unconstrained scale; its Pareto k as importance sampling proposal | `laplace` |
  | `advi(model, t; family)`, `pathfinder(model, t; init)` | mean-field or full-rank ADVI; single-path Pathfinder | `variational`, `pathfinder` |
  | `unconstrained_logdensity(model, t)`, `draws_df(t, X)` | the log density on the unconstrained scale (with the log Jacobian); unconstrained draws as a DataFrame | |
  | `dhmc_sbc_run(model, t, generate, S; vars)` | simulation-based calibration checking with DynamicHMC.jl | `sbc_run` (BayesianWorkflowCmdStanPlutoSupport) |
  | `add_affine!(post, name, raw, n; offset, multiplier)` | adds `x = offset + multiplier * x_raw` to the draws | `vector<offset, multiplier>` |
  | `sum_to_zero(x)`, `sum_to_zero_adjoint(g)` | the sum-to-zero transform (Helmert basis, O(K)) and its adjoint for gradients | `sum_to_zero_vector` |
  | `gauss_hermite(n)`, `gauss_legendre(n)` | quadrature rules, in place of `integrate_1d` | `integrate_1d` |
  | `bernoulli_logit_sum`, `bernoulli_log_sum`, `guessing_lpmf`, `normal_lpdf_sum`, `student_t_lpdf` | log densities of Stan statements (the last two without constant terms, as `~`) | the Stan functions |
  | `compare_transformed(res, post, g)` | (needs `using CmdStan`) compares `g` of the draws with Stan's, for parameters without a mean | |
  | `draws_nt(r)` | the draws as NamedTuples of the parameters | |
  | `spin(x; lower, upper, conf)` | the shortest posterior interval | `SHORTH::spin` |
  | `pit_discrete(yrep, y, W)`, `pav(y)` | randomized (LOO-)PIT values of discrete data; isotonic regression for reliability diagrams | |
  | `normal_interval_lpdf(lo, hi, mu, sigma)` | log probability of an interval (censored observation), computed in the accurate tail | `log_diff_exp(normal_lcdf(...), normal_lcdf(...))` |
  | `PHI`, `PHI_periodic`, `diagSPD_EQ` | basis functions and spectral density of the Hilbert space approximate GP | the functions of the birthday case study |

* Shared notebook code:

  | Function | Does | Replaces (StanSample.jl) |
  |---|---|---|
  | `summary_value(ms, :a, :mean)` | one statistic for one parameter from a `fit_summary`/`model_summary` table | `ms[:a, :mean]` |
  | `notebook_layout(; left, right)` | the page-width `<style>` cell | the `html"<style>…"` cell |

* With CmdStan.jl loaded (`using CmdStan`, the CmdStan extension):

  | Function | Does | Replaces (StanSample.jl) |
  |---|---|---|
  | `posterior_df(fit)` | draws as a DataFrame, one column per variable element, no `chain`/`draw`/`__` columns | `read_samples(m, :dataframe)` |
  | `posterior_df(q)` | the draws of a `quap` result | `sample(qm)` |
  | `fit_summary(fit, [:a, :b])` | `stansummary` rows for those variables (`:b` selects `b[1]`, `b[2]`, …) | `describe(m, [:a, :b])` |
  | `distr(q)` | `Normal` (one parameter) or `MvNormal` from a `quap` result | `qm.distr` |
  | `loglik(fit)` | the pointwise log likelihood from the `log_lik` columns, for `compare_models` | |
  | `draws_matrix(fit, name)` | iterations × chains of one variable element | |
  | `stanc_warnings(prog)` | stanc's (pedantic) warnings for a Stan program | cmdstanr's `pedantic = TRUE` |

  Without CmdStan.jl, calling `compare_with_stan`, `fit_summary` or `stanc_warnings` gives a `MethodError`
  that says to load it.

* Re-exported: DynamicHMC.jl, TransformVariables.jl, LogDensityProblems.jl,
  TransformedLogDensities.jl, CSV, DataFrames, Distributions, StatsBase, Statistics, Random, LinearAlgebra,
  NamedArrays, KernelDensity and LaTeXStrings.

Through package extensions, once the other packages are loaded:

| Load | Adds |
|---|---|
| Makie (or CairoMakie) | `trankplot`, `plot_chains`, `pairplot`, `plot_model_coef`, `getellipsepoints`, `sbc_plot` (rank histograms and ECDF difference plots, Chapter 14), `pit_ecdf!` (PIT ECDF with a simultaneous band, optionally as difference), `rootogram!`, `reliability_diagram!` and `powerscale_dens` (power-scaling sensitivity, as priorsense) |
| Makie and CmdStan | `plot_model_coef([fit1, fit2], [:a, :b])` for a vector of `StanResult`s |

The causal-inference functions of the template (DAGs, CausalInference.jl and GraphViz.jl
extensions) are left out: the Bayesian Workflow notebooks do not use them. CmdStan.jl's
`sbc_run` (in BayesianWorkflowCmdStanPlutoSupport) is replaced by `dhmc_sbc_run`.

## Usage

A model is a callable struct holding the data, which returns the log density for a
NamedTuple of parameters; a TransformVariables.jl transformation takes the place of
Stan's constraints. The linear regression of the first pass through the workflow, on
simulated data:

```julia
using CairoMakie
using BayesianWorkflowDHMCPlutoSupport     # also loads DynamicHMC.jl

Random.seed!(1)
x = randn(100)
y = 1.0 .+ 0.5 .* x .+ 0.8 .* randn(100)

struct LinReg
    x::Vector{Float64}
    y::Vector{Float64}
end
(m::LinReg)(θ) = logpdf(Normal(0, 2), θ.a) + logpdf(Normal(0, 1), θ.b) +
    logpdf(Exponential(1), θ.sigma) +
    loglikelihood(MvNormal(θ.a .+ θ.b .* m.x, θ.sigma), m.y)

r = dhmc_sample(LinReg(x, y), as((a = asℝ, b = asℝ, sigma = asℝ₊)))
dhmc_summary(r)
rhat(draws_matrix(r, "b")), ess_tail(draws_matrix(r, "b"))

post = posterior_df(r)
trankplot(post, "b")
```

The same model with Stan, to check the translation:

```julia
using CmdStan

stan_linreg = "
data { int N; vector[N] x; vector[N] y; }
parameters { real a; real b; real<lower=0> sigma; }
model {
    a ~ normal(0, 2);
    b ~ normal(0, 1);
    sigma ~ exponential(1);
    y ~ normal(a + b * x, sigma);
}"

res = compare_with_stan("linreg", stan_linreg, (N = 100, x, y), post)
res.comparison
```

## Issues, comments and questions

Please file issues, comments and questions
[here](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl/issues).
Pull requests are also welcome.
