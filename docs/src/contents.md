# Contents

After `using BayesianWorkflowDHMCPlutoSupport`:

* **Everything BayesianWorkflow.jl exports**: the datasets (`bw_datadir`), summaries
  (`model_summary`, `post_summary`, `hpdi`, `spin`, …), PSIS-LOO and model comparison,
  convergence diagnostics, SBC ranks and bands, `compare_posteriors`, the Stan-style log
  densities (`binomial_logit_lpmf`, `bernoulli_logit_sum`, `normal_interval_lpdf`, …), the
  transforms and quadrature rules (`sum_to_zero`, `gauss_hermite`, the HSGP basis `PHI`),
  and, with Makie or CairoMakie loaded, the plots. Its
  [documentation](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflow.jl/dev/functions/) lists them.
* **DynamicHMC.jl, TransformVariables.jl, LogDensityProblems.jl and
  TransformedLogDensities.jl**, re-exported.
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
  | `pointwise_loglik(f, r)`, `pointwise_loglik(f, q; draws, rng)` | draws × observations log likelihood, of a NUTS result `r` or of draws from a quadratic approximation `q`, for `psisloo`, `waic` | `log_lik` in `generated quantities` |
  | `OrderedVector(n)` | TransformVariables transformation to an increasing vector | Stan's `ordered[n]` |
  | `compare_with_stan(name, prog, data, post; method, params, kwargs...)` | (needs `using CmdStan`) compiles and runs the Stan program, compares with `post` (`compare_posteriors` with `labels = ("dhmc", "stan")`); also returns the elapsed times (`dhmc_s`, `stan_s`, `stan_chains_s`, `stan_compile_s`) and the Stan chains left out because they stopped early (`dropped_chains`) | |
  | `dhmc_elapsed(r)`, `dhmc_elapsed(post)` | elapsed time of a DynamicHMC run (kept as metadata of `posterior_df(r)`) | |

* Helpers that several translated notebooks share:

  | Function | Does | Stan / CmdStan counterpart |
  |---|---|---|
  | `post_means(post, t)` | the posterior means in the shape of transformation `t` (e.g. as `init`) | |
  | `diagnostics(r, vars)`, `divergences(r)`, `divergent_draws(r)` | R̂, bulk and tail ESS, divergences and maximum tree depth hits; the number of divergent transitions; which draws diverged | CmdStan's diagnostics |
  | `stan_init(rng, t; fixed...)`, `dhmc_sample_inits(model, t, inits)`, `dhmc_sample_stan_inits(model, t; radius)` | Stan's default initial values; one chain per initial value; chains from Stan's random inits, redrawn while the density is zero, failed chains reported | `init` |
  | `lp_draws(r, model)` | the log density of each draw | `lp__` |
  | `ManualGradient(ℓ, f)`, `manual_logdensity_and_gradient`, `dhmc_sample_gradient(∇ℓ, t)` | a hand-written gradient, for `dhmc_sample(...; ad = :manual)` or sampling a LogDensityProblems object directly | |
  | `optim_runs(model, t; starts)`, `optim_init(model, t)` | L-BFGS from Stan's random inits: all runs, or the best end point | `optimize`, Pathfinder for inits |
  | `dhmc_laplace(model, t)`, `laplace_pareto_k(model, t, θ̂)` | a Laplace approximation on the unconstrained scale; its Pareto k as importance sampling proposal | `laplace` |
  | `advi(model, t; family)`, `pathfinder(model, t; init)` | mean-field or full-rank ADVI; single-path Pathfinder | `variational`, `pathfinder` |
  | `unconstrained_logdensity(model, t)`, `draws_df(t, X)` | the log density on the unconstrained scale (with the log Jacobian); unconstrained draws as a DataFrame | |
  | `dhmc_sbc_run(model, t, generate, S; vars)` | simulation-based calibration checking with DynamicHMC.jl | `sbc_run` (BayesianWorkflowCmdStanPlutoSupport) |
  | `draws_nt(r)` | the draws as NamedTuples of the parameters | |

Up to v0.1.0 this package carried its own copies of the datasets and the shared
functions. `PI`, `lin`, `logprob`, `estimparam`, `meanlowerupper`, `scale!`,
`summary_value`, `compare_models`, `categorical_logit_lpmf`, `ordered_logistic_lpmf`,
`softmax`, `pairplot`, `plot_model_coef` and `getellipsepoints`, which no notebook used,
are gone. `compare_posteriors` and `compare_transformed` now need `labels`, e.g.
`labels = ("dhmc", "stan")`.

The DynamicHMC.jl helpers come from
[RegressionAndOtherStoriesDHMCPlutoSupport.jl](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesDHMCPlutoSupport.jl).
