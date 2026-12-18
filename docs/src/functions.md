```@meta
CurrentModule = BayesianWorkflowDHMCPlutoSupport
```

# Functions

The functions this package adds to
[BayesianWorkflow.jl](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflow.jl/dev/functions/), which it re-exports.

`draws_matrix` and, with `using CmdStan`, `compare_with_stan` also have methods for
this package's results; [their documentation](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflow.jl/dev/functions/) is in BayesianWorkflow.jl.

```@docs
BayesianWorkflowDHMCPlutoSupport
```

## Sampling

```@docs
dhmc_sample
DHMCResult
dhmc_sample_inits
dhmc_sample_stan_inits
stan_init
dhmc_elapsed
```

## Hand-written gradients

```@docs
ManualGradient
manual_logdensity_and_gradient
dhmc_sample_gradient
```

## Draws and summaries

```@docs
posterior_df
draws_array
draws_nt
draws_df
lp_draws
pointwise_loglik
dhmc_summary
post_means
```

## Sampler diagnostics

```@docs
tree_summary
diagnostics
divergences
divergent_draws
```

## Approximations

```@docs
dhmc_quap
DHMCQuap
distr
quap_summary
dhmc_laplace
laplace_pareto_k
advi
pathfinder
optim_runs
optim_init
unconstrained_logdensity
```

## Models and transformations

```@docs
Regression
transformation
OrderedVector
```

## Simulation-based calibration

```@docs
dhmc_sbc_run
```

