"""
    BayesianWorkflowDHMCPlutoSupport

Support functions for the BayesianWorkflowDHMCPluto notebooks (Bayesian
Workflow, with the models of the BayesianWorkflowCmdStanPluto notebooks
translated to DynamicHMC.jl).

It re-exports BayesianWorkflow.jl, the data and sampler-independent functions
shared by the three notebook projects (`bw_datadir`, `model_summary`,
PSIS-LOO, convergence diagnostics, SBC, the Stan-style log densities, the
plots, and the CmdStan.jl methods of `posterior_df`, `fit_summary`, …), so
the notebooks only need this one package. On top of that it re-exports
DynamicHMC.jl, TransformVariables.jl and the LogDensityProblems packages a
translated model needs, and adds `dhmc_sample`, `posterior_df` of its results,
`dhmc_summary`, `tree_summary`, `pointwise_loglik`, `dhmc_quap` (the quadratic
approximation, as rstanarm's `algorithm = "optimizing"`), the other
approximations (`dhmc_laplace`, `advi`, `pathfinder`) and `dhmc_sbc_run`.

`compare_with_stan`, which runs the Stan version of a model next to its
translation, needs `using CmdStan` (a package extension); plotting needs
Makie or CairoMakie.
"""
module BayesianWorkflowDHMCPlutoSupport

using Reexport

@reexport using BayesianWorkflow
@reexport using DynamicHMC, LogDensityProblems, TransformVariables, TransformedLogDensities

# The generic functions of BayesianWorkflow.jl this package adds methods to
import BayesianWorkflow: posterior_df, distr, pointwise_loglik, draws_matrix,
    divergences, divergent_draws, diagnostics, compare_with_stan

using LogDensityProblemsAD: ADgradient
using MCMCDiagnosticTools: ess_rhat
import ForwardDiff
import ReverseDiff
import Optim
using DocStringExtensions: SIGNATURES

# Translated models: sampling with DynamicHMC.jl and its results
include("dhmc/sampling.jl")
include("dhmc/results.jl")
include("dhmc/compare.jl")
include("dhmc/ordered.jl")
include("dhmc/quap.jl")
include("dhmc/regression.jl")
include("dhmc/summaries.jl")
include("dhmc/sampling_extra.jl")
include("dhmc/approximations.jl")
include("dhmc/sbc.jl")
include("dhmc/checks.jl")

export
    DHMCResult,
    dhmc_sample,
    draws_array,
    DHMCQuap,
    dhmc_quap,
    quap_summary,
    Regression,
    transformation,
    dhmc_summary,
    tree_summary,
    dhmc_elapsed,
    OrderedVector,
    post_means,
    lp_draws,
    stan_init,
    dhmc_sample_inits,
    dhmc_sample_stan_inits,
    dhmc_sample_gradient,
    ManualGradient,
    manual_logdensity_and_gradient,
    unconstrained_logdensity,
    draws_df,
    optim_runs,
    optim_init,
    dhmc_laplace,
    laplace_pareto_k,
    advi,
    pathfinder,
    dhmc_sbc_run,
    draws_nt

end # module
