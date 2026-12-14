"""
    BayesianWorkflowDHMCPlutoSupport

Support functions and datasets for the BayesianWorkflowDHMCPluto notebooks
(Bayesian Workflow, with the models of the BayesianWorkflowCmdStanPluto
notebooks translated to DynamicHMC.jl).

The datasets are those of BayesianWorkflowCmdStanPlutoSupport (`bw_datadir`).
The package is modelled on RegressionAndOtherStoriesDHMCPlutoSupport, so the
notebooks only need this one package. It re-exports DynamicHMC.jl,
TransformVariables.jl and the LogDensityProblems packages a translated model needs,
and adds `dhmc_sample`, `posterior_df`, `dhmc_summary`, `tree_summary`,
`pointwise_loglik`, `dhmc_quap` (the quadratic approximation, as rstanarm's
`algorithm = "optimizing"`) and Stan-style log probability functions
(`binomial_logit_lpmf`, …) on top of them.

It also has the sampler-independent tools of the book: convergence diagnostics
(`rhat`, `ess_bulk`, `ess_tail`, `mcse_mean`, … on an iterations × chains matrix,
`draws_matrix`), PSIS-LOO, LOO-PIT and model comparison (`psisloo`, `loo_pit`,
`loo_compare`, `stacking_weights`, `pit_ecdf_band`) and simulation-based
calibration checking (`sbc_rank`, `sbc_gamma`, `sbc_ecdf_band`), and the shared
notebook code (`notebook_layout`). Functions that need other packages live in
package extensions and become available once that package is loaded: running
the Stan version of a model next to its translation (`compare_with_stan`,
`fit_summary`, `stanc_warnings`, and `posterior_df`, `distr`, `draws_matrix` and
`loglik` of CmdStan.jl results) needs `using CmdStan`; plotting (including
`sbc_plot`) needs Makie or CairoMakie.
"""
module BayesianWorkflowDHMCPlutoSupport

using Reexport

@reexport using CSV, DataFrames, Distributions
@reexport using StatsBase, Statistics, Random, LinearAlgebra
@reexport using NamedArrays, KernelDensity, LaTeXStrings
@reexport using DynamicHMC, LogDensityProblems, TransformVariables, TransformedLogDensities

using PSIS: PSIS
using StatsFuns: logistic, logsumexp, log1pexp, softmax, logaddexp, log1mexp
using SpecialFunctions: loggamma, logabsbinomial
using LogDensityProblemsAD: ADgradient
using MCMCDiagnosticTools: ess_rhat
import ForwardDiff
import ReverseDiff
import Optim
using CategoricalArrays: CategoricalArrays
using DocStringExtensions: SIGNATURES

"""
Default figure size used by the plotting functions and the notebooks.
"""
default_figure_resolution = (1100, 600)

"""
    bw_datadir(parts...)

Path to a dataset shipped with BayesianWorkflowDHMCPlutoSupport.

### Example
```julia
df = CSV.read(bw_datadir("mydata.csv"), DataFrame)
```
"""
bw_datadir(parts...) = normpath(joinpath(@__DIR__, "..", "data", parts...))

# General helpers
include("general/hpdi.jl")
include("general/PI.jl")
include("general/link.jl")
include("general/lin.jl")
include("general/estimparam.jl")
include("general/meanlowerupper.jl")
include("general/simulate.jl")
include("general/logprob.jl")
include("general/model_summary.jl")
include("general/scale.jl")

# Model checking and comparison: lppd, PSIS-LOO, LOO-PIT, WAIC, loo_compare and stacking
include("comparison/lppd.jl")
include("comparison/psis.jl")
include("comparison/pit.jl")
include("comparison/loo_compare.jl")
include("comparison/sample_dataframe.jl")

# Convergence diagnostics, ESS and MCSE (posterior package), and SBC
include("diagnostics/posterior.jl")
include("diagnostics/sbc.jl")

# Shared notebook code
include("general/summary_value.jl")
include("comparison/compare_models.jl")
include("notebook/layout.jl")

# Translated models: sampling with DynamicHMC.jl and its results
include("dhmc/sampling.jl")
include("dhmc/results.jl")
include("dhmc/compare.jl")
include("dhmc/lpmf.jl")
include("dhmc/ordered.jl")
include("dhmc/quap.jl")
include("dhmc/regression.jl")

# Internal utilities for the plotting extensions
include("utilities/bin_vector.jl")
include("utilities/rank_vector.jl")

# Function stubs and types filled in by the package extensions
include("plotting/stubs.jl")
include("stan/stubs.jl")

function __init__()
    Base.Experimental.register_error_hint(cmdstan_error_hint, MethodError)
end

export
    default_figure_resolution,
    bw_datadir,
    logistic,
    logsumexp,
    log1pexp,
    softmax,
    logaddexp,
    log1mexp,
    posterior_df,
    fit_summary,
    stanc_warnings,
    summary_value,
    distr,
    notebook_layout,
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
    compare_posteriors,
    compare_with_stan,
    dhmc_elapsed,
    pointwise_loglik,
    binomial_logit_lpmf,
    poisson_log_lpmf,
    categorical_logit_lpmf,
    neg_binomial_2_log_lpmf,
    ordered_logistic_lpmf,
    OrderedVector

end # module
