module CmdStanExt

# The part of BayesianWorkflowDHMCPlutoSupport that needs CmdStan.jl, loaded
# with `using CmdStan` (in the notebooks: when `compare_stan` is true). The
# methods for CmdStan.jl results (`posterior_df`, `fit_summary`, `draws_matrix`,
# `incomplete_chains`, …) come from BayesianWorkflow.jl's own CmdStan extension.

using BayesianWorkflowDHMCPlutoSupport
using BayesianWorkflowDHMCPlutoSupport: dhmc_elapsed
import BayesianWorkflowDHMCPlutoSupport: compare_with_stan
using BayesianWorkflowDHMCPlutoSupport.BayesianWorkflow: incomplete_chains
using BayesianWorkflowDHMCPlutoSupport.DataFrames
using CmdStan

function compare_with_stan(name::AbstractString, prog::AbstractString, data, post::DataFrame;
        method = Sample(), params = Symbol.(names(post)), kwargs...)
    stan_name = replace(name, r"[^A-Za-z0-9_]" => "_") * "s"
    compile_s = @elapsed sm = StanModel(stan_name, prog)
    stan_s = @elapsed fit = stan(sm, method; data, kwargs...)
    comparison = insertcols!(compare_posteriors(post, posterior_df(fit), params;
        labels = ("dhmc", "stan")), 1, :model => name)
    dropped_chains = incomplete_chains(fit)
    chains_s = sum(t -> get(t, "Total", get(t, "Warm-up", 0.0) + get(t, "Sampling", 0.0)),
        stan_metadata(fit).timing; init = 0.0)
    timing = (model = String(name), dhmc_s = dhmc_elapsed(post), stan_s = stan_s,
        stan_chains_s = chains_s, stan_compile_s = compile_s)
    (; comparison, timing, fit, model = sm, dropped_chains)
end

end # module
