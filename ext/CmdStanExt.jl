module CmdStanExt

# The parts of BayesianWorkflowDHMCPlutoSupport that need CmdStan.jl, loaded
# with `using CmdStan` (in the notebooks: when `compare_stan` is true).

using BayesianWorkflowDHMCPlutoSupport
using BayesianWorkflowDHMCPlutoSupport: estimparam, dhmc_elapsed
import BayesianWorkflowDHMCPlutoSupport: posterior_df, fit_summary, distr, loglik,
    plot_model_coef, compare_with_stan, stanc_warnings, draws_matrix
using BayesianWorkflowDHMCPlutoSupport.DataFrames
using BayesianWorkflowDHMCPlutoSupport.Distributions: Normal, MvNormal
using CmdStan

"""
    posterior_df(fit::StanResult) -> DataFrame
    posterior_df(q::QuapResult) -> DataFrame

The draws as a `DataFrame` with one column per program variable element
(`"mu"`, `"b.1"`, …), chains stacked: `DataFrame(fit)` without the `chain`,
`draw` and `__` columns. This is what v10's `read_samples(m, :dataframe)`
returned.

Chains with fewer draws than asked for (a chain that stopped early, or failed
in a run with `throw_on_error = false`) are left out, with a warning; with
complete chains this is `DataFrame(fit)` as it is.

For a `QuapResult` these are the draws of the quadratic approximation
(CmdStan's Laplace draws at the mode); v10's `sample(qm)`.

### Example
```julia
fit = stan(m, Sample(); data)
post = posterior_df(fit)
model_summary(post, [:a, :b, :sigma])
```
"""
function posterior_df(fit::StanResult)
    df = chains_df(fit)
    select!(df, Not(Cols(:chain, :draw, r"__$")))
end

# The chains of a Sample run that have all their draws, and the number of
# draws of every chain. A chain can stop early (fewer draws) or fail (none);
# CmdStan.jl's readers then refuse the whole result, so `chains_df` reads the
# complete chains only.
function complete_chains(fit::StanResult)
    csvs = CmdStan.stan_csvs(fit)
    n = [length(CmdStan.draw_rows(fit, c)) for c in csvs]
    fit.method isa Sample || return collect(eachindex(csvs)), n
    expected = maximum(cld(get(c.config, "sample.num_samples", 0), get(c.config, "sample.thin", 1))
        for c in csvs)
    expected > 0 || (expected = maximum(n))
    findall(==(expected), n), n
end

# DataFrame(fit), with the `chain` and `draw` columns, of the complete chains
# only; warns when chains are left out.
function chains_df(fit::StanResult)
    keep, n = complete_chains(fit)
    length(keep) == length(n) && return DataFrame(fit)
    isempty(keep) && error("`$(fit.model.name)`: no Stan chain is complete (draws per chain: $n)")
    @warn "`$(fit.model.name)`: using Stan chains $keep only; draws per chain: $n"
    csvs = CmdStan.stan_csvs(fit)
    blocks = [csvs[i].data[CmdStan.draw_rows(fit, csvs[i]), :] for i in keep]
    df = DataFrame(reduce(vcat, blocks), CmdStan.column_names(fit))
    insertcols!(df, 1, :chain => reduce(vcat, [fill(i, size(b, 1)) for (i, b) in zip(keep, blocks)]),
        :draw => reduce(vcat, [1:size(b, 1) for b in blocks]))
end
posterior_df(q::QuapResult) = posterior_df(q.laplace)

function fit_summary(fit::StanResult, pars = nothing; kwargs...)
    df = DataFrame(stan_summary(fit; kwargs...))
    isnothing(pars) && return df
    want = string.(pars)
    keep = [any(p -> n == p || startswith(n, p * "["), want) for n in df.name]
    df[keep, :]
end

"""
    distr(q::QuapResult)

The quadratic approximation as a Distributions.jl distribution: `Normal`
for a model with one parameter, otherwise `MvNormal` over `q.names`
(in that order). Replaces v10's `qm.distr`.

### Example
```julia
q = quap(m; data, init)
lines!(x, pdf.(distr(q), x))
```
"""
function distr(q::QuapResult)
    length(q.mode) == 1 && return Normal(q.mode[1], sqrt(q.vcov[1, 1]))
    MvNormal(q.mode, (q.vcov + q.vcov') / 2)
end

function stanc_warnings(source::AbstractString; pedantic::Bool = true)
    dir = mktempdir()
    file = joinpath(dir, "model.stan")
    write(file, source)
    stanc = joinpath(cmdstan_home(), "bin", "stanc")
    flags = pedantic ? ["--warn-pedantic"] : String[]
    err = IOBuffer()
    cmd = `$stanc $flags $file --o $(joinpath(dir, "model.hpp"))`
    ok = success(pipeline(ignorestatus(cmd); stdout = devnull, stderr = err))
    msg = replace(String(take!(err)), file => "model.stan")
    ok || error("stanc could not compile the program:\n" * msg)
    msg
end
stanc_warnings(m::StanModel; kwargs...) = stanc_warnings(m.source; kwargs...)

# The draws of one variable element of a fit, iterations × chains (see `draws_matrix`)
function draws_matrix(fit::StanResult, name)
    df = chains_df(fit)
    chains = sort(unique(df.chain))
    reduce(hcat, [Float64.(df[df.chain .== c, string(name)]) for c in chains])
end

# Pointwise log likelihood of a fit, from its `log_lik` columns (see `loglik`)
loglik(fit::Union{StanResult, QuapResult}) = Matrix(select(posterior_df(fit), r"^log_lik"))

"""
    plot_model_coef(fits::Vector{<:StanResult}, pars::Vector{Symbol}; fig = "", title = "", labels = nothing)

Compare the mean and 89% interval of `pars` across models (needs Makie or
CairoMakie). Model names (first 9 characters) label the rows. `labels`, one
string per parameter, replaces the parameter names on the y axis.
"""
function plot_model_coef(fits::Vector{<:StanResult}, pars::Vector{Symbol};
        fig = "", title = "", labels = nothing)
    mnames = [first(f.model.name, 9) for f in fits]
    s = Vector{NamedTuple}(undef, length(fits))
    for (i, f) in enumerate(fits)
        df = posterior_df(f)
        m, l, u = estimparam(df)
        s[i] = NamedTuple(Symbol(par) => (mean = m[j], lower = l[j], upper = u[j])
            for (j, par) in enumerate(names(df)))
    end
    plot_model_coef(s, pars; mnames, fig, title, labels)
end

function compare_with_stan(name::AbstractString, prog::AbstractString, data, post::DataFrame;
        method = Sample(), params = Symbol.(names(post)), kwargs...)
    stan_name = replace(name, r"[^A-Za-z0-9_]" => "_") * "s"
    compile_s = @elapsed sm = StanModel(stan_name, prog)
    stan_s = @elapsed fit = stan(sm, method; data, kwargs...)
    comparison = insertcols!(compare_posteriors(post, posterior_df(fit), params), 1, :model => name)
    keep, n = complete_chains(fit)
    dropped_chains = setdiff(eachindex(n), keep)
    chains_s = sum(t -> get(t, "Total", get(t, "Warm-up", 0.0) + get(t, "Sampling", 0.0)),
        stan_metadata(fit).timing; init = 0.0)
    timing = (model = String(name), dhmc_s = dhmc_elapsed(post), stan_s = stan_s,
        stan_chains_s = chains_s, stan_compile_s = compile_s)
    (; comparison, timing, fit, model = sm, dropped_chains)
end

end # module
