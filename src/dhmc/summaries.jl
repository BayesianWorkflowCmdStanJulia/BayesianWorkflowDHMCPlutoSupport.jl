# Summaries and diagnostics of DynamicHMC results and of tables of draws,
# with the columns the CmdStan notebooks show.

"""
    divergences(r::DHMCResult) -> Int

The number of divergent transitions of all chains.
"""
divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
    reduce(vcat, [c.tree_statistics for c in r.chains]))

"""
    divergent_draws(r::DHMCResult) -> Vector{Bool}

Whether each draw ended with a divergent transition, chains stacked as in
`posterior_df(r)`.
"""
divergent_draws(r::DHMCResult) =
    reduce(vcat, [[DynamicHMC.is_divergent(t.termination) for t in c.tree_statistics] for c in r.chains])

"""
    diagnostics(r::DHMCResult, vars) -> DataFrame

Convergence summary of the parameter elements `vars` (names as in `r.names`):
mean, sd, 5% and 95% quantiles, R-hat, bulk and tail ESS, and the numbers of
divergent transitions and of transitions that hit the maximum tree depth
(10, DynamicHMC's default, as Stan's), as `diagnostics(fit, vars)` in the
CmdStan notebooks.
"""
function diagnostics(r::DHMCResult, vars)
    A = draws_array(r)
    ts = reduce(vcat, [c.tree_statistics for c in r.chains])
    ndiv = count(t -> DynamicHMC.is_divergent(t.termination), ts)
    nmax = count(t -> t.termination == DynamicHMC.REACHED_MAX_DEPTH, ts)
    DataFrame(map(vars) do v
        j = findfirst(==(string(v)), r.names)
        isnothing(j) && throw(ArgumentError("no parameter element $(v); the names are $(r.names)"))
        x = A[:, :, j]
        (variable = string(v), mean = mean(x), sd = std(vec(x)), q5 = quantile(vec(x), 0.05),
         q95 = quantile(vec(x), 0.95), rhat = rhat(x), ess_bulk = ess_bulk(x), ess_tail = ess_tail(x),
         divergent = ndiv, treedepth_hits = nmax)
    end)
end

"""
    post_means(post::DataFrame, t) -> NamedTuple

The posterior means of the columns of `post` as a NamedTuple of the shape of
transformation `t` (scalars and vectors only), e.g. as `init` for `dhmc_sample`.
"""
function post_means(post::DataFrame, t)
    template = TransformVariables.transform(t, zeros(TransformVariables.dimension(t)))
    vals = map(keys(template), values(template)) do k, v
        v isa Real ? mean(post[!, string(k)]) : [mean(post[!, "$k.$i"]) for i in eachindex(v)]
    end
    NamedTuple{keys(template)}(vals)
end

"""
    lp_draws(r::DHMCResult, model) -> Vector{Float64}

The log density of `model` with the log Jacobian of `r.transformation` (the
analogue of Stan's `lp__`, up to a constant) of each draw, chains stacked as in
`posterior_df(r)`.
"""
function lp_draws(r::DHMCResult, model)
    ℓ = TransformedLogDensity(r.transformation, model)
    [LogDensityProblems.logdensity(ℓ, q) for ch in r.chains for q in eachcol(ch.posterior_matrix)]
end
