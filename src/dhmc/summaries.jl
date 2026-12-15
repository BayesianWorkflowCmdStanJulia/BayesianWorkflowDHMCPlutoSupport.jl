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
    post_summary(post::DataFrame, pars) -> DataFrame

Mean, sd and the 5%, 50% and 95% quantiles of the columns of `post` for `pars`
(a name also selects its elements: `:theta` selects `theta.1`, `theta.2`, …),
the columns of CmdStan.jl's `fit_summary`.
"""
function post_summary(post::DataFrame, pars)
    cols = filter(n -> any(p -> n == string(p) || startswith(n, string(p) * "."), pars), names(post))
    DataFrame(:name => cols,
        :Mean => [mean(post[!, c]) for c in cols], :StdDev => [std(post[!, c]) for c in cols],
        Symbol("5%") => [quantile(post[!, c], 0.05) for c in cols],
        Symbol("50%") => [quantile(post[!, c], 0.5) for c in cols],
        Symbol("95%") => [quantile(post[!, c], 0.95) for c in cols])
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
    add_affine!(post, name, raw, n; offset = 0.0, multiplier = 1.0) -> post

Stan's `vector<offset = mu, multiplier = sigma>[n] x`: adds the columns `x.1`, …,
`x.n`, `x = offset + multiplier * x_raw`, to the draws `post`. `offset` and
`multiplier` are numbers or the names of columns of `post`.
"""
function add_affine!(post, name, raw, n; offset = 0.0, multiplier = 1.0)
    col(v) = v isa AbstractString ? post[!, v] : v
    for i in 1:n
        post[!, "$name.$i"] = col(offset) .+ col(multiplier) .* post[!, "$raw.$i"]
    end
    post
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
