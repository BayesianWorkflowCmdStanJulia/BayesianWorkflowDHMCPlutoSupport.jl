# Variants of `dhmc_sample`: Stan's default initial values, one chain per initial value,
# and log densities with a hand-written gradient.

# Combine single-chain results of the same model into one result
combine_results(rs) = DHMCResult(rs[1].transformation, rs[1].names, reduce(vcat, [r.chains for r in rs]),
    reduce(vcat, [r.elapsed for r in rs]))

"""
    stan_init(rng, t; fixed...) -> NamedTuple

Stan's default initial values for transformation `t`: every parameter drawn
uniformly on (-2, 2) on the unconstrained scale. The values in `fixed` replace
the drawn ones.
"""
stan_init(rng::AbstractRNG, t; fixed...) =
    merge(TransformVariables.transform(t, 4 .* rand(rng, TransformVariables.dimension(t)) .- 2), values(fixed))

"""
    dhmc_sample_inits(model, t, inits; rng = default_rng(), kwargs...) -> DHMCResult

One chain from each initial value in `inits` (a vector of NamedTuples, as Stan's
`init` with one value per chain), combined in one result. `kwargs` are passed on
to `dhmc_sample`.
"""
dhmc_sample_inits(model, t, inits; rng::AbstractRNG = Random.default_rng(), kwargs...) =
    combine_results([dhmc_sample(model, t; nchains = 1, rng, init, kwargs...) for init in inits])

"""
    dhmc_sample_stan_inits(model, t; rng = default_rng(), nchains = 4, radius = 2.0, kwargs...)
        -> (; r, failed)

Stan's default initialization for DynamicHMC: each chain starts at a point drawn
uniformly from (-radius, radius) on the unconstrained scale, redrawn (up to 100
times) while the log density is not finite there. (`dhmc_sample` itself does not
redraw: a starting point with zero density stops it with "Starting point has
non-finite density".)

One chain is run from each starting point; a chain that stops with an error is
left out of the result `r`, and its error message is kept in `failed`
(chain => message).
"""
function dhmc_sample_stan_inits(model, t; rng::AbstractRNG = Random.default_rng(), nchains::Integer = 4,
        radius = 2.0, kwargs...)
    ℓ = TransformedLogDensity(t, model)
    n = TransformVariables.dimension(t)
    draw() = radius .* (2 .* rand(rng, n) .- 1)
    runs = map(1:nchains) do c
        q = draw()
        for _ in 1:100
            isfinite(LogDensityProblems.logdensity(ℓ, q)) && break
            q = draw()
        end
        try
            dhmc_sample(model, t; nchains = 1, rng, init = TransformVariables.transform(t, q), kwargs...)
        catch e
            c => first(split(sprint(showerror, e), "\n"))
        end
    end
    ok = filter(x -> !(x isa Pair), runs)
    isempty(ok) && error("all chains failed: $(runs)")
    (; r = combine_results(ok), failed = filter(x -> x isa Pair, runs))
end

"""
    dhmc_sample_gradient(∇ℓ, t; ndraws = 1000, nchains = 4, rng = default_rng(),
                         warmup_stages = default_warmup_stages(), init = nothing) -> DHMCResult

`dhmc_sample` for a LogDensityProblems object `∇ℓ` that computes its own gradient
(e.g. a [`ManualGradient`](@ref)), with transformation `t` for the starting point
and the names of the draws.
"""
function dhmc_sample_gradient(∇ℓ, t; ndraws::Integer = 1000, nchains::Integer = 4,
        rng::AbstractRNG = Random.default_rng(), warmup_stages = default_warmup_stages(), init = nothing)
    initialization = isnothing(init) ? () : (q = collect(Float64, TransformVariables.inverse(t, init)),)
    elapsed = Float64[]
    chains = map(1:nchains) do _
        t0 = time_ns()
        ch = mcmc_with_warmup(rng, ∇ℓ, ndraws; reporter = NoProgressReport(), warmup_stages, initialization)
        push!(elapsed, (time_ns() - t0) / 1e9)
        ch
    end
    names = flat_names(TransformVariables.transform(t, chains[1].posterior_matrix[:, 1]))
    DHMCResult(t, names, chains, elapsed)
end

"""
    manual_logdensity_and_gradient(f, t, x) -> (lp, gradient)

The log density and its gradient at the unconstrained point `x`, from a
hand-written `f(θ)` that returns the log density on the constrained scale and a
Dict (or NamedTuple) of its derivatives with respect to each component of `θ`.
`t` is a NamedTuple transformation of `asℝ`, `asℝ₊`, `as(Vector, n)` and
`as(Vector, asℝ₊, n)` components; the log Jacobian of the `exp` transforms is
added here.
"""
function manual_logdensity_and_gradient(f, t, x)
    all(isfinite, x) || return -Inf, zeros(length(x))
    θ = TransformVariables.transform(t, x)
    lp, g = f(θ)
    G = Float64[]
    for k in keys(θ)
        tr = getfield(t, :inner)[k]
        if tr isa TransformVariables.TVExp || tr isa TransformVariables.ArrayTransformation{<:TransformVariables.TVExp}
            lp += sum(log, θ[k])                     # log Jacobian of exp
            append!(G, g[k] .* θ[k] .+ 1)
        else
            append!(G, g[k])
        end
    end
    isfinite(lp) || return -Inf, zeros(length(x))
    lp, G
end

"""
    ManualGradient(ℓ, f)

A log density `ℓ` (a `TransformedLogDensity`) with the hand-written gradient of
`f` (see [`manual_logdensity_and_gradient`](@ref)), for `dhmc_sample(...; ad = :manual)`.
A notebook adds the method for its model, e.g.

```julia
BayesianWorkflowDHMCPlutoSupport.ADgradient(::Val{:manual}, ℓ::TransformedLogDensity{<:Any, MyModel}) =
    ManualGradient(ℓ, θ -> my_logpost_grad(ℓ.log_density_function, θ))
```
"""
struct ManualGradient{L, F}
    ℓ::L
    f::F
end
LogDensityProblems.capabilities(::Type{<:ManualGradient}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(g::ManualGradient) = LogDensityProblems.dimension(g.ℓ)
LogDensityProblems.logdensity(g::ManualGradient, x) = LogDensityProblems.logdensity(g.ℓ, x)
LogDensityProblems.logdensity_and_gradient(g::ManualGradient, x) =
    manual_logdensity_and_gradient(g.f, g.ℓ.transformation, x)
