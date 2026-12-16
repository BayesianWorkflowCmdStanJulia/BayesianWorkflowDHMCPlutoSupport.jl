# Optimization and approximate inference on the unconstrained scale of a transformation,
# in place of CmdStan's optimize, laplace, variational and pathfinder methods.

"""
    unconstrained_logdensity(model, t) -> Function

The log density of `model` on the unconstrained scale of transformation `t`,
the log Jacobian included (Stan's `lp__`), as a function of a vector.
"""
unconstrained_logdensity(model, t) = x -> begin
    θ, lj = TransformVariables.transform_and_logjac(t, x)
    model(θ) + lj
end

"""
    draws_df(t, X) -> DataFrame

The draws in the columns of `X` (on the unconstrained scale of `t`) as a
DataFrame of the parameters, with Stan's column names.
"""
function draws_df(t, X::AbstractMatrix)
    θs = [TransformVariables.transform(t, x) for x in eachcol(X)]
    DataFrame(permutedims(reduce(hcat, flat_values.(θs))), flat_names(first(θs)))
end

# minus the log density on the unconstrained scale, Inf outside the support
function _neg_lp(model, t)
    lp = unconstrained_logdensity(model, t)
    x -> (v = lp(x); isfinite(v) ? -v : oftype(v, Inf))
end

"""
    optim_runs(model, t; starts = 40, rng = Xoshiro(1)) -> DataFrame

L-BFGS on the unconstrained scale, with the log Jacobian of `t` (the target of
Pathfinder and of Stan's `lp__`), from `starts` random starting points uniform
on (-2, 2), as Stan's default inits; in place of multi-path Pathfinder. One row
per run: the log density at the end (`lp`; -Inf: the run failed, e.g. it
started outside the support), whether L-BFGS converged, and the end point `θ`
on the scale of the parameters.
"""
function optim_runs(model, t; starts::Integer = 40, rng::AbstractRNG = Xoshiro(1))
    f = _neg_lp(model, t)
    g!(G, x) = ForwardDiff.gradient!(G, f, x)
    fits = [Optim.optimize(f, g!, 4 .* rand(rng, TransformVariables.dimension(t)) .- 2, Optim.LBFGS(),
        Optim.Options(iterations = 2000)) for _ in 1:starts]
    DataFrame(run = 1:starts, lp = -Optim.minimum.(fits), converged = Optim.converged.(fits),
        θ = [TransformVariables.transform(t, Optim.minimizer(r)) for r in fits])
end

"""
    optim_init(model, t; starts = 10, init = nothing, rng = Xoshiro(1)) -> NamedTuple

As [`optim_runs`](@ref), from `starts` random starting points (or from `init`),
but returns only the optimum with the highest log density, on the scale of the
parameters: initial values in place of Stan's Pathfinder.
"""
function optim_init(model, t; starts::Integer = 10, init = nothing, rng::AbstractRNG = Xoshiro(1))
    f = _neg_lp(model, t)
    g!(G, x) = ForwardDiff.gradient!(G, f, x)
    x0s = isnothing(init) ? [4 .* rand(rng, TransformVariables.dimension(t)) .- 2 for _ in 1:starts] :
        [collect(Float64, TransformVariables.inverse(t, init))]
    fits = [Optim.optimize(f, g!, x0, Optim.LBFGS(), Optim.Options(iterations = 2000)) for x0 in x0s]
    best = fits[argmin(Optim.minimum.(fits))]
    TransformVariables.transform(t, Optim.minimizer(best))
end

# Hessian of the log density by central differences of its gradient
function _fd_hessian(grad, x̂; h = 1e-5)
    d = length(x̂)
    H = reduce(hcat, [(grad(x̂ .+ h .* (1:d .== i)) .- grad(x̂ .- h .* (1:d .== i))) ./ 2h for i in 1:d])
    Symmetric((H + H') / 2)
end

"""
    dhmc_laplace(model, t; ad = :ForwardDiff, ndraws = 4000, rng = default_rng(), h = 1e-5)
        -> (; post, converged)

A Laplace approximation on the unconstrained scale of `t` (Stan's `laplace`
with `jacobian = true`): L-BFGS to the mode with the gradient of `ad`, the
Hessian by central differences of the gradient, and `ndraws` draws of the
normal approximation as a DataFrame `post`.
"""
function dhmc_laplace(model, t; ad = :ForwardDiff, ndraws::Integer = 4000,
        rng::AbstractRNG = Random.default_rng(), h = 1e-5)
    ∇ℓ = ADgradient(ad, TransformedLogDensity(t, model))
    grad(x) = LogDensityProblems.logdensity_and_gradient(∇ℓ, x)[2]
    f(x) = -LogDensityProblems.logdensity(∇ℓ, x)
    g!(G, x) = (G .= .-grad(x))
    res = Optim.optimize(f, g!, zeros(TransformVariables.dimension(t)), Optim.LBFGS(),
        Optim.Options(iterations = 10_000))
    x̂ = Optim.minimizer(res)
    Σ = inv(-_fd_hessian(grad, x̂; h))
    X = rand(rng, MvNormal(x̂, Symmetric(Σ)), ndraws)
    (post = draws_df(t, X), converged = Optim.converged(res))
end

"""
    laplace_pareto_k(model, t, θ̂; ndraws = 1000, rng = Xoshiro(1), h = 1e-5) -> Float64

A normal (Laplace) approximation on the unconstrained scale of `t` at the
optimum `θ̂` (a NamedTuple; Hessian as in [`dhmc_laplace`](@ref)), used as
importance sampling proposal for the posterior, as Pathfinder uses its normal
approximations. Returns the Pareto k of the importance ratios (k < 0.7: a
good approximation).
"""
function laplace_pareto_k(model, t, θ̂; ndraws::Integer = 1000, rng::AbstractRNG = Xoshiro(1), h = 1e-5)
    ℓ = TransformedLogDensity(t, model)
    ∇ℓ = ADgradient(:ForwardDiff, ℓ)
    grad(x) = LogDensityProblems.logdensity_and_gradient(∇ℓ, x)[2]
    x̂ = collect(Float64, TransformVariables.inverse(t, θ̂))
    q = MvNormal(x̂, Symmetric(inv(-_fd_hessian(grad, x̂; h))))
    X = rand(rng, q, ndraws)
    importance_weights([LogDensityProblems.logdensity(ℓ, x) - logpdf(q, x) for x in eachcol(X)])[2]
end

"""
    advi(model, t; family = :meanfield, draws = 4000, n_mc = 1000, rng = default_rng()) -> DataFrame

ADVI: the normal approximation (on the unconstrained scale of `t`) that maximizes
the ELBO, mean-field (`family = :meanfield`, diagonal covariance) or full-rank
(`:fullrank`). The ELBO is estimated with `n_mc` fixed standard normal draws and
maximized with L-BFGS. Returns `draws` draws of the parameters, with `log_p__`
(the log density) and `log_g__` (the approximation's log density), as CmdStan's
`Variational`, and the approximation itself as metadata `"q"`.
"""
function advi(model, t; family::Symbol = :meanfield, draws::Integer = 4000, n_mc::Integer = 1000,
        rng::AbstractRNG = Random.default_rng())
    family in (:meanfield, :fullrank) || throw(ArgumentError("family must be :meanfield or :fullrank"))
    lp = unconstrained_logdensity(model, t)
    d = TransformVariables.dimension(t)
    E = randn(rng, d, n_mc)
    lower = [(i, j) for j in 1:d for i in j:d]
    function scale(p)
        family == :meanfield && return Diagonal(exp.(p[d+1:2d]))
        L = zeros(eltype(p), d, d)
        for (k, (i, j)) in enumerate(lower)
            L[i, j] = i == j ? exp(p[d+k]) : p[d+k]
        end
        LowerTriangular(L)
    end
    function negelbo(p)
        μ, L = p[1:d], scale(p)
        v = -(sum(lp(μ .+ L * E[:, s]) for s in 1:n_mc) / n_mc + sum(log, diag(L)))
        isfinite(v) ? v : oftype(v, Inf)
    end
    p0 = zeros(family == :meanfield ? 2d : d + length(lower))
    res = Optim.optimize(negelbo, (G, p) -> ForwardDiff.gradient!(G, negelbo, p), p0, Optim.LBFGS())
    p̂ = Optim.minimizer(res)
    L = Matrix(scale(p̂))
    q = MvNormal(p̂[1:d], Symmetric(L * L'))
    X = rand(rng, q, draws)
    df = draws_df(t, X)
    df.log_p__ = [lp(x) for x in eachcol(X)]
    df.log_g__ = logpdf(q, X)
    metadata!(df, "q", q; style = :default)
end

"""
    pathfinder(model, t; init, draws = 1000, n_elbo = 200, rng = default_rng()) -> DataFrame

Single-path Pathfinder with exact Hessians: L-BFGS from the unconstrained point
`init` towards the mode; at each point of the path with a positive definite
negative Hessian the normal approximation there (inverse negative Hessian as
covariance) is formed and its ELBO estimated with `n_elbo` draws; the one with
the largest ELBO gives `draws` draws, with `lp__` and `lp_approx__` as
CmdStan's `Pathfinder`.
"""
function pathfinder(model, t; init, draws::Integer = 1000, n_elbo::Integer = 200,
        rng::AbstractRNG = Random.default_rng())
    lp = unconstrained_logdensity(model, t)
    f(x) = -lp(x)
    res = Optim.optimize(f, (G, x) -> ForwardDiff.gradient!(G, f, x), collect(Float64, init), Optim.LBFGS(),
        Optim.Options(store_trace = true, extended_trace = true))
    best, best_elbo = nothing, -Inf
    for tr in Optim.trace(res)
        x = tr.metadata["x"]
        H = Symmetric(ForwardDiff.hessian(f, x))
        (all(isfinite, H) && isposdef(H)) || continue
        q = MvNormal(x, inv(H))
        Z = rand(rng, q, n_elbo)
        elbo = mean(lp(z) for z in eachcol(Z)) - mean(logpdf(q, Z))
        if isfinite(elbo) && elbo > best_elbo
            best, best_elbo = q, elbo
        end
    end
    isnothing(best) && error("pathfinder: no point of the path has a positive definite negative Hessian")
    X = rand(rng, best, draws)
    df = draws_df(t, X)
    df.lp__ = [lp(x) for x in eachcol(X)]
    df.lp_approx__ = logpdf(best, X)
    df
end
