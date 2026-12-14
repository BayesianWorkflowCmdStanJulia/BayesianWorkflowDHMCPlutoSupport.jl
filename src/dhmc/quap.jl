# The quadratic approximation of a translated model, as rethinking's quap().

"""
The result of [`dhmc_quap`](@ref): the posterior mode and covariance of the
quadratic approximation, on the scale of the parameters.

* `names`: parameter element names, as in `posterior_df` (`"mu"`, `"b.1"`, …)
* `mode`: the posterior mode, one value per name
* `vcov`: the covariance of the approximation
* `converged`: whether the optimizer converged
* `optim`: the Optim.jl result, on the unconstrained scale
"""
struct DHMCQuap{T,O}
    transformation::T
    names::Vector{String}
    mode::Vector{Float64}
    vcov::Matrix{Float64}
    converged::Bool
    optim::O
end

"""
    dhmc_quap(model, t; init = nothing) -> DHMCQuap

The quadratic approximation of the posterior of `model` (a callable returning
the log density for a NamedTuple of parameters, as for [`dhmc_sample`](@ref))
with transformation `t`, as rethinking's `quap()` computes it: the posterior
mode, and a Normal distribution at the mode whose covariance is the inverse of
the negative Hessian of the log density there.

The log density is taken on the scale of the parameters, without the Jacobian
of `t`: the mode is that of the posterior of the parameters themselves, as in
`quap()`. The optimizer works on the unconstrained scale of `t`, so bounds are
respected; the covariance is mapped back to the scale of the parameters.

`init` is a NamedTuple of starting values for the parameters; by default the
optimizer starts at zero on the unconstrained scale.

Use `distr(q)` for the approximation as a distribution and
`posterior_df(q; draws)` for draws from it (rethinking's `extract.samples`).

### Example
```julia
q = dhmc_quap(M4_1(d2.height), as((mu = as(Real, 0, 250), sigma = as(Real, 0, 50))))
q.mode, q.vcov
```
"""
function dhmc_quap(model, t; init = nothing)
    f(x) = -model(TransformVariables.transform(t, x))
    g!(G, x) = ForwardDiff.gradient!(G, f, x)
    x0 = isnothing(init) ? zeros(TransformVariables.dimension(t)) :
        collect(Float64, TransformVariables.inverse(t, init))
    # Step 1, with the log Jacobian of t: it goes to -Inf at the bounds of a
    # constrained parameter, which keeps the optimizer away from them. Without
    # it the log density is flat far out on the unconstrained scale, where
    # the optimizer can stop with a zero gradient at a bound.
    function fj(x)
        θ, logjac = TransformVariables.transform_and_logjac(t, x)
        -(model(θ) + logjac)
    end
    gj!(G, x) = ForwardDiff.gradient!(G, fj, x)
    x1 = Optim.minimizer(Optim.optimize(fj, gj!, x0, Optim.LBFGS()))
    # Step 2, without the Jacobian, from there: the mode of the parameters
    res = Optim.optimize(f, g!, x1, Optim.LBFGS())
    x̂ = Optim.minimizer(res)
    # Covariance on the unconstrained scale, mapped to the parameters with the
    # Jacobian of the transformation. At the mode the gradient is zero, so this
    # equals the inverse negative Hessian on the scale of the parameters.
    H = ForwardDiff.hessian(f, x̂)
    to_values(x) = flat_values(TransformVariables.transform(t, x))
    J = ForwardDiff.jacobian(to_values, x̂)
    V = J * (H \ J')
    names = flat_names(TransformVariables.transform(t, x̂))
    DHMCQuap(t, names, to_values(x̂), (V + V') / 2, Optim.converged(res), res)
end

"""
    distr(q::DHMCQuap)

The quadratic approximation as a distribution: `Normal` for one parameter,
otherwise `MvNormal` over `q.names`.
"""
function distr(q::DHMCQuap)
    length(q.mode) == 1 && return Normal(q.mode[1], sqrt(q.vcov[1, 1]))
    MvNormal(q.mode, q.vcov)
end

"""
    posterior_df(q::DHMCQuap; draws = 4000, rng = Random.default_rng()) -> DataFrame

Draws from the quadratic approximation, one column per parameter element, as
rethinking's `extract.samples(m, n = draws)`.
"""
function posterior_df(q::DHMCQuap; draws::Integer = 4000, rng = Random.default_rng())
    d = distr(q)
    X = length(q.mode) == 1 ? reshape(rand(rng, d, draws), draws, 1) : permutedims(rand(rng, d, draws))
    DataFrame(X, q.names)
end

"""
    quap_summary(q::DHMCQuap) -> DataFrame

Mode, standard deviation and 89% interval of each parameter, as rethinking's
`precis()` of a `quap()` result.
"""
function quap_summary(q::DHMCQuap)
    sd = sqrt.(max.(0, [q.vcov[i, i] for i in eachindex(q.names)]))
    z = quantile(Normal(), 0.945)
    DataFrame(parameters = q.names, mean = q.mode, sd = sd,
        var"5.5%" = q.mode .- z .* sd, var"94.5%" = q.mode .+ z .* sd)
end

function Base.show(io::IO, ::MIME"text/plain", q::DHMCQuap)
    println(io, "Quadratic approximation", q.converged ? "" : " (optimizer did not converge)")
    show(io, MIME"text/plain"(), quap_summary(q); summary = false, eltypes = false)
end

# The NamedTuple of `template`'s shape with the values of the flat vector `v`
# (in the order of `flat_names`: column-major within an array).
function unflatten(template::NamedTuple, v::AbstractVector)
    i = Ref(0)
    vals = map(values(template)) do x
        if x isa Real
            i[] += 1
            v[i[]]
        else
            n = length(x)
            y = reshape(v[i[] + 1:i[] + n], size(x))
            i[] += n
            y
        end
    end
    NamedTuple{keys(template)}(vals)
end

"""
    pointwise_loglik(f, q::DHMCQuap; draws = 4000, rng = Random.default_rng()) -> Matrix{Float64}

The pointwise log likelihood, draws × observations, for `draws` draws from the
quadratic approximation `q` (as `posterior_df(q; draws, rng)`): row `s` is
`f(θ)`, with `θ` the NamedTuple of parameters of draw `s`. As rethinking's
`WAIC` and `PSIS` of a `quap` fit. The result can be passed to
`compare_models`, `psisloo` and `waic`.
"""
function pointwise_loglik(f, q::DHMCQuap; draws::Integer = 4000, rng = Random.default_rng())
    X = Matrix(posterior_df(q; draws, rng))
    template = TransformVariables.transform(q.transformation,
        zeros(TransformVariables.dimension(q.transformation)))
    rows = [f(unflatten(template, X[s, :])) for s in axes(X, 1)]
    Matrix{Float64}(permutedims(reduce(hcat, rows)))
end
