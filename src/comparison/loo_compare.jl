"""
    loo_compare(pointwise; reference=nothing)

Compare models by their pointwise leave-one-out log predictive densities.
`pointwise` is a vector of `name => elpd_loo_i` pairs (for example the second
value returned by `psisloo`), all for the same observations.

Returns a DataFrame with, for each model, `elpd_loo`, `elpd_diff` and `se_diff`
relative to the `reference` model (by default the model with the highest
elpd_loo), and `p_better`: the probability that the model has better expected
predictive performance than the reference, from the normal approximation
`normal(elpd_diff, se_diff)` (Sivula et al. 2025; Section 9.4 of the book).
"""
function loo_compare(pointwise::AbstractVector{<:Pair}; reference=nothing)
    names_ = [string(first(p)) for p in pointwise]
    elpds = [sum(last(p)) for p in pointwise]
    ref = reference === nothing ? argmax(elpds) : findfirst(==(string(reference)), names_)
    ref === nothing && throw(ArgumentError("reference model $(reference) not found"))
    rows = map(eachindex(pointwise)) do k
        d = last(pointwise[k]) .- last(pointwise[ref])
        n = length(d)
        se = k == ref ? 0.0 : sqrt(n * var(d))
        (model = names_[k], elpd_loo = elpds[k], elpd_diff = sum(d), se_diff = se,
         p_better = k == ref ? missing : cdf(Normal(), sum(d) / se))
    end
    DataFrame(rows)
end

"""
    stacking_weights(lpd; maxiter=100_000, tol=1e-10)

Stacking weights for combining predictive distributions (Yao et al. 2018).
`lpd` is a matrix of pointwise leave-one-out log predictive densities,
observations × models. The weights maximize
`sum_i log(sum_k w_k exp(lpd[i, k]))` over the simplex, found with the EM
fixed-point iteration for mixture weights.
"""
function stacking_weights(lpd::AbstractMatrix{<:Real}; maxiter::Integer=100_000, tol::Real=1e-10)
    n, K = size(lpd)
    p = exp.(lpd .- maximum(lpd; dims=2))
    w = fill(1 / K, K)
    for _ in 1:maxiter
        mix = p * w
        wnew = w .* vec(mean(p ./ mix; dims=1))
        wnew ./= sum(wnew)
        maximum(abs.(wnew .- w)) < tol && return wnew
        w = wnew
    end
    w
end

export loo_compare, stacking_weights
