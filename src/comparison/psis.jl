"""
    psisloo(log_lik; reff=1, warn=false)

Pareto-smoothed importance sampling leave-one-out cross-validation (PSIS-LOO),
using PSIS.jl for the smoothing.

`log_lik` is a matrix of log likelihoods (draws × observations). `reff` is the
relative efficiency of the draws: one number or one per observation. With
`warn=true`, PSIS.jl warns about large Pareto k values.

Returns `(loo, loos, ks)`: the expected log pointwise predictive density, its
value for each observation and the Pareto k value of each observation.
"""
function psisloo(log_lik::AbstractMatrix{<:Real}; reff=1, warn::Bool=false)
    ndraws, nobs = size(log_lik)
    # PSIS.jl wants draws × chains × observations
    res = PSIS.psis(reshape(-log_lik, ndraws, 1, nobs), reff; warn)
    logw = reshape(res.log_weights, ndraws, nobs)
    loos = vec(logsumexp(logw .+ log_lik; dims=1))
    (sum(loos), loos, vec(collect(res.pareto_shape)))
end

"""
    pk_qualify(ks)

Count the Pareto k values that are `good` (k ≤ 0.5), `ok` (0.5 < k ≤ 0.7),
`bad` (0.7 < k ≤ 1) and `very_bad` (k > 1, or not available).
"""
pk_qualify(ks::AbstractVector{<:Real}) = (
    good = count(k -> k <= 0.5, ks),
    ok = count(k -> 0.5 < k <= 0.7, ks),
    bad = count(k -> 0.7 < k <= 1, ks),
    very_bad = count(k -> k > 1 || isnan(k), ks),
)

"""
    var2(x)

Variance of `x`, dividing by `length(x)` as R's `rethinking` package does.
"""
var2(x) = var(x; corrected=false)

"""
    waic(log_lik; pointwise=false)

Widely Applicable Information Criterion. `log_lik` is a matrix of log
likelihoods (draws × observations).

Returns `(WAIC, lppd, penalty, std_err)`. With `pointwise=true`, all but
`std_err` are vectors with one value per observation.
"""
function waic(log_lik::AbstractMatrix{<:Real}; pointwise::Bool=false)
    lpd = lppd(log_lik)
    penalty = var2.(eachcol(log_lik))
    w = -2 .* (lpd .- penalty)
    std_err = sqrt(length(w) * var2(w))
    pointwise ? (; WAIC=w, lppd=lpd, penalty, std_err) :
        (; WAIC=sum(w), lppd=sum(lpd), penalty=sum(penalty), std_err)
end

"""
    psis_weights(log_lik; reff=1)

Pareto-smoothed importance weights for leave-one-out cross-validation.
`log_lik` is a matrix of log likelihoods (draws × observations).

Returns `(weights, ks)`: a matrix of weights (draws × observations), each
column normalized to sum to 1, and the Pareto k value of each observation.
"""
function psis_weights(log_lik::AbstractMatrix{<:Real}; reff=1)
    ndraws, nobs = size(log_lik)
    res = PSIS.psis(reshape(-log_lik, ndraws, 1, nobs), reff; warn=false)
    logw = reshape(res.log_weights, ndraws, nobs)
    w = exp.(logw .- logsumexp(logw; dims=1))
    (w, vec(collect(res.pareto_shape)))
end

"""
    loo_pit(y_rep, y, log_lik; reff=1)

Leave-one-out probability integral transform: for each observation, the
PSIS-weighted share of the replicated values `y_rep` (draws × observations)
that are at most `y[i]`. Meant for continuous outcomes.
"""
function loo_pit(y_rep::AbstractMatrix{<:Real}, y::AbstractVector{<:Real},
        log_lik::AbstractMatrix{<:Real}; reff=1)
    w, _ = psis_weights(log_lik; reff)
    [sum(view(w, :, i) .* (view(y_rep, :, i) .<= y[i])) for i in eachindex(y)]
end

"""
    importance_weights(log_ratios)

Pareto-smoothed importance weights for one vector of log importance ratios,
for example `(α - 1) .* log_prior` to power-scale a prior by `α`.

Returns `(weights, k)`: the weights normalized to sum to 1, and the Pareto k
value (k < 0.7 means the reweighting can be trusted).
"""
function importance_weights(log_ratios::AbstractVector{<:Real})
    res = PSIS.psis(reshape(collect(float.(log_ratios)), :, 1, 1); warn=false)
    logw = vec(res.log_weights)
    (exp.(logw .- logsumexp(logw)), only(res.pareto_shape))
end

export
    psisloo,
    importance_weights,
    psis_weights,
    loo_pit,
    pk_qualify,
    var2,
    waic
