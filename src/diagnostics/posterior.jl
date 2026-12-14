# Convergence diagnostics, effective sample size and Monte Carlo standard error
# as in Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021), "Rank-normalization,
# folding, and localization: an improved R-hat", and the R `posterior` package.
#
# Draws are given as a matrix with one column per chain (iterations × chains).

"""
    draws_matrix(r::DHMCResult, name) -> Matrix{Float64}
    draws_matrix(fit::StanResult, name) -> Matrix{Float64}
    draws_matrix(x::AbstractMatrix) / draws_matrix(x::AbstractVector)

The draws of variable element `name` (e.g. `"beta"` or `"theta.1"`, as in
`posterior_df`) as an iterations × chains matrix, for the diagnostics below
(`rhat`, `ess_bulk`, …). The `StanResult` method needs CmdStan.jl
(`using CmdStan`). A matrix is taken as iterations × chains, a vector as one
chain.
"""
function draws_matrix end

draws_matrix(x::AbstractMatrix) = Float64.(x)
draws_matrix(x::AbstractVector) = reshape(Float64.(x), :, 1)

function _split_chains(x::AbstractMatrix)
    n = size(x, 1)
    n < 4 && return x
    h = n ÷ 2
    hcat(x[1:h, :], x[(n - h + 1):n, :])
end

"""
    rank_normalize(x::AbstractMatrix)

Rank-normalized draws, ``z = Φ^{-1}((r - 3/8)/(S + 1/4))`` with average ranks
over all chains.
"""
function rank_normalize(x::AbstractMatrix)
    r = tiedrank(vec(x))
    S = length(r)
    reshape(quantile.(Normal(), (r .- 0.375) ./ (S + 0.25)), size(x))
end

"Potential scale reduction of a matrix of draws, without splitting."
function _rhat_basic(x::AbstractMatrix)
    n, m = size(x)
    (any(!isfinite, x) || n < 2) && return NaN
    B = n * var(vec(mean(x; dims = 1)))
    W = mean(vec(var(x; dims = 1)))
    W == 0 && return NaN
    sqrt(((n - 1) / n * W + B / n) / W)
end

"""
    rhat_basic(x; split = true)

The classic (split-) ``\\hat{R}`` of Gelman et al. (BDA3).
"""
rhat_basic(x; split = true) = _rhat_basic(split ? _split_chains(draws_matrix(x)) : draws_matrix(x))

"""
    rhat(x)

Rank-normalized split-``\\hat{R}``: the maximum of the bulk ``\\hat{R}`` (of the
rank-normalized draws) and the tail ``\\hat{R}`` (of the rank-normalized
absolute deviations from the median).
"""
function rhat(x)
    s = _split_chains(draws_matrix(x))
    bulk = _rhat_basic(rank_normalize(s))
    tail = _rhat_basic(rank_normalize(abs.(s .- median(s))))
    max(bulk, tail)
end

"Effective sample size of a matrix of draws (no splitting), as `posterior::ess_basic` computes it."
function _ess(x::AbstractMatrix)
    n, m = size(x)
    (any(!isfinite, x) || n < 3) && return NaN
    acov = reduce(hcat, [autocov(x[:, j], 0:(n - 1); demean = true) for j in 1:m])
    chain_var = acov[1, :] .* n ./ (n - 1)
    mean_var = mean(chain_var)
    var_plus = mean_var * (n - 1) / n + (m > 1 ? var(vec(mean(x; dims = 1))) : 0.0)
    var_plus == 0 && return NaN
    r(t) = 1 - (mean_var - mean(acov[t + 1, :])) / var_plus   # lag t
    rho = zeros(n)
    t = 0
    even, odd = 1.0, r(1)
    rho[1], rho[2] = even, odd
    while t < n - 5 && !isnan(even + odd) && even + odd > 0
        t += 2
        even, odd = r(t), r(t + 1)
        if even + odd >= 0
            rho[t + 1], rho[t + 2] = even, odd
        end
    end
    max_t = t
    even > 0 && (rho[max_t + 1] = even)
    t = 0
    while t <= max_t - 4
        t += 2
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2
            rho[t + 2] = rho[t + 1]
        end
    end
    S = n * m
    tau = -1 + 2 * sum(rho[1:max_t]) + rho[max_t + 1]
    S / max(tau, 1 / log10(S))
end

"""
    ess_bulk(x)

Bulk effective sample size: the ESS of the rank-normalized split chains.
"""
ess_bulk(x) = _ess(rank_normalize(_split_chains(draws_matrix(x))))

"""
    ess_basic(x) / ess_mean(x)

Effective sample size for the mean (split chains, no rank normalization).
"""
ess_basic(x) = _ess(_split_chains(draws_matrix(x)))
const ess_mean = ess_basic

"""
    ess_quantile(x, p)

Effective sample size for the `p` quantile: the ESS of the indicator
``I(θ ≤ \\hat{q}_p)``.
"""
function ess_quantile(x, p)
    s = _split_chains(draws_matrix(x))
    q = quantile(vec(s), p)
    _ess(Float64.(s .<= q))
end

"""
    ess_tail(x)

Tail effective sample size: the minimum of the ESS of the 5% and 95% quantiles.
"""
ess_tail(x) = min(ess_quantile(x, 0.05), ess_quantile(x, 0.95))

"""
    mcse_mean(x)

Monte Carlo standard error of the posterior mean, ``sd/\\sqrt{ESS}``.
"""
mcse_mean(x) = std(vec(draws_matrix(x))) / sqrt(ess_mean(x))

"""
    mcse_quantile(x, p)

Monte Carlo standard error of the `p` quantile, from the ESS of the indicator
and the beta distribution of the cumulative probability (as in `posterior`).
"""
function mcse_quantile(x, p)
    s = draws_matrix(x)
    v = sort(vec(s))
    S = length(v)
    ess = ess_quantile(s, p)
    a, b = p * ess + 1, (1 - p) * ess + 1   # Beta for the cdf value
    lo, hi = quantile(Beta(a, b), 0.1586553), quantile(Beta(a, b), 0.8413447)
    th1 = v[clamp(floor(Int, lo * S), 1, S)]
    th2 = v[clamp(ceil(Int, hi * S), 1, S)]
    (th2 - th1) / 2
end

"""
    draws_summary(x; probs = (0.05, 0.95))

A named tuple with the mean, sd, quantiles, ``\\hat{R}``, bulk and tail ESS and
the MCSE of the mean and quantiles of a set of draws (iterations × chains).
"""
function draws_summary(x; probs = (0.05, 0.95))
    s = draws_matrix(x)
    v = vec(s)
    (mean = mean(v), sd = std(v), q_lo = quantile(v, probs[1]), q_hi = quantile(v, probs[2]),
     rhat = rhat(s), ess_bulk = ess_bulk(s), ess_tail = ess_tail(s),
     mcse_mean = mcse_mean(s), mcse_q_lo = mcse_quantile(s, probs[1]),
     mcse_q_hi = mcse_quantile(s, probs[2]))
end

export draws_matrix, rank_normalize, rhat, rhat_basic, ess_bulk, ess_tail, ess_basic,
    ess_mean, ess_quantile, mcse_mean, mcse_quantile, draws_summary
