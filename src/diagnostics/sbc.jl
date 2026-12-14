# Simulation-based calibration checking (SBC), Chapter 14 of Bayesian Workflow.

"""
    sbc_rank(truth, draws; rng = Random.default_rng())

Rank of `truth` among the posterior `draws`: the number of draws smaller than
`truth`, an integer in `0:length(draws)`. Ties are broken uniformly at random.
"""
function sbc_rank(truth::Real, draws::AbstractVector{<:Real}; rng::AbstractRNG=Random.default_rng())
    below = count(<(truth), draws)
    ties = count(==(truth), draws)
    below + (ties > 0 ? rand(rng, 0:ties) : 0)
end

"""
    sbc_gamma(ranks, M)

The γ statistic of eq. (14.1) for SBC `ranks` in `0:M`: twice the smallest
two-sided binomial tail probability of the empirical CDF of the ranks at the points
`z_i = i / (M + 1)`, `i = 1, ..., M`. Small values mean non-uniform ranks; compare
with `sbc_gamma_threshold`.
"""
function sbc_gamma(ranks::AbstractVector{<:Integer}, M::Integer)
    S = length(ranks)
    sorted = sort(ranks)
    minimum(1:M) do i
        R = searchsortedfirst(sorted, i) - 1          # ranks smaller than i
        d = Binomial(S, i / (M + 1))
        2 * min(cdf(d, R), 1 - cdf(d, R - 1))
    end
end

"""
    sbc_gamma_threshold(S, M; prob = 0.95, nsim = 2000, rng = Xoshiro(1))

The `1 - prob` quantile of `sbc_gamma` for `S` uniform ranks in `0:M`, by
simulation. A `γ` below it means the ECDF leaves the `prob` simultaneous band.
"""
function sbc_gamma_threshold(S::Integer, M::Integer; prob::Real=0.95, nsim::Integer=2000,
        rng::AbstractRNG=Random.Xoshiro(1))
    quantile([sbc_gamma(rand(rng, 0:M, S), M) for _ in 1:nsim], 1 - prob)
end

"""
    sbc_ecdf_band(S, M; prob = 0.95, nsim = 2000, rng = Xoshiro(1))

Simultaneous `prob` band for the ECDF of `S` uniform ranks in `0:M`. Returns
`(z, lo, hi)` with `z_i = i / (M + 1)`; plot the ECDF of `ranks ./ (M + 1)` minus `z`
against the band minus `z` for the ECDF difference plot of Figure 14.4.
"""
function sbc_ecdf_band(S::Integer, M::Integer; prob::Real=0.95, nsim::Integer=2000,
        rng::AbstractRNG=Random.Xoshiro(1))
    γ = sbc_gamma_threshold(S, M; prob, nsim, rng)
    z = collect((1:M) ./ (M + 1))
    dists = Binomial.(S, z)
    (z, quantile.(dists, γ / 2) ./ S, quantile.(dists, 1 - γ / 2) ./ S)
end

export sbc_rank, sbc_gamma, sbc_gamma_threshold, sbc_ecdf_band
