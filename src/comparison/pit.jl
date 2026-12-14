"""
    pit_ecdf_band(n; prob=0.95, K=100, nsim=2000, rng=Xoshiro(1))

Simultaneous `prob` band for the empirical CDF of `n` PIT values under
uniformity, evaluated at `K` points `z = (1:K) ./ (K + 1)`, as in
Säilynoja, Bürkner and Vehtari (2022). The pointwise binomial level is
adjusted by simulation so that all `K` points of the ECDF of `n` uniform
values lie in the band with probability `prob`.

Returns `(z, lower, upper)`.
"""
function pit_ecdf_band(n::Integer; prob::Real=0.95, K::Integer=100,
        nsim::Integer=2000, rng::AbstractRNG=Random.Xoshiro(1))
    z = collect((1:K) ./ (K + 1))
    dists = Binomial.(n, z)
    minp = map(1:nsim) do _
        u = sort!(rand(rng, n))
        k = [searchsortedlast(u, zi) for zi in z]
        minimum(2 .* min.(cdf.(dists, k), ccdf.(dists, k .- 1)))
    end
    γ = quantile(minp, 1 - prob)
    (z, quantile.(dists, γ / 2) ./ n, quantile.(dists, 1 - γ / 2) ./ n)
end

export pit_ecdf_band
