@testset "sbc" begin
    rng = Xoshiro(2)
    @test sbc_rank(0.5, [0.1, 0.2, 0.7]) == 2
    @test sbc_rank(0.0, [0.0, 0.0]; rng) in 0:2
    M, S = 99, 500
    γ_uniform = sbc_gamma(rand(rng, 0:M, S), M)
    thr = sbc_gamma_threshold(S, M; nsim = 500)
    @test 0 < thr < 0.1
    @test γ_uniform > thr / 10
    # overconfident posterior: ranks pile up at the ends
    skewed = [sbc_rank(randn(rng), 0.5 .* randn(rng, M)) for _ in 1:S]
    @test sbc_gamma(skewed, M) < thr
    z, lo, hi = sbc_ecdf_band(S, M; nsim = 500)
    @test length(z) == M && all(lo .<= z .<= hi)
end
