@testset "diagnostics" begin
    rng = Xoshiro(1)
    x = randn(rng, 1000, 4)
    @test isapprox(rhat(x), 1; atol = 0.01)
    @test 3000 < ess_bulk(x) < 5000
    @test 3000 < ess_tail(x) < 5000
    @test isapprox(mcse_mean(x), 1 / sqrt(4000); rtol = 0.2)
    @test 0.02 < mcse_quantile(x, 0.05) < 0.08
    y = zeros(1000, 4)
    for j in 1:4, t in 2:1000
        y[t, j] = 0.9y[t - 1, j] + randn(rng)
    end
    @test 100 < ess_bulk(y) < 350
    z = hcat(randn(rng, 1000), randn(rng, 1000) .+ 1)
    @test rhat(z) > 1.1
    s = draws_summary(x)
    @test s.q_lo < 0 < s.q_hi
end
