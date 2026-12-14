@testset "psis_weights, loo_pit and importance_weights" begin
    # Normal model with known sd: compare with the exact leave-one-out PIT
    rng = Random.Xoshiro(7)
    y = randn(rng, 20)
    n = length(y)
    mu = mean(y) .+ randn(rng, 4000) ./ sqrt(n)
    ll = [logpdf(Normal(m, 1), yi) for m in mu, yi in y]
    _, _, ks = psisloo(ll)

    w, ks2 = psis_weights(ll)
    @test vec(sum(w; dims = 1)) ≈ ones(n)
    @test ks2 ≈ ks
    yrep = mu .+ randn(rng, length(mu), n)
    exact_pit = [cdf(Normal((sum(y) - yi) / (n - 1), sqrt(1 + 1 / (n - 1))), yi) for yi in y]
    @test loo_pit(yrep, y, ll) ≈ exact_pit atol = 0.04

    # reweighting a normal(0, 1) sample to normal(0.3, 1)
    θ = randn(rng, 4000)
    iw, k = importance_weights(logpdf.(Normal(0.3, 1), θ) .- logpdf.(Normal(), θ))
    @test sum(iw) ≈ 1
    @test sum(iw .* θ) ≈ 0.3 atol = 0.06
    @test k < 0.7
end

@testset "pit_ecdf_band" begin
    z, lo, hi = pit_ecdf_band(50; K = 40)
    @test length(z) == length(lo) == length(hi) == 40
    @test all(lo .<= z .<= hi)
    # about 95% of uniform samples stay inside the whole band
    rng = Random.Xoshiro(3)
    inside = map(1:500) do _
        u = rand(rng, 50)
        F = [mean(u .<= zi) for zi in z]
        all(lo .<= F .<= hi)
    end
    @test 0.9 < mean(inside) <= 1
end

@testset "loo_compare and stacking_weights" begin
    rng = Random.Xoshiro(9)
    a = -1 .+ 0.1 .* randn(rng, 200)
    b = a .- 0.05 .+ 0.1 .* randn(rng, 200)
    c = loo_compare(["a" => a, "b" => b])
    @test c.elpd_diff[1] == 0 && c.se_diff[1] == 0 && ismissing(c.p_better[1])
    @test c.elpd_diff[2] ≈ sum(b .- a)
    @test c.se_diff[2] ≈ sqrt(200 * var(b .- a))
    @test c.p_better[2] < 0.01
    @test loo_compare(["a" => a, "b" => b]; reference = "b").elpd_diff[1] ≈ sum(a .- b)
    # identical models share the weight; a dominated model gets none
    @test stacking_weights(hcat(a, a)) ≈ [0.5, 0.5]
    @test stacking_weights(hcat(a, a .- 5))[1] > 0.999
    # each model better on its own half: weight near 1/2 each
    x = vcat(fill(0.0, 100), fill(-3.0, 100)); y = reverse(x)
    @test stacking_weights(hcat(x, y)) ≈ [0.5, 0.5] atol = 0.01
end
