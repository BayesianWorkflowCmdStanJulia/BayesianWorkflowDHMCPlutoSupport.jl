# compare_with_stan; the methods for CmdStan.jl results are tested in BayesianWorkflow.jl.
@testset "compare_with_stan" begin
    if haskey(ENV, "CMDSTAN")
        stan_model = "
        data { int N; vector[N] y; }
        parameters { real mu; real<lower=0> sigma; vector[2] b; }
        model { mu ~ normal(0, 5); sigma ~ exponential(1); b ~ normal(0, 1);
                y ~ normal(mu, sigma); }"
        Random.seed!(1)
        data = (N = 50, y = randn(50) .+ 3)
        tm = TestModel(data.y)
        t = as((mu = asℝ, sigma = asℝ₊, b = as(Vector, 2)))
        post = posterior_df(dhmc_sample(tm, t; rng = Xoshiro(1)))
        res = compare_with_stan("complete", stan_model, data, post; seed = 1)
        @test isempty(res.dropped_chains)
        @test res.comparison.model == fill("complete", 4)
        @test names(res.comparison) ==
            ["model", "parameters", "mean_dhmc", "mean_stan", "sd_dhmc", "sd_stan", "z"]
        @test all(abs.(res.comparison.z) .< 0.3)
        @test keys(res.timing) == (:model, :dhmc_s, :stan_s, :stan_chains_s, :stan_compile_s)
        @test res.timing.dhmc_s > 0 && res.timing.stan_chains_s > 0
        @test res.fit isa StanResult && res.model isa StanModel

        rc = compare_transformed(res, post, x -> 2x; labels = ("dhmc", "stan"), from = "mu")
        @test rc.comparison.parameters == ["u"]
        @test rc.comparison.mean_stan[1] ≈ 2 * mean(posterior_df(res.fit).mu)
    else
        @info "CMDSTAN not set: skipping the CmdStan.jl tests"
    end
end
