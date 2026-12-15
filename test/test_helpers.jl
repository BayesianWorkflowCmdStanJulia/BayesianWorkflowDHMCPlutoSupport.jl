# The DynamicHMC helpers moved from the notebooks: diagnostics, sampling variants,
# approximations and SBC.

using BayesianWorkflowDHMCPlutoSupport: ForwardDiff

struct NormalMean
    y::Vector{Float64}
end
(m::NormalMean)(θ) = sum(logpdf.(Normal(θ.mu, θ.sigma), m.y)) + logpdf(Normal(0, 10), θ.mu) +
    logpdf(Exponential(1), θ.sigma)

@testset "helpers moved from the notebooks" begin
    rng = Xoshiro(1)
    y = 1.0 .+ 2.0 .* randn(rng, 50)
    m = NormalMean(y)
    t = as((mu = asℝ, sigma = asℝ₊))

    @testset "summaries and diagnostics" begin
        r = dhmc_sample(m, t; ndraws = 500, rng = Xoshiro(2))
        post = posterior_df(r)
        @test divergences(r) == count(divergent_draws(r))
        @test length(divergent_draws(r)) == nrow(post)
        d = diagnostics(r, ["mu", "sigma"])
        @test d.variable == ["mu", "sigma"]
        @test all(d.rhat .< 1.05)
        @test isapprox(d.mean[1], mean(y); atol = 0.2)
        @test_throws ArgumentError diagnostics(r, ["nope"])
        pm = post_means(post, t)
        @test pm.mu ≈ mean(post.mu) && pm.sigma ≈ mean(post.sigma)
        lp = lp_draws(r, m)
        @test length(lp) == nrow(post) && all(isfinite, lp)
    end

    @testset "sampling variants" begin
        init = stan_init(Xoshiro(3), t; mu = 0.5)
        @test init.mu == 0.5 && init.sigma > 0
        r = dhmc_sample_inits(m, t, [init, (mu = 1.0, sigma = 1.0)]; ndraws = 200, rng = Xoshiro(4))
        @test length(r.chains) == 2 && length(r.elapsed) == 2
        res = dhmc_sample_stan_inits(m, t; nchains = 2, ndraws = 200, rng = Xoshiro(5))
        @test length(res.r.chains) == 2 && isempty(res.failed)
        # a hand-written gradient against ForwardDiff
        function f(θ)
            r = y .- θ.mu
            v = -sum(abs2, r) / (2θ.sigma^2) - length(y) * log(θ.sigma) - θ.mu^2 / 200 - θ.sigma
            v, Dict(:mu => sum(r) / θ.sigma^2 - θ.mu / 100,
                :sigma => sum(abs2, r) / θ.sigma^3 - length(y) / θ.sigma - 1)
        end
        ℓ = TransformedLogDensity(t, m)
        g = ManualGradient(ℓ, f)
        x = [0.3, -0.2]
        lp, G = LogDensityProblems.logdensity_and_gradient(g, x)
        lp_fd(x) = (θ = TransformVariables.transform(t, x); f(θ)[1] + x[2])
        @test G ≈ ForwardDiff.gradient(lp_fd, x)
        @test lp ≈ lp_fd(x)
        rg = dhmc_sample_gradient(g, t; ndraws = 300, nchains = 2, rng = Xoshiro(6))
        @test isapprox(mean(posterior_df(rg).mu), mean(y); atol = 0.3)
    end

    @testset "approximations" begin
        X = randn(Xoshiro(7), 2, 5)
        df = draws_df(t, X)
        @test names(df) == ["mu", "sigma"] && df.sigma ≈ exp.(X[2, :])
        lpu = unconstrained_logdensity(m, t)
        @test lpu([0.0, 0.0]) ≈ m((mu = 0.0, sigma = 1.0))
        runs = optim_runs(m, t; starts = 4)
        @test nrow(runs) == 4 && all(runs.converged)
        θ̂ = optim_init(m, t; starts = 3)
        @test θ̂.mu ≈ runs.θ[argmax(runs.lp)].mu atol = 1e-4
        la = dhmc_laplace(m, t; ndraws = 2000, rng = Xoshiro(8))
        @test la.converged && isapprox(mean(la.post.mu), mean(y); atol = 0.2)
        @test laplace_pareto_k(m, t, θ̂) < 0.7
        a = advi(m, t; n_mc = 100, draws = 1000, rng = Xoshiro(9))
        @test isapprox(mean(a.mu), mean(y); atol = 0.3) && "log_g__" in names(a)
        af = advi(m, t; family = :fullrank, n_mc = 100, draws = 1000, rng = Xoshiro(9))
        @test isapprox(mean(af.mu), mean(y); atol = 0.3)
        p = pathfinder(m, t; init = [3.0, 1.0], draws = 1000, rng = Xoshiro(10))
        @test isapprox(mean(p.mu), mean(y); atol = 0.3) && "lp_approx__" in names(p)
    end

    @testset "dhmc_sbc_run" begin
        generate(rng) = (mu = randn(rng); ((mu = mu,), (y = mu .+ randn(rng, 10),)))
        model(d) = θ -> sum(logpdf.(Normal(θ.mu, 1), d.y)) + logpdf(Normal(), θ.mu)
        res = dhmc_sbc_run(model, as((mu = asℝ,)), generate, 4; vars = [:mu], M = 20,
            ndraws = 100, nchains = 2)
        @test nrow(res) == 4 && all(0 .<= res.rank .<= 20)
        @test names(res) == ["sim", "variable", "rank", "truth", "mean", "sd", "divergent", "max_rhat"]
    end

    @testset "draws_nt" begin
        r = dhmc_sample(m, t; ndraws = 200, nchains = 2, rng = Xoshiro(13))
        nts = draws_nt(r)
        @test length(nts) == 400 && [θ.mu for θ in nts] ≈ posterior_df(r).mu
    end
end
