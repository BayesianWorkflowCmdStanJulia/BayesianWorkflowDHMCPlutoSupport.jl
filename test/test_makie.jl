using CairoMakie

@testset "Makie extension" begin
    @test Base.get_extension(BayesianWorkflowDHMCPlutoSupport, :MakieExt) !== nothing

    Random.seed!(1)
    df = DataFrame(a = randn(4000), b = randn(4000))   # 4 chains of 1000 draws

    f = trankplot(df, "a")
    @test f isa Figure
    ax = only(filter(x -> x isa Axis, f.content))
    @test length(ax.scene.plots) == 4 * 81

    @test plot_chains(df, [:a, :b]) isa Figure
    f = pairplot(df)
    @test f isa Figure
    @test length(filter(x -> x isa Axis, f.content)) == 4
    @test pairplot(df[1:200, :]; diag = :name, lower = :scatter) isa Figure
    @test_throws ArgumentError pairplot(df; diag = :hist)

    s, f = plot_model_coef(df, [:a, :b]; mname="m")
    @test f isa Figure
    @test s[1].a.lower < s[1].a.mean < s[1].a.upper
    s, f = plot_model_coef("m" => df, [:a])
    @test f isa Figure

    sbc = DataFrame(variable = repeat(["a", "b"]; inner = 200), rank = rand(0:99, 400))
    @test sbc_plot(sbc; M = 99) isa Figure
    @test sbc_plot(sbc; M = 99, kind = :hist) isa Figure
    f = Figure()
    @test pit_ecdf!(Axis(f[1, 1]), rand(Xoshiro(1), 200)) isa Bool
    @test pit_ecdf!(Axis(f[1, 2]), rand(Xoshiro(1), 200); difference = true) isa Bool
    @test reliability_diagram!(Axis(f[2, 1]), rand(Xoshiro(2), 100), rand(Xoshiro(3), 100) .< 0.5; nsim = 50) isa Axis
    @test rootogram!(Axis(f[2, 2]), rand(Xoshiro(4), 0:5, 20, 30), rand(Xoshiro(5), 0:5, 30); maxy = 8) isa Axis
    post_ps = DataFrame(a = randn(Xoshiro(6), 1000), lprior = randn(Xoshiro(7), 1000), log_lik = randn(Xoshiro(8), 1000))
    @test powerscale_dens(post_ps, ["a"]) isa Figure
end

@testset "plot_model_coef with several DataFrames" begin
    df1 = DataFrame(a = randn(100), b = randn(100))
    df2 = DataFrame(a = randn(100), c = randn(100))
    s, f = plot_model_coef(["m1" => df1, "a_long_model_name" => df2], [:a, :b])
    @test length(s) == 2
    @test f isa Figure
end

@testset "plot_model_coef with a long model name" begin
    # label padding used to be negative here (ArgumentError from repeat)
    df = DataFrame(a = randn(100))
    s, f = plot_model_coef(df, [:a]; mname="a_long_model_name")
    @test f isa Figure
end

@testset "plot_model_coef with labels" begin
    df = DataFrame(a = randn(100), b = randn(100))
    s, f = plot_model_coef(df, [:a, :b]; mname = "m", labels = ["a: first", "b: second"])
    ax = only(filter(x -> x isa Axis, f.content))
    ticks = ax.yticks[][2]
    @test any(endswith("a: first"), ticks) && any(endswith("b: second"), ticks)
    @test_throws ArgumentError plot_model_coef(df, [:a, :b]; labels = ["only one"])
end
