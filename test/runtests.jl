using BayesianWorkflowDHMCPlutoSupport
using Test

# Before CmdStan.jl is loaded: the package works without it
@testset "Without CmdStan.jl" begin
    @test Base.get_extension(BayesianWorkflowDHMCPlutoSupport, :CmdStanExt) === nothing
    @test !isdefined(@__MODULE__, :StanModel)
    err = try
        compare_with_stan("m", "", nothing, DataFrame())
    catch e
        e
    end
    @test err isa MethodError
    @test occursin("using CmdStan", sprint(showerror, err))
    @test_throws MethodError stanc_warnings("parameters { real mu; } model { }")
end

using CmdStan

@testset "BayesianWorkflowDHMCPlutoSupport" begin
    @test Base.get_extension(BayesianWorkflowDHMCPlutoSupport, :CmdStanExt) !== nothing
    include(joinpath(@__DIR__, "test_general.jl"))
    include(joinpath(@__DIR__, "test_comparison.jl"))
    include(joinpath(@__DIR__, "test_loo.jl"))
    include(joinpath(@__DIR__, "test_diagnostics.jl"))
    include(joinpath(@__DIR__, "test_sbc.jl"))
    include(joinpath(@__DIR__, "test_makie.jl"))
    include(joinpath(@__DIR__, "test_cmdstan.jl"))
    include(joinpath(@__DIR__, "test_dhmc.jl"))
    include(joinpath(@__DIR__, "test_helpers.jl"))
end
