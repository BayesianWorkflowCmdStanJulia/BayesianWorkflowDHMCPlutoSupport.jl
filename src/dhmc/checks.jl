# Posterior summaries and predictive checks shared by several notebooks.

"""
    draws_nt(r::DHMCResult) -> Vector{NamedTuple}

The draws of `r` as NamedTuples of the parameters (on the constrained scale),
chains stacked as in `posterior_df(r)`.
"""
draws_nt(r::DHMCResult) = [TransformVariables.transform(r.transformation, ch.posterior_matrix[:, s])
    for ch in r.chains for s in axes(ch.posterior_matrix, 2)]

"""
    spin(x; lower = nothing, upper = nothing, conf = 0.95) -> (lo, hi)

The shortest posterior interval of the draws `x` containing a fraction `conf`
of them (as `spin` of the R package SHORTH). `lower` and `upper` add a known
bound of the support as an extra draw, so that an interval can reach it.
"""
function spin(x; lower = nothing, upper = nothing, conf = 0.95)
    x = sort(vec(x))
    lower === nothing || (x = [lower; x])
    upper === nothing || (x = [x; upper])
    n = length(x)
    gap = round(Int, conf * n)
    width = x[(gap + 1):n] .- x[1:(n - gap)]
    i = argmin(width)
    (x[i], x[i + gap])
end

"""
    pav(y) -> Vector{Float64}

Isotonic regression by the pool-adjacent-violators algorithm: the
non-decreasing sequence closest (in least squares) to `y`, e.g. the 0/1
outcomes ordered by their predicted probability, for a reliability diagram
(see `reliability_diagram!`).
"""
function pav(y)
    v, wt = Float64[], Int[]
    for yi in y
        push!(v, yi); push!(wt, 1)
        while length(v) > 1 && v[end - 1] > v[end]
            w = wt[end - 1] + wt[end]
            v[end - 1] = (v[end - 1] * wt[end - 1] + v[end] * wt[end]) / w
            wt[end - 1] = w
            pop!(v); pop!(wt)
        end
    end
    reduce(vcat, fill.(v, wt))
end

"""
    pit_discrete(yrep, y, W; rng = Xoshiro(1)) -> Vector{Float64}

Randomized PIT values of discrete observations `y`: for each observation `i`
the weighted proportion of replicates `yrep[:, i]` below `y[i]`, plus a uniform
random fraction of the weight of the replicates equal to `y[i]`. `W` (draws ×
observations) holds the weights of the draws: equal weights for the
posterior predictive PIT, PSIS-LOO weights for LOO-PIT.
"""
pit_discrete(yrep, y, W; rng::AbstractRNG = Xoshiro(1)) =
    [sum(W[:, i] .* (yrep[:, i] .< y[i])) + rand(rng) * sum(W[:, i] .* (yrep[:, i] .== y[i])) for i in eachindex(y)]
