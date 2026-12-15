# Simulation-based calibration checking with DynamicHMC.jl (the counterpart of CmdStan's `sbc_run`).

"""
    dhmc_sbc_run(model, t, generate, S; vars, M = 100, ndraws = 1000, nchains = 4,
                 seed = 1, ntasks = 1, derived = identity, fit = nothing, kwargs...) -> DataFrame

Simulation-based calibration checking with DynamicHMC.jl: the counterpart of `sbc_run`
of BayesianWorkflowCmdStanPlutoSupport, with the same arguments where possible and the
same result.

* `generate(rng)` returns `(truth, data)`: the true values of the test quantities (a
  NamedTuple) and a simulated dataset, as for `sbc_run`.
* `model(data)` builds the model (a callable log density) for a dataset; `t` is its
  transformation. These two take the place of `sbc_run`'s `StanModel`.
* Each dataset is fit with `dhmc_sample(model(data), t; ndraws, nchains, rng, kwargs...)`
  (`ndraws` per chain, Stan's `num_samples`); `kwargs` are passed on (`init`, `ad`,
  `warmup_stages`). `derived(post)` may add columns to the draws, e.g. the parameters
  Stan declares with `offset`/`multiplier`.
* `fit`, if given, replaces NUTS (`sbc_run`'s `sampler`): `fit(m, t, rng)` returns a
  DataFrame of draws, e.g. of an ADVI approximation; there are then no divergences and
  `max_rhat` is `NaN`.
* The draws are thinned to `M` equally spaced draws, and the rank of each true value among
  them, in `0:M`, is `sbc_rank(truth, draws)`.

The `S` datasets are drawn one after another from `Xoshiro(seed)`; dataset `s` is fit with
`Xoshiro(seed + s)` and ranked with `Xoshiro(seed + 100_000 + s)`, as in `sbc_run`. A fit that
throws an error is left out. With `ntasks > 1` the fits run in `ntasks` tasks on Julia's
threads (after the first fit, which runs alone); the result does not depend on `ntasks`.
(With Julia 1.13 on macOS, long multithreaded runs crashed Julia now and then, in the garbage
collector, so the notebooks use the default `ntasks = 1`.)

Returns a DataFrame with one row per simulation and variable: `sim`, `variable`, `rank`,
`truth`, `mean` and `sd` (of all draws), `divergent` (the number of divergent transitions
of the fit) and `max_rhat` (the largest R̂ over `vars`).
"""
function dhmc_sbc_run(model, t, generate, S::Integer; vars, M::Integer = 100,
        ndraws::Integer = 1000, nchains::Integer = 4, seed::Integer = 1, ntasks::Integer = 1,
        derived = identity, fit = nothing, kwargs...)
    rng = Xoshiro(seed)
    sims = [generate(rng) for _ in 1:S]
    function one_sim(s)
        truth, data = sims[s]
        m = model(data)
        frng = Xoshiro(seed + s)
        res = try
            if isnothing(fit)
                r = dhmc_sample(m, t; ndraws, nchains, rng = frng, kwargs...)
                (post = derived(posterior_df(r)), div = divergences(r), nch = nchains)
            else
                (post = derived(fit(m, t, frng)), div = 0, nch = 0)
            end
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        isnothing(res) && return NamedTuple[]
        (; post, div, nch) = res
        n = nrow(post)
        keep = round.(Int, range(1, n; length = min(M, n)))
        mr = nch > 1 ? maximum(v -> rhat(reshape(Float64.(post[!, string(v)]), :, nch)), vars) : NaN
        rrng = Xoshiro(seed + 100_000 + s)
        map(vars) do v
            x = post[!, string(v)]
            tv = truth[Symbol(v)]
            (sim = s, variable = string(v), rank = sbc_rank(tv, x[keep]; rng = rrng),
             truth = tv, mean = mean(x), sd = std(x), divergent = div, max_rhat = mr)
        end
    end
    results = Vector{Vector{NamedTuple}}(undef, S)
    # the first fit runs alone, so the code is compiled once
    S >= 1 && (results[1] = one_sim(1))
    next = Threads.Atomic{Int}(2)
    @sync for _ in 1:max(ntasks, 1)
        Threads.@spawn while true
            s = Threads.atomic_add!(next, 1)
            s > S && break
            results[s] = one_sim(s)
        end
    end
    DataFrame(reduce(vcat, results; init = NamedTuple[]))
end
