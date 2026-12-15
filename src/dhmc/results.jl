# DynamicHMC results in the layout the notebooks use for CmdStan.jl fits.

"""
    posterior_df(r::DHMCResult) -> DataFrame

The draws as a `DataFrame` with one column per parameter element, chains
stacked; the same layout as `posterior_df` of a CmdStan.jl fit, so
`model_summary` and the plotting code work unchanged. The elapsed time of the
run is kept as the metadata `"dhmc_elapsed"` (see [`dhmc_elapsed`](@ref)).
"""
function posterior_df(r::DHMCResult)
    A = draws_array(r)
    nd, nc, np = size(A)
    df = DataFrame(reshape(A, nd * nc, np), r.names)
    metadata!(df, "dhmc_elapsed", dhmc_elapsed(r); style = :note)
end

"""
    compare_posteriors(post, post_ref, params = nothing; labels = ("dhmc", "stan"))
        -> DataFrame

Mean and standard deviation of each parameter column in two posterior
`DataFrame`s (e.g. `posterior_df` of a DynamicHMC result and of a CmdStan.jl
fit), and `z`: the difference of the means in units of the reference's
standard deviation. `params` (Strings or Symbols) defaults to the columns the
two have in common. A name also selects the elements of a container: `:a`
selects `"a.1"`, `"a.2"`, ….
"""
function compare_posteriors(post::DataFrame, post_ref::DataFrame, params = nothing;
        labels = ("dhmc", "stan"))
    common = filter(in(names(post_ref)), names(post))
    cols = isnothing(params) ? common :
        filter(n -> any(p -> n == p || startswith(n, p * "."), string.(params)), common)
    m1, m2 = [mean(post[!, c]) for c in cols], [mean(post_ref[!, c]) for c in cols]
    s1, s2 = [std(post[!, c]) for c in cols], [std(post_ref[!, c]) for c in cols]
    l1, l2 = labels
    DataFrame("parameters" => cols, "mean_$l1" => m1, "mean_$l2" => m2,
        "sd_$l1" => s1, "sd_$l2" => s2, "z" => (m1 .- m2) ./ s2)
end

"""
    compare_transformed(res, post, g; name = "u", from = "theta")

For a parameter without a mean (e.g. Cauchy): compare `g` of the draws of column
`from` of both posteriors, the DynamicHMC draws `post` and the Stan fit of
`res`, a result of `compare_with_stan` (needs `using CmdStan`). Returns `res`
with its `comparison` replaced.
"""
function compare_transformed(res, post::DataFrame, g; name = "u", from = "theta")
    p1 = DataFrame(name => g.(post[!, from]))
    p2 = DataFrame(name => g.(posterior_df(res.fit)[!, from]))
    merge(res, (comparison = insertcols!(compare_posteriors(p1, p2), 1, :model => res.timing.model),))
end
