# The draws of a DynamicHMC result as NamedTuples, for posterior predictive checks.

"""
    draws_nt(r::DHMCResult) -> Vector{NamedTuple}

The draws of `r` as NamedTuples of the parameters (on the constrained scale),
chains stacked as in `posterior_df(r)`.
"""
draws_nt(r::DHMCResult) = [TransformVariables.transform(r.transformation, ch.posterior_matrix[:, s])
    for ch in r.chains for s in axes(ch.posterior_matrix, 2)]
