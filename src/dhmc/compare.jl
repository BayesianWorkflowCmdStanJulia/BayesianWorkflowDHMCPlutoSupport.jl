# Pointwise log likelihoods for PSIS and WAIC (`psisloo`, `waic`, `loo_compare`).

"""
    pointwise_loglik(f, r::DHMCResult) -> Matrix{Float64}

The pointwise log likelihood, draws × observations, for PSIS and WAIC: row `s`
is `f(θ)` for draw `s`, with `θ` the NamedTuple of parameters of that draw.
`f` returns the log likelihood of each observation, as the `log_lik` vector in
a Stan program's `generated quantities` block does. Draws are in the order of
`posterior_df(r)` (chains stacked).

The result can be passed to `psisloo` and `waic`.

### Example
```julia
loglik_terms(m::M11_10, θ) = [poisson_log_lpmf(m.tools[i], θ.a[m.cid[i]] + θ.b[m.cid[i]] * m.P[i])
                              for i in eachindex(m.tools)]
ll11_10 = pointwise_loglik(θ -> loglik_terms(m11_10, θ), r11_10)
psisloo(ll11_10)
```
"""
function pointwise_loglik(f, r::DHMCResult)
    rows = [f(TransformVariables.transform(r.transformation, ch.posterior_matrix[:, d]))
            for ch in r.chains for d in axes(ch.posterior_matrix, 2)]
    Matrix{Float64}(permutedims(reduce(hcat, rows)))
end
