# Example

A model is a callable struct holding the data, which returns the log density for a
NamedTuple of parameters; a TransformVariables.jl transformation takes the place of
Stan's constraints. The linear regression of the first pass through the workflow, on
simulated data:

```julia
using CairoMakie
using BayesianWorkflowDHMCPlutoSupport     # also loads DynamicHMC.jl

Random.seed!(1)
x = randn(100)
y = 1.0 .+ 0.5 .* x .+ 0.8 .* randn(100)

struct LinReg
    x::Vector{Float64}
    y::Vector{Float64}
end
(m::LinReg)(θ) = logpdf(Normal(0, 2), θ.a) + logpdf(Normal(0, 1), θ.b) +
    logpdf(Exponential(1), θ.sigma) +
    loglikelihood(MvNormal(θ.a .+ θ.b .* m.x, θ.sigma), m.y)

r = dhmc_sample(LinReg(x, y), as((a = asℝ, b = asℝ, sigma = asℝ₊)))
dhmc_summary(r)
rhat(draws_matrix(r, "b")), ess_tail(draws_matrix(r, "b"))

post = posterior_df(r)
trankplot(post, "b")
```

The same model with Stan, to check the translation:

```julia
using CmdStan

stan_linreg = "
data { int N; vector[N] x; vector[N] y; }
parameters { real a; real b; real<lower=0> sigma; }
model {
    a ~ normal(0, 2);
    b ~ normal(0, 1);
    sigma ~ exponential(1);
    y ~ normal(a + b * x, sigma);
}"

res = compare_with_stan("linreg", stan_linreg, (N = 100, x, y), post)
res.comparison
```
