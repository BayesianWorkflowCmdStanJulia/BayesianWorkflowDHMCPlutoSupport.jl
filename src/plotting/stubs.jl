function plot_model_coef(df::DataFrame, pars::Vector{Symbol};
    mname="", fig="", title="", labels=nothing)

  if length(mname) > 9
    mname = mname[1:9]
  end
 
  s = Vector{NamedTuple}(undef, 1)
  for mindx in 1:1
    m, l, u = estimparam(df)
    d = Dict{Symbol, NamedTuple}()
    for (indx, par) in enumerate(names(df))
      d[Symbol(par)] = (mean=m[indx], lower=l[indx], upper=u[indx])
    end
    s[mindx] =   (; d...)
  end

  plot_model_coef(s, pars; mnames=[mname], fig, title, labels)
end

function plot_model_coef(p::Pair{String, DataFrame}, pars::Vector{Symbol};
    fig="", title="", labels=nothing)

  mname = p.first
  if length(mname) > 9
    mname = mname[1:9]
  end
 
  s = Vector{NamedTuple}(undef, 1)
  for mindx in 1:1
    m, l, u = estimparam(p.second)
    d = Dict{Symbol, NamedTuple}()
    for (indx, par) in enumerate(names(p.second))
      d[Symbol(par)] = (mean=m[indx], lower=l[indx], upper=u[indx])
    end
    s[mindx] =   (; d...)
  end

  plot_model_coef(s, pars; mnames=[mname], fig, title, labels)
end

"""
    plot_model_coef(models::Vector{<:Pair{String, DataFrame}}, pars; fig = "", title = "", labels = nothing)

Compare the coefficients `pars` of several models, each given as
`name => draws`, e.g. `["m5.1" => post5_1_df, "m5.2" => post5_2_df]`. The
DataFrame version of the method for a vector of Stan fits. Model names are
shortened to 9 characters.
"""
function plot_model_coef(models::Vector{<:Pair{String, DataFrame}}, pars::Vector{Symbol};
    fig="", title="", labels=nothing)
  s = Vector{NamedTuple}(undef, length(models))
  for (i, (_, df)) in enumerate(models)
    m, l, u = estimparam(df)
    s[i] = NamedTuple(Symbol(par) => (mean = m[j], lower = l[j], upper = u[j])
      for (j, par) in enumerate(names(df)))
  end
  mnames = [first(name, 9) for (name, _) in models]
  plot_model_coef(s, pars; mnames, fig, title, labels)
end


"""

Create a trankplot.

$(SIGNATURES)

## Positional arguments
```julia
* `df::DataFrame` # DataFrame holding the draws
* `param::AbstractString` # Symbol to use
```

## Keyword arguments
```julia
* `bins = 40` # Number of bins
* `n_draws = 1000` # Number of draws in df
* `n_chains = 4` # Number of chains appended in df
* `n_eff = 0` # Effective number of samples
```

"""
function trankplot() end


"""

Plot the traces and densities of the chains.

$(SIGNATURES)

## Positional arguments
```julia
* `df::DataFrame` # DataFrame holding the draws
* `pars::Vector{Symbol}` # Vector of Symbols or Strings to be included
```

## Keyword arguments
```julia
* `no_of_chains = 4` # Number of chains
* 'no_of_draws = 1000' # Number of draws (after warmup) in each chain
```

KernelDensity.jl keyword arguments are passed on to `kde()`.

"""
function plot_chains() end


"""

Pairplot

$(SIGNATURES)

As rethinking's `pairs()`: the densities on the diagonal, scatter plots of at most `n` rows
above it and the correlations below it. With `diag = :name, lower = :scatter` it looks like
base R's `pairs()` instead: the column names on the diagonal and scatter plots on both sides.

## Positional arguments
```julia
* `df::DataFrame` # DataFrame holding the values
```

## Keyword arguments
```julia
* `diag = :density`                  # :density or :name
* `lower = :cor`                     # :cor or :scatter
* `n = 200`                          # the most rows in each scatter plot
* `stride = 1`                       # use every stride-th row
* `color = (:darkblue, 0.5)`, `markersize = 6`, `fsize = default_figure_resolution`
```

"""
function pairplot() end


"""
# getellipsepoints

Plot confidence intervals of a covariance matrix.

$(SIGNATURES)

Extended by the Makie extension.

"""
function getellipsepoints() end

function _getellipsepoints() end

"""
    sbc_plot(sbc; M = 100, kind = :ecdf_diff, prob = 0.95, bins = 20, ncols = 3, size = nothing)

SBC plot of the ranks in `sbc`, a DataFrame with columns `variable` and `rank`
(the ranks of `sbc_rank`, one row per simulation and variable), one panel per variable (Figures 14.3 and 14.4 of the book).
`kind = :hist` gives rank histograms with the approximate 95% range of a bin count for
uniform ranks; `kind = :ecdf_diff` gives the ECDF of the ranks minus the uniform
CDF with a simultaneous `prob` band. Ranks are in `0:M`. Needs a Makie backend.
"""
function sbc_plot() end


"""
    pit_ecdf!(ax, pit; difference = false, prob = 0.95) -> Bool

The ECDF of the PIT values `pit` in Makie axis `ax`, with the simultaneous
`prob` band of `pit_ecdf_band` for uniform values; with `difference = true`
the ECDF minus the uniform CDF (as bayesplot's `ppc_pit_ecdf(..., plot_diff = TRUE)`).
The ECDF is blue when it stays inside the band, red otherwise; returns whether
it does. Needs a Makie backend.
"""
function pit_ecdf! end

"""
    rootogram!(ax, yrep, y; maxy = 400) -> ax

A rootogram-style check of count data in Makie axis `ax`: for each count
`0:maxy` the frequency in the replicated datasets `yrep` (draws × observations;
mean and 95% interval) against the observed frequency in `y`, red where it is
outside the interval. Needs a Makie backend.
"""
function rootogram! end

"""
    reliability_diagram!(ax, p, y; nsim = 1000, rng = Xoshiro(1)) -> ax

A reliability diagram (calibration plot) of predicted probabilities `p` for the
0/1 outcomes `y` in Makie axis `ax`: the isotonic (`pav`) calibration curve
(red) with a 90% band of curves for outcomes simulated from `p` (as the
reliabilitydiag R package), and a histogram of `p`. Needs a Makie backend.
"""
function reliability_diagram! end

"""
    powerscale_dens(post, vars; alphas = (0.5, 1.0, 2.0), xlims = nothing) -> Figure

Power-scaling sensitivity of the marginal posteriors of `vars` (as priorsense's
`powerscale_plot_dens`): the densities of the draws `post` reweighted by PSIS for
the prior (column `lprior`) or the likelihood (column `log_lik`, the total log
likelihood of each draw) raised to the powers `alphas`, with the Pareto k of the
weights. `xlims`, if given, has one `(lo, hi)` per variable. Needs a Makie backend.
"""
function powerscale_dens end


export
    plot_model_coef,
    trankplot,
    plot_chains,
    pairplot,
    sbc_plot,
    getellipsepoints,
    _getellipsepoints,
    pit_ecdf!,
    rootogram!,
    reliability_diagram!,
    powerscale_dens
