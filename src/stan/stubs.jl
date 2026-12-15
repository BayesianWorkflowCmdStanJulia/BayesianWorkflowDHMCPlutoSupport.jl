# Functions implemented in the CmdStan extension (ext/CmdStanExt.jl), loaded with
# `using CmdStan`. Without CmdStan.jl they have no methods; an error hint (see
# `cmdstan_error_hint`, registered in `__init__`) says to load it.

"""
    fit_summary(fit::StanResult, pars = nothing; kwargs...) -> DataFrame

CmdStan's `stansummary` of `fit` as a `DataFrame`, restricted to `pars`
(Symbols or Strings) when given. A name selects the scalar of that name and
every element of a container (`:b` selects `"b[1]"`, `"b[2]"`, …). Names
that are not in the summary are ignored. Keywords go to `stan_summary`
(e.g. `percentiles = [5.5, 50, 94.5]`).

Replaces v10's `describe(m, [:a, :b])`.

Implemented in the CmdStan extension: needs `using CmdStan`.
"""
function fit_summary end

"""
    compare_with_stan(name, prog, data, post; method = Sample(),
                      params = Symbol.(names(post)), kwargs...)
        -> (comparison, timing, fit, model, dropped_chains)

Compile the Stan program `prog` and run it with CmdStan.jl (`kwargs` go to
`stan`, e.g. `seed` or `init`), then compare its posterior with the DynamicHMC
draws `post` (see [`compare_posteriors`](@ref)).

* `comparison`: the `compare_posteriors` table, with a first column `model = name`.
* `timing`: a NamedTuple of elapsed seconds, a row of a timing table:
  * `dhmc_s`: the DynamicHMC run, chains one after another (`dhmc_elapsed(post)`;
    `missing` when `post` has no time, e.g. draws from a quadratic approximation).
  * `stan_s`: the CmdStan run, chains in parallel.
  * `stan_chains_s`: Stan's own time of the chains (warmup and sampling), summed:
    the time the chains would take one after another, as `dhmc_s`.
  * `stan_compile_s`: compiling the Stan program; close to 0 when CmdStan.jl
    reuses an executable it built earlier.
* `fit`: the CmdStan.jl result; `model`: the compiled `StanModel`.
* `dropped_chains`: the Stan chains left out of the comparison because they
  have fewer draws than asked for (a chain that stopped early or failed, e.g.
  with `throw_on_error = false`); usually empty. `posterior_df(fit)` and
  `draws_matrix(fit, name)` leave them out too, with a warning.

Implemented in the CmdStan extension: needs `using CmdStan` and a CmdStan installation.
"""
function compare_with_stan end

"""
    stanc_warnings(source::AbstractString; pedantic = true) -> String
    stanc_warnings(m::StanModel; pedantic = true) -> String

The warnings stanc gives for a Stan program, with `--warn-pedantic` when
`pedantic = true` (as cmdstanr's `cmdstan_model(file, pedantic = TRUE)`).
Returns an empty string when there are none. Throws an `ErrorException` with
stanc's message if the program does not compile.

Implemented in the CmdStan extension: needs `using CmdStan` and a CmdStan installation.
"""
function stanc_warnings end

const CMDSTAN_FUNCTIONS = (:fit_summary, :compare_with_stan, :stanc_warnings)

function cmdstan_error_hint(io, exc, argtypes, kwargs)
    f = exc.f
    if f isa Function && nameof(f) in CMDSTAN_FUNCTIONS && parentmodule(f) === (@__MODULE__) &&
            Base.get_extension((@__MODULE__), :CmdStanExt) === nothing
        print(io, "\n$(nameof(f)) needs CmdStan.jl: load it with `using CmdStan` ",
            "(running a Stan model also needs a CmdStan installation).")
    end
end
