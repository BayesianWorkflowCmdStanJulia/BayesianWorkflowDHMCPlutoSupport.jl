# BayesianWorkflowDHMCPlutoSupport.jl

[![CI](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl)
[![Docs dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflowDHMCPlutoSupport.jl/dev/)

The support package of the [BayesianWorkflowDHMCPluto.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPluto.jl) notebooks, which work through *Bayesian Workflow* (Gelman, Vehtari, McElreath et al.) with [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl) and [Pluto](https://plutojl.org). It re-exports [BayesianWorkflow.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflow.jl), the shared base of the three notebook projects (the datasets, via `bw_datadir`, summaries, convergence diagnostics, PSIS-LOO, simulation-based calibration and the plots), and adds only the DynamicHMC.jl code. The models are translations of the Stan models in [BayesianWorkflowCmdStanPluto.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowCmdStanPluto.jl).

## Usage

To work through the book, use the [BayesianWorkflowDHMCPluto.jl](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPluto.jl) notebooks: their project depends on this package, and each notebook loads it with one `using` line. Installing that project installs this package from the registry; [Running the notebooks](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflow.jl/dev/#Running-the-notebooks) shows the steps.

The [BayesianWorkflow.jl documentation](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflow.jl/dev/) describes the three notebook projects and how the packages fit together.

## Installation

The package is in the General registry:

```
julia> using Pkg
julia> Pkg.add("BayesianWorkflowDHMCPlutoSupport")
```

To change the package itself, clone it:

```
$ cd ~/.julia/dev
$ git clone https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl.git BayesianWorkflowDHMCPlutoSupport
$ cd BayesianWorkflowDHMCPlutoSupport
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

This installs BayesianWorkflow.jl from the registry. To change both packages together, clone BayesianWorkflow.jl as well and run `Pkg.develop(path = "../BayesianWorkflow")` in the package's environment.

Julia 1.11 or later. The DynamicHMC.jl models need nothing else. Only `compare_with_stan`, which runs the Stan version of a model to check a translation, needs CmdStan.jl (`using CmdStan`, a weak dependency that activates this package's CmdStan extension) and a CmdStan installation (≥ 2.40).

## Documentation

The [documentation](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflowDHMCPlutoSupport.jl/dev/) has:

* [Contents](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflowDHMCPlutoSupport.jl/dev/contents/): the DynamicHMC.jl functions and their Stan counterparts;
* [Example](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflowDHMCPlutoSupport.jl/dev/example/): a linear regression with DynamicHMC.jl, and the same model with Stan;
* [Functions](https://bayesianworkflowcmdstanjulia.github.io/BayesianWorkflowDHMCPlutoSupport.jl/dev/functions/): the reference of the package's functions.

## License

The code in this package is released under the [MIT License](LICENSE.md). The datasets come with BayesianWorkflow.jl and remain under the terms of their original sources.

## Questions and issues

Please open an [issue](https://github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl/issues) for problems or questions. Pull requests are welcome.
