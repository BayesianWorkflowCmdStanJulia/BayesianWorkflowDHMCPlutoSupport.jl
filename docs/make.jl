using BayesianWorkflowDHMCPlutoSupport, Documenter

makedocs(
    sitename = "BayesianWorkflowDHMCPlutoSupport.jl",
    authors = "Rob Goedman and contributors.",
    modules = [BayesianWorkflowDHMCPlutoSupport],
    checkdocs = :exports,
    repo = Remotes.GitHub("BayesianWorkflowCmdStanJulia", "BayesianWorkflowDHMCPlutoSupport.jl"),
    format = Documenter.HTML(prettyurls = haskey(ENV, "GITHUB_ACTIONS"), edit_link = "main"),
    pages = [
        "Home" => "index.md",
        "Contents" => "contents.md",
        "Example" => "example.md",
        "Functions" => "functions.md",
    ],
)

deploydocs(
    repo = "github.com/BayesianWorkflowCmdStanJulia/BayesianWorkflowDHMCPlutoSupport.jl.git",
    devbranch = "main",
    push_preview = true,
)
