using Pkg

Pkg.activate(@__DIR__)
cd(@__DIR__) do
    Pkg.develop(path="..")
    Pkg.instantiate()
end

# GR can render the tutorial figures without a display server.
get!(ENV, "GKSwstype", "100")

using BulkLMM
using Documenter

DocMeta.setdocmeta!(BulkLMM, :DocTestSetup, :(using BulkLMM); recursive=true)

# Keep the package overview and citation in one place.
cp(joinpath(@__DIR__, "..", "README.md"), joinpath(@__DIR__, "src", "index.md"); force=true)

makedocs(;
    authors="Zifan Yu, Gregory Farage, Śaunak Sen and contributors",
    sitename="BulkLMM.jl",
    remotes=nothing,
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        repolink="https://github.com/senresearch/BulkLMM.jl",
        edit_link=nothing,
        disable_git=true,
    ),
    pages=[
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "BXD genome scans" => "QTL_BulkLMM.md",
        "eQTL mapping" => "eQTL_BulkLMM.md",
        "Types and Functions" => "functions.md",
    ],
)
