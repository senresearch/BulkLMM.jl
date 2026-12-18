using Pkg

Pkg.activate(@__DIR__)

if isempty(ARGS)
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
elseif ARGS == ["--deploy-only"]
    # Publish the existing build so the tutorials run only in the step without the SSH key.
    using Documenter

    deploydocs(;
        root=@__DIR__,
        repo="github.com/senresearch/BulkLMM.jl.git",
        branch="gh-pages",
        devbranch="main",
        devurl="dev",
    )
else
    error("Usage: julia --project=docs docs/make.jl [--deploy-only]")
end
