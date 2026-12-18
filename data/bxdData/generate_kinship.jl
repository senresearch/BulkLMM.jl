# Generates spleen-bxd-kinship.csv from the BXD genotype probabilities.
#
# Usage: julia generate_kinship.jl
# Requires only the DelimitedFiles and LinearAlgebra standard libraries.
using DelimitedFiles
using LinearAlgebra

# Kinship from an n × p matrix (n samples, p markers) of genotype probabilities.
function calcKinship(geno::AbstractMatrix{<:Real})
    X = geno .- 0.5
    K = 2 .* (X * X') ./ size(X, 2) .+ 0.5
    K[diagind(K)] .= 1.0  # a sample is fully related to itself
    return K
end

# Write the BXD kinship matrix, rounded to 12 decimal places, to `output`.
function generate_kinship(output=joinpath(@__DIR__, "spleen-bxd-kinship.csv"))
    # Sample IDs come from the phenotype file; genotype rows must be in the same order.
    pheno = readdlm(joinpath(@__DIR__, "spleen-pheno-nomissing.csv"), ','; skipstart=1)
    ids = string.(Int.(pheno[:, 1]))
    geno = readdlm(joinpath(@__DIR__, "spleen-bxd-genoprob.csv"), ',', Float64; skipstart=1)
    length(ids) == size(geno, 1) && allunique(ids) || error("Invalid BXD sample IDs")

    # Each marker has two complementary probability columns; keep the first of each pair.
    K = round.(calcKinship(geno[:, 1:2:end]); digits=12)

    # Header row and first column hold the sample IDs.
    writedlm(output, ["sample_id" permutedims(ids); ids K], ',')
end

# Run the kinship generation if this file is executed directly.
if abspath(PROGRAM_FILE) == @__FILE__
    generate_kinship()
end
