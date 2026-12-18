@testset "Saved BXD kinship matrix" begin
    sample_ids = pheno_raw[2:end, 1]
    @test kinship_raw[1, 1] == "sample_id"
    @test allunique(sample_ids)
    @test kinship_raw[2:end, 1] == sample_ids
    @test kinship_raw[1, 2:end] == sample_ids
    @test size(kinship) == (size(geno, 1), size(geno, 1))
    @test issymmetric(kinship)
    @test all(isone, diag(kinship))
end

# Compare the saved matrix and permutation results with the independent reference.
kinship_ref = Helium.readhe(joinpath(@__DIR__, "ref_data_for_tests", "kinship_ref.he")) |> x -> round.(x, digits = 12);
println("Kinship test: ", @test kinship == kinship_ref)

test_perms = scan(pheno_y, geno, kinship; permutation_test = true).L_perms;
ref_perms = scan(pheno_y, geno, kinship_ref; permutation_test = true).L_perms;
println("Permutation LODs test: ", @test test_perms == ref_perms)

test_thrs = BulkLMM.get_thresholds(test_perms, [0.90, 0.95]).thrs;
ref_thrs = BulkLMM.get_thresholds(ref_perms, [0.90, 0.95]).thrs;
println("Permutation thresholds test: ", @test test_thrs == ref_thrs)
