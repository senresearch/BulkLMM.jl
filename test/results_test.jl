@testset "Scan results and display" begin
    rng = MersenneTwister(47)
    n, p, m = 28, 8, 5
    G = rand(rng, n, p)
    Y = randn(rng, n, m)
    K = G * G' / p + I
    Z = randn(rng, n, 2)
    w = collect(range(0.8, 1.2; length=n))
    y = Y[:, 1]

    s = scan(y, G, K)
    @test s isa ScanResult
    @test !ismutable(s)
    @test s.n == n && s.ncovariates == 0 && !s.weighted
    @test !hasproperty(s, :L_perms)
    @test !hasproperty(s, :log10pvals)
    @test propertynames(s) == (:b, :sigma2_e, :h2_null, :lod)
    @test s[:lod] === s.lod === NamedTuple(s).lod
    @test s.lod ≈ scan_perms_lite(Y[:, 1:1], G, ones(n, 1), K;
        addIntercept=false, prior_variance=0.0, nperms=0).lod
    @test repr(s) == "ScanResult(8 markers, null)"
    @test !occursin("Permutations", repr("text/plain", s))

    perm = scan(y, G, Z, K; weights=w, reml=true, permutation_test=true,
        nperms=12, output_pvals=true)
    @test perm isa ScanResult
    @test perm.weighted && perm.reml && perm.ncovariates == 2
    @test perm.L_perms === NamedTuple(perm).L_perms
    @test size(perm.log10Pvals_perms) == (p, 12)
    @test haskey(perm, :L_perms)
    @test get_thresholds(perm.L_perms, [0.05]).thrs[1] ≈
        quantile(vec(maximum(perm.L_perms; dims=1)), 0.95)
    summary = repr("text/plain", perm)
    @test occursin("REML", summary)
    @test occursin(r"Weighted\s+yes", summary)
    @test occursin(r"Covariates supplied\s+2", summary)
    @test occursin("8 × 12", summary)
    @test occursin(string(round(maximum(perm.lod); digits=4)), summary)
    @test occursin("…", summary)

    alt = scan(Y[:, 1:1], G, K; assumption="alt")
    @test alt isa ScanResult && alt.assumption == "alt"
    @test length(alt.h2_each_marker) == p
    profiled, profile = scan(y, G, K; profileLL=true, markerID=2, h2_grid=[0.0, 0.5])
    @test profiled isa ScanResult
    @test profiled.lod ≈ s.lod
    @test length(profile.ll_list_alt) == 2

    bulk = bulkscan(Y, G, K)
    @test bulk isa BulkScanResult
    @test !ismutable(bulk)
    @test bulk.n == n && bulk.ncovariates == 0 && !bulk.weighted
    @test bulk.L === NamedTuple(bulk).L
    @test bulk.L ≈ bulkscan_null_grid(Y, G, K, collect(0.0:0.1:0.9)).L
    @test repr(bulk) == "BulkScanResult(8 markers × 5 traits, null-grid)"
    @test occursin("…", repr("text/plain", bulk))

    for method in ("null-grid", "null-exact", "alt-grid")
        r = bulkscan(Y, G, Z, K; method, weights=w, nb=1, output_pvals=true)
        @test r isa BulkScanResult && r.method == method
        @test r.ncovariates == 2 && r.weighted
        @test size(r.log10Pvals_mat) == (p, m)
        @test hasproperty(r, :h2_panel) == (method == "alt-grid")
        @test hasproperty(r, :h2_null_list) == (method != "alt-grid")
        @test occursin(method, repr("text/plain", r))
        @test occursin("8 × 5", repr("text/plain", r))
    end

    markers = DataFrame(G, :auto)
    @test scan(y, markers, K) isa ScanResult
    @test bulkscan(DataFrame(Y, :auto), markers, K) isa BulkScanResult
end
