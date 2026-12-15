# Scan callers must construct their intercept before rotating the design matrix.
@testset "Explicit intercepts in rotation callers" begin
    rng = MersenneTwister(812)
    n_obs = 24
    markers = randn(rng, n_obs, 3)
    covariates = randn(rng, n_obs, 1)
    explicit_covariates = [ones(n_obs) covariates]
    responses = 2 .+ covariates .+ randn(rng, n_obs, 2)
    response = responses[:, 1:1]
    kinship_factor = randn(rng, n_obs, n_obs)
    covariance = kinship_factor * kinship_factor' / n_obs + Matrix{Float64}(I, n_obs, n_obs)
    grid = [0.0, 0.3, 0.7]
    observation_weights = collect(range(0.7, 1.3; length = n_obs))

    for scheme in ("eigen", "svd")
        for assumption in ("null", "alt")
            automatic = BulkLMM.scan(response, markers, covariates, covariance;
                assumption = assumption, decomp_scheme = scheme)
            explicit = BulkLMM.scan(response, markers, explicit_covariates, covariance;
                addIntercept = false, assumption = assumption, decomp_scheme = scheme)
            @test automatic.lod ≈ explicit.lod
            @test automatic.h2_null ≈ explicit.h2_null
        end

        automatic = BulkLMM.scan_perms_lite(response, markers, covariates, covariance;
            nperms = 5, decomp_scheme = scheme)
        explicit = BulkLMM.scan_perms_lite(response, markers, explicit_covariates, covariance;
            addIntercept = false, nperms = 5, decomp_scheme = scheme)
        @test automatic.lod ≈ explicit.lod
        @test automatic.L_perms ≈ explicit.L_perms

        for weights in (missing, observation_weights)
            for method in ("null-exact", "null-grid", "alt-grid")
                automatic = BulkLMM.bulkscan(responses, markers, covariates, covariance;
                    method = method, h2_grid = grid, weights = weights,
                    nb = 1, decomp_scheme = scheme)
                explicit = BulkLMM.bulkscan(responses, markers, explicit_covariates, covariance;
                    addIntercept = false, method = method, h2_grid = grid, weights = weights,
                    nb = 1, decomp_scheme = scheme)
                @test automatic.L ≈ explicit.L
                if hasproperty(automatic, :B)
                    @test automatic.B ≈ explicit.B
                end
            end
        end
    end
end
