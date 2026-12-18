module BulkLMM

    # dependent packages 
    using DelimitedFiles, Missings 
    using LinearAlgebra, Statistics, Optim
    using Random, Distributions
    
    include("./util.jl");
    export p2lod, lod2p, lod2log10p
    
    include("./kinship.jl"); # TODO: remove this file 
    export calcKinship

    include("table_io.jl")
    export read_csv

    include("./readData.jl"); # TODO: remove this file
    export readBXDpheno
    export readGenoProb_ExcludeComplements

    # code for (wls) weighted least squares
    include("./wls.jl");
    export wls
    export wls_multivar # multivariate version of WLS
    export LSEstimates
    export LSEstimates_multivar # multivariate version of WLS results

    # code for applying the Brent's method on multiple subintervals for estimating the required parameter 
    include("./gridbrent.jl");

    # code for rorateData and flmm
    include("./lmm.jl");
    # data type we are exporting
    export LMMEstimates

    # code for scan and bulkscan
    include("results.jl")
    include("show.jl")
    export ScanResult, BulkScanResult

    include("./scan.jl");
    export scan
    # export scan_perms
    export scan_perms_lite

    include("./bulkscan_helpers.jl");

    include("./bulkscan.jl");
    export bulkscan, bulkscan_null, bulkscan_null_grid, bulkscan_alt_grid

    include("./transform_helpers.jl");
    export transform_rotation

    include("./analysis_helpers/single_trait_analysis.jl");
    export LODthresholds, get_thresholds, getLL, plotLL

end # module
