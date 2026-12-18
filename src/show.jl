################################################################################
# Show methods for Bulklmm scan results
################################################################################


"""
    show(io, r::ScanResult)

Display a summary of a single-trait scan result.
"""
function Base.show(io::IO, r::ScanResult)
    print(io, "ScanResult(", length(r.lod), " markers, ", r.assumption, ")")
end

"""
    show(io, r::BulkScanResult)

Display a summary of a multiple-trait scan result.
"""
function Base.show(io::IO, r::BulkScanResult)
    p, m = size(r.L)
    print(io, "BulkScanResult(", p, " markers × ", m, " traits, ", r.method, ")")
end

"""
    _show_settings(io, r)

Display the settings of a scan result.
"""
function _show_settings(io, r)
    println(io, "  Estimation          ", r.reml ? "REML" : "ML")
    println(io, "  Covariates supplied ", r.ncovariates)
    println(io, "  Weighted            ", r.weighted ? "yes" : "no")
end


"""
    _show_preview(io, x)

Display a preview of a vector (first 3 elements, rounded to 4 digits).
"""
function _show_preview(io, x)
    print(io, "[")
    for i in 1:min(3, length(x))
        i > 1 && print(io, ", ")
        print(io, round(x[i]; digits=4))
    end
    length(x) > 3 && print(io, ", …")
    print(io, "]")
end


"""
    show(io, ::MIME"text/plain", r::ScanResult)

Display a detailed summary of a single-trait scan result.
"""
function Base.show(io::IO, ::MIME"text/plain", r::ScanResult)
    println(io, "BulkLMM single-trait genome scan")
    println(io, "  Individuals         ", r.n)
    println(io, "  Markers             ", length(r.lod))
    println(io, "  Assumption          ", r.assumption)
    _show_settings(io, r)
    println(io, "  Null heritability   ", round(r.h2_null; digits=4))
    println(io, "  Residual variance   ", round(r.sigma2_e; digits=4))
    if !isempty(r.lod)
        peak, index = findmax(r.lod)
        println(io, "  Maximum LOD         ", round(peak; digits=4))
        println(io, "  Peak marker index   ", index)
    end
    if hasproperty(r, :L_perms)
        p, nperms = size(r.L_perms)
        println(io, "  Permutations        ", nperms)
        println(io, "  Permutation matrix  ", p, " × ", nperms)
    end
    print(io, "  LOD scores          ")
    _show_preview(io, r.lod)
end


"""
    show(io, ::MIME"text/plain", r::BulkScanResult)

Display a detailed summary of a multiple-trait scan result.
"""
function Base.show(io::IO, ::MIME"text/plain", r::BulkScanResult)
    p, m = size(r.L)
    println(io, "BulkLMM multiple-trait genome scan")
    println(io, "  Individuals         ", r.n)
    println(io, "  Markers             ", p)
    println(io, "  Traits              ", m)
    println(io, "  Method              ", r.method)
    _show_settings(io, r)
    if hasproperty(r, :h2_null_list)
        print(io, "  Null heritability   ")
        _show_preview(io, r.h2_null_list)
        println(io)
    else
        println(io, "  Heritability panel  ", size(r.h2_panel, 1), " × ", size(r.h2_panel, 2))
    end
    print(io, "  LOD matrix          ", p, " × ", m)
    if p > 0
        print(io, "\n  First row of LOD    ")
        _show_preview(io, view(r.L, 1, :))
    end
end
