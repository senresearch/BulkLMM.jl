################################
# BulkLMM scan result types
################################


# Each method keeps its own result NamedTuple with its exact field types
# (no shared abstract type). Input matrices are not retained, and optional
# outputs are present only when requested.

"""
    ScanResult{T<:NamedTuple}

    A struct to hold the results of a single-trait genome scan.
"""
struct ScanResult{T<:NamedTuple}
    estimates::T
    n::Int
    ncovariates::Int
    weighted::Bool
    reml::Bool
    assumption::String
end

"""
    BulkScanResult{T<:NamedTuple}

    A struct to hold the results of a multiple-trait genome scan.
""" 
struct BulkScanResult{T<:NamedTuple}
    estimates::T
    n::Int
    ncovariates::Int
    weighted::Bool
    reml::Bool
    method::String
end

const _ScanOutput = Union{ScanResult, BulkScanResult}

# Existing callers can access the original fields or pass NamedTuple(result)
# to packages that dispatch on NamedTuple.
Base.NamedTuple(r::_ScanOutput) = getfield(r, :estimates)

"""
    getproperty(r::_ScanOutput, name::Symbol)

Get a property from a scan result, either from the estimates or the result itself.
"""
@inline function Base.getproperty(r::_ScanOutput, name::Symbol)
    data = NamedTuple(r)
    return haskey(data, name) ? getproperty(data, name) : getfield(r, name)
end


# Define the property names for a scan result.
Base.propertynames(r::_ScanOutput, private::Bool=false) =
    private ? (keys(r)..., fieldnames(typeof(r))...) : keys(r)
Base.keys(r::_ScanOutput) = keys(NamedTuple(r))
Base.values(r::_ScanOutput) = values(NamedTuple(r))
Base.pairs(r::_ScanOutput) = pairs(NamedTuple(r))
Base.haskey(r::_ScanOutput, key) = haskey(NamedTuple(r), key)
Base.getindex(r::_ScanOutput, key) = NamedTuple(r)[key]
Base.length(r::_ScanOutput) = length(NamedTuple(r))
Base.iterate(r::_ScanOutput, state...) = iterate(NamedTuple(r), state...)
