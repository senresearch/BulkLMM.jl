module BulkLMMDataFramesExt

###########
# Library #
###########

import BulkLMM: scan, bulkscan
using DataFrames: AbstractDataFrame

#####################
# Helpers functions #
#####################

# Helpers functions for converting DataFrames to matrices and passing them to the engine.

# Preserve numeric row/column order; never silently remove IDs or missings.

"""
    _as_matrix(df::AbstractDataFrame, label)

Convert a DataFrame to a Float64 matrix, checking that all columns are numeric and contain no missing values.
The `label` argument is used in error messages to indicate which table is being processed.
Throws an ArgumentError if any column contains non-numeric values or missing entries.
"""
function _as_matrix(df::AbstractDataFrame, label)
	for (name, col) in zip(names(df), eachcol(df))
		all(x -> x isa Real, col) || throw(ArgumentError(
			"$label column $name must contain only real numeric values; missing entries are not allowed"))
	end
	# The documented engine examples use Float64 matrices.
	return Matrix{Float64}(df)
end

"""
    _as_matrix(x::AbstractMatrix, label)
Convert an AbstractMatrix to a Float64 matrix.
"""
_as_matrix(x::AbstractMatrix, label) = convert(Matrix{Float64}, x)

"""
    _as_matrix(x::AbstractVector, label)
Convert an AbstractVector to a Float64 vector.
"""
_as_matrix(x::AbstractVector, label) = convert(Vector{Float64}, x)

"""
    _convert_kwargs(kwargs)
Convert table-valued keyword arguments to matrices, preserving their names.
"""
function _convert_kwargs(kwargs)
	# Convert table-valued keywords without changing their names.
	return (; (k => (v isa AbstractDataFrame ? _as_matrix(v, string(k)) : v)
			   for (k, v) in kwargs)...)
end

"""
    _scan_tables(f, Y, G, K; kwargs...)
Scan a set of tables with the given function.
"""
function _scan_tables(f, Y, G, K; kwargs...)
	n = size(Y, 1)
	size(G, 1) == n || throw(DimensionMismatch("Y and G must have the same row count"))
	size(K) == (n, n) || throw(DimensionMismatch("K must be n × n"))
	return f(_as_matrix(Y, "Y"), _as_matrix(G, "G"), _as_matrix(K, "K");
		_convert_kwargs(kwargs)...)
end


"""
    _scan_tables(f, Y, G, Z, K; kwargs...)
Scan a set of tables with the given function, including covariates.
"""
function _scan_tables(f, Y, G, Z, K; kwargs...)
	n = size(Y, 1)
	size(G, 1) == n || throw(DimensionMismatch("Y and G must have the same row count"))
	size(Z, 1) == n || throw(DimensionMismatch("Y and covariates must have the same row count"))
	size(K) == (n, n) || throw(DimensionMismatch("K must be n × n"))
	return f(_as_matrix(Y, "Y"), _as_matrix(G, "G"), _as_matrix(Z, "Covar"), _as_matrix(K, "K");
		_convert_kwargs(kwargs)...)
end

# Covariate (Y, G, Covar, K) forms and vector-valued Y. The engine's Float64-array
# methods are more specific, so they still take precedence for all-Float64 input.
scan(Y::_Response, G::_Table, K::_Table; kwargs...) =
	_scan_tables(scan, Y, G, K; kwargs...)

scan(Y::_Response, G::_Table, Z::_Table, K::_Table; kwargs...) =
	_scan_tables(scan, Y, G, Z, K; kwargs...)

bulkscan(Y::_Table, G::_Table, K::_Table; kwargs...) =
	_scan_tables(bulkscan, Y, G, K; kwargs...)

bulkscan(Y::_Table, G::_Table, Z::_Table, K::_Table; kwargs...) =
	_scan_tables(bulkscan, Y, G, Z, K; kwargs...)

# Explicit mixed-input overloads avoid intercepting the all-matrix method.
scan(Y::AbstractMatrix, G::AbstractMatrix, K::AbstractDataFrame; kwargs...) =
	_scan_tables(scan, Y, G, K; kwargs...)

scan(Y::AbstractMatrix, G::AbstractDataFrame, K::AbstractMatrix; kwargs...) =
	_scan_tables(scan, Y, G, K; kwargs...)

scan(Y::AbstractMatrix, G::AbstractDataFrame, K::AbstractDataFrame; kwargs...) =
	_scan_tables(scan, Y, G, K; kwargs...)

scan(Y::AbstractDataFrame, G::AbstractMatrix, K::AbstractMatrix; kwargs...) =
	_scan_tables(scan, Y, G, K; kwargs...)

scan(Y::AbstractDataFrame, G::AbstractMatrix, K::AbstractDataFrame; kwargs...) =
	_scan_tables(scan, Y, G, K; kwargs...)

scan(Y::AbstractDataFrame, G::AbstractDataFrame, K::AbstractMatrix; kwargs...) =
	_scan_tables(scan, Y, G, K; kwargs...)

scan(Y::AbstractDataFrame, G::AbstractDataFrame, K::AbstractDataFrame; kwargs...) =
	_scan_tables(scan, Y, G, K; kwargs...)

bulkscan(Y::AbstractMatrix, G::AbstractMatrix, K::AbstractDataFrame; kwargs...) =
	_scan_tables(bulkscan, Y, G, K; kwargs...)

bulkscan(Y::AbstractMatrix, G::AbstractDataFrame, K::AbstractMatrix; kwargs...) =
	_scan_tables(bulkscan, Y, G, K; kwargs...)

bulkscan(Y::AbstractMatrix, G::AbstractDataFrame, K::AbstractDataFrame; kwargs...) =
	_scan_tables(bulkscan, Y, G, K; kwargs...)

bulkscan(Y::AbstractDataFrame, G::AbstractMatrix, K::AbstractMatrix; kwargs...) =
	_scan_tables(bulkscan, Y, G, K; kwargs...)

bulkscan(Y::AbstractDataFrame, G::AbstractMatrix, K::AbstractDataFrame; kwargs...) =
	_scan_tables(bulkscan, Y, G, K; kwargs...)

bulkscan(Y::AbstractDataFrame, G::AbstractDataFrame, K::AbstractMatrix; kwargs...) =
	_scan_tables(bulkscan, Y, G, K; kwargs...)

bulkscan(Y::AbstractDataFrame, G::AbstractDataFrame, K::AbstractDataFrame; kwargs...) =
	_scan_tables(bulkscan, Y, G, K; kwargs...)

end
