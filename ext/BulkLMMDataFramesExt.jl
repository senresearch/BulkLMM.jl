module BulkLMMDataFramesExt

###########
# Library #
###########

import BulkLMM: scan, bulkscan
using DataFrames: AbstractDataFrame


####################
# Helper functions #
####################

"""
    _as_matrix(df::AbstractDataFrame, label)

Convert a DataFrame to a Float64 matrix.

Check that all columns contain real numeric values and
no missing entries. Preserve row and column order.
"""
function _as_matrix(df::AbstractDataFrame, label)

    for (name, col) in zip(names(df), eachcol(df))
        all(x -> x isa Real, col) || throw(ArgumentError(
            "$label column $name must contain only real numeric values; " *
            "missing entries are not allowed."
        ))
    end

    return Matrix{Float64}(df)
end


"""
    _as_matrix(x::AbstractMatrix, label)

Convert an AbstractMatrix to a Float64 matrix.
"""
function _as_matrix(x::AbstractMatrix, label)
    return convert(Matrix{Float64}, x)
end


"""
    _as_matrix(x::AbstractVector, label)

Convert an AbstractVector to a Float64 vector.
"""
function _as_matrix(x::AbstractVector, label)
    return convert(Vector{Float64}, x)
end


"""
    _convert_kwargs(kwargs)

Convert DataFrame-valued keyword arguments to matrices,
preserving keyword names and leaving other values unchanged.
"""
function _convert_kwargs(kwargs)

    return (; (
        k => (
            v isa AbstractDataFrame ?
            _as_matrix(v, string(k)) : v
        )
        for (k, v) in kwargs
    )...)
end


##################
# Scan functions #
##################

"""
    _scan_tables(f, Y, G, K; kwargs...)

Validate input dimensions, convert DataFrames to matrices,
and call the corresponding BulkLMM function.

Individuals must appear in the same row order across
all input datasets.
"""
function _scan_tables(f, Y, G, K; kwargs...)

    n = size(Y, 1)

    size(G, 1) == n ||
        throw(DimensionMismatch(
            "Y and G must have the same row count."
        ))

    size(K) == (n, n) ||
        throw(DimensionMismatch(
            "K must be an n × n matrix."
        ))

    return f(
        _as_matrix(Y, "Y"),
        _as_matrix(G, "G"),
        _as_matrix(K, "K");
        _convert_kwargs(kwargs)...
    )
end


"""
    _scan_tables(f, Y, G, Z, K; kwargs...)

Validate input dimensions, including covariates, convert
DataFrames to matrices, and call the corresponding
BulkLMM function.
"""
function _scan_tables(f, Y, G, Z, K; kwargs...)

    n = size(Y, 1)

    size(G, 1) == n ||
        throw(DimensionMismatch(
            "Y and G must have the same row count."
        ))

    size(Z, 1) == n ||
        throw(DimensionMismatch(
            "Y and covariates must have the same row count."
        ))

    size(K) == (n, n) ||
        throw(DimensionMismatch(
            "K must be an n × n matrix."
        ))

    return f(
        _as_matrix(Y, "Y"),
        _as_matrix(G, "G"),
        _as_matrix(Z, "Covariates"),
        _as_matrix(K, "K");
        _convert_kwargs(kwargs)...
    )
end


######################
# DataFrame dispatch #
######################

# Generate methods for scan and bulkscan with three or
# four positional arguments.
#
# At least one argument must be an AbstractDataFrame.
# Matrix-only calls remain handled by the original
# BulkLMM methods.

for f in (:scan, :bulkscan)

    for nargs in (3, 4)

        combinations = Iterators.product(
            ntuple(
                _ -> (AbstractMatrix, AbstractDataFrame),
                nargs
            )...
        )

        for types in combinations

            # Skip matrix-only combinations.
            AbstractDataFrame in types || continue

            args = [gensym(:arg) for _ in 1:nargs]

            typed_args = [
                :($(args[i])::$(types[i]))
                for i in eachindex(args)
            ]

            @eval function $f(
                $(typed_args...);
                kwargs...
            )
                return _scan_tables(
                    $f,
                    $(args...);
                    kwargs...
                )
            end

        end
    end
end


##########################
# Vector-valued response #
##########################

# Generate additional scan methods for a vector-valued
# response Y and at least one DataFrame among the
# remaining positional arguments.

for nargs in (3, 4)

    combinations = Iterators.product(
        ntuple(
            _ -> (AbstractMatrix, AbstractDataFrame),
            nargs - 1
        )...
    )

    for types in combinations

        # Skip combinations without DataFrames.
        AbstractDataFrame in types || continue

        args = [
            gensym(:arg)
            for _ in 1:(nargs - 1)
        ]

        typed_args = [
            :($(args[i])::$(types[i]))
            for i in eachindex(args)
        ]

        @eval function scan(
            Y::AbstractVector,
            $(typed_args...);
            kwargs...
        )
            return _scan_tables(
                scan,
                Y,
                $(args...);
                kwargs...
            )
        end

    end
end

end # module BulkLMMDataFramesExt