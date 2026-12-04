module BulkLMMCSVExt

import BulkLMM: read_csv
using CSV: CSV
using DataFrames: DataFrame

read_csv(path::AbstractString; kwargs...) = CSV.read(path, DataFrame; kwargs...)

end
