module BulkLMMCSVExt

###########
# Library #
###########

import BulkLMM: read_csv
import CSV
using DataFrames: DataFrame


#################
# CSV functions #
#################

"""
    read_csv(path::AbstractString; kwargs...)

Read a CSV file into a DataFrame.

Additional keyword arguments are forwarded to CSV.read().
"""
function read_csv(path::AbstractString; kwargs...)
    return CSV.read(path, DataFrame; kwargs...)
end

end # module BulkLMMCSVExt