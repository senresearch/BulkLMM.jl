# Types and Functions

```@meta
CurrentModule = BulkLMM
```

```@contents
Pages = ["functions.md"]
Depth = 2
```

## [Single-trait scans](@id scan)

```julia
scan(y, G, K; kwargs...)
scan(y, G, Z, K; kwargs...)
```

Test one quantitative trait against each marker. Use a vector or a
one-column matrix for `y`. See [Getting Started](getting_started.md) for
the shape and order of `G`, `K`, and the optional covariates `Z`.

| Keyword | Default | Meaning |
|:--------|:--------|:--------|
| `assumption` | `"null"` | Fit variance components once under the null model. Use `"alt"` to re-estimate for each marker. |
| `permutation_test` | `false` | Enable permutations with the null model. |
| `nperms` | `1024` | Number of permutations when enabled. |
| `rndseed` | `0` | Seed for the permutation generator. |
| `method` | `"qr"` | Factorization for weighted least squares. Also accepts `"cholesky"`. |
| `profileLL` | `false` | Evaluate the likelihood at the supplied `h2_grid` and one-based `markerID`. |

```@docs
ScanResult
```

The result contains the marker effects `b`, LOD vector `lod`, null
heritability `h2_null`, and residual variance `sigma2_e`. Additional fields
depend on the requested analysis.

- `assumption="alt"` adds `h2_each_marker`.
- `permutation_test=true` adds `L_perms` with markers in rows and
  permutations in columns.
- `output_pvals=true` adds `log10pvals` and, with permutations,
  `log10Pvals_perms`. Both store negative base-10 logarithms of p-values.

With `profileLL=true`, unpack the return as `result, profile = scan(...)`.
The second value has `ll_list_null` and `ll_list_alt` in grid order.

## [Multiple-trait scans](@id bulkscan)

```julia
bulkscan(Y, G, K; kwargs...)
bulkscan(Y, G, Z, K; kwargs...)
```

Scan the columns of `Y` against the markers in `G`. See the
[comparison of methods](getting_started.md#Choose-a-method) and
[worked eQTL analysis](eQTL_BulkLMM.md).

| Keyword | Default | Meaning |
|:--------|:--------|:--------|
| `method` | `"null-grid"` | Choose `"null-grid"`, `"null-exact"`, or `"alt-grid"`. |
| `h2_grid` | `collect(0.0:0.1:0.9)` | Candidate heritabilities for grid methods. |
| `subset_size_for_h2_scale` | `0.0` | A positive fraction requests a grid based on heritability quantiles from a random subset of traits. |
| `nb` | `Threads.nthreads()` | Number of trait blocks for `"null-exact"`. |
| `nt_blas` | `1` | BLAS thread count set by `"null-exact"`. |

```@docs
BulkScanResult
```

For $p$ markers and $m$ traits, `result.L` is a $p \times m$ matrix of LOD
scores. The two null methods return `h2_null_list`, one heritability per
trait. The alternative grid method returns `h2_panel`, one estimate per
marker and trait. With `output_pvals=true`, `log10Pvals_mat` contains
negative base-10 log p-values and `Chisq_df` records the degrees of freedom.

## Shared scan options

| Keyword | Default | Meaning |
|:--------|:--------|:--------|
| `addIntercept` | `true` | Add an intercept to the supplied covariates. |
| `reml` | `false` | Estimate variance components by ML. Set to `true` for REML. |
| `weights` | `missing` | Optional vector of sample weights in the same order as the traits. |
| `output_pvals` | `false` | Include negative log p-values in the results. |
| `decomp_scheme` | `"eigen"` | Decompose the kinship matrix using `"eigen"` or `"svd"`. |
| `optim_interval` | `1` | Number of subintervals for continuous heritability optimization. |
| `prior_sample_size` | `0.0` | Prior degrees of freedom for residual variance. Zero disables regularization. |
| `prior_variance` | `0.0` for `scan`, `1.0` for `bulkscan` | Scale of the variance prior. |

Use `keys(result)` to inspect the available estimates, or
`NamedTuple(result)` to pass them to a function expecting a named tuple.
Both result types record `n`, `ncovariates`, `weighted`, and `reml`.
The single-trait result also records `assumption`, and the bulk result
records `method`.

## Permutation thresholds and score conversions

```julia
get_thresholds(L_perms, signif_level)
```

For each column of `L_perms`, take the largest LOD across markers.
Return `(probs, thrs)` as a named tuple of quantile probabilities and
corresponding thresholds. For example,
`get_thresholds(result.L_perms, [0.10, 0.05])` uses the 90th and 95th
percentiles. See [BXD genome scans](QTL_BulkLMM.md#Estimate-genome-wide-thresholds).

The following scalar functions use a chi-squared reference distribution
with `df` degrees of freedom. Use broadcasting for a vector of scores,
for example `lod2p.(result.lod, 1)`.

| Call | Returns |
|:-----|:--------|
| `p2lod(pval, df)` | LOD score corresponding to an upper-tail probability |
| `lod2p(lod, df)` | Upper-tail probability corresponding to the LOD score |
| `lod2log10p(lod, df)` | Negative base-10 logarithm of that probability |

## Data input

```@docs
read_csv
```

`read_csv` forwards keyword arguments such as `select` to `CSV.read`.
Load both CSV and DataFrames to activate the extension.

- `readBXDpheno(file)` returns the numeric phenotype matrix after skipping
  the header and dropping the first and last columns.
- `readGenoProb_ExcludeComplements(file; getids=true)` keeps the first
  probability in each pair. Use `getids=false` for a file without an ID
  column, such as the bundled genotype file.

## Lower-level scan functions

These functions take numeric matrices and return named tuples. Most
analyses can use [`scan`](@ref scan) or [`bulkscan`](@ref bulkscan) directly.

| Call | Purpose |
|:-----|:--------|
| `scan_perms_lite(y, G, Z, K; nperms=1024)` | Scan a one-column trait matrix and its permuted residuals under the null model. |
| `bulkscan_null(Y, G, K; nb=Threads.nthreads())` | Optimize null-model heritability for each trait. |
| `bulkscan_null_grid(Y, G, K, grid)` | Choose a null-model heritability from a supplied grid. |
| `bulkscan_alt_grid(Y, G, K, grid)` | Search the supplied grid for each marker and trait pair. |

Each lower-level bulk function also accepts `Z` immediately before `K`.
The `fixed_effects` keyword controls whether the result includes marker
effect estimates in `B`. Use `hasproperty(result, :SE)` to check whether
standard errors are available.

## Rotation and model fitting

```@docs
transform_rotation
```

`getLL(y0, X0, lambda0, num_of_covar, markerID, h2)` evaluates
`ll_null` and `ll_markerID` at a fixed heritability. Use the rotated
response, design, and eigenvalues from `transform_rotation`. The first
`num_of_covar` design columns contain the background predictors, including
any intercept. The marker index counts from the first marker column.

For weighted least squares, supply a positive weight vector `w` and
`prior = [prior_variance, prior_sample_size]`. Use `[0.0, 0.0]` for an
unregularized fit.

| Function | Result type | Fields |
|:---------|:------------|:-------|
| `wls(y, X, w, prior)` | `LSEstimates` | Coefficients `b`, variance `sigma2`, log likelihood `ell` |
| `wls_multivar(Y, X, w, prior)` | `LSEstimates_multivar` | Coefficients `B`, variances `Sigma2`, log likelihoods `Ell` |

`LMMEstimates` holds coefficients `b`, residual variance `sigma2`,
heritability `h2`, and log likelihood `ell` for a fitted mixed model.
