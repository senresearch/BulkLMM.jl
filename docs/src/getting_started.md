# Getting Started

Use [`scan`](functions.md#scan) to test one trait against all markers.
Use [`bulkscan`](functions.md#bulkscan) to repeat this analysis for
many traits measured on the same individuals. Each trait gets its own
univariate linear mixed model.

## Set up Julia

The [installation instructions](index.md#Installation) cover BulkLMM itself.
For the tutorials, install the packages for reading tables and plotting
results in the same Julia environment.

```julia
using Pkg
Pkg.add(["CSV", "DataFrames", "BigRiverQTLPlots", "Plots"])
```

Load CSV and DataFrames alongside BulkLMM to enable `read_csv` and
DataFrame inputs. If you already have numeric arrays, `using BulkLMM`
is enough to run a scan.

## Arrange your data

Let $n$ be the number of individuals, $p$ the number of markers, $m$ the number of traits,
and $q$ the number of background covariates. The column order of each matrix determines
the order of the corresponding results.

| Input | Dimensions | Contents |
|:------|:-----------|:---------|
| `y` | $n$ or $n \times 1$ | One quantitative trait |
| `Y` | $n \times m$ | One trait per column |
| `G` | $n \times p$ | One genotype probability or predictor per marker |
| `K` | $n \times n$ | Symmetric kinship matrix |
| `Z` (optional) | $n \times q$ | One background covariate per column |

**Match individuals by ID before scanning.** Row $i$ of the trait,
genotype and covariate matrices must refer to the same individual as
row and column $i$ of `K`. BulkLMM uses row order to match observations.
Remove ID columns after checking the order. Use complete numeric data and
convert arrays to `Float64`. If you exclude individuals, subset both axes
of `K` in the same order.

The scan functions add an intercept by default. Supply covariates as
the argument before `K`. If `Z` already contains an intercept, pass
`addIntercept=false`.

```julia
using BulkLMM
single = scan(y, G, K)
adjusted = scan(y, G, Z, K)
multiple = bulkscan(Y, G, K)
```

The vector `single.lod` has one entry per marker. The matrix
`multiple.L` has markers in rows and traits in columns, so
`multiple.L[i, j]` is the LOD score for marker `i` and trait `j`.

## Choose a method

For a single trait, `scan` estimates variance components once under the
null model by default. Set `assumption="alt"` to re-estimate them for
each marker. Permutation testing requires the default `"null"` assumption.

For multiple traits, choose how to estimate heritability with the
`method` keyword.

| Method | How it estimates heritability | Result field |
|:-------|:-----------------------------|:-------------|
| `"null-grid"` (default) | Search a grid once per trait under the null model | `h2_null_list` |
| `"null-exact"` | Optimize continuously once per trait under the null model | `h2_null_list` |
| `"alt-grid"` | Search a grid for each marker and trait pair | `h2_panel` |

A grid search can give slightly different scores from continuous optimization.
To check the effect on a trait of interest, compare its results with
`scan` using the same covariates and estimation settings.

## Try the BXD data

- [BXD genome scans](QTL_BulkLMM.md) follows one expression trait from
  the input files to a peak marker, estimates permutation thresholds,
  and then scans three traits together.
- [eQTL mapping](eQTL_BulkLMM.md) relates each transcript's position to
  its peak marker and shows how to run the analysis on all 35,554 traits.
- [Types and Functions](functions.md) describes the inputs, options and
  return values for each function.
