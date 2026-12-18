# BulkLMM.jl

[![CI](https://github.com/senresearch/BulkLMM.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/senresearch/BulkLMM.jl/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/senresearch/BulkLMM.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/senresearch/BulkLMM.jl)

## Description

BulkLMM is a Julia computational engine for fitting a large number of
univariate linear mixed models (LMMs) _in bulk_. The most common use case
is to perform genome scans for a large number of traits. For example, an
expression quantitative trait locus (eQTL) study may require genome scans
for 20,000 gene expression traits.

The package is optimized for association tests with one degree of freedom.
By sharing computations across traits, BulkLMM can perform genome scans
orders of magnitude faster than scanning one trait at a time. In many
cases, results can be obtained in a few seconds.

BulkLMM supports the following analyses.

- Real-time eQTL scans using LMMs.
- Permutation tests for single-trait genome scans.
- Differential expression analysis with respect to one covariate in
  paired or clustered data.
- Genome scans or differential expression analyses with
  sample-specific weights.

BulkLMM is designed as a library. For data preparation and kinship
estimation, see [BigRiverQTL.jl](https://github.com/senresearch/BigRiverQTL.jl).
For visualization, see [BigRiverQTLPlots.jl](https://github.com/senresearch/BigRiverQTLPlots.jl).

## Background

### Linear mixed model

We consider a univariate trait measured in a population of related
individuals with kinship matrix $K$. The trait vector $y$ follows the
linear mixed model

```math
y = X\beta + \epsilon, \qquad
\operatorname{Var}(\epsilon) = \sigma_g^2 K + \sigma_e^2 I.
```

The design matrix $X$ includes an intercept, the candidate genetic marker,
and any background covariates. The vector $\beta$ contains their fixed
effects. The variance components $\sigma_g^2$ and $\sigma_e^2$ denote
the genetic and residual error variances, respectively.

### Single-trait scans

For each candidate marker, `scan` compares models with and without the
marker using a likelihood ratio test. Both models include the intercept
and any background covariates. The LOD score is the base-10 logarithm of
the likelihood ratio.

By default, `scan` estimates the variance components once under the null
model using maximum likelihood (ML). Set `reml=true` to use restricted
maximum likelihood (REML). To re-estimate variance components separately
for each marker, use `assumption="alt"`. This takes more computation.

### Permutation tests for a single trait

Related individuals can have correlated trait values even when no marker
is associated with the trait. Randomly shuffling the observed values
would disrupt that correlation. Instead, BulkLMM uses the eigendecomposition
of the kinship matrix to rotate the data, fits the null model, and permutes
the rescaled residuals. The function `get_thresholds` uses the
distribution of the maximum LOD scores across permutations to estimate
genome-wide significance thresholds.

### Scans for multiple traits

`bulkscan` fits a univariate LMM for each combination of trait and marker.
The default method, `"null-grid"`, estimates heritability for each trait
under the null model on a grid of candidate values. Traits with the same
estimate can then be scanned together using matrix operations. The LOD
matrix has one row per marker and one column per trait.

### Multithreading

BulkLMM uses multiple threads to speed up some operations, including
scans with `method="null-exact"`. To use four threads, for example,
start Julia with `julia --threads=4`.

## Installation

To install the registered version, run the following in Julia.

```julia
using Pkg
Pkg.add("BulkLMM")
```

Alternatively, press `]` at the Julia REPL to enter package mode and
run `add BulkLMM`.

To install the development version from GitHub, run

```julia
using Pkg
Pkg.add(url="https://github.com/senresearch/BulkLMM.jl", rev="main")
```

## Documentation

After loading the package with `using BulkLMM`, enter `?scan` or
`?bulkscan` at the Julia REPL for inputs, options, and return values.

The [BXD example](https://github.com/senresearch/BulkLMM.jl/blob/main/example/script_example.jl)
uses [spleen expression data from 79 BXD strains](https://github.com/senresearch/BulkLMM.jl/tree/main/data/bxdData)
to scan a single trait, estimate permutation thresholds, and compare
LOD scores with GEMMA.

## Contributing

We welcome bug reports and feature requests through
[GitHub Issues](https://github.com/senresearch/BulkLMM.jl/issues)
and code or documentation contributions through pull requests.
See [NEWS.md](https://github.com/senresearch/BulkLMM.jl/blob/main/NEWS.md)
for release notes.

## Questions

For questions about using or contributing to BulkLMM, contact the
authors through [GitHub](https://github.com/senresearch/BulkLMM.jl/issues)
or reach out to [Zifan Yu](https://github.com/learningMalanya).

## Citing BulkLMM

If you use BulkLMM in a scientific publication, please cite the following
preprint.

Yu Z, Farage G, Williams RW, Broman KW, Sen Ś (2023).
[BulkLMM: Real-time genome scans for multiple quantitative traits using linear mixed models](https://doi.org/10.1101/2023.12.20.572698).
*bioRxiv*. doi:10.1101/2023.12.20.572698.

```bibtex
@article{Yu2023BulkLMM,
    author = {Yu, Zifan and Farage, Gregory and Williams, Robert W. and
              Broman, Karl W. and Sen, Śaunak},
    title = {{BulkLMM}: Real-time genome scans for multiple quantitative traits using linear mixed models},
    journal = {bioRxiv},
    year = {2023},
    doi = {10.1101/2023.12.20.572698},
    url = {https://doi.org/10.1101/2023.12.20.572698}
}
```
