# BXD genome scans

Which marker shows the strongest association with spleen expression
of probe **X10339113**? We will locate the peak, compare it with a
genome-wide permutation threshold, and check the same trait in a bulk scan.

## Load the BXD files

The package includes expression measurements on 79 BXD mouse strains,
genotype probabilities at 7,321 markers, and a kinship matrix. The filenames
below are relative to the installed package. See [Getting Started](getting_started.md)
for the tutorial dependencies.

```@example bxd
using BulkLMM, CSV, DataFrames, DelimitedFiles
using Plots, BigRiverQTLPlots

data = pkgdir(BulkLMM, "data", "bxdData")
traits = read_csv(joinpath(data, "spleen-pheno-nomissing.csv"));
markers = read_csv(joinpath(data, "gmap.csv"));
kin = read_csv(joinpath(data, "spleen-bxd-kinship.csv"));
nothing # hide
```

The first phenotype column holds sample IDs and the last holds sex.
Check the IDs against both axes of the saved kinship matrix before
extracting its numeric values. The genotype file uses the same row
order and has no sample ID column.

```@example bxd
ids = string.(traits[:, 1]);
@assert allunique(ids) && ids == string.(kin.sample_id) == names(kin)[2:end]
K = Matrix{Float64}(kin[:, 2:end]);
Y = traits[:, 2:end-1];
nothing # hide
```

Each marker has two complementary genotype probabilities. Keeping the
first column of each pair gives one predictor per marker. Check the
marker order against the genetic map. A hyphen in a marker ID appears
as a period in the genotype column name.

```@example bxd
G = read_csv(joinpath(data, "spleen-bxd-genoprob.csv");
             select=(i, name) -> isodd(i));
loci = [replace(id, "-" => ".") for id in markers.Locus];
@assert all(endswith.(names(G), ".AA." .* loci))
@assert size(G, 1) == length(ids)
(traits=size(Y), markers=size(G), kinship=size(K))
```

## Find the peak marker

Select the probe by name so the analysis remains readable even if the
columns are reordered. [`scan`](functions.md#scan) estimates variance
components under the null model and tests each marker in turn.

```@example bxd
probe = "X10339113"
y = Y[!, probe];
single = scan(y, G, K)
```

The [`ScanResult`](functions.md#BulkLMM.ScanResult) summary gives the peak marker's
column index in `G`. Use that index to look up its identifier, chromosome,
and physical position in megabases.

```@example bxd
peak_lod, peak = findmax(single.lod)
(marker=String(markers.Locus[peak]), chr=String(markers.Chr[peak]),
 Mb=markers.Mb[peak], lod=round(peak_lod; digits=3))
```

The strongest association is near 128.37 Mb on chromosome 2. How often
would a score this large arise anywhere in the genome under the null
model?

## Estimate genome-wide thresholds

For each permutation, BulkLMM shuffles the rotated and rescaled residuals
from the null model. Set a seed to reproduce the permutations. Each column
of `L_perms` contains the marker scores from one permutation.

```@example bxd
permuted = scan(y, G, K; permutation_test=true, nperms=1000, rndseed=0)
@assert permuted.lod ≈ single.lod # hide
size(permuted.L_perms)
```

Pass significance levels to `get_thresholds`. For example, 0.05 selects
the 95th percentile of the 1,000 genome-wide maxima.

```@example bxd
levels = [0.10, 0.05]
cutoffs = get_thresholds(permuted.L_perms, levels)
DataFrame(level=levels, quantile=cutoffs.probs,
          threshold=round.(cutoffs.thrs; digits=3),
          peak_exceeds_threshold=peak_lod .> cutoffs.thrs)
```

The observed peak exceeds both thresholds. These thresholds account for
searching across markers for this trait. A study testing many expression
traits must also consider multiplicity across traits.

## Compare the scan with GEMMA

The package includes precomputed LOD scores from
[GEMMA](https://github.com/genetics-statistics/GEMMA) for the same probe.
Overlay them on the BulkLMM scan. The horizontal lines mark the two
permutation thresholds.

```@example bxd
gemma_path = joinpath(data, "GEMMA_BXDTrait1112", "gemma_lod_1112.txt")
gemma = vec(readdlm(gemma_path, Float64));
@assert length(gemma) == length(single.lod)
plot_QTL(single.lod, markers; thresholds=cutoffs.thrs, label="BulkLMM",
         title="Spleen expression of $probe", size=(860, 450),
         bottom_margin=5 * Plots.mm, left_margin=4 * Plots.mm)
plot_QTL!(gemma, markers; label="GEMMA", legend=:topright,
          linecolor=:purple, linestyle=:dash)
savefig("bxd-scan.png") # hide
nothing # hide
```

![BulkLMM and GEMMA LOD scores for X10339113 across chromosomes, with a peak on chromosome 2.](bxd-scan.png)

## Scan three traits together

Use [`bulkscan`](functions.md#bulkscan) to scan the same probe and its
two neighbors in the expression table. The default grid search estimates
one heritability per trait. Column 1 of `bulk.L` corresponds to the trait
we just scanned.

```@example bxd
first_probe = findfirst(==(probe), names(Y))
panel = Y[:, first_probe:first_probe+2];
bulk = bulkscan(panel, G, K)
```

```@example bxd
peaks = [argmax(column) for column in eachcol(bulk.L)]
DataFrame(probe=names(panel), marker=markers.Locus[peaks],
          lod=round.(vec(maximum(bulk.L; dims=1)); digits=3))
```

The grid search picks the same peak marker for X10339113 but gives a
slightly different LOD score. It selected a heritability of 0.8, while
`scan` estimated about 0.85. Use continuous optimization to compare the
two calculations under the same null model.

```@example bxd
exact = bulkscan(panel, G, K; method="null-exact", nb=1)
matches = isapprox(exact.L[:, 1], single.lod; atol=1e-6)
@assert matches # hide
matches
```

Continue to [eQTL mapping](eQTL_BulkLMM.md) to relate peak markers to
the genomic positions of hundreds of transcripts.
