# eQTL mapping

An expression quantitative trait locus (eQTL) is a genomic region
associated with variation in gene expression. Here we ask whether each
transcript's strongest association lies near its own genomic position.
We use the BXD spleen data and scan **724 traits at 7,321 markers**.
The last section shows how to scale up to all 35,554 traits.

## Choose a subset with known positions

This page runs independently of [BXD genome scans](QTL_BulkLMM.md).
See [Getting Started](getting_started.md) for the tutorial dependencies.

```@example eqtl
using BulkLMM, CSV, DataFrames
using Plots, BigRiverQTLPlots

data = pkgdir(BulkLMM, "data", "bxdData")
markers = read_csv(joinpath(data, "gmap.csv"));
probes = read_csv(joinpath(data, "phenocovar.csv"));
chromosomes = Set(markers.Chr)
mapped = findall(chr -> chr in chromosomes, probes.Chr);
selected = mapped[1:40:end];
positions = probes[selected, :];
@assert Set(positions.Chr) == chromosomes # hide
(total=nrow(probes), mapped=length(mapped), selected=length(selected))
```

We keep probes on chromosomes represented in the marker map, then take
every 40th probe in file order. This gives a reproducible illustration
without selecting on the strength of association.

The first column of the expression file contains sample IDs. Add one
to each probe index to select the corresponding expression column. Check
that the column names match the probe IDs in the same order.

```@example eqtl
trait_file = joinpath(data, "spleen-pheno-nomissing.csv")
traits = read_csv(trait_file; select=vcat(1, selected .+ 1));
Y = traits[:, 2:end];
@assert names(Y) == "X" .* string.(positions.ProbeSet)
first(positions, 3)
```

## Align the samples and markers

The genotype file has two complementary probabilities per marker.
Use its odd-numbered columns and check the marker order against the map.
The saved kinship matrix includes sample IDs on both axes.

```@example eqtl
G = read_csv(joinpath(data, "spleen-bxd-genoprob.csv");
             select=(i, name) -> isodd(i));
loci = [replace(id, "-" => ".") for id in markers.Locus];
@assert all(endswith.(names(G), ".AA." .* loci))
kin = read_csv(joinpath(data, "spleen-bxd-kinship.csv"));
ids = string.(traits[:, 1]);
@assert allunique(ids) && ids == string.(kin.sample_id) == names(kin)[2:end]
@assert size(G, 1) == length(ids)
K = Matrix{Float64}(kin[:, 2:end]);
(traits=size(Y), markers=size(G), kinship=size(K))
```

## Find the strongest association for each transcript

[`bulkscan`](functions.md#bulkscan) tests each trait separately and shares
computations across traits. Each column of the resulting LOD matrix
corresponds to one row of `positions`.

```@example eqtl
result = bulkscan(Y, G, K; method="null-grid")
```

The row of the highest score in each column identifies the peak marker.
The table below shows the five highest peaks. Compare the transcript
and marker chromosomes first, then compare their positions in megabases
when the chromosomes match.

```@example eqtl
@assert size(result.L) == (nrow(markers), nrow(positions))
peak_rows = [argmax(column) for column in eachcol(result.L)];
peaks = DataFrame(
    probe=positions.ProbeSet, probe_chr=positions.Chr, probe_Mb=positions.Mb,
    marker=markers.Locus[peak_rows], peak_chr=markers.Chr[peak_rows],
    peak_Mb=markers.Mb[peak_rows], lod=vec(maximum(result.L; dims=1))
)
first(sort(peaks, :lod; rev=true), 5)
```

For example, probe 10403046 maps to chromosome 12 at about 116.73 Mb.
Its peak marker, rs50557938, lies on the same chromosome near 115.69 Mb.
This pair appears close to the diagonal in the plot below.

## Plot peak positions

Each point represents a transcript whose maximum LOD exceeds 5.
The horizontal axis gives the peak marker's position and the vertical
axis gives the transcript's position. Color indicates the peak LOD score.

```@example eqtl
plot_eQTL(result.L, positions, markers; threshold=5.0)
savefig("bxd-eqtl.png") # hide
nothing # hide
```

![Peak marker position versus transcript position across the BXD genome.](bxd-eqtl.png)

Points near the diagonal suggest local associations. Points far from
the diagonal suggest more distant associations. A threshold of 5 here
controls which points appear in the plot. Assessing genome-wide
significance and testing multiple traits require separate statistical
checks.

## Run the full scan

The following code uses all expression columns, including probes without
a mapped position. The LOD matrix alone requires about 1.94 GiB, and
the computation needs additional memory for intermediate arrays.
The documentation build runs only the subset above.

```julia
all_traits = read_csv(trait_file);
@assert string.(all_traits[:, 1]) == ids
Y_all = all_traits[:, 2:end-1];  # drop the sample ID and sex columns
@assert names(Y_all) == "X" .* string.(probes.ProbeSet)
full = bulkscan(Y_all, G, K);
size(full.L)  # (7321, 35554)
```

To visualize the full scan, use the same `mapped` indices on the columns
of the LOD matrix and the rows of the probe table. The subset operation
below also allocates a copy of the selected scores.

```julia
plot_eQTL(full.L[:, mapped], probes[mapped, :], markers; threshold=5.0)
```
