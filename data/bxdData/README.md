## BXD spleen traits data used for BulkLMM.jl package demo:

This data directory contains the BXD mice spleen traits data, the corresponding mean genotype file and the meta data files.

Genotype-related files:
- spleen-bxd-genoprob.csv: contains the mean genotype probabilities of 79 samples at 7321 markers. 
- gmap.csv: contains the locus name, chromosome, cM and Mb of each of those 7321 genotyped markers.

Spleen traits-related files:
- spleen-pheno-nomissing.csv: contains the measurements of 79 samples on 35,554 spleen traits. 
- phenocovar.csv: contains the ProbeSet id, chromosome and Mb length of each of the 35,554 spleen traits.
- phenocovar_original.csv: the original file of the phenocovar.csv.

Kinship-related files:
- spleen-bxd-kinship.csv: the kinship matrix of the 79 samples.
- generate_kinship.jl: generates spleen-bxd-kinship.csv from spleen-bxd-genoprob.csv.

