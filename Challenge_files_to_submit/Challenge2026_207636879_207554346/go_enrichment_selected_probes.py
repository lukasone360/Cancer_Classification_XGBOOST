import re
from pathlib import Path

import gseapy as gp
import pandas as pd


base_dir = Path(__file__).resolve().parent

selected_features_file = base_dir / "selected_features_task_1.csv"
feature_metadata_file = base_dir / "feature_metadata.csv"
probes_file = base_dir / "probes_info.csv"

output_dir = base_dir / "go_enrichment_results"
output_dir.mkdir(exist_ok=True)

libraries = [
    "GO_Biological_Process_2026",
    "GTEx_Tissues_V8_2023",
]


def split_gene_names(value):
    if pd.isna(value):
        return []

    genes = []
    for gene in re.split(r"[;,]", str(value)):
        gene = gene.strip()
        if gene and gene.lower() != "nan":
            genes.append(gene)

    return genes


print("Loading selected model features...", flush=True)
selected_features = pd.read_csv(selected_features_file).iloc[:, 0].dropna()
selected_features = selected_features.astype(str).tolist()

print("Mapping selected features to probe IDs...", flush=True)
feature_metadata = pd.read_csv(
    feature_metadata_file,
    usecols=["feature_name", "feature_type", "gene", "n_probes", "probe_ids"],
)
selected_metadata = feature_metadata[
    feature_metadata["feature_name"].isin(selected_features)
].copy()

selected_probe_ids = set()
for probe_ids in selected_metadata["probe_ids"].dropna():
    selected_probe_ids.update(
        probe_id.strip()
        for probe_id in str(probe_ids).split(";")
        if probe_id.strip()
    )

print("Selected features:", len(selected_features), flush=True)
print("Matched selected features:", len(selected_metadata), flush=True)
print("Unique selected probes:", len(selected_probe_ids), flush=True)

selected_metadata.to_csv(
    output_dir / "selected_feature_metadata_for_enrichment.csv",
    index=False,
)

print("Loading geneNames for selected probes...", flush=True)
probe_info = pd.read_csv(
    probes_file,
    usecols=["probeID", "geneNames"],
)
selected_probe_info = probe_info[probe_info["probeID"].isin(selected_probe_ids)].copy()
selected_probe_info.to_csv(
    output_dir / "selected_probe_gene_names.csv",
    index=False,
)

genes = set()
for gene_names in selected_probe_info["geneNames"]:
    genes.update(split_gene_names(gene_names))

genes = sorted(genes)
pd.DataFrame({"gene": genes}).to_csv(
    output_dir / "selected_probe_genes_for_enrichment.csv",
    index=False,
)

print("Unique genes from selected probes:", len(genes), flush=True)

results = {}
for library in libraries:
    print("Running Enrichr:", library, flush=True)
    enrichment = gp.enrichr(
        gene_list=genes,
        gene_sets=library,
        organism="human",
        outdir=None,
        cutoff=0.1,
    )

    results[library] = enrichment.results
    output_file = output_dir / f"{library}_enrichment.csv"
    enrichment.results.to_csv(output_file, index=False)
    print("Saved", output_file, flush=True)

print("Done.", flush=True)
