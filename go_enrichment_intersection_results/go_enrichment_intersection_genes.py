from pathlib import Path

import gseapy as gp
import pandas as pd


base_dir = Path(__file__).resolve().parent

selected_genes_file = base_dir / "selected_genes_task_1.csv"
probe_genes_file = base_dir / "go_enrichment_results" / "selected_probe_genes_for_enrichment.csv"

output_dir = base_dir / "go_enrichment_intersection_results"
output_dir.mkdir(exist_ok=True)

libraries = [
    "GO_Biological_Process_2026",
    "GTEx_Tissues_V8_2023",
]


print("Loading gene lists...", flush=True)
selected_genes = set(
    pd.read_csv(selected_genes_file)["gene"].dropna().astype(str).str.strip()
)
probe_genes = set(
    pd.read_csv(probe_genes_file)["gene"].dropna().astype(str).str.strip()
)

genes = sorted(selected_genes & probe_genes)
pd.DataFrame({"gene": genes}).to_csv(
    output_dir / "intersection_genes_for_enrichment.csv",
    index=False,
)

print("Genes in selected_genes_task_1:", len(selected_genes), flush=True)
print("Genes in selected_probe_genes_for_enrichment:", len(probe_genes), flush=True)
print("Genes in both lists:", len(genes), flush=True)

results = {}
for library in libraries:
    print("Running Enrichr:", library, flush=True)
    enrichment = gp.enrichr(
        gene_list=genes,
        gene_sets=library,
        organism="human",
        outdir=None,
        cutoff=0.05,
    )

    results[library] = enrichment.results
    output_file = output_dir / f"{library}_enrichment.csv"
    enrichment.results.to_csv(output_file, index=False)
    print("Saved", output_file, flush=True)

print("Done.", flush=True)
