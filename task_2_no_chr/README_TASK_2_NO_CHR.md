# Task 2 Classifier Without Chromosome Features

This folder is for a task 2 comparison run without chromosome features.

Task 2 is different from task 1 because the model can use at most 100 probes.

The score is:

```text
score = accuracy - 0.01 * N
```

where `N` is the number of probes used.

## Main Idea

1. Rank all probes using the train labels.
2. Try different numbers of probes:

```text
10, 20, 30, 50, 75, 100
```

3. For each number of probes, create features only from those probes.
4. Run 5-fold cross-validation.
5. Calculate accuracy, error, ROC-AUC, and score.
6. Choose the number of probes with the best score.
7. Train the final model on all train patients.
8. Predict the real test patients.

## Probe Selection

The probes are ranked by an ANOVA-style score.

The idea is:

```text
good probes = probes whose methylation values are different between cancer types
```

This is supervised feature selection because it uses the known cancer labels from
`train_patients.csv`.

## Feature Sets

After choosing probes, the code creates these feature groups:

1. Gene methylation means:

```text
{gene}_gene_mean
```

2. Gene + CGIposition methylation means:

```text
{gene}_island_mean
{gene}_shore_mean
{gene}_shelf_mean
```

3. Gene + TSS-distance methylation means:

```text
{gene}_TSS_proximal_mean
{gene}_TSS_mid_mean
{gene}_TSS_distal_mean
```

This version does **not** create chromosome methylation features.

`CGIposition` and `distToTSS` are not added directly as metadata features. They
are only used to group probes before averaging methylation.

## How To Run

From the main challenge folder:

```bash
python3 task_2_no_chr/task_2_no_chr_classifier.py
```

## Output Files

All output files are saved inside `task_2_no_chr/`.

- `task_2_preds.csv` - final predictions for the real test set.
- `metrics_task_2.txt` - best N, accuracy, error, score, ROC-AUC, and report.
- `probe_count_comparison_task_2.csv` - comparison of N values.
- `cross_validation_metrics_task_2.csv` - metrics for each fold.
- `known_test_predictions_task_2.csv` - cross-validation predictions.
- `classification_report_task_2.csv` - classification report as a table.
- `selected_probes_task_2.csv` - final selected probes.
- `selected_probes_top_100_task_2.csv` - top 100 ranked probes.
- `feature_metadata_task_2.csv` - features and the probes used to make them.
- `selected_genes_task_2.csv` - genes for GO enrichment.
- `go_enrichment_task_2.csv` - GO enrichment results, if `gseapy` is installed.

## Parameters To Change

At the top of the script:

```python
batch_size = 100
random_state = 42
number_of_folds = 5
probe_numbers_to_try = [10, 20, 30, 50, 75, 100]
```
