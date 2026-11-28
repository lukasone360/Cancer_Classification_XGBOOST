# Task 1 With Chromosome Features

This folder is a comparison run for task 1.

It repeats the task 1 classifier, but adds one more feature set:

```text
chromosome methylation means
```

For example:

```text
chr1_mean
chr2_mean
chr3_mean
...
```

`CpG_chrm` is probe metadata. The code does not add chromosome as a raw
categorical feature. It uses chromosome only to group probes, then calculates
the mean methylation value for each chromosome group per patient.

## Feature Sets

This run uses:

1. Gene mean methylation.
2. Gene + CGIposition mean methylation.
3. Gene + TSS-distance mean methylation.
4. Chromosome mean methylation.

The chromosome features are forced to stay in the final selected feature list,
so this run really tests whether adding them helps.

## How To Run

From the main challenge folder:

```bash
python3 task_1_with_chromosome/task_1_chromosome_classifier.py
```

Or from inside this folder:

```bash
python3 task_1_chromosome_classifier.py
```

## Outputs

All outputs are saved inside `task_1_with_chromosome/`.

- `task_1_preds_chromosome.csv`
- `metrics_task_1_chromosome.txt`
- `cross_validation_metrics_task_1_chromosome.csv`
- `classification_report_task_1_chromosome.csv`
- `known_test_predictions_task_1_chromosome.csv`
- `selected_features_task_1_chromosome.csv`
- `selected_chromosome_features_task_1.csv`
- `feature_metadata.csv`
- `feature_batches/`

Compare `metrics_task_1_chromosome.txt` with the original task 1
`metrics_task_1.txt` to see whether chromosome features helped.
