# XGBoost Classifier

This code trains a model that predicts the cancer type of each patient using
DNA methylation values.

The first feature we used is (in accordance with instructions given):

**For every gene, calculate the average methylation value of all probes that
belong to that gene.**

So instead of using every probe as a feature, the model uses genes as features.

we also added two more feature groups:

1. **Gene + CGIposition features**

For every patient, gene, and CGIposition group:

```text
gene_island_mean
gene_shore_mean
gene_shelf_mean
```

2. **Gene + TSS-distance features**

For every patient, gene, and TSS distance group:

```text
gene_TSS_proximal_mean
gene_TSS_mid_mean
gene_TSS_distal_mean
```

The TSS groups are:

```text
TSS_proximal: abs(distToTSS) <= 1500
TSS_mid: 1500 < abs(distToTSS) <= 10000
TSS_distal: abs(distToTSS) > 10000
```

we also added global TSS features:

```text
global_TSS_proximal_mean
global_TSS_mid_mean
global_TSS_distal_mean
```

## Files Needed

The script expects these files in the same folder:

- `train.parquet`
- `test.parquet`
- `train_patients.csv`
- `probes_info.csv`
- `task_1_preds.csv`

## How To Run

First install the needed packages:

```bash
python3 -m pip install -r requirements_task_1.txt
```

Then run:

```bash
python3 methylation_xgboost_classifier.py
```

## What The Code Does

1. Loads the patient labels from `train_patients.csv`.
2. Loads the probe to gene information from `probes_info.csv`.
3. Splits probes that belong to more than one gene.
4. Uses `CGIposition` to make island / shore / shelf probe groups.
5. Uses `distToTSS` to make TSS-distance probe groups.
6. Reads the methylation data in small batches of patients.
7. Calculates average methylation values for each feature group.
8. Chooses the top features with the highest variance.
9. Runs 5-fold cross-validation on the train data.
10. Saves accuracy, error, ROC-AUC, and classification report.
11. Trains again on all the train data.
12. Predicts cancer types for the real test patients.

## Output Files

- `task_1_preds.csv` - predictions for the test patients.
- `selected_features_task_1.csv` - the features selected for the model.
- `feature_metadata.csv` - shows which probes were used for each feature.
- `metrics_task_1.txt` - accuracy and classification report.
- `cross_validation_metrics_task_1.csv` - accuracy/error/ROC-AUC for each fold.
- `classification_report_task_1.csv` - same report in table form.
- `known_test_predictions_task_1.csv` - true and predicted labels from cross-validation.
- `feature_batches/` - temporary batch feature files created while the code runs.



