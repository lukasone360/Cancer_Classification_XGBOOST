# Cancer Classification from DNA Methylation with XGBoost

This project classifies patient samples into **13 TCGA cancer types** from DNA methylation measurements. It was developed for the 2026 Computational and Systems Genomics Challenge and contains two related pipelines:

- **Task 1:** engineer biologically meaningful methylation features and maximize multiclass classification performance.
- **Task 2:** select at most 100 methylation probes while maximizing the challenge objective `accuracy - 0.01 × number of probes`.

The evaluation set used for the reported cross-validation results contains **4,418 labeled patients**.

## Main results

All values below are out-of-fold results from **5-fold stratified cross-validation** with shuffling and `random_state=42`.

| Experiment | Selected input | Accuracy | Macro F1 | ROC-AUC OvR | ROC-AUC OvO | Challenge score |
|---|---:|---:|---:|---:|---:|---:|
| **Task 1: main model** | 5,000 engineered features | **0.9660** | **0.96** | **0.9978** | **0.9977** | — |
| Task 1 + chromosome features | 5,023 features, including 23 chromosome means | 0.9658 | 0.96 | 0.9978 | 0.9977 | — |
| **Task 2: selected model** | **18 probes** | **0.5475** | 0.52 | 0.8878 | 0.8858 | **0.3675** |
| Task 2 without chromosome features | 20 probes | 0.5548 | 0.53 | 0.8899 | 0.8879 | 0.3548 |

The chromosome-level additions did not improve Task 1 accuracy. In Task 2, the no-chromosome variant had slightly higher raw accuracy, but the main 18-probe model achieved the better challenge score because it used fewer probes.

![Task 1 cross-validation summary](auc_roc_summary.png)

## Algorithm

The classifier is an **XGBoost multiclass gradient-boosted decision-tree model** implemented with `XGBClassifier`.

### Task 1 pipeline

1. Map methylation probes to genes; probes assigned to multiple genes are expanded so they contribute to each gene.
2. Convert raw probe measurements into biologically grouped features:
   - mean methylation for each gene;
   - gene × CpG-island context means (`island`, `shore`, and `shelf`);
   - gene × transcription-start-site distance means (`proximal`, `mid`, and `distal`);
   - global transcription-start-site distance means.
3. Rank engineered features by variance across patients and retain the top **5,000**.
4. Replace missing values using training-set feature medians.
5. Evaluate with 5-fold stratified cross-validation, then retrain on all labeled samples and predict the held-out test patients.

Task 1 XGBoost configuration:

```text
n_estimators     = 400
max_depth        = 4
learning_rate    = 0.05
subsample        = 0.85
colsample_bytree = 0.85
eval_metric      = mlogloss
```

![Task 1 model pipeline](model_pipeline_flowchart_clean.png)

### Task 2 pipeline

1. Calculate a supervised ANOVA F-score for every probe using the ratio of between-cancer to within-cancer methylation variation.
2. Rank all probes by F-score.
3. Test every probe count from **10 through 100** using 5-fold stratified cross-validation.
4. For each candidate set, construct gene, CpG-context, TSS-distance, global TSS, and chromosome mean features from only those probes.
5. Select the probe count maximizing:

```text
score = cross-validation accuracy - 0.01 × number of probes
```

6. Retrain the best model on all labeled patients, generate test predictions, and run GO enrichment for genes associated with the selected probes.

Task 2 XGBoost configuration:

```text
n_estimators     = 300
max_depth        = 3
learning_rate    = 0.05
subsample        = 0.85
colsample_bytree = 0.85
eval_metric      = mlogloss
```

![Task 2 model pipeline](task2_pipeline_flowchart.png)

## Cancer classes

The model predicts the following TCGA cohorts: BLCA, BRCA, CESC, COAD, HNSC, KIRC, KIRP, LIHC, LUAD, LUSC, PRAD, THCA, and UCEC.

## Repository guide

- [`methylation_xgboost_classifier.py`](Challenge_files_to_submit/Challenge2026_207636879_207554346/methylation_xgboost_classifier.py) — main Task 1 pipeline.
- [`task_2_classifier.py`](Challenge_files_to_submit/Challenge2026_207636879_207554346/task_2_classifier.py) — probe-constrained Task 2 pipeline.
- [`Challenge_files_to_submit/`](Challenge_files_to_submit/) — final submission code, reports, and prediction files.
- [`metrics_task_1.txt`](metrics_task_1.txt) — complete Task 1 metrics and per-class report.
- [`Challenge_files_to_submit/task_2/`](Challenge_files_to_submit/task_2/) — Task 2 metrics, selected probes, GO enrichment, and predictions.
- [`task_1_with_chromosome/`](task_1_with_chromosome/) and [`task_2_no_chr/`](task_2_no_chr/) — comparison experiments.
- [`go_enrichment_results/`](go_enrichment_results/) — biological enrichment outputs for selected genes.

## Running the project

Install the Python dependencies:

```bash
python3 -m pip install -r Challenge_files_to_submit/Challenge2026_207636879_207554346/requirements_task_1.txt
```

The pipelines require these source files:

```text
train.parquet
test.parquet
train_patients.csv
probes_info.csv
```

The large parquet datasets and `probes_info.csv` are intentionally excluded from GitHub because they exceed GitHub's regular file-size limits. Place them at the paths configured near the top of each classifier script, then run the relevant script with Python.

## Technology

Python, pandas, NumPy, PyArrow, scikit-learn, XGBoost, Matplotlib, and GSEApy.
