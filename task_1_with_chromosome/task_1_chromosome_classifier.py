import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier


# ------------------------------------------------------------
# This script makes methylation features from probe groups.
# Main feature:
# average methylation of all probes that belong to each gene.
#
# Extra features:
# 1. gene + CGIposition group means
# 2. gene + TSS distance group means
# 3. global TSS distance group means
# 4. chromosome group means
# ------------------------------------------------------------


# Folders
script_folder = Path(__file__).parent
main_folder = script_folder.parent
output_folder = script_folder


# Files from the main folder
train_file = main_folder / "train.parquet"
test_file = main_folder / "test.parquet"
labels_file = main_folder / "train_patients.csv"
probes_file = main_folder / "probes_info.csv"
submission_file = main_folder / "task_1_preds.csv"


# Parameters
batch_size = 100
top_k_features = 5000
random_state = 42
number_of_folds = 5

batch_folder = output_folder / "feature_batches"
batch_folder.mkdir(exist_ok=True)


# The labels we need to submit in the final csv
cancer_to_number = {
    "TCGA-BRCA": 1,
    "TCGA-HNSC": 2,
    "TCGA-THCA": 3,
    "TCGA-PRAD": 4,
    "TCGA-LUAD": 5,
    "TCGA-UCEC": 6,
    "TCGA-BLCA": 7,
    "TCGA-LIHC": 8,
    "TCGA-LUSC": 9,
    "TCGA-KIRC": 10,
    "TCGA-CESC": 11,
    "TCGA-COAD": 12,
    "TCGA-KIRP": 13,
}


print("Loading labels and probe information...", flush=True)

labels = pd.read_csv(labels_file)
probes = pd.read_csv(
    probes_file,
    usecols=["probeID", "genesUniq", "CGIposition", "distToTSS", "CpG_chrm"],
)


# Some probes belong to more than one gene, for example "GENE1;GENE2".
# We split them so each probe can be counted for each gene.
probes = probes.rename(columns={"probeID": "probe_id"})
probes["gene"] = probes["genesUniq"].str.split(";")
probe_to_gene = probes[["probe_id", "gene"]].explode("gene")
probe_to_gene["gene"] = probe_to_gene["gene"].str.strip()
probe_to_gene = probe_to_gene.drop_duplicates()


def read_methylation_batch(parquet_file, patient_ids):
    methylation = pd.read_parquet(parquet_file, columns=["probe_id"] + patient_ids)

    if "probe_id" not in methylation.columns:
        methylation = methylation.reset_index()

    return methylation


# Make probe groups by CGIposition.
# N_Shore and S_Shore both become "shore".
# N_Shelf and S_Shelf both become "shelf".
probe_to_cgi = probes[["probe_id", "gene", "CGIposition"]].explode("gene")
probe_to_cgi["gene"] = probe_to_cgi["gene"].str.strip()
probe_to_cgi["CGIposition"] = probe_to_cgi["CGIposition"].str.lower()

probe_to_cgi["cgi_group"] = np.nan
probe_to_cgi.loc[probe_to_cgi["CGIposition"].str.contains("island", na=False), "cgi_group"] = "island"
probe_to_cgi.loc[probe_to_cgi["CGIposition"].str.contains("shore", na=False), "cgi_group"] = "shore"
probe_to_cgi.loc[probe_to_cgi["CGIposition"].str.contains("shelf", na=False), "cgi_group"] = "shelf"

probe_to_cgi = probe_to_cgi.dropna(subset=["cgi_group"])
probe_to_cgi["feature_name"] = (
    probe_to_cgi["gene"] + "_" + probe_to_cgi["cgi_group"] + "_mean"
)
probe_to_cgi = probe_to_cgi[["probe_id", "gene", "cgi_group", "feature_name"]]
probe_to_cgi = probe_to_cgi.drop_duplicates()


# Make probe groups by distance from TSS.
# distToTSS sometimes has several values separated by ";", because a gene can
# have several transcripts. I use the closest TSS distance for that probe.
def closest_tss_distance(distances):
    numbers = []

    for value in str(distances).split(";"):
        value = pd.to_numeric(value, errors="coerce")
        if not pd.isna(value):
            numbers.append(abs(value))

    if len(numbers) == 0:
        return np.nan

    return min(numbers)


probes["abs_distToTSS"] = probes["distToTSS"].apply(closest_tss_distance)
probes_with_tss = probes.dropna(subset=["abs_distToTSS"]).copy()

probes_with_tss["TSS_bin"] = "TSS_distal"
probes_with_tss.loc[probes_with_tss["abs_distToTSS"] <= 1500, "TSS_bin"] = "TSS_proximal"
probes_with_tss.loc[
    (probes_with_tss["abs_distToTSS"] > 1500)
    & (probes_with_tss["abs_distToTSS"] <= 10000),
    "TSS_bin",
] = "TSS_mid"

probe_to_tss = probes_with_tss[["probe_id", "gene", "TSS_bin"]].explode("gene")
probe_to_tss["gene"] = probe_to_tss["gene"].str.strip()
probe_to_tss["feature_name"] = (
    probe_to_tss["gene"] + "_" + probe_to_tss["TSS_bin"] + "_mean"
)
probe_to_tss = probe_to_tss[["probe_id", "gene", "TSS_bin", "feature_name"]]
probe_to_tss = probe_to_tss.drop_duplicates()

probe_to_global_tss = probes_with_tss[["probe_id", "TSS_bin"]].drop_duplicates()
probe_to_global_tss["feature_name"] = (
    "global_" + probe_to_global_tss["TSS_bin"] + "_mean"
)


# Make probe groups by chromosome.
probe_to_chromosome = probes[["probe_id", "CpG_chrm"]].dropna()
probe_to_chromosome["feature_name"] = probe_to_chromosome["CpG_chrm"] + "_mean"
probe_to_chromosome = probe_to_chromosome.drop_duplicates()


# Save information about which probes created each feature.
feature_metadata_parts = []

gene_metadata = probe_to_gene.groupby("gene")["probe_id"].apply(list).reset_index()
gene_metadata["feature_name"] = gene_metadata["gene"]
gene_metadata["feature_type"] = "gene_mean"
gene_metadata["TSS_bin"] = ""
gene_metadata["n_probes"] = gene_metadata["probe_id"].apply(len)
gene_metadata["probe_ids"] = gene_metadata["probe_id"].apply(lambda x: ";".join(x))
feature_metadata_parts.append(
    gene_metadata[["feature_name", "feature_type", "gene", "TSS_bin", "n_probes", "probe_ids"]]
)

cgi_metadata = probe_to_cgi.groupby(["feature_name", "gene"])["probe_id"].apply(list).reset_index()
cgi_metadata["feature_type"] = "gene_CGIposition_mean"
cgi_metadata["TSS_bin"] = ""
cgi_metadata["n_probes"] = cgi_metadata["probe_id"].apply(len)
cgi_metadata["probe_ids"] = cgi_metadata["probe_id"].apply(lambda x: ";".join(x))
feature_metadata_parts.append(
    cgi_metadata[["feature_name", "feature_type", "gene", "TSS_bin", "n_probes", "probe_ids"]]
)

tss_metadata = probe_to_tss.groupby(["feature_name", "gene", "TSS_bin"])["probe_id"].apply(list).reset_index()
tss_metadata["feature_type"] = "gene_TSS_bin_mean"
tss_metadata["n_probes"] = tss_metadata["probe_id"].apply(len)
tss_metadata["probe_ids"] = tss_metadata["probe_id"].apply(lambda x: ";".join(x))
feature_metadata_parts.append(
    tss_metadata[["feature_name", "feature_type", "gene", "TSS_bin", "n_probes", "probe_ids"]]
)

global_tss_metadata = probe_to_global_tss.groupby(["feature_name", "TSS_bin"])["probe_id"].apply(list).reset_index()
global_tss_metadata["feature_type"] = "global_TSS_bin_mean"
global_tss_metadata["gene"] = "GLOBAL"
global_tss_metadata["n_probes"] = global_tss_metadata["probe_id"].apply(len)
global_tss_metadata["probe_ids"] = global_tss_metadata["probe_id"].apply(lambda x: ";".join(x))
feature_metadata_parts.append(
    global_tss_metadata[["feature_name", "feature_type", "gene", "TSS_bin", "n_probes", "probe_ids"]]
)

chromosome_metadata = probe_to_chromosome.groupby(["feature_name", "CpG_chrm"])["probe_id"].apply(list).reset_index()
chromosome_metadata["feature_type"] = "chromosome_mean"
chromosome_metadata["gene"] = ""
chromosome_metadata["TSS_bin"] = ""
chromosome_metadata["n_probes"] = chromosome_metadata["probe_id"].apply(len)
chromosome_metadata["probe_ids"] = chromosome_metadata["probe_id"].apply(lambda x: ";".join(x))
feature_metadata_parts.append(
    chromosome_metadata[["feature_name", "feature_type", "gene", "TSS_bin", "n_probes", "probe_ids"]]
)

feature_metadata = pd.concat(feature_metadata_parts)
feature_metadata.to_csv(output_folder / "feature_metadata.csv", index=False)


# ------------------------------------------------------------
# Make train features
# ------------------------------------------------------------

print("Creating train gene-average features...", flush=True)

train_patients = list(labels["patient_id"])
train_batch_files = []
feature_sum = None
feature_sum_squared = None
feature_count = None

for start in range(0, len(train_patients), batch_size):
    batch_patients = train_patients[start:start + batch_size]
    print("Train patients", start + 1, "to", start + len(batch_patients), flush=True)

    # Read only a small group of patients each time, so the computer does not
    # need to hold the whole methylation table in memory.
    methylation = read_methylation_batch(train_file, batch_patients)

    methylation_gene = methylation.merge(probe_to_gene, on="probe_id")

    # Average all probes belonging to the same gene.
    gene_means = methylation_gene.groupby("gene")[batch_patients].mean()

    # Now rows are patients and columns are genes.
    gene_means = gene_means.T
    gene_means.index.name = "patient_id"

    # Average probes belonging to each gene + CGIposition group.
    methylation_cgi = methylation.merge(probe_to_cgi, on="probe_id")
    cgi_means = methylation_cgi.groupby("feature_name")[batch_patients].mean()
    cgi_means = cgi_means.T
    cgi_means.index.name = "patient_id"

    # Average probes belonging to each gene + TSS-distance group.
    methylation_tss = methylation.merge(probe_to_tss, on="probe_id")
    tss_means = methylation_tss.groupby("feature_name")[batch_patients].mean()
    tss_means = tss_means.T
    tss_means.index.name = "patient_id"

    # Global TSS-distance means, without separating by gene.
    methylation_global_tss = methylation.merge(probe_to_global_tss, on="probe_id")
    global_tss_means = methylation_global_tss.groupby("feature_name")[batch_patients].mean()
    global_tss_means = global_tss_means.T
    global_tss_means.index.name = "patient_id"

    # Average probes belonging to each chromosome.
    methylation_chromosome = methylation.merge(probe_to_chromosome, on="probe_id")
    chromosome_means = methylation_chromosome.groupby("feature_name")[batch_patients].mean()
    chromosome_means = chromosome_means.T
    chromosome_means.index.name = "patient_id"

    all_features = pd.concat(
        [gene_means, cgi_means, tss_means, global_tss_means, chromosome_means],
        axis=1,
    )

    all_features = all_features.astype("float32")

    # Save this batch instead of keeping all batches in memory.
    batch_number = start // batch_size
    batch_file = batch_folder / ("train_batch_" + str(batch_number) + ".parquet")
    all_features.to_parquet(batch_file)
    train_batch_files.append(batch_file)

    # Keep only the numbers needed to calculate variance later.
    batch_sum = all_features.sum()
    batch_sum_squared = (all_features ** 2).sum()
    batch_count = all_features.count()

    if feature_sum is None:
        feature_sum = batch_sum
        feature_sum_squared = batch_sum_squared
        feature_count = batch_count
    else:
        feature_sum = feature_sum.add(batch_sum, fill_value=0)
        feature_sum_squared = feature_sum_squared.add(batch_sum_squared, fill_value=0)
        feature_count = feature_count.add(batch_count, fill_value=0)



# ------------------------------------------------------------
# Make test features
# ------------------------------------------------------------

print("Creating test gene-average features...", flush=True)

submission = pd.read_csv(submission_file)
test_patients = list(submission["patient_id"])
test_batch_files = []

for start in range(0, len(test_patients), batch_size):
    batch_patients = test_patients[start:start + batch_size]
    print("Test patients", start + 1, "to", start + len(batch_patients), flush=True)

    methylation = read_methylation_batch(test_file, batch_patients)

    methylation_gene = methylation.merge(probe_to_gene, on="probe_id")
    gene_means = methylation_gene.groupby("gene")[batch_patients].mean()
    gene_means = gene_means.T
    gene_means.index.name = "patient_id"

    methylation_cgi = methylation.merge(probe_to_cgi, on="probe_id")
    cgi_means = methylation_cgi.groupby("feature_name")[batch_patients].mean()
    cgi_means = cgi_means.T
    cgi_means.index.name = "patient_id"

    methylation_tss = methylation.merge(probe_to_tss, on="probe_id")
    tss_means = methylation_tss.groupby("feature_name")[batch_patients].mean()
    tss_means = tss_means.T
    tss_means.index.name = "patient_id"

    methylation_global_tss = methylation.merge(probe_to_global_tss, on="probe_id")
    global_tss_means = methylation_global_tss.groupby("feature_name")[batch_patients].mean()
    global_tss_means = global_tss_means.T
    global_tss_means.index.name = "patient_id"

    methylation_chromosome = methylation.merge(probe_to_chromosome, on="probe_id")
    chromosome_means = methylation_chromosome.groupby("feature_name")[batch_patients].mean()
    chromosome_means = chromosome_means.T
    chromosome_means.index.name = "patient_id"

    all_features = pd.concat(
        [gene_means, cgi_means, tss_means, global_tss_means, chromosome_means],
        axis=1,
    )

    all_features = all_features.astype("float32")

    batch_number = start // batch_size
    batch_file = batch_folder / ("test_batch_" + str(batch_number) + ".parquet")
    all_features.to_parquet(batch_file)
    test_batch_files.append(batch_file)


# ------------------------------------------------------------
# Simple feature selection
# ------------------------------------------------------------

print("Choosing the most useful features...", flush=True)

# Simple idea:
# features that change a lot between patients may be more useful.
feature_scores = (
    feature_sum_squared - (feature_sum ** 2 / feature_count)
) / (feature_count - 1)

feature_scores = feature_scores.sort_values(ascending=False)
selected_features = list(feature_scores.head(top_k_features).index)

# Force chromosome features to stay in the model, so this run really tests
# whether adding them helps.
chromosome_features = sorted(set(probe_to_chromosome["feature_name"]))
for feature in chromosome_features:
    if feature in feature_scores.index and feature not in selected_features:
        selected_features.append(feature)

feature_scores.reindex(selected_features).to_csv(output_folder / "selected_features_task_1_chromosome.csv")

selected_chromosome_features = [
    feature for feature in selected_features
    if feature in chromosome_features
]
pd.DataFrame({"feature_name": selected_chromosome_features}).to_csv(
    output_folder / "selected_chromosome_features_task_1.csv",
    index=False,
)


# ------------------------------------------------------------
# Load only selected features
# ------------------------------------------------------------

print("Loading selected train features...", flush=True)

train_feature_parts = []

for batch_file in train_batch_files:
    batch_features = pd.read_parquet(batch_file, columns=selected_features)
    train_feature_parts.append(batch_features)

train_features = pd.concat(train_feature_parts)

print("Loading selected test features...", flush=True)

test_feature_parts = []

for batch_file in test_batch_files:
    batch_features = pd.read_parquet(batch_file, columns=selected_features)
    test_feature_parts.append(batch_features)

test_features = pd.concat(test_feature_parts)


# Replace missing values with the median value of each gene.
gene_medians = train_features.median()
train_features = train_features.fillna(gene_medians)
test_features = test_features.fillna(gene_medians)


# ------------------------------------------------------------
# Labels
# ------------------------------------------------------------

labels = labels.set_index("patient_id")
train_labels = labels.loc[train_features.index, "cancer_type"]

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(train_labels)


# ------------------------------------------------------------
# Cross-validation
# ------------------------------------------------------------

print("Running cross-validation...", flush=True)

skf = StratifiedKFold(
    n_splits=number_of_folds,
    shuffle=True,
    random_state=random_state,
)

fold_metrics = []
all_known_test_results = []
all_known_test_probabilities = np.zeros((len(y), len(label_encoder.classes_)))
all_known_test_predictions = np.zeros(len(y), dtype=int)

for fold_number, (train_index, known_test_index) in enumerate(skf.split(train_features, y), start=1):
    print("Fold", fold_number, "of", number_of_folds, flush=True)

    X_train = train_features.iloc[train_index]
    X_known_test = train_features.iloc[known_test_index]
    y_train = y[train_index]
    y_known_test = y[known_test_index]

    model = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="mlogloss",
        random_state=random_state,
    )

    model.fit(X_train, y_train)

    known_test_predictions = model.predict(X_known_test)
    known_test_probabilities = model.predict_proba(X_known_test)

    accuracy = accuracy_score(y_known_test, known_test_predictions)
    error = sum(y_known_test != known_test_predictions) / len(y_known_test)

    roc_auc_ovr = roc_auc_score(
        y_known_test,
        known_test_probabilities,
        multi_class="ovr",
        average="macro",
    )

    roc_auc_ovo = roc_auc_score(
        y_known_test,
        known_test_probabilities,
        multi_class="ovo",
        average="macro",
    )

    fold_metrics.append({
        "fold": fold_number,
        "accuracy": accuracy,
        "error": error,
        "roc_auc_ovr": roc_auc_ovr,
        "roc_auc_ovo": roc_auc_ovo,
    })

    fold_results = pd.DataFrame()
    fold_results["fold"] = fold_number
    fold_results["patient_id"] = X_known_test.index
    fold_results["Label"] = y_known_test
    fold_results["predict_label"] = known_test_predictions
    fold_results["true_cancer_type"] = label_encoder.inverse_transform(y_known_test)
    fold_results["predicted_cancer_type"] = label_encoder.inverse_transform(known_test_predictions)
    fold_results["correct"] = (
        fold_results["true_cancer_type"]
        == fold_results["predicted_cancer_type"]
    )
    all_known_test_results.append(fold_results)

    all_known_test_predictions[known_test_index] = known_test_predictions
    all_known_test_probabilities[known_test_index] = known_test_probabilities


cv_metrics = pd.DataFrame(fold_metrics)
cv_metrics.to_csv(output_folder / "cross_validation_metrics_task_1_chromosome.csv", index=False)

known_test_results = pd.concat(all_known_test_results)
known_test_results.to_csv(output_folder / "known_test_predictions_task_1_chromosome.csv", index=False)

cv_accuracy = accuracy_score(y, all_known_test_predictions)
cv_error = sum(y != all_known_test_predictions) / len(y)

cv_roc_auc_ovr = roc_auc_score(
    y,
    all_known_test_probabilities,
    multi_class="ovr",
    average="macro",
)

cv_roc_auc_ovo = roc_auc_score(
    y,
    all_known_test_probabilities,
    multi_class="ovo",
    average="macro",
)

report_text = classification_report(
    y,
    all_known_test_predictions,
    target_names=label_encoder.classes_,
)
report_table = classification_report(
    y,
    all_known_test_predictions,
    target_names=label_encoder.classes_,
    output_dict=True,
)

print()
print("Cross-validation accuracy:", cv_accuracy)
print("Cross-validation error:", cv_error)
print("Cross-validation ROC-AUC OvR:", cv_roc_auc_ovr)
print("Cross-validation ROC-AUC OvO:", cv_roc_auc_ovo)
print("Selected features:", len(selected_features))
print("Selected chromosome features:", len(selected_chromosome_features))
print()
print(report_text)


# Save metrics so it is easier to compare different runs.
with open(output_folder / "metrics_task_1_chromosome.txt", "w") as metrics_file:
    metrics_file.write("Cross-validation folds: " + str(number_of_folds) + "\n\n")
    metrics_file.write("Cross-validation accuracy: " + str(cv_accuracy) + "\n\n")
    metrics_file.write("Cross-validation error: " + str(cv_error) + "\n\n")
    metrics_file.write("Cross-validation ROC-AUC OvR: " + str(cv_roc_auc_ovr) + "\n\n")
    metrics_file.write("Cross-validation ROC-AUC OvO: " + str(cv_roc_auc_ovo) + "\n\n")
    metrics_file.write("Average fold accuracy: " + str(cv_metrics["accuracy"].mean()) + "\n\n")
    metrics_file.write("Average fold error: " + str(cv_metrics["error"].mean()) + "\n\n")
    metrics_file.write("Selected features: " + str(len(selected_features)) + "\n\n")
    metrics_file.write("Selected chromosome features: " + str(len(selected_chromosome_features)) + "\n\n")
    metrics_file.write(report_text)

pd.DataFrame(report_table).T.to_csv(output_folder / "classification_report_task_1_chromosome.csv")


# ------------------------------------------------------------
# Train again on all train patients and predict the real test
# ------------------------------------------------------------

print("Training final model on all train patients...", flush=True)

model.fit(train_features, y)

test_predictions = model.predict(test_features)
test_cancer_types = label_encoder.inverse_transform(test_predictions)
test_numbers = [cancer_to_number[cancer] for cancer in test_cancer_types]


# ------------------------------------------------------------
# Save submission
# ------------------------------------------------------------

submission["predict_label"] = test_numbers
submission.to_csv(output_folder / "task_1_preds_chromosome.csv", index=False)

print("Done. Saved predictions to task_1_preds_chromosome.csv", flush=True)
print("Saved selected features to selected_features_task_1_chromosome.csv", flush=True)
