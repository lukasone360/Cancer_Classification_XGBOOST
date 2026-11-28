import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier


# ------------------------------------------------------------
# Task 2:
# choose at most 100 probes, train a classifier, and calculate:
# score = accuracy - 0.01 * number_of_probes
# ------------------------------------------------------------


# Folders
script_folder = Path(__file__).parent
main_folder = script_folder.parent


# Files from the main folder
train_file = main_folder / "train.parquet"
test_file = main_folder / "test.parquet"
labels_file = main_folder / "train_patients.csv"
probes_file = main_folder / "probes_info.csv"
submission_file = main_folder / "task_2_preds.csv"


# Outputs stay inside task_2
output_folder = script_folder


# Parameters
batch_size = 100
random_state = 42
number_of_folds = 5
probe_numbers_to_try = np.arange(10, 101)
max_probes = max(probe_numbers_to_try)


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


def closest_tss_distance(distances):
    numbers = []

    for value in str(distances).split(";"):
        value = pd.to_numeric(value, errors="coerce")
        if not pd.isna(value):
            numbers.append(abs(value))

    if len(numbers) == 0:
        return np.nan

    return min(numbers)


def make_model():
    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="mlogloss",
        random_state=random_state,
    )

    return model


def read_methylation_batch(parquet_file, patient_ids):
    methylation = pd.read_parquet(parquet_file, columns=["probe_id"] + patient_ids)


    if "probe_id" not in methylation.columns:
        methylation = methylation.reset_index()

    return methylation


def rank_probes_by_cancer_difference():
    print("Ranking probes by how different they are between cancer types...", flush=True)

    train_patients = list(labels["patient_id"])
    cancer_types = sorted(labels["cancer_type"].unique())

    probe_ids = None
    sums = {}
    sums_squared = {}
    counts = {}

    for cancer in cancer_types:
        sums[cancer] = None
        sums_squared[cancer] = None
        counts[cancer] = None

    for start in range(0, len(train_patients), batch_size):
        batch_patients = train_patients[start:start + batch_size]
        print("Probe ranking patients", start + 1, "to", start + len(batch_patients), flush=True)

        methylation = read_methylation_batch(train_file, batch_patients)

        if probe_ids is None:
            probe_ids = list(methylation["probe_id"])

        for cancer in cancer_types:
            cancer_patients = labels.loc[
                labels["patient_id"].isin(batch_patients)
                & (labels["cancer_type"] == cancer),
                "patient_id",
            ]
            cancer_patients = list(cancer_patients)

            if len(cancer_patients) == 0:
                continue

            values = methylation[cancer_patients]
            batch_sum = values.sum(axis=1)
            batch_sum_squared = (values ** 2).sum(axis=1)
            batch_count = values.count(axis=1)

            if sums[cancer] is None:
                sums[cancer] = batch_sum
                sums_squared[cancer] = batch_sum_squared
                counts[cancer] = batch_count
            else:
                sums[cancer] = sums[cancer] + batch_sum
                sums_squared[cancer] = sums_squared[cancer] + batch_sum_squared
                counts[cancer] = counts[cancer] + batch_count

    total_sum = None
    total_sum_squared = None
    total_count = None

    for cancer in cancer_types:
        if total_sum is None:
            total_sum = sums[cancer].copy()
            total_sum_squared = sums_squared[cancer].copy()
            total_count = counts[cancer].copy()
        else:
            total_sum = total_sum + sums[cancer]
            total_sum_squared = total_sum_squared + sums_squared[cancer]
            total_count = total_count + counts[cancer]

    grand_mean = total_sum / total_count

    between_groups = 0
    within_groups = 0

    for cancer in cancer_types:
        class_mean = sums[cancer] / counts[cancer]
        between_groups = between_groups + counts[cancer] * ((class_mean - grand_mean) ** 2)
        within_groups = within_groups + (sums_squared[cancer] - (sums[cancer] ** 2 / counts[cancer]))

    number_of_classes = len(cancer_types)
    f_score = (between_groups / (number_of_classes - 1)) / (
        within_groups / (total_count - number_of_classes)
    )

    probe_scores = pd.DataFrame()
    probe_scores["probe_id"] = probe_ids
    probe_scores["f_score"] = f_score
    probe_scores = probe_scores.replace([np.inf, -np.inf], np.nan)
    probe_scores = probe_scores.dropna()
    probe_scores = probe_scores.sort_values("f_score", ascending=False)

    probe_scores.to_csv(output_folder / "all_probe_scores_task_2.csv", index=False)

    return probe_scores


def load_probe_values(parquet_file, patient_ids, selected_probe_ids, name):
    print("Loading", name, "values for selected probes...", flush=True)

    pieces = []

    for start in range(0, len(patient_ids), batch_size):
        batch_patients = patient_ids[start:start + batch_size]
        print(name, "patients", start + 1, "to", start + len(batch_patients), flush=True)

        methylation = read_methylation_batch(parquet_file, batch_patients)
        methylation = methylation[methylation["probe_id"].isin(selected_probe_ids)]
        methylation = methylation.set_index("probe_id")
        methylation = methylation.loc[selected_probe_ids]
        methylation = methylation.T
        methylation.index.name = "patient_id"

        pieces.append(methylation)

    probe_values = pd.concat(pieces)
    probe_values = probe_values.astype("float32")

    return probe_values


def add_feature(feature_table, feature_metadata, probe_values, feature_name, feature_type, gene, tss_bin, chromosome, probe_ids):
    probe_ids = [probe for probe in probe_ids if probe in probe_values.columns]

    if len(probe_ids) == 0:
        return feature_table, feature_metadata

    feature_table[feature_name] = probe_values[probe_ids].mean(axis=1)

    feature_metadata.append({
        "feature_name": feature_name,
        "feature_type": feature_type,
        "gene": gene,
        "TSS_bin": tss_bin,
        "chromosome": chromosome,
        "n_probes": len(probe_ids),
        "probe_ids": ";".join(probe_ids),
    })

    return feature_table, feature_metadata


def make_features_from_selected_probes(probe_values, selected_probe_ids, save_metadata, metadata_file):
    selected_info = probes[probes["probe_id"].isin(selected_probe_ids)].copy()
    feature_table = pd.DataFrame(index=probe_values.index)
    feature_metadata = []

    # Feature set 1: gene means
    gene_info = selected_info[["probe_id", "gene"]].explode("gene")
    gene_info["gene"] = gene_info["gene"].str.strip()

    for gene, group in gene_info.groupby("gene"):
        feature_name = gene + "_gene_mean"
        feature_table, feature_metadata = add_feature(
            feature_table,
            feature_metadata,
            probe_values,
            feature_name,
            "gene_mean",
            gene,
            "",
            "",
            list(group["probe_id"]),
        )

    # Feature set 2: gene + CGIposition means
    cgi_info = selected_info[["probe_id", "gene", "CGIposition"]].explode("gene")
    cgi_info["gene"] = cgi_info["gene"].str.strip()
    cgi_info["CGIposition"] = cgi_info["CGIposition"].str.lower()
    cgi_info["cgi_group"] = np.nan
    cgi_info.loc[cgi_info["CGIposition"].str.contains("island", na=False), "cgi_group"] = "island"
    cgi_info.loc[cgi_info["CGIposition"].str.contains("shore", na=False), "cgi_group"] = "shore"
    cgi_info.loc[cgi_info["CGIposition"].str.contains("shelf", na=False), "cgi_group"] = "shelf"
    cgi_info = cgi_info.dropna(subset=["cgi_group"])

    for (gene, cgi_group), group in cgi_info.groupby(["gene", "cgi_group"]):
        feature_name = gene + "_" + cgi_group + "_mean"
        feature_table, feature_metadata = add_feature(
            feature_table,
            feature_metadata,
            probe_values,
            feature_name,
            "gene_CGIposition_mean",
            gene,
            "",
            "",
            list(group["probe_id"]),
        )

    # Feature set 3: gene + TSS-distance means
    tss_info = selected_info.dropna(subset=["TSS_bin"]).copy()
    tss_info = tss_info[["probe_id", "gene", "TSS_bin"]].explode("gene")
    tss_info["gene"] = tss_info["gene"].str.strip()

    for (gene, tss_bin), group in tss_info.groupby(["gene", "TSS_bin"]):
        feature_name = gene + "_" + tss_bin + "_mean"
        feature_table, feature_metadata = add_feature(
            feature_table,
            feature_metadata,
            probe_values,
            feature_name,
            "gene_TSS_bin_mean",
            gene,
            tss_bin,
            "",
            list(group["probe_id"]),
        )

    # Global TSS-distance features
    for tss_bin, group in tss_info.groupby("TSS_bin"):
        feature_name = "global_" + tss_bin + "_mean"
        feature_table, feature_metadata = add_feature(
            feature_table,
            feature_metadata,
            probe_values,
            feature_name,
            "global_TSS_bin_mean",
            "GLOBAL",
            tss_bin,
            "",
            list(group["probe_id"]),
        )

    # Feature set 4: chromosome means
    chromosome_info = selected_info.dropna(subset=["CpG_chrm"])

    for chromosome, group in chromosome_info.groupby("CpG_chrm"):
        feature_name = chromosome + "_mean"
        feature_table, feature_metadata = add_feature(
            feature_table,
            feature_metadata,
            probe_values,
            feature_name,
            "chromosome_mean",
            "",
            "",
            chromosome,
            list(group["probe_id"]),
        )

    if save_metadata:
        pd.DataFrame(feature_metadata).to_csv(metadata_file, index=False)

    return feature_table


def run_cross_validation(features, y, number_of_probes):
    skf = StratifiedKFold(
        n_splits=number_of_folds,
        shuffle=True,
        random_state=random_state,
    )

    all_predictions = np.zeros(len(y), dtype=int)
    all_probabilities = np.zeros((len(y), len(label_encoder.classes_)))
    fold_rows = []
    prediction_rows = []

    for fold_number, (train_index, known_test_index) in enumerate(skf.split(features, y), start=1):
        print("N =", number_of_probes, "| fold", fold_number, "of", number_of_folds, flush=True)

        X_train = features.iloc[train_index]
        X_known_test = features.iloc[known_test_index]
        y_train = y[train_index]
        y_known_test = y[known_test_index]

        model = make_model()
        model.fit(X_train, y_train)

        predictions = model.predict(X_known_test)
        probabilities = model.predict_proba(X_known_test)

        accuracy = accuracy_score(y_known_test, predictions)
        error = sum(y_known_test != predictions) / len(y_known_test)
        score = accuracy - 0.01 * number_of_probes

        roc_auc_ovr = roc_auc_score(
            y_known_test,
            probabilities,
            multi_class="ovr",
            average="macro",
        )

        roc_auc_ovo = roc_auc_score(
            y_known_test,
            probabilities,
            multi_class="ovo",
            average="macro",
        )

        fold_rows.append({
            "N_probes": number_of_probes,
            "fold": fold_number,
            "accuracy": accuracy,
            "error": error,
            "score": score,
            "roc_auc_ovr": roc_auc_ovr,
            "roc_auc_ovo": roc_auc_ovo,
        })

        fold_predictions = pd.DataFrame()
        fold_predictions["N_probes"] = number_of_probes
        fold_predictions["fold"] = fold_number
        fold_predictions["patient_id"] = X_known_test.index
        fold_predictions["Label"] = y_known_test
        fold_predictions["predict_label"] = predictions
        fold_predictions["true_cancer_type"] = label_encoder.inverse_transform(y_known_test)
        fold_predictions["predicted_cancer_type"] = label_encoder.inverse_transform(predictions)
        fold_predictions["correct"] = (
            fold_predictions["true_cancer_type"]
            == fold_predictions["predicted_cancer_type"]
        )
        prediction_rows.append(fold_predictions)

        all_predictions[known_test_index] = predictions
        all_probabilities[known_test_index] = probabilities

    cv_accuracy = accuracy_score(y, all_predictions)
    cv_error = sum(y != all_predictions) / len(y)
    cv_score = cv_accuracy - 0.01 * number_of_probes

    cv_roc_auc_ovr = roc_auc_score(
        y,
        all_probabilities,
        multi_class="ovr",
        average="macro",
    )

    cv_roc_auc_ovo = roc_auc_score(
        y,
        all_probabilities,
        multi_class="ovo",
        average="macro",
    )

    summary = {
        "N_probes": number_of_probes,
        "cv_accuracy": cv_accuracy,
        "cv_error": cv_error,
        "cv_score": cv_score,
        "cv_roc_auc_ovr": cv_roc_auc_ovr,
        "cv_roc_auc_ovo": cv_roc_auc_ovo,
    }

    all_fold_metrics = pd.DataFrame(fold_rows)
    all_predictions_table = pd.concat(prediction_rows)

    return summary, all_fold_metrics, all_predictions_table, all_predictions


def run_go_enrichment(selected_probe_ids):
    selected_info = probes[probes["probe_id"].isin(selected_probe_ids)].copy()
    selected_genes = selected_info["gene"].explode()
    selected_genes = selected_genes.dropna().astype(str).str.strip()
    selected_genes = sorted(set(selected_genes[selected_genes != ""]))

    pd.DataFrame({"gene": selected_genes}).to_csv(
        output_folder / "selected_genes_task_2.csv",
        index=False,
    )

    try:
        import gseapy as gp
    except ImportError:
        print("gseapy is not installed, so GO enrichment was skipped.", flush=True)
        return

    libraries = ["GO_Biological_Process_2026", "GTEx_Tissues_V8_2023"]
    go_results = []

    for library in libraries:
        try:
            enrichment = gp.enrichr(
                gene_list=selected_genes,
                gene_sets=library,
                organism="human",
                outdir=None,
                cutoff=0.05,
            )

            table = enrichment.results.copy()
            table["library"] = library
            go_results.append(table)

        except Exception as error:
            print("GO enrichment failed for", library, ":", error, flush=True)

    if len(go_results) > 0:
        pd.concat(go_results).to_csv(output_folder / "go_enrichment_task_2.csv", index=False)


print("Loading labels and probe information...", flush=True)

labels = pd.read_csv(labels_file)
probes = pd.read_csv(
    probes_file,
    usecols=["probeID", "genesUniq", "CGIposition", "distToTSS", "CpG_chrm"],
)

probes = probes.rename(columns={"probeID": "probe_id"})
probes["gene"] = probes["genesUniq"].str.split(";")
probes["abs_distToTSS"] = probes["distToTSS"].apply(closest_tss_distance)

probes["TSS_bin"] = ""
probes.loc[probes["abs_distToTSS"] <= 1500, "TSS_bin"] = "TSS_proximal"
probes.loc[
    (probes["abs_distToTSS"] > 1500)
    & (probes["abs_distToTSS"] <= 10000),
    "TSS_bin",
] = "TSS_mid"
probes.loc[probes["abs_distToTSS"] > 10000, "TSS_bin"] = "TSS_distal"
probes.loc[probes["abs_distToTSS"].isna(), "TSS_bin"] = np.nan

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels["cancer_type"])


probe_scores = rank_probes_by_cancer_difference()
top_probe_ids = list(probe_scores.head(max_probes)["probe_id"])

selected_probes_table = probe_scores.head(max_probes).merge(
    probes,
    on="probe_id",
    how="left",
)
selected_probes_table.to_csv(output_folder / "selected_probes_top_100_task_2.csv", index=False)


train_probe_values = load_probe_values(
    train_file,
    list(labels["patient_id"]),
    top_probe_ids,
    "train",
)

submission = pd.read_csv(submission_file)
test_probe_values = load_probe_values(
    test_file,
    list(submission["patient_id"]),
    top_probe_ids,
    "test",
)


all_summaries = []
all_fold_metrics = []
best_score = -999
best_n = None
best_features = None
best_selected_probe_ids = None
best_predictions_table = None
best_predictions = None

for number_of_probes in probe_numbers_to_try:
    print("Testing", number_of_probes, "probes...", flush=True)

    selected_probe_ids = top_probe_ids[:number_of_probes]

    train_features = make_features_from_selected_probes(
        train_probe_values[selected_probe_ids],
        selected_probe_ids,
        save_metadata=False,
        metadata_file=None,
    )

    feature_medians = train_features.median()
    train_features = train_features.fillna(feature_medians)

    summary, fold_metrics, predictions_table, predictions = run_cross_validation(
        train_features,
        y,
        number_of_probes,
    )

    all_summaries.append(summary)
    all_fold_metrics.append(fold_metrics)

    if summary["cv_score"] > best_score:
        best_score = summary["cv_score"]
        best_n = number_of_probes
        best_features = train_features
        best_selected_probe_ids = selected_probe_ids
        best_predictions_table = predictions_table
        best_predictions = predictions


comparison = pd.DataFrame(all_summaries)
comparison.to_csv(output_folder / "probe_count_comparison_task_2.csv", index=False)

pd.concat(all_fold_metrics).to_csv(
    output_folder / "cross_validation_metrics_task_2.csv",
    index=False,
)

best_predictions_table.to_csv(
    output_folder / "known_test_predictions_task_2.csv",
    index=False,
)

report_text = classification_report(
    y,
    best_predictions,
    target_names=label_encoder.classes_,
)
report_table = classification_report(
    y,
    best_predictions,
    target_names=label_encoder.classes_,
    output_dict=True,
)

pd.DataFrame(report_table).T.to_csv(output_folder / "classification_report_task_2.csv")

best_summary = comparison.loc[comparison["N_probes"] == best_n].iloc[0]

with open(output_folder / "metrics_task_2.txt", "w") as metrics_file:
    metrics_file.write("Best number of probes: " + str(best_n) + "\n\n")
    metrics_file.write("Cross-validation accuracy: " + str(best_summary["cv_accuracy"]) + "\n\n")
    metrics_file.write("Cross-validation error: " + str(best_summary["cv_error"]) + "\n\n")
    metrics_file.write("Cross-validation score: " + str(best_summary["cv_score"]) + "\n\n")
    metrics_file.write("Cross-validation ROC-AUC OvR: " + str(best_summary["cv_roc_auc_ovr"]) + "\n\n")
    metrics_file.write("Cross-validation ROC-AUC OvO: " + str(best_summary["cv_roc_auc_ovo"]) + "\n\n")
    metrics_file.write(report_text)


print("Best N:", best_n, flush=True)
print("Best score:", best_score, flush=True)


pd.DataFrame({"probe_id": best_selected_probe_ids}).merge(
    probe_scores,
    on="probe_id",
    how="left",
).merge(
    probes,
    on="probe_id",
    how="left",
).to_csv(output_folder / "selected_probes_task_2.csv", index=False)


# Save metadata for the best chosen probe set.
best_train_features = make_features_from_selected_probes(
    train_probe_values[best_selected_probe_ids],
    best_selected_probe_ids,
    save_metadata=True,
    metadata_file=output_folder / "feature_metadata_task_2.csv",
)
best_train_features = best_train_features.fillna(best_train_features.median())


best_test_features = make_features_from_selected_probes(
    test_probe_values[best_selected_probe_ids],
    best_selected_probe_ids,
    save_metadata=False,
    metadata_file=None,
)
best_test_features = best_test_features[best_train_features.columns]
best_test_features = best_test_features.fillna(best_train_features.median())


print("Training final model on all train patients...", flush=True)

final_model = make_model()
final_model.fit(best_train_features, y)

test_predictions = final_model.predict(best_test_features)
test_cancer_types = label_encoder.inverse_transform(test_predictions)
test_numbers = [cancer_to_number[cancer] for cancer in test_cancer_types]

submission["predict_label"] = test_numbers
submission.to_csv(output_folder / "task_2_preds.csv", index=False)


run_go_enrichment(best_selected_probe_ids)


print("Done.", flush=True)
print("Saved task 2 predictions to task_2_preds.csv", flush=True)
print("Saved metrics to metrics_task_2.txt", flush=True)
