import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib_cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_metric(metrics_text, metric_name):
    pattern = re.compile(r"^" + re.escape(metric_name) + r":\s*([0-9.]+)\s*$")

    for line in metrics_text.splitlines():
        match = pattern.match(line.strip())
        if match:
            return float(match.group(1))

    return None


def parse_metrics(metrics_path):
    metrics_text = metrics_path.read_text(encoding="utf-8")

    wanted_metrics = {
        "Cross-validation accuracy": "cv_accuracy",
        "Cross-validation error": "cv_error",
        "Cross-validation ROC-AUC OvR": "roc_auc_ovr",
        "Cross-validation ROC-AUC OvO": "roc_auc_ovo",
        "Average fold accuracy": "average_fold_accuracy",
        "Average fold error": "average_fold_error",
    }

    parsed = {}
    for metric_name, key in wanted_metrics.items():
        value = read_metric(metrics_text, metric_name)
        if value is not None:
            parsed[key] = value

    return parsed


def annotate_bars(axis, bars):
    for bar in bars:
        height = bar.get_height()
        axis.annotate(
            f"{height:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )


def plot_auc_metrics(metrics, output_path):
    auc_names = []
    auc_values = []

    if "roc_auc_ovr" in metrics:
        auc_names.append("ROC-AUC OvR")
        auc_values.append(metrics["roc_auc_ovr"])

    if "roc_auc_ovo" in metrics:
        auc_names.append("ROC-AUC OvO")
        auc_values.append(metrics["roc_auc_ovo"])

    if not auc_values:
        raise ValueError("No ROC-AUC values were found in the metrics file.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Cross-validation AUC-ROC Summary", fontsize=16, fontweight="bold")

    auc_colors = ["#2f6f73", "#b85c38"][: len(auc_values)]
    auc_bars = axes[0].bar(auc_names, auc_values, color=auc_colors)
    axes[0].set_ylabel("AUC")
    axes[0].set_ylim(max(0.0, min(auc_values) - 0.02), 1.01)
    axes[0].set_title("ROC-AUC")
    axes[0].grid(axis="y", alpha=0.25)
    annotate_bars(axes[0], auc_bars)

    comparison_names = []
    comparison_values = []

    if "cv_accuracy" in metrics:
        comparison_names.append("CV accuracy")
        comparison_values.append(metrics["cv_accuracy"])

    if "average_fold_accuracy" in metrics:
        comparison_names.append("Avg fold accuracy")
        comparison_values.append(metrics["average_fold_accuracy"])

    if "cv_error" in metrics:
        comparison_names.append("CV error")
        comparison_values.append(metrics["cv_error"])

    if "average_fold_error" in metrics:
        comparison_names.append("Avg fold error")
        comparison_values.append(metrics["average_fold_error"])

    if comparison_values:
        comparison_colors = ["#4c78a8", "#72b7b2", "#e45756", "#f58518"][
            : len(comparison_values)
        ]
        comparison_bars = axes[1].bar(
            comparison_names,
            comparison_values,
            color=comparison_colors,
        )
        axes[1].set_ylabel("Score")
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("Validation Performance")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].tick_params(axis="x", rotation=20)
        annotate_bars(axes[1], comparison_bars)
    else:
        axes[1].axis("off")

    note = (
        "Note: metrics.txt contains summary AUC values only, so this graph shows "
        "AUC scores rather than a full ROC curve."
    )
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Create AUC-ROC summary graphs from a metrics.txt file."
    )
    parser.add_argument(
        "metrics_file",
        nargs="?",
        default="metrics_task_1.txt",
        help="Path to the metrics text file. Default: metrics_task_1.txt",
    )
    parser.add_argument(
        "--output",
        default="auc_roc_summary.png",
        help="Output image path. Default: auc_roc_summary.png",
    )
    args = parser.parse_args()

    metrics_path = Path(args.metrics_file)
    output_path = Path(args.output)

    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    metrics = parse_metrics(metrics_path)
    plot_auc_metrics(metrics, output_path)

    print("Saved AUC-ROC summary graph to:", output_path)


if __name__ == "__main__":
    main()
