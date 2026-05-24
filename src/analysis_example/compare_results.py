"""6設定（LR/SVM-RBF/SVM-linear × 7:2:1/LOO）の比較分析"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils import OUTPUT_DIR

CONFIGS = {
    "LR / 7:2:1 (test)":         ("logistic_regression_split_results.xlsx", "test"),
    "LR / LOO":                   ("logistic_regression_loo_results.xlsx",   "LOO"),
    "SVM-RBF / 7:2:1 (test)":    ("svm_split_results.xlsx",                 "test"),
    "SVM-RBF / LOO":              ("svm_loo_results.xlsx",                   "LOO"),
    "SVM-linear / 7:2:1 (test)": ("svm_linear_split_results.xlsx",          "test"),
    "SVM-linear / LOO":           ("svm_linear_loo_results.xlsx",            "LOO"),
}

METRICS = ["accuracy", "macro_recall", "specificity", "f1", "macro_auc", "balanced_accuracy", "weighted_auc"]
METRIC_LABELS = {
    "accuracy":          "Accuracy",
    "macro_recall":      "Macro Recall",
    "specificity":       "Specificity",
    "f1":                "F1-score",
    "macro_auc":         "AUC (macro)",
    "balanced_accuracy": "Balanced Accuracy",
    "weighted_auc":      "AUC (weighted)",
}


def load_summary() -> pd.DataFrame:
    rows = []
    for label, (filename, split) in CONFIGS.items():
        path = os.path.join(OUTPUT_DIR, filename)
        df = pd.read_excel(path, sheet_name="Summary")
        row = df[df["split"] == split].iloc[0]
        entry = {"config": label}
        entry.update({m: row[m] for m in METRICS})
        rows.append(entry)
    return pd.DataFrame(rows)


def save_comparison_excel(df_summary: pd.DataFrame) -> None:
    path = os.path.join(OUTPUT_DIR, "comparison_results.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Summary", index=False)

        df_melted = df_summary.melt(id_vars="config", value_vars=METRICS,
                                    var_name="metric", value_name="value")
        df_melted["metric"] = df_melted["metric"].map(METRIC_LABELS)
        df_melted.to_excel(writer, sheet_name="Detail", index=False)
    print(f"Comparison Excel saved: {path}")


def plot_metric_bars(df_summary: pd.DataFrame) -> None:
    df_plot = df_summary.melt(id_vars="config", value_vars=METRICS,
                               var_name="metric", value_name="value")
    df_plot["metric"] = df_plot["metric"].map(METRIC_LABELS)

    palette = sns.color_palette("tab10", len(CONFIGS))

    fig, axes = plt.subplots(1, len(METRICS), figsize=(26, 5), sharey=False)
    for ax, metric_label in zip(axes, METRIC_LABELS.values()):
        data = df_plot[df_plot["metric"] == metric_label]
        sns.barplot(data=data, x="config", y="value", hue="config", palette=palette, legend=False, ax=ax)
        ax.set_title(metric_label)
        ax.set_xlabel("")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=45)
    sns.despine()
    fig.suptitle("Comparison: LR vs SVM-RBF vs SVM-linear  ×  7:2:1 split (test) vs LOO", fontsize=13, y=1.02)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "comparison_metrics_bar.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {path}")


def plot_radar(df_summary: pd.DataFrame) -> None:
    import numpy as np

    labels = [METRIC_LABELS[m] for m in METRICS]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    palette = sns.color_palette("tab10", len(df_summary))
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})

    for i, row in df_summary.iterrows():
        values = [row[m] for m in METRICS]
        values += values[:1]
        ax.plot(angles, values, linewidth=1.5, label=row["config"], color=palette[i])
        ax.fill(angles, values, alpha=0.08, color=palette[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title("Radar Chart: LR vs SVM-RBF vs SVM-linear  ×  7:2:1 split (test) vs LOO", fontsize=11, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)

    path = os.path.join(OUTPUT_DIR, "comparison_radar.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Radar chart saved: {path}")


def print_table(df_summary: pd.DataFrame) -> None:
    df_print = df_summary.copy()
    df_print.columns = ["Config"] + [METRIC_LABELS[m] for m in METRICS]
    print("\n=== Comparison Summary ===")
    print(df_print.to_string(index=False, float_format="{:.4f}".format))


def main() -> None:
    df_summary = load_summary()
    print_table(df_summary)
    save_comparison_excel(df_summary)
    plot_metric_bars(df_summary)
    plot_radar(df_summary)


if __name__ == "__main__":
    main()
