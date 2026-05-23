import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix,
)

TARGET_COL = "Number_of_Doctors_Visited"
CLASSES = [1, 2, 3]
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "outputs")


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_excel(filepath, sheet_name="npha")
    df = df.dropna()
    return df


def preprocess_data(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COL]).values
    y = df[TARGET_COL].astype(int).values
    feature_names = [c for c in df.columns if c != TARGET_COL]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, scaler, feature_names


def _specificity_per_class(y_true: np.ndarray, y_pred: np.ndarray, classes) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    specs = {}
    total = cm.sum()
    for i, cls in enumerate(classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        specs[cls] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return specs


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    classes=None,
) -> dict:
    if classes is None:
        classes = CLASSES

    y_bin = label_binarize(y_true, classes=classes)

    accuracy = accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    spec_per_class = _specificity_per_class(y_true, y_pred, classes)
    specificity = float(np.mean(list(spec_per_class.values())))

    macro_auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")

    per_class_precision = {}
    per_class_recall = {}
    per_class_f1 = {}
    per_class_auc = {}
    for i, cls in enumerate(classes):
        fpr_c, tpr_c, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        per_class_auc[cls] = auc(fpr_c, tpr_c)
        prec_c, rec_c, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        per_class_precision[cls] = float(np.mean(prec_c))
        per_class_recall[cls] = float(np.mean(rec_c))
        per_class_f1[cls] = (
            2 * per_class_precision[cls] * per_class_recall[cls]
            / (per_class_precision[cls] + per_class_recall[cls])
            if (per_class_precision[cls] + per_class_recall[cls]) > 0 else 0.0
        )

    roc_data = {}
    prc_data = {}
    for i, cls in enumerate(classes):
        fpr_c, tpr_c, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_data[cls] = {"fpr": fpr_c, "tpr": tpr_c}
        prec_c, rec_c, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        prc_data[cls] = {"precision": prec_c, "recall": rec_c}

    return {
        "summary": {
            "accuracy": accuracy,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "f1": f1,
            "macro_auc": macro_auc,
        },
        "per_class": {
            cls: {
                "precision": per_class_precision[cls],
                "recall": per_class_recall[cls],
                "specificity": spec_per_class[cls],
                "f1": per_class_f1[cls],
                "auc": per_class_auc[cls],
            }
            for cls in classes
        },
        "roc_data": roc_data,
        "prc_data": prc_data,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def save_results_to_excel(
    metrics: dict,
    filepath: str,
    split_label: str = "",
    extra_metrics: dict | None = None,
) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    rows = []
    label = split_label if split_label else "result"
    row = {"split": label}
    row.update(metrics["summary"])
    rows.append(row)
    if extra_metrics:
        for lbl, m in extra_metrics.items():
            r = {"split": lbl}
            r.update(m["summary"])
            rows.append(r)
    df_summary = pd.DataFrame(rows)

    per_rows = []
    base_lbl = split_label if split_label else "result"
    for cls, vals in metrics["per_class"].items():
        r = {"split": base_lbl, "class": cls}
        r.update(vals)
        per_rows.append(r)
    if extra_metrics:
        for lbl, m in extra_metrics.items():
            for cls, vals in m["per_class"].items():
                r = {"split": lbl, "class": cls}
                r.update(vals)
                per_rows.append(r)
    df_per_class = pd.DataFrame(per_rows)

    roc_frames = []
    all_metrics = {base_lbl: metrics}
    if extra_metrics:
        all_metrics.update(extra_metrics)
    for lbl, m in all_metrics.items():
        for cls, d in m["roc_data"].items():
            size = len(d["fpr"])
            tmp = pd.DataFrame({
                f"split": [lbl] * size,
                f"class": [cls] * size,
                "fpr": d["fpr"],
                "tpr": d["tpr"],
            })
            roc_frames.append(tmp)
    df_roc = pd.concat(roc_frames, ignore_index=True)

    prc_frames = []
    for lbl, m in all_metrics.items():
        for cls, d in m["prc_data"].items():
            size = len(d["precision"])
            tmp = pd.DataFrame({
                "split": [lbl] * size,
                "class": [cls] * size,
                "precision": d["precision"],
                "recall": d["recall"],
            })
            prc_frames.append(tmp)
    df_prc = pd.concat(prc_frames, ignore_index=True)

    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Summary", index=False)
        df_per_class.to_excel(writer, sheet_name="PerClass", index=False)
        df_roc.to_excel(writer, sheet_name="ROC_data", index=False)
        df_prc.to_excel(writer, sheet_name="PRC_data", index=False)

    print(f"Excel saved: {filepath}")


def plot_roc_curves(
    metrics: dict,
    title: str,
    save_path: str,
    extra_metrics: dict | None = None,
    classes=None,
) -> None:
    if classes is None:
        classes = CLASSES

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    palette = sns.color_palette("tab10", len(classes))

    fig, ax = plt.subplots(figsize=(8, 6))
    all_metrics = {"": metrics}
    if extra_metrics:
        all_metrics.update(extra_metrics)

    main_metrics = list(all_metrics.values())[0]
    for i, cls in enumerate(classes):
        d = main_metrics["roc_data"][cls]
        roc_auc_val = main_metrics["per_class"][cls]["auc"]
        sns.lineplot(
            x=d["fpr"], y=d["tpr"],
            ax=ax,
            color=palette[i],
            label=f"Class {cls} (AUC={roc_auc_val:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    sns.despine()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"ROC plot saved: {save_path}")


def plot_pr_curves(
    metrics: dict,
    title: str,
    save_path: str,
    extra_metrics: dict | None = None,
    classes=None,
) -> None:
    if classes is None:
        classes = CLASSES

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    palette = sns.color_palette("tab10", len(classes))

    fig, ax = plt.subplots(figsize=(8, 6))
    main_metrics = metrics

    for i, cls in enumerate(classes):
        d = main_metrics["prc_data"][cls]
        sns.lineplot(
            x=d["recall"], y=d["precision"],
            ax=ax,
            color=palette[i],
            label=f"Class {cls}",
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right")
    sns.despine()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"PR plot saved: {save_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_path: str,
    classes=None,
) -> None:
    if classes is None:
        classes = CLASSES

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    df_cm = pd.DataFrame(cm, index=[f"True {c}" for c in classes], columns=[f"Pred {c}" for c in classes])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(df_cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved: {save_path}")
