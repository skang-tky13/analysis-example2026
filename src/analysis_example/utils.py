import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize

TARGET_COL = "Number_of_Doctors_Visited"
CLASSES = [1, 2, 3]
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "outputs")


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_excel(filepath, sheet_name="npha")
    df = df.dropna()
    return df


def preprocess_data(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int).values
    feature_names = list(X.columns)
    return X, y, feature_names


def split_feature_columns(
    X: pd.DataFrame,
    max_categories: int = 10,
) -> tuple[list[str], list[str]]:
    # 0/1 binary columns are classified as categorical; after one-hot + drop=0 they become identity (intentional)
    categorical_cols = []
    numeric_cols = []
    for col in X.columns:
        series = X[col]
        if series.nunique(dropna=True) <= 1:
            continue  # constant column — no predictive value (e.g. Age=2 for all rows)
        if (
            pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or (
                pd.api.types.is_integer_dtype(series)
                and series.nunique(dropna=True) <= max_categories
            )
        ):
            categorical_cols.append(col)
        else:
            numeric_cols.append(col)
    return numeric_cols, categorical_cols


def _drop_categories_without_missing_code(
    X: pd.DataFrame,
    categorical_cols: list[str],
) -> list:
    drop_categories = []
    for col in categorical_cols:
        values = sorted(X[col].dropna().unique())
        non_missing_values = [v for v in values if v != -1]
        drop_categories.append(non_missing_values[0] if non_missing_values else values[0])
    return drop_categories


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    X: pd.DataFrame | None = None,
    categories=None,
) -> ColumnTransformer:
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        drop = (
            _drop_categories_without_missing_code(X, categorical_cols)
            if X is not None
            else "first"
        )
        transformers.append(
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop=drop,
                    categories=categories if categories is not None else "auto",
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_model_pipeline(
    X: pd.DataFrame,
    estimator,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    categories=None,
) -> Pipeline:
    if numeric_cols is None or categorical_cols is None:
        numeric_cols, categorical_cols = split_feature_columns(X)
    return Pipeline([
        ("preprocess", build_preprocessor(numeric_cols, categorical_cols, X, categories=categories)),
        ("model", estimator),
    ])


def compute_categories(X: pd.DataFrame, categorical_cols: list[str]) -> list:
    enc = OneHotEncoder(sparse_output=False)
    enc.fit(X[categorical_cols])
    return list(enc.categories_)


def predict_proba_for_classes(model, X, classes=None) -> np.ndarray:
    if classes is None:
        classes = CLASSES

    fitted_estimator = getattr(model, "named_steps", {}).get("model", model)
    model_classes = list(fitted_estimator.classes_)

    if hasattr(fitted_estimator, "predict_proba"):
        raw = model.predict_proba(X)
    else:
        # decision_function を softmax 正規化してスコアとして使用（Platt scaling の代替）
        decision = model.decision_function(X)
        if decision.ndim == 1:
            decision = np.column_stack([-decision, decision])
        shifted = decision - decision.max(axis=1, keepdims=True)
        exp_d = np.exp(shifted)
        raw = exp_d / exp_d.sum(axis=1, keepdims=True)

    prob_full = np.zeros((raw.shape[0], len(classes)))
    for ci, cls in enumerate(classes):
        if cls in model_classes:
            prob_full[:, ci] = raw[:, model_classes.index(cls)]
    return prob_full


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
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    precisions, recalls, f1s, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=classes,
        zero_division=0,
    )

    spec_per_class = _specificity_per_class(y_true, y_pred, classes)
    specificity = float(np.mean(list(spec_per_class.values())))

    macro_auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
    weighted_auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="weighted")

    per_class_precision = {}
    per_class_recall = {}
    per_class_f1 = {}
    per_class_auc = {}
    per_class_average_precision = {}
    for i, cls in enumerate(classes):
        fpr_c, tpr_c, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        per_class_auc[cls] = auc(fpr_c, tpr_c)
        per_class_average_precision[cls] = average_precision_score(y_bin[:, i], y_prob[:, i])
        per_class_precision[cls] = float(precisions[i])
        per_class_recall[cls] = float(recalls[i])
        per_class_f1[cls] = float(f1s[i])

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
            "macro_recall": macro_recall,
            "specificity": specificity,
            "f1": f1,
            "macro_auc": macro_auc,
            "balanced_accuracy": balanced_acc,
            "weighted_auc": weighted_auc,
        },
        "per_class": {
            cls: {
                "precision": per_class_precision[cls],
                "recall": per_class_recall[cls],
                "specificity": spec_per_class[cls],
                "f1": per_class_f1[cls],
                "auc": per_class_auc[cls],
                "average_precision": per_class_average_precision[cls],
            }
            for cls in classes
        },
        "roc_data": roc_data,
        "prc_data": prc_data,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
    classes=None,
) -> dict:
    if classes is None:
        classes = CLASSES
    rng = np.random.RandomState(random_state)
    n = len(y_true)
    boot_summaries = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < len(classes):
            continue
        m = compute_metrics(y_true[idx], y_pred[idx], y_prob[idx], classes)
        boot_summaries.append(m["summary"])
    alpha = (1 - ci) / 2
    return {
        key: (
            float(np.percentile([m[key] for m in boot_summaries], alpha * 100)),
            float(np.percentile([m[key] for m in boot_summaries], (1 - alpha) * 100)),
        )
        for key in boot_summaries[0]
    }


def save_results_to_excel(
    metrics: dict,
    filepath: str,
    split_label: str = "",
    extra_metrics: dict | None = None,
    extra_ci: dict | None = None,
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
            if extra_ci and lbl in extra_ci:
                for metric, (lo, hi) in extra_ci[lbl].items():
                    r[f"{metric}_ci95_lo"] = lo
                    r[f"{metric}_ci95_hi"] = hi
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
                "split": [lbl] * size,
                "class": [cls] * size,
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
        average_precision = main_metrics["per_class"][cls]["average_precision"]
        sns.lineplot(
            x=d["recall"], y=d["precision"],
            ax=ax,
            color=palette[i],
            label=f"Class {cls} (AP={average_precision:.3f})",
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
