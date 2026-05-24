"""ロジスティック回帰 × 7:2:1 固定分割による分析"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from utils import (
    CLASSES,
    OUTPUT_DIR,
    build_model_pipeline,
    compute_metrics,
    load_data,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
    predict_proba_for_classes,
    preprocess_data,
    save_results_to_excel,
    split_feature_columns,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "inputs", "npha.xlsx")
PREFIX = "logistic_regression_split"


def main() -> None:
    df = load_data(DATA_PATH)
    X, y, _ = preprocess_data(df)

    numeric_cols, categorical_cols = split_feature_columns(X)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.1, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=2 / 9, stratify=y_trainval, random_state=42
    )

    model = build_model_pipeline(
        X_train,
        LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42),
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )
    model.fit(X_train, y_train)

    y_pred_val = model.predict(X_val)
    y_prob_val = predict_proba_for_classes(model, X_val, CLASSES)
    metrics_val = compute_metrics(y_val, y_pred_val, y_prob_val, CLASSES)

    y_pred_test = model.predict(X_test)
    y_prob_test = predict_proba_for_classes(model, X_test, CLASSES)
    metrics_test = compute_metrics(y_test, y_pred_test, y_prob_test, CLASSES)

    print("=== Validation ===")
    for k, v in metrics_val["summary"].items():
        print(f"  {k}: {v:.4f}")
    print("=== Test ===")
    for k, v in metrics_test["summary"].items():
        print(f"  {k}: {v:.4f}")

    excel_path = os.path.join(OUTPUT_DIR, f"{PREFIX}_results.xlsx")
    save_results_to_excel(
        metrics_val,
        excel_path,
        split_label="validation",
        extra_metrics={"test": metrics_test},
    )

    plot_roc_curves(
        metrics_val,
        title="Logistic Regression ROC (7:2:1 split) — Validation",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_roc_val.png"),
    )
    plot_roc_curves(
        metrics_test,
        title="Logistic Regression ROC (7:2:1 split) — Test",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_roc_test.png"),
    )
    plot_pr_curves(
        metrics_val,
        title="Logistic Regression PR Curve (7:2:1 split) — Validation",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_prc_val.png"),
    )
    plot_pr_curves(
        metrics_test,
        title="Logistic Regression PR Curve (7:2:1 split) — Test",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_prc_test.png"),
    )
    plot_confusion_matrix(
        metrics_val["y_true"],
        metrics_val["y_pred"],
        title="Logistic Regression Confusion Matrix (7:2:1 split) — Validation",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_cm_val.png"),
    )
    plot_confusion_matrix(
        metrics_test["y_true"],
        metrics_test["y_pred"],
        title="Logistic Regression Confusion Matrix (7:2:1 split) — Test",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_cm_test.png"),
    )


if __name__ == "__main__":
    main()
