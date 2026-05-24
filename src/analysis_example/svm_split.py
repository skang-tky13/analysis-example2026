"""SVM × 7:2:1 固定分割による分析"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from sklearn.svm import SVC
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from utils import (
    CLASSES,
    OUTPUT_DIR,
    bootstrap_ci,
    build_model_pipeline,
    compute_categories,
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
PREFIX = "svm_split"


def main() -> None:
    df = load_data(DATA_PATH)
    X, y, _ = preprocess_data(df)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.1, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=2 / 9, stratify=y_trainval, random_state=42
    )

    numeric_cols, categorical_cols = split_feature_columns(X_train)
    train_categories = compute_categories(X_train, categorical_cols)

    best_params = None
    best_score = -1.0
    best_model = None
    for C in [0.1, 1.0, 10.0, 100.0]:
        for gamma in ["scale", "auto", 0.01, 0.001]:
            candidate = build_model_pipeline(
                X_train,
                SVC(kernel="rbf", probability=True, decision_function_shape="ovr", random_state=42, C=C, gamma=gamma),  # OvR scoring
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols,
                categories=train_categories,
            )
            candidate.fit(X_train, y_train)
            score = f1_score(y_val, candidate.predict(X_val), average="macro", zero_division=0)
            if score > best_score:
                best_params = {"C": C, "gamma": gamma}
                best_score = score
                best_model = candidate
    print(
        f"Best SVM C={best_params['C']}, gamma={best_params['gamma']} "
        f"by validation macro-F1: {best_score:.4f}"
    )

    y_pred_val = best_model.predict(X_val)
    y_prob_val = predict_proba_for_classes(best_model, X_val, CLASSES)
    metrics_val = compute_metrics(y_val, y_pred_val, y_prob_val, CLASSES)

    final_numeric_cols, final_categorical_cols = split_feature_columns(X_trainval)
    final_categories = compute_categories(X_trainval, final_categorical_cols)
    model = build_model_pipeline(
        X_trainval,
        SVC(
            kernel="rbf",
            probability=True,
            decision_function_shape="ovr",
            random_state=42,
            C=best_params["C"],
            gamma=best_params["gamma"],
        ),  # OvR scoring
        numeric_cols=final_numeric_cols,
        categorical_cols=final_categorical_cols,
        categories=final_categories,
    )
    model.fit(X_trainval, y_trainval)

    y_pred_test = model.predict(X_test)
    y_prob_test = predict_proba_for_classes(model, X_test, CLASSES)
    metrics_test = compute_metrics(y_test, y_pred_test, y_prob_test, CLASSES)

    print("=== Validation ===")
    for k, v in metrics_val["summary"].items():
        print(f"  {k}: {v:.4f}")
    print("=== Test ===")
    for k, v in metrics_test["summary"].items():
        print(f"  {k}: {v:.4f}")

    # M4: bootstrap 95% CI for test split (72 samples)
    ci_test = bootstrap_ci(y_test, y_pred_test, y_prob_test)
    print("=== Test 95% CI ===")
    for k, (lo, hi) in ci_test.items():
        print(f"  {k}: [{lo:.4f}, {hi:.4f}]")

    excel_path = os.path.join(OUTPUT_DIR, f"{PREFIX}_results.xlsx")
    save_results_to_excel(
        metrics_val,
        excel_path,
        split_label="validation",
        extra_metrics={"test": metrics_test},
        extra_ci={"test": ci_test},
    )

    plot_roc_curves(
        metrics_val,
        title="SVM ROC (7:2:1 split) — Validation",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_roc_val.png"),
    )
    plot_roc_curves(
        metrics_test,
        title="SVM ROC (7:2:1 split) — Test",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_roc_test.png"),
    )
    plot_pr_curves(
        metrics_val,
        title="SVM PR Curve (7:2:1 split) — Validation",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_prc_val.png"),
    )
    plot_pr_curves(
        metrics_test,
        title="SVM PR Curve (7:2:1 split) — Test",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_prc_test.png"),
    )
    plot_confusion_matrix(
        metrics_val["y_true"],
        metrics_val["y_pred"],
        title="SVM Confusion Matrix (7:2:1 split) — Validation",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_cm_val.png"),
    )
    plot_confusion_matrix(
        metrics_test["y_true"],
        metrics_test["y_pred"],
        title="SVM Confusion Matrix (7:2:1 split) — Test",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_cm_test.png"),
    )


if __name__ == "__main__":
    main()
