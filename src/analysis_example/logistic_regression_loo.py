"""ロジスティック回帰 × LOO (Leave-One-Out) による分析"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut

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
PREFIX = "logistic_regression_loo"


def main() -> None:
    df = load_data(DATA_PATH)
    X, y, _ = preprocess_data(df)

    numeric_cols, categorical_cols = split_feature_columns(X)

    loo = LeaveOneOut()
    n_classes = len(CLASSES)
    all_y_true = []
    all_y_pred = []
    all_y_prob = np.zeros((len(y), n_classes))

    print(f"LOO: {len(y)} folds — this may take a moment...")
    for fold, (train_idx, test_idx) in enumerate(loo.split(X)):
        if fold % 100 == 0:
            print(f"  fold {fold}/{len(y)}")
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train = y[train_idx]

        model = build_model_pipeline(
            X_train,
            LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42),
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
        )
        model.fit(X_train, y_train)

        pred = model.predict(X_test)
        prob = predict_proba_for_classes(model, X_test, CLASSES)

        all_y_true.append(y[test_idx[0]])
        all_y_pred.append(pred[0])
        all_y_prob[fold] = prob[0]

    y_true_all = np.array(all_y_true)
    y_pred_all = np.array(all_y_pred)

    metrics = compute_metrics(y_true_all, y_pred_all, all_y_prob, CLASSES)

    print("=== LOO Results ===")
    for k, v in metrics["summary"].items():
        print(f"  {k}: {v:.4f}")

    excel_path = os.path.join(OUTPUT_DIR, f"{PREFIX}_results.xlsx")
    save_results_to_excel(metrics, excel_path, split_label="LOO")

    plot_roc_curves(
        metrics,
        title="Logistic Regression ROC (LOO)",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_roc.png"),
    )
    plot_pr_curves(
        metrics,
        title="Logistic Regression PR Curve (LOO)",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_prc.png"),
    )
    plot_confusion_matrix(
        metrics["y_true"],
        metrics["y_pred"],
        title="Logistic Regression Confusion Matrix (LOO)",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_cm.png"),
    )


if __name__ == "__main__":
    main()
