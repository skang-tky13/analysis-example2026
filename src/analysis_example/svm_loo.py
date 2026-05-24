"""SVM × LOO (Leave-One-Out) による分析"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, LeaveOneOut, StratifiedKFold

from utils import (
    CLASSES,
    OUTPUT_DIR,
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
PREFIX = "svm_loo"


def main() -> None:
    df = load_data(DATA_PATH)
    X, y, _ = preprocess_data(df)

    numeric_cols, categorical_cols = split_feature_columns(X)
    full_categories = compute_categories(X, categorical_cols)  # M1: fix rare-category encoding

    # M3: select C and gamma via 5-fold stratified CV on full X
    _cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    _proto = build_model_pipeline(
        X,
        SVC(kernel="rbf", probability=True, decision_function_shape="ovr", random_state=42),  # OvR scoring
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        categories=full_categories,
    )
    _gs = GridSearchCV(
        _proto,
        {
            "model__C": [0.1, 1.0, 10.0, 100.0],
            "model__gamma": ["scale", "auto", 0.01, 0.001],
        },
        cv=_cv,
        scoring="f1_macro",
        refit=False,
        n_jobs=-1,
    )
    _gs.fit(X, y)
    best_C = _gs.best_params_["model__C"]
    best_gamma = _gs.best_params_["model__gamma"]
    print(f"Best SVM C={best_C}, gamma={best_gamma} (5-fold CV on full X)")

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
            SVC(kernel="rbf", probability=True, decision_function_shape="ovr", random_state=42, C=best_C, gamma=best_gamma),  # OvR scoring
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            categories=full_categories,  # M1: stable category space across folds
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
        title="SVM ROC (LOO)",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_roc.png"),
    )
    plot_pr_curves(
        metrics,
        title="SVM PR Curve (LOO)",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_prc.png"),
    )
    plot_confusion_matrix(
        metrics["y_true"],
        metrics["y_pred"],
        title="SVM Confusion Matrix (LOO)",
        save_path=os.path.join(OUTPUT_DIR, f"{PREFIX}_cm.png"),
    )


if __name__ == "__main__":
    main()
