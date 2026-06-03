"""
Lecture 01: Basic model and evaluation metrics

This script contains two small exercises:
0. Linear Regression with a simple synthetic dataset
1. Logistic Regression classification with npha.xlsx

Run from the repository root:
    python lecture01_basic_model_and_metrics.py

Required packages:
    pandas, numpy, matplotlib, scikit-learn, openpyxl
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
TARGET_COLUMN = "Number_of_Doctors_Visited"


def find_npha_file() -> Path:
    """Find npha.xlsx from common execution locations."""
    current = Path.cwd()
    candidates = [
        current / "data" / "inputs" / "npha.xlsx",
        current.parent / "data" / "inputs" / "npha.xlsx",
        Path(__file__).resolve().parent / "data" / "inputs" / "npha.xlsx",
        Path("/mnt/data/analysis-example-main/data/inputs/npha.xlsx"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find data/inputs/npha.xlsx. "
        "Please run this script from the repository root or update the path."
    )


def run_linear_regression_demo() -> None:
    """Run a tiny linear regression example with synthetic data."""
    print("\n" + "=" * 80)
    print("0. Linear Regression demo: study hours -> test score")
    print("=" * 80)

    rng = np.random.default_rng(RANDOM_STATE)
    study_hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    noise = rng.normal(loc=0.0, scale=5.0, size=len(study_hours))
    test_score = 45 + 5 * study_hours + noise

    X = study_hours.reshape(-1, 1)
    y = test_score

    reg_model = LinearRegression()
    reg_model.fit(X, y)
    y_pred = reg_model.predict(X)

    mae = mean_absolute_error(y, y_pred)
    rmse = mean_squared_error(y, y_pred) ** 0.5
    r2 = r2_score(y, y_pred)

    print(f"Regression equation: score = {reg_model.coef_[0]:.3f} * hours + {reg_model.intercept_:.3f}")
    print(f"MAE : {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R^2 : {r2:.3f}")

    plt.figure(figsize=(6, 4))
    plt.scatter(study_hours, test_score, label="Observed data")
    plt.plot(study_hours, y_pred, label="Linear regression")
    plt.xlabel("Study hours")
    plt.ylabel("Test score")
    plt.title("Linear Regression Demo")
    plt.legend()
    plt.tight_layout()
    plt.show()


def split_feature_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into numeric and categorical columns for this lecture example."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in X.columns:
        nunique = X[col].nunique(dropna=True)
        is_numeric = pd.api.types.is_numeric_dtype(X[col])

        # Treat low-cardinality numeric columns as categorical survey items.
        if is_numeric and nunique > 10:
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols


def make_logistic_regression_pipeline(
    numeric_cols: list[str], categorical_cols: list[str]
) -> Pipeline:
    """Create a preprocessing + logistic regression pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(max_iter=2000, solver="lbfgs")

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ]
    )
    return model


def run_logistic_regression_demo() -> None:
    """Run a simple logistic regression classification example with npha.xlsx."""
    print("\n" + "=" * 80)
    print("1. Logistic Regression demo: NPHA classification")
    print("=" * 80)

    npha_path = find_npha_file()
    df = pd.read_excel(npha_path, sheet_name="npha")

    print(f"Data file: {npha_path}")
    print(f"Data shape: {df.shape[0]} samples, {df.shape[1]} columns")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' was not found in the dataset.")

    # Remove constant columns because they do not help prediction.
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=True) <= 1]
    if constant_cols:
        print(f"Dropped constant columns: {constant_cols}")
        df = df.drop(columns=constant_cols)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    numeric_cols, categorical_cols = split_feature_columns(X)
    print(f"\nNumeric features    : {numeric_cols}")
    print(f"Categorical features: {categorical_cols}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples    : {len(X_test)}")

    model = make_logistic_regression_pipeline(numeric_cols, categorical_cols)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    balanced_acc = balanced_accuracy_score(y_test, y_pred)

    # A simple baseline: always predict the majority class in the training set.
    majority_class = y_train.value_counts().idxmax()
    y_baseline = np.full(shape=len(y_test), fill_value=majority_class)
    baseline_accuracy = accuracy_score(y_test, y_baseline)
    baseline_macro_f1 = f1_score(y_test, y_baseline, average="macro")
    baseline_balanced_acc = balanced_accuracy_score(y_test, y_baseline)

    print("\nEvaluation metrics")
    print("-" * 80)
    print(f"Accuracy          : {accuracy:.3f}")
    print(f"Macro F1          : {macro_f1:.3f}")
    print(f"Balanced Accuracy : {balanced_acc:.3f}")

    print("\nMajority-class baseline")
    print("-" * 80)
    print(f"Predicted class   : {majority_class}")
    print(f"Accuracy          : {baseline_accuracy:.3f}")
    print(f"Macro F1          : {baseline_macro_f1:.3f}")
    print(f"Balanced Accuracy : {baseline_balanced_acc:.3f}")

    print("\nClassification report")
    print("-" * 80)
    print(classification_report(y_test, y_pred, zero_division=0))

    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("\nConfusion matrix")
    print("-" * 80)
    print(pd.DataFrame(cm, index=[f"Actual {c}" for c in labels], columns=[f"Pred {c}" for c in labels]))

    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot(values_format="d")
    plt.title("Confusion Matrix: Logistic Regression")
    plt.tight_layout()
    plt.show()

    results = pd.DataFrame(
        [
            {
                "Model": "Majority baseline",
                "Accuracy": baseline_accuracy,
                "Macro F1": baseline_macro_f1,
                "Balanced Accuracy": baseline_balanced_acc,
            },
            {
                "Model": "Logistic Regression",
                "Accuracy": accuracy,
                "Macro F1": macro_f1,
                "Balanced Accuracy": balanced_acc,
            },
        ]
    )
    print("\nSummary")
    print("-" * 80)
    print(results.round(3))

    print("\nInterpretation hints")
    print("-" * 80)
    print("1. Accuracy can look high when the majority class is large.")
    print("2. Macro F1 gives equal importance to each class.")
    print("3. Balanced Accuracy is useful when class sizes are imbalanced.")
    print("4. The confusion matrix shows which classes are confused with each other.")


def main() -> None:
    run_linear_regression_demo()
    run_logistic_regression_demo()


if __name__ == "__main__":
    main()
