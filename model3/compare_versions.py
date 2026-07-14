from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "inputs" / "npha.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
TARGET_COL = "Number_of_Doctors_Visited"

ORDINAL_COLS = [
    "Age",
    "Physical_Health",
    "Mental_Health",
    "Dental_Health",
    "Trouble_Sleeping",
    "Prescription_Sleep_Medication",
]

ALL_FEATURE_COLS = [
    "Age",
    "Physical_Health",
    "Mental_Health",
    "Dental_Health",
    "Employment",
    "Stress_Keeps_Patient_from_Sleeping",
    "Medication_Keeps_Patient_from_Sleeping",
    "Pain_Keeps_Patient_from_Sleeping",
    "Bathroom_Needs_Keeps_Patient_from_Sleeping",
    "Uknown_Keeps_Patient_from_Sleeping",
    "Trouble_Sleeping",
    "Prescription_Sleep_Medication",
    "Race",
    "Gender",
]


def load_raw() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")
    return pd.read_excel(DATA_PATH, sheet_name="npha")


def split_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET_COL]).copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y


def _drop_constant_columns(X: pd.DataFrame) -> pd.DataFrame:
    keep_cols = [c for c in X.columns if X[c].nunique(dropna=False) > 1]
    return X[keep_cols].copy()


def prep_v0_numeric_keep_minus1(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # Use raw integer codes as numeric features, keep -1 as-is.
    X, y = split_X_y(df)
    X = X.astype(int)
    X = _drop_constant_columns(X)
    return X, y


def prep_v1_numeric_drop_minus1(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # Remove rows where any feature uses -1 code.
    features = [c for c in df.columns if c != TARGET_COL]
    mask_minus1 = (df[features] == -1).any(axis=1)
    filtered = df.loc[~mask_minus1].copy()
    X, y = split_X_y(filtered)
    X = X.astype(int)
    X = _drop_constant_columns(X)
    return X, y


def prep_v2_numeric_impute_plus_flag(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # Replace -1 with mode for numeric learning and add binary missing flags.
    X, y = split_X_y(df)
    X = X.astype(int)

    for col in X.columns:
        minus1_mask = X[col] == -1
        if minus1_mask.any():
            X[f"{col}__was_minus1"] = minus1_mask.astype(int)
            non_minus1 = X.loc[~minus1_mask, col]
            if non_minus1.empty:
                fill_val = 0
            else:
                fill_val = int(non_minus1.mode().iloc[0])
            X.loc[minus1_mask, col] = fill_val

    X = _drop_constant_columns(X)
    return X, y


def prep_v3_refused_categorical(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[int]]:
    # Keep all features categorical, represent -1 as explicit Refused category.
    X, y = split_X_y(df)
    X = X.copy()

    for col in X.columns:
        X[col] = X[col].astype(int).astype(str)
        X.loc[X[col] == "-1", col] = "Refused"

    X = _drop_constant_columns(X)
    cat_idx = list(range(X.shape[1]))
    return X, y, cat_idx


def prep_v4_ordinal_categorical_mix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[int]]:
    # Ordinal columns stay numeric rank order; non-ordinal columns are categorical strings.
    X, y = split_X_y(df)
    X = X.copy()

    for col in X.columns:
        if col in ORDINAL_COLS:
            minus1_mask = X[col] == -1
            if minus1_mask.any():
                non_minus1 = X.loc[~minus1_mask, col]
                fill_val = int(non_minus1.mode().iloc[0]) if not non_minus1.empty else 0
                X.loc[minus1_mask, col] = fill_val
            X[col] = X[col].astype(int)
        else:
            X[col] = X[col].astype(int).astype(str)
            X.loc[X[col] == "-1", col] = "Refused"

    X = _drop_constant_columns(X)
    cat_idx = [i for i, col in enumerate(X.columns) if col not in ORDINAL_COLS]
    return X, y, cat_idx


def _run_grid(
    X: pd.DataFrame,
    y: pd.Series,
    estimator,
    param_grid: dict,
    scoring: str,
    fit_params: dict | None = None,
) -> GridSearchCV:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
        refit=True,
    )
    gs.fit(X, y, **(fit_params or {}))
    return gs


def _numeric_model_specs(v_has_rf: bool) -> list[tuple[str, object, dict]]:
    specs = [
        (
            "LR",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=3000, random_state=42)),
                ]
            ),
            {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
                "clf__solver": ["lbfgs"],
            },
        ),
        (
            "SVM",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(kernel="rbf", random_state=42)),
                ]
            ),
            {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__gamma": ["scale", 0.1, 0.01],
            },
        ),
    ]

    if v_has_rf:
        specs.append(
            (
                "RF",
                RandomForestClassifier(random_state=42),
                {
                    "n_estimators": [100, 300],
                    "max_depth": [None, 10, 30],
                    "min_samples_split": [2, 5],
                },
            )
        )
    return specs


def run_version_numeric(
    version: str,
    minus1_policy: str,
    feature_policy: str,
    tuning_metric: str,
    prep_fn: Callable[[pd.DataFrame], tuple[pd.DataFrame, pd.Series]],
    include_rf: bool,
    raw_df: pd.DataFrame,
) -> list[dict]:
    rows = []
    X, y = prep_fn(raw_df)
    for model_name, estimator, grid in _numeric_model_specs(v_has_rf=include_rf):
        gs = _run_grid(X, y, estimator=estimator, param_grid=grid, scoring=tuning_metric)
        rows.append(
            {
                "version": version,
                "minus1_policy": minus1_policy,
                "feature_policy": feature_policy,
                "model": model_name,
                "tuning_metric": tuning_metric,
                "n_samples": len(X),
                "n_features": X.shape[1],
                "best_score": float(gs.best_score_),
                "best_params": str(gs.best_params_),
            }
        )
    return rows


def run_version_v3(raw_df: pd.DataFrame) -> list[dict]:
    X, y, cat_idx = prep_v3_refused_categorical(raw_df)
    est = CatBoostClassifier(
        verbose=0,
        random_state=42,
        allow_writing_files=False,
    )
    grid = {
        "iterations": [100, 300],
        "depth": [4, 6],
        "learning_rate": [0.1, 0.03],
    }
    gs = _run_grid(
        X,
        y,
        estimator=est,
        param_grid=grid,
        scoring="f1_macro",
        fit_params={"cat_features": cat_idx},
    )
    return [
        {
            "version": "V3",
            "minus1_policy": "Refused category",
            "feature_policy": "categorical",
            "model": "CatBoost",
            "tuning_metric": "f1_macro",
            "n_samples": len(X),
            "n_features": X.shape[1],
            "best_score": float(gs.best_score_),
            "best_params": str(gs.best_params_),
        }
    ]


def run_version_v4(raw_df: pd.DataFrame) -> list[dict]:
    X, y, cat_idx = prep_v4_ordinal_categorical_mix(raw_df)
    est = CatBoostClassifier(
        verbose=0,
        random_state=42,
        allow_writing_files=False,
    )
    grid = {
        "iterations": [100, 300],
        "depth": [4, 6],
        "learning_rate": [0.1, 0.03],
    }
    gs = _run_grid(
        X,
        y,
        estimator=est,
        param_grid=grid,
        scoring="f1_macro",
        fit_params={"cat_features": cat_idx},
    )
    return [
        {
            "version": "V4",
            "minus1_policy": "ordinal-mode impute / categorical Refused",
            "feature_policy": "ordinal + categorical mix",
            "model": "CatBoost",
            "tuning_metric": "f1_macro",
            "n_samples": len(X),
            "n_features": X.shape[1],
            "best_score": float(gs.best_score_),
            "best_params": str(gs.best_params_),
        }
    ]


def main() -> int:
    raw_df = load_raw()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []

    results.extend(
        run_version_numeric(
            version="V0",
            minus1_policy="keep -1",
            feature_policy="numeric",
            tuning_metric="accuracy",
            prep_fn=prep_v0_numeric_keep_minus1,
            include_rf=False,
            raw_df=raw_df,
        )
    )

    results.extend(
        run_version_numeric(
            version="V1",
            minus1_policy="drop rows with -1",
            feature_policy="numeric",
            tuning_metric="f1_macro",
            prep_fn=prep_v1_numeric_drop_minus1,
            include_rf=True,
            raw_df=raw_df,
        )
    )

    results.extend(
        run_version_numeric(
            version="V2",
            minus1_policy="mode impute + missing flag",
            feature_policy="numeric + flag",
            tuning_metric="f1_macro",
            prep_fn=prep_v2_numeric_impute_plus_flag,
            include_rf=True,
            raw_df=raw_df,
        )
    )

    results.extend(run_version_v3(raw_df))
    results.extend(run_version_v4(raw_df))

    out = pd.DataFrame(results).sort_values(["version", "best_score"], ascending=[True, False])
    out_path = OUTPUT_DIR / "results_summary.csv"
    out.to_csv(out_path, index=False)

    print(f"Saved summary: {out_path}")
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
