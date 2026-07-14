from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "inputs" / "npha-preprocess.xlsx"
DEFAULT_SHEET = "encoded_all_categorical"


def load_data(path: str = None, target_col: str = None, sheet_name: str = DEFAULT_SHEET):
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise FileNotFoundError(f"Data file not found at {p}")
    df = pd.read_excel(p, sheet_name=sheet_name)
    if target_col and target_col in df.columns:
        return df, target_col
    if "Number_of_Doctors_Visited" in df.columns:
        return df, "Number_of_Doctors_Visited"
    # Try to infer a target column: prefer columns with 3 unique values
    candidate_cols = [c for c in df.columns if df[c].nunique() == 3]
    if candidate_cols:
        inferred = candidate_cols[0]
        print(f"Inferred target column: {inferred}")
        return df, inferred
    # fallback: ask the user to provide a target
    raise ValueError(
        "Could not infer target column. Please pass `target_col` to load_data() or inspect columns manually."
    )


def prepare_X_y(df, target_col: str):
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col} not in dataframe")
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()
    # Always encode labels to ensure they are 0..n_classes-1
    le = LabelEncoder()
    y = le.fit_transform(y)
    return X, y, le
