from __future__ import annotations

from pathlib import Path

import pandas as pd

INPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "inputs" / "npha.xlsx"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "inputs" / "npha-preprocess.xlsx"
SHEET_NAME = "npha"
TARGET_COL = "Number_of_Doctors_Visited"

# Codebook mappings provided by the user/documentation.
CODEBOOK = {
    "Age": {
        1: "50-64",
        2: "65-80",
    },
    "Physical_Health": {
        -1: "Refused",
        1: "Excellent",
        2: "Very_Good",
        3: "Good",
        4: "Fair",
        5: "Poor",
    },
    "Mental_Health": {
        -1: "Refused",
        1: "Excellent",
        2: "Very_Good",
        3: "Good",
        4: "Fair",
        5: "Poor",
    },
    "Dental_Health": {
        -1: "Refused",
        1: "Excellent",
        2: "Very_Good",
        3: "Good",
        4: "Fair",
        5: "Poor",
    },
    "Employment": {
        1: "Full_time",
        2: "Part_time",
        3: "Retired",
        4: "Not_working",
    },
    "Stress_Keeps_Patient_from_Sleeping": {
        0: "No",
        1: "Yes",
    },
    "Medication_Keeps_Patient_from_Sleeping": {
        0: "No",
        1: "Yes",
    },
    "Pain_Keeps_Patient_from_Sleeping": {
        0: "No",
        1: "Yes",
    },
    "Bathroom_Needs_Keeps_Patient_from_Sleeping": {
        0: "No",
        1: "Yes",
    },
    "Uknown_Keeps_Patient_from_Sleeping": {
        0: "No",
        1: "Yes",
    },
    "Trouble_Sleeping": {
        -1: "Refused",
        1: "Rarely_or_never",
        2: "Sometimes",
        3: "Often",
    },
    "Prescription_Sleep_Medication": {
        -1: "Refused",
        1: "Regularly",
        2: "Sometimes",
        3: "Never",
    },
    "Race": {
        1: "White_non_Hispanic",
        2: "Black_non_Hispanic",
        3: "Other_non_Hispanic",
        4: "Hispanic",
        5: "TwoPlusRaces_non_Hispanic",
    },
    "Gender": {
        1: "Male",
        2: "Female",
    },
    "Number_of_Doctors_Visited": {
        1: "0_1_doctors",
        2: "2_3_doctors",
        3: "4plus_doctors",
    },
}


def _map_with_fallback(series: pd.Series, mapping: dict[int, str]) -> pd.Series:
    mapped = series.map(mapping)
    fallback = series.astype("Int64").astype(str).radd("Unknown_")
    return mapped.fillna(fallback)


def main(input_path: Path = INPUT_PATH, output_path: Path = OUTPUT_PATH) -> int:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_excel(input_path, sheet_name=SHEET_NAME)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column not found: {TARGET_COL}")

    labeled = pd.DataFrame(index=df.index)
    for col in df.columns:
        if col in CODEBOOK:
            labeled[col] = _map_with_fallback(df[col], CODEBOOK[col])
        else:
            labeled[col] = df[col].astype(str)

    # Constant columns do not help model training. Keep this transparent by excluding only from encoded features.
    feature_cols = [c for c in labeled.columns if c != TARGET_COL]
    non_constant_feature_cols = [c for c in feature_cols if labeled[c].nunique(dropna=False) > 1]

    encoded_X = pd.get_dummies(
        labeled[non_constant_feature_cols],
        prefix=non_constant_feature_cols,
        prefix_sep="=",
        dtype=int,
    )
    encoded = pd.concat([encoded_X, labeled[[TARGET_COL]]], axis=1)

    schema_rows = []
    for col in df.columns:
        observed_codes = sorted(pd.Series(df[col].dropna().unique()).tolist())
        used_map = CODEBOOK.get(col, {})
        unknown_codes = [code for code in observed_codes if code not in used_map]
        schema_rows.append(
            {
                "column": col,
                "is_target": int(col == TARGET_COL),
                "n_unique_raw": int(df[col].nunique(dropna=True)),
                "raw_codes": ", ".join(map(str, observed_codes)),
                "mapped_categories": ", ".join(sorted(labeled[col].astype(str).unique().tolist())),
                "unknown_codes": ", ".join(map(str, unknown_codes)),
                "used_for_onehot": int(col in non_constant_feature_cols),
                "dropped_reason": "constant_feature" if col in feature_cols and col not in non_constant_feature_cols else "",
            }
        )

    schema_df = pd.DataFrame(schema_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        labeled.to_excel(writer, sheet_name="labeled", index=False)
        encoded.to_excel(writer, sheet_name="encoded_all_categorical", index=False)
        schema_df.to_excel(writer, sheet_name="schema", index=False)

    print(f"Saved: {output_path}")
    print(f"Rows: {len(df)}, Encoded feature columns: {encoded_X.shape[1]}")
    dropped = [c for c in feature_cols if c not in non_constant_feature_cols]
    print(f"Dropped constant feature columns: {dropped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
