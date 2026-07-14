from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from compare_versions import DATA_PATH, TARGET_COL, prep_v1_numeric_drop_minus1

OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def main() -> int:
    df = pd.read_excel(DATA_PATH, sheet_name="npha")
    X, y = prep_v1_numeric_drop_minus1(df)

    # Best params from V1-RF run in results_summary.csv
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)

    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])

    report = classification_report(y, y_pred, labels=labels, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()

    macro_f1 = f1_score(y, y_pred, average="macro", zero_division=0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cm_csv = OUTPUT_DIR / "v1_rf_confusion_matrix.csv"
    cm_df.to_csv(cm_csv, index=True)

    report_csv = OUTPUT_DIR / "v1_rf_classification_report.csv"
    report_df.to_csv(report_csv, index=True)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.title(f"V1-RF Confusion Matrix (OOF 5-fold)\\nMacro-F1={macro_f1:.4f}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    cm_png = OUTPUT_DIR / "v1_rf_confusion_matrix.png"
    plt.savefig(cm_png, dpi=160)
    plt.close()

    print(f"Saved: {cm_csv}")
    print(f"Saved: {report_csv}")
    print(f"Saved: {cm_png}")
    print("\nClass-wise metrics:")
    print(report_df.to_string())
    print(f"\nMacro-F1 (OOF 5-fold): {macro_f1:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
