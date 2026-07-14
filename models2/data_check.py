import os
from pathlib import Path
import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "inputs" / "npha-preprocess.xlsx"


def main(path: str = None):
    p = Path(path) if path else DEFAULT_PATH
    print(f"Checking for file: {p}")
    if not p.exists():
        print("File not found.")
        return 1
    try:
        xl = pd.ExcelFile(p)
        print("Sheets:", xl.sheet_names)
        df = xl.parse(xl.sheet_names[0])
        print("Columns:", list(df.columns))
        print("Preview:")
        print(df.head())
        return 0
    except Exception as e:
        print("Error reading Excel:", e)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
