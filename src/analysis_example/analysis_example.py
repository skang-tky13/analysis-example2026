"""
analysis_example.py
分析用の主要な関数やクラスを定義します。
"""

import pandas as pd


def load_data(filepath: str) -> pd.DataFrame:
    """
    指定したExcelファイルからデータを読み込む
    """
    return pd.read_excel(filepath)


def main_analysis(df: pd.DataFrame) -> None:
    """
    データフレームに対して主要な分析処理を実行
    """
    # ここに分析ロジックを記述
    print("データの先頭:")
    print(df.head())
