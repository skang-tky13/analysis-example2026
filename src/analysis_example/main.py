"""
main.py
エントリーポイント。コマンドラインから実行可能。
"""

from analysis_example.analysis_example import load_data, main_analysis


def main():
    # データファイルのパス
    data_path = "../../data/inputs/m_data.xlsx"
    df = load_data(data_path)
    main_analysis(df)


if __name__ == "__main__":
    main()
