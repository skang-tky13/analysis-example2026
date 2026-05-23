# Analysis Example

## 作成日
2026-05-23T10:00（JST）

## 最終更新日
2026-05-23T19:52（JST）

## 概要

`npha.xlsx`（National Poll on Healthy Aging）の健康調査データを用いて、`Number_of_Doctors_Visited`（受診した医師数：1/2/3 の3クラス）を目的変数とした多クラス分類分析を行うプログラム群です。

ロジスティック回帰と SVM の2手法を、7:2:1 固定分割と Leave-One-Out (LOO) の2バリデーション方法で比較します。

前処理は各 train split / train fold 内でのみ fit する `Pipeline` として実行し、カテゴリ特徴量は One-Hot Encoding します。

## 対象データ

| 項目 | 内容 |
| ------ | ------ |
| ファイル | `data/inputs/npha.xlsx` |
| シート | `npha` |
| サンプル数 | 714 件 |
| 特徴量 | 14 列（年齢・健康状態・睡眠障害要因・人口統計等） |
| 目的変数 | `Number_of_Doctors_Visited`（1 / 2 / 3） |

## ファイル構成

```text
src/analysis_example/
├── analysis_example.py             # オーケストレーター（全スクリプトを順に実行）
├── main.py                         # CLI エントリーポイント
├── utils.py                        # 共通処理（データ読み込み・前処理・指標計算・可視化・出力）
├── logistic_regression_split.py    # ロジスティック回帰 × 7:2:1 固定分割
├── logistic_regression_loo.py      # ロジスティック回帰 × LOO
├── svm_split.py                    # SVM × 7:2:1 固定分割
├── svm_loo.py                      # SVM × LOO
└── compare_results.py              # 全設定の結果を横断比較
```

## 実行方法

### 全通し実行（推奨）

```bash
uv run analysis_example
```

全5ステップ（LR split → LR LOO → SVM split → SVM LOO → 比較）を順に実行します。

### 個別実行

```bash
uv run python src/analysis_example/logistic_regression_split.py
uv run python src/analysis_example/logistic_regression_loo.py
uv run python src/analysis_example/svm_split.py
uv run python src/analysis_example/svm_loo.py
uv run python src/analysis_example/compare_results.py  # 上記4スクリプトの実行後
```

結果は `data/outputs/` に出力されます（`.gitignore` 対象）。

## 出力ファイル

### 各手法・バリデーション方法ごと（4設定 × 各ファイル）

| 種別 | ファイル例 | 内容 |
| ------ | ----------- | ------ |
| Excel | `*_results.xlsx` | Summary / PerClass / ROC_data / PRC_data シート |
| PNG | `*_roc*.png` | ROC 曲線（クラス別 OVR） |
| PNG | `*_prc*.png` | PR 曲線（クラス別 OVR） |
| PNG | `*_cm*.png` | 混同行列ヒートマップ |

### 横断比較（compare_results.py）

| 種別 | ファイル | 内容 |
| ------ | -------- | ------ |
| Excel | `comparison_results.xlsx` | 全設定の指標一覧（Summary / Detail シート） |
| PNG | `comparison_metrics_bar.png` | 指標ごとに全設定を並べたバーチャート |
| PNG | `comparison_radar.png` | 全指標を俯瞰するレーダーチャート |

## 評価指標

- 正解率 (Accuracy)
- 感度 (Sensitivity / Macro Recall)
- 特異度 (Specificity / Macro)
- F 値 (F1-score / Macro)
- クラス別 Precision / Recall / F1-score（`precision_recall_fscore_support`）
- ROC 曲線・AUC（One-vs-Rest、Macro 平均）
- PR 曲線・Average Precision（One-vs-Rest、クラス別）
