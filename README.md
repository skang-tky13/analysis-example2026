# Analysis Example

## 作成日
2026-05-23T10:00（JST）

## 最終更新日
2026-05-24T22:13（JST）

## 概要

`npha.xlsx`（National Poll on Healthy Aging）の健康調査データを用いて、`Number_of_Doctors_Visited`（受診した医師数：1/2/3 の3クラス）を目的変数とした多クラス分類分析を行うプログラム群です。

ロジスティック回帰、RBF カーネル SVM、線形カーネル SVM の3モデルを、7:2:1 固定分割と Leave-One-Out (LOO) の2バリデーション方法で比較します。

## 対象データ

| 項目 | 内容 |
| ------ | ------ |
| ファイル | `data/inputs/npha.xlsx` |
| シート | `npha` |
| サンプル数 | 714 件 |
| 特徴量 | 元データ14列（`Age` は定数列のため除外され、実使用は13列） |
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
├── svm_linear_split.py             # SVM-linear × 7:2:1 固定分割
├── svm_linear_loo.py               # SVM-linear × LOO
└── compare_results.py              # 全設定の結果を横断比較
```

補足ドキュメントとして、実験目的・比較方法・結果解釈・結論を `inprementation.md` にまとめています。

## 実行方法

### 全通し実行（推奨）

```bash
uv run analysis_example
```

全7ステップ（LR split → LR LOO → SVM-RBF split → SVM-RBF LOO → SVM-linear split → SVM-linear LOO → 比較）を順に実行します。

### 個別実行

```bash
uv run python src/analysis_example/logistic_regression_split.py
uv run python src/analysis_example/logistic_regression_loo.py
uv run python src/analysis_example/svm_split.py
uv run python src/analysis_example/svm_loo.py
uv run python src/analysis_example/svm_linear_split.py
uv run python src/analysis_example/svm_linear_loo.py
uv run python src/analysis_example/compare_results.py  # 上記6スクリプトの実行後
```

結果は `data/outputs/` に出力されます（`.gitignore` 対象）。

## 前処理

### 列型の判定

カテゴリカル列と数値列の判定（`split_feature_columns`）は、固定分割では評価段階に応じて学習に使用できるデータのみから判定します。validation によるパラメータ選択時は train、最終 test 評価時は train+validation を基準にします。LOO ではフォールドごとの nunique が変化して列分類が揺れる問題を防ぐため、分割前の全データで一度だけ判定します。

### エンコーディング・スケーリング

- **数値列**: `StandardScaler`（各 train fold / train split 内で fit）
- **カテゴリカル列**: `OneHotEncoder(handle_unknown='ignore')`
  - 各カテゴリカル列では、欠損・不明コードとして扱われる `-1` を可能な限り残し、最初の非 `-1` カテゴリを参照カテゴリとして drop
  - 完全多重共線性を回避しつつ、`-1` の情報を one-hot 特徴として保持
  - 未知カテゴリはゼロベクトル（参照カテゴリ扱い）

現データでは、定数列の `Age` を除く13特徴量が整数型かつユニーク値数 10 以下であるため、`split_feature_columns` の判定ではすべてカテゴリカル列として扱われます。

### SVM の確率スコア

`SVC(probability=True)` を使用し、AUC / PR 曲線用のスコアには Platt scaling による較正済み確率を使用します。

## バリデーション方法

### 7:2:1 固定分割

データを train (70%) / validation (20%) / test (10%) に分割します。固定分割では GridSearchCV を使わず、各ハイパーパラメータ候補を train のみで学習し、validation の Macro F1 で最良パラメータを選択します。その後、選択したパラメータで train+validation に再学習し、test セットを最終評価にのみ使用します。**手法比較には test セット（10%）の指標のみを使用します。**

### Leave-One-Out (LOO)

全サンプル数 N 回のフォールドを実行し、各フォールドで n-1 サンプルを学習・1 サンプルをテストします。全サンプルに対する予測を集約して指標を計算します。

## 手法比較の設定

横断比較（`compare_results.py`）では以下の **6 設定** を比較します。validation セットの指標は固定分割でのパラメータ選択に使用済みのため除外しています。主な比較指標は、クラス不均衡を考慮して **Macro F1** とします。

| 設定名 | 手法 | バリデーション |
| ------ | ---- | -------------- |
| LR / 7:2:1 (test) | ロジスティック回帰 | 固定分割 test セット |
| LR / LOO | ロジスティック回帰 | Leave-One-Out |
| SVM-RBF / 7:2:1 (test) | SVM (RBF カーネル) | 固定分割 test セット |
| SVM-RBF / LOO | SVM (RBF カーネル) | Leave-One-Out |
| SVM-linear / 7:2:1 (test) | SVM (linear カーネル) | 固定分割 test セット |
| SVM-linear / LOO | SVM (linear カーネル) | Leave-One-Out |

## 出力ファイル

### 各手法・バリデーション方法ごと（6設定 × 各ファイル）

| 種別 | ファイル例 | 内容 |
| ------ | ----------- | ------ |
| Excel | `*_results.xlsx` | Summary / PerClass / ROC_data / PRC_data シート |
| PNG | `*_roc*.png` | ROC 曲線（クラス別 OVR） |
| PNG | `*_prc*.png` | PR 曲線（クラス別 OVR） |
| PNG | `*_cm*.png` | 混同行列ヒートマップ |

固定分割の `*_results.xlsx` には、パラメータ選択に使った validation 指標と、最終評価用の test 指標の両方を保存します。横断比較では test 指標のみを使用します。

### 横断比較（compare_results.py）

| 種別 | ファイル | 内容 |
| ------ | -------- | ------ |
| Excel | `comparison_results.xlsx` | 全設定の指標一覧（Summary / Detail シート） |
| PNG | `comparison_metrics_bar.png` | 指標ごとに全設定を並べたバーチャート |
| PNG | `comparison_radar.png` | 全指標を俯瞰するレーダーチャート |

## 評価指標

### サマリー指標（全設定共通）

| 指標名 | 説明 |
| ------ | ------ |
| Accuracy | 正解率 |
| Macro Recall | クラス別再現率の単純平均 |
| Specificity | クラス別特異度の単純平均（OVR） |
| F1-score (macro) | クラス別 F1 値の単純平均。主指標として使用 |
| AUC (macro) | クラス別 ROC-AUC の単純平均（OVR） |
| Balanced Accuracy | クラスサイズを考慮した再現率の平均（不均衡クラスへの配慮） |
| AUC (weighted) | クラス別サンプル数で重み付けした ROC-AUC（OVR） |

Accuracy は多数派クラスの影響を受けやすいため補助指標として扱います。AUC 系の指標はランキング性能の確認に有用です。SVM では `SVC(probability=True)` の Platt scaling による確率を使っていますが、小規模データでは確率較正が不安定になり得るため、Macro F1 とあわせて解釈します。

### クラス別指標（Excel PerClass シート）

- Precision / Recall / F1-score（`precision_recall_fscore_support`）
- 特異度（OVR 混同行列から算出）
- ROC-AUC（OVR）
- Average Precision（PR 曲線下面積）
