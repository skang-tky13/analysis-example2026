# 実験まとめ

## 作成日
2026-05-24T14:38（JST）

## 最終更新日
2026-05-24T22:13（JST）

## 目的

National Poll on Healthy Aging の調査データ `npha.xlsx` を用いて、`Number_of_Doctors_Visited`（1 / 2 / 3 の3クラス）を予測する多クラス分類モデルを比較する。比較対象はロジスティック回帰（LR）、RBF カーネル SVM（SVM-RBF）、線形カーネル SVM（SVM-linear）の3モデルであり、クラス不均衡の影響を受けにくい **Macro F1** を主指標として評価する。

## 比較方法概要

入力データは欠損行を除外した 714 件で、元の特徴量は14列である。ただし `Age` は全件同一値（定数列）のため自動的に除外され、実際に使用する特徴量は13列である。目的変数のクラス分布は class 1 が131件、class 2 が372件、class 3 が211件であり、class 2 が最多である。

固定分割では、特徴量の列種別とカテゴリ空間を評価段階に応じて学習に使用できるデータのみから決定する。validation によるパラメータ選択時は train、最終 test 評価時は train+validation を基準にする。LOO では特徴量の列種別を分割前の全データで一度だけ判定し、その列リストを各 fold に渡す。現データでは使用する13特徴量すべてが整数型かつユニーク値数 10 以下であるため、すべてカテゴリカル列として one-hot 化される（one-hot 後の次元数は35）。one-hot 化では `-1` を可能な限り保持し、最初の非 `-1` カテゴリを参照カテゴリとして drop する。

固定分割のハイパーパラメータは、train のみで各候補を学習し、validation の `f1_macro` で選択する。選択後、train+validation で再学習して test を最終評価する。LOO 設定では計算コストを抑えるため、全 X に対する 5-fold 層化 CV で得られた最良パラメータを全 LOO fold に適用する（簡略化ネスト CV）。

| モデル | 探索グリッド | split での最良値 | LOO での最良値 |
| ------ | ------ | ------ | ------ |
| LR | C ∈ {0.01, 0.1, 1, 10, 100} | C=10 | C=100 |
| SVM-RBF | C ∈ {0.1, 1, 10, 100}、gamma ∈ {scale, auto, 0.01, 0.001} | C=10, gamma=scale | C=100, gamma=auto |
| SVM-linear | C ∈ {0.01, 0.1, 1, 10, 100} | C=10 | C=10 |

評価設定は次の6通りである。

| 設定 | 学習・評価方法 |
| ------ | ------ |
| LR / 7:2:1 (test) | train 70% / validation 20% / test 10% の固定分割。validation でパラメータ選択後、train+validation で再学習し、比較には test のみ使用 |
| LR / LOO | Leave-One-Out による out-of-fold 予測を集約 |
| SVM-RBF / 7:2:1 (test) | train 70% / validation 20% / test 10% の固定分割。validation でパラメータ選択後、train+validation で再学習し、比較には test のみ使用 |
| SVM-RBF / LOO | Leave-One-Out による out-of-fold 予測を集約 |
| SVM-linear / 7:2:1 (test) | train 70% / validation 20% / test 10% の固定分割。validation でパラメータ選択後、train+validation で再学習し、比較には test のみ使用 |
| SVM-linear / LOO | Leave-One-Out による out-of-fold 予測を集約 |

**多クラス戦略の違い：** LR（solver=lbfgs）は multinomial（全クラス同時最適化）、SVM（RBF・linear とも）は OvR（One-vs-Rest）を採用する。これは両モデルの設計上の差であり、統一できないため比較上の制約として留意する。linear SVM を加えることで、LR と同じ線形分離空間における比較が可能になる。

SVM は `SVC(probability=True)` を用い、AUC / PR 曲線用のスコアには Platt scaling による較正済み確率を使用する。これにより LR の `predict_proba` と同一条件で AUC を比較できる。

## 結果概要

`data/outputs/comparison_results.xlsx` に基づく比較結果は次の通り。

| 設定 | Accuracy | Macro Recall | Specificity | Macro F1 | Macro AUC | Balanced Accuracy | Weighted AUC |
| ------ | ------: | ------: | ------: | ------: | ------: | ------: | ------: |
| LR / 7:2:1 (test) | 0.5000 | 0.3513 | 0.6759 | 0.3206 | 0.5383 | 0.3513 | 0.5131 |
| LR / LOO | 0.4986 | 0.3549 | 0.6783 | 0.3238 | 0.5554 | 0.3549 | 0.5369 |
| SVM-RBF / 7:2:1 (test) | 0.4861 | 0.3976 | 0.6934 | 0.4022 | 0.4426 | 0.3976 | 0.4531 |
| SVM-RBF / LOO | 0.4552 | 0.3418 | 0.6679 | 0.3291 | 0.4924 | 0.3418 | 0.4789 |
| SVM-linear / 7:2:1 (test) | 0.5278 | 0.3475 | 0.6782 | 0.2841 | 0.5928 | 0.3475 | 0.5722 |
| SVM-linear / LOO | 0.4958 | 0.3331 | 0.6681 | 0.2742 | 0.4689 | 0.3331 | 0.4215 |

主指標 Macro F1 では SVM-RBF が split/LOO ともに上位だが差は小さい（split: SVM-RBF 0.402 / LR 0.321 / SVM-linear 0.284、LOO: SVM-RBF 0.329 / LR 0.324 / SVM-linear 0.274）。

**固定分割 test セットの bootstrap 95% 信頼区間（n=72, 1000回リサンプリング）：**

| 設定 | Macro F1 95% CI | Macro AUC 95% CI |
| ------ | ------ | ------ |
| LR / 7:2:1 (test) | [0.231, 0.404] | [0.434, 0.652] |
| SVM-RBF / 7:2:1 (test) | [0.288, 0.521] | [0.342, 0.535] |
| SVM-linear / 7:2:1 (test) | [0.212, 0.367] | [0.501, 0.676] |

CI 幅が広く、モデル間の点推定値の差は CI の重複範囲内に収まるため、統計的な差があるとは言えない。

参考として、全件を多数派クラスである class 2 と予測する単純ベースラインでは Accuracy は約 0.5210、Macro F1 は約 0.2284、Balanced Accuracy は 0.3333、Macro AUC は 0.5000 となる。したがって、Macro F1 では各モデルはベースラインを上回るが、Accuracy では一部設定が多数派ベースラインと同程度または下回る。

## 結果解釈

主指標 Macro F1 では 3モデルすべてが bootstrap CI の重複範囲内であり、統計的な差は認められない。SVM-RBF は split/LOO ともに高い F1 を示すが、SVM-RBF の Macro AUC が LR・SVM-linear より低い（split: 0.443 vs 0.538/0.593）点は留意が必要である。RBF カーネル + sparse one-hot 特徴量では Platt scaling を経ても確率が歪みやすく、AUC 系指標の信頼性が他のモデルに比べて低い。

SVM-linear は LR と同じ線形分離空間で動作するが、固定分割では AUC が最も高い一方で Macro F1 は低く、LOO では F1 と AUC の双方で LR を下回った。LR の multinomial 最適化と SVM-linear の OvR ヒンジ損失の差、および固定分割 test セットの小ささが影響している可能性がある。

固定分割 test と LOO は評価サンプル数と学習データ構成が異なるため、これらを同列に並べた比較は「モデル手法の差」と「評価設計の差」が混在する。手法そのものの優劣をより厳密に見るには、repeated stratified k-fold で全モデルを paired に比較する方が望ましい。

## 全体の結論

bootstrap CI を考慮すると、LR・SVM-RBF・SVM-linear の間に統計的な差は認められない。点推定では SVM-RBF が Macro F1 で最も高いが、AUC は LR・SVM-linear の方が高く、固定分割 test は72件と小さい。現行データ・前処理・ハイパーパラメータの条件下では、単一の明確な勝者を断定せず、主指標の Macro F1 では SVM-RBF、AUC の安定性・解釈性・計算コストでは LR を有力候補として扱うのが妥当である。

今後の改善として以下が考えられる：repeated stratified k-fold による paired 比較、順序尺度特徴量（Physical_Health 等）の OrdinalEncoder 検討、class_weight='balanced' によるクラス不均衡対処。
