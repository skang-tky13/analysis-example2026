# model3

Version-based comparison runner requested by user.

## Versions

- V0: keep -1, numeric features, LR/SVM, tuning metric=accuracy
- V1: drop rows with -1, numeric features, LR/SVM/RF, tuning metric=f1_macro
- V2: impute -1 with mode + add missing flags, numeric+flag, LR/SVM/RF, tuning metric=f1_macro
- V3: map -1 to `Refused` category, categorical features, CatBoost, tuning metric=f1_macro
- V4: ordinal + categorical mixed representation, CatBoost, tuning metric=f1_macro

## Run

```bash
c:/Users/SooinKANG/srcs/analysis-example/0610SG/Scripts/python.exe model3/compare_versions.py
```

Results are saved to:

- `model3/results/results_summary.csv`

## V1-RF report

Generate confusion matrix and class-wise precision/recall report for V1-RF:

```bash
c:/Users/SooinKANG/srcs/analysis-example/0610SG/Scripts/python.exe model3/report_v1_rf.py
```

Output files:

- `model3/results/v1_rf_confusion_matrix.csv`
- `model3/results/v1_rf_confusion_matrix.png`
- `model3/results/v1_rf_classification_report.csv`
