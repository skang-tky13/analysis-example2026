This folder contains model definitions and a comparison script.

- `data_check.py`: quick check for `data/inputs/npha.xlsx`.
- `utils.py`: `load_data()` and `prepare_X_y()` helpers.
- `model_*.py`: each file exposes `get_estimator_and_grid()` returning `(estimator, param_grid)`.
- `compare_models.py`: runs stratified 5-fold CV and grid search for each model, saves results to CSV.

Usage:

1. Inspect the data and confirm the target column, or let the loader infer it.
2. From this folder run:

```bash
python compare_models.py
```

Requirements: `pandas scikit-learn xgboost catboost` (install in your environment if missing).
