from xgboost import XGBClassifier


def get_estimator_and_grid():
    est = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    grid = {
        'clf__n_estimators': [100, 300],
        'clf__max_depth': [3, 6],
        'clf__learning_rate': [0.1, 0.01]
    }
    return est, grid
