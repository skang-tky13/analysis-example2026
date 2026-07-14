from catboost import CatBoostClassifier


def get_estimator_and_grid():
    # avoid CatBoost creating train/tmp dirs by disabling file writing
    est = CatBoostClassifier(verbose=0, random_state=42, allow_writing_files=False)
    grid = {
        'clf__iterations': [100, 300],
        'clf__depth': [4, 6],
        'clf__learning_rate': [0.1, 0.01]
    }
    return est, grid
