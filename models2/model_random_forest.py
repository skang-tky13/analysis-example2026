from sklearn.ensemble import RandomForestClassifier


def get_estimator_and_grid():
    est = RandomForestClassifier(random_state=42)
    grid = {
        'clf__n_estimators': [100, 300],
        'clf__max_depth': [None, 10, 30],
        'clf__min_samples_split': [2, 5]
    }
    return est, grid
