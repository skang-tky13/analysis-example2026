from sklearn.svm import SVC


def get_estimator_and_grid():
    est = SVC(kernel='rbf', probability=True, random_state=42)
    grid = {
        'clf__C': [0.1, 1, 10],
        'clf__gamma': ['scale', 'auto', 0.01, 0.001]
    }
    return est, grid
