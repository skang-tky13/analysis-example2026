from sklearn.svm import SVC


def get_estimator_and_grid():
    est = SVC(kernel='linear', probability=True, random_state=42)
    grid = {
        'clf__C': [0.01, 0.1, 1, 10, 100]
    }
    return est, grid
