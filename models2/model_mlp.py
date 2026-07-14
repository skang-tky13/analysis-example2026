from sklearn.neural_network import MLPClassifier


def get_estimator_and_grid():
    est = MLPClassifier(random_state=42, max_iter=1000)
    grid = {
        'clf__hidden_layer_sizes': [(50,), (100,), (50, 50)],
        'clf__alpha': [0.0001, 0.001],
        'clf__learning_rate_init': [0.001, 0.01]
    }
    return est, grid
