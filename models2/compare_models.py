import importlib
import os
from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from utils import load_data, prepare_X_y
import matplotlib.pyplot as plt
import seaborn as sns

MODELS = [
    'model_svm_linear',
    'model_svm_rbf',
    'model_random_forest',
    'model_xgboost',
    'model_catboost',
    'model_mlp',
]

VARIANTS = ['baseline', 'smote', 'class_weight']

RESULTS_PATH = Path(__file__).resolve().parent
DEFAULT_FILE = Path(__file__).resolve().parents[1] / 'data' / 'inputs' / 'npha-preprocess.xlsx'


def ensure_dirs():
    results_dir = RESULTS_PATH / 'results'
    plots_dir = results_dir / 'plots'
    results_dir.mkdir(exist_ok=True)
    plots_dir.mkdir(exist_ok=True)
    return results_dir, plots_dir


def run_all(file_path: str = None, target_col: str = None):
    file_path = file_path or DEFAULT_FILE
    df, inferred_target = load_data(file_path, target_col)
    X, y, le = prepare_X_y(df, inferred_target)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    summary = []
    results_dir, plots_dir = ensure_dirs()

    for mod_name in MODELS:
        print(f"Running: {mod_name}")
        mod = importlib.import_module(mod_name)
        est, grid = mod.get_estimator_and_grid()
        for variant in VARIANTS:
            variant_name = f"{mod_name}_{variant}"
            print(f"  Variant: {variant}")
            # prepare estimator / pipeline per variant
            if variant == 'baseline':
                pipe = Pipeline([('scaler', StandardScaler()), ('clf', est)])
            elif variant == 'smote':
                try:
                    pipe = ImbPipeline([('scaler', StandardScaler()), ('smote', SMOTE(random_state=42)), ('clf', est)])
                except Exception as e:
                    print(f"    Skipping SMOTE for {mod_name}: {e}")
                    continue
            elif variant == 'class_weight':
                # only apply if estimator supports class_weight
                if 'class_weight' in est.get_params():
                    est2 = clone(est)
                    try:
                        est2.set_params(class_weight='balanced')
                    except Exception:
                        # some estimators may not accept class_weight
                        print(f"    class_weight not supported for {mod_name}")
                        continue
                    pipe = Pipeline([('scaler', StandardScaler()), ('clf', est2)])
                else:
                    print(f"    class_weight not available for {mod_name}, skipping")
                    continue
            else:
                continue

            param_grid = grid
            gs = GridSearchCV(pipe, param_grid=param_grid, cv=skf, scoring='accuracy', n_jobs=-1, return_train_score=False)
            try:
                gs.fit(X, y)
            except Exception as e:
                print(f"    Failed to fit {variant_name}: {e}")
                continue
            best = gs.best_score_
            best_params = gs.best_params_
            print(f"    Best accuracy: {best:.4f}")
            summary.append({'model': variant_name, 'best_score': best, 'best_params': best_params})
            # save cv results
            cvdf = pd.DataFrame(gs.cv_results_)
            cvdf.to_csv(results_dir / f"{variant_name}_cv_results.csv", index=False)
        # plot per-model cv results (mean_test_score across param combos)
        try:
            plt.figure(figsize=(8, 4))
            sns.scatterplot(x=range(len(cvdf)), y=cvdf['mean_test_score'])
            plt.title(f"CV mean_test_score for {mod_name}")
            plt.xlabel('param_index')
            plt.ylabel('mean_test_score')
            # annotate best
            best_idx = cvdf['mean_test_score'].idxmax()
            plt.scatter([best_idx], [cvdf.loc[best_idx, 'mean_test_score']], color='red')
            plt.tight_layout()
            plt.savefig(plots_dir / f"{mod_name}_cv_plot.png")
            plt.close()
        except Exception as e:
            print(f"Plotting failed for {mod_name}: {e}")

    srd = pd.DataFrame(summary).sort_values('best_score', ascending=False)
    srd.to_csv(results_dir / 'results_summary.csv', index=False)
    print("Summary saved to", results_dir / 'results_summary.csv')
    print(srd)

    # bar plot of best scores
    try:
        plt.figure(figsize=(8, 4))
        sns.barplot(x='model', y='best_score', data=srd)
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        plt.title('Model comparison (best CV accuracy)')
        plt.tight_layout()
        plt.savefig(plots_dir / 'models_best_score_bar.png')
        plt.close()
    except Exception as e:
        print('Failed to create summary plot:', e)


if __name__ == '__main__':
    run_all()
