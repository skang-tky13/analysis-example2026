"""全分析スクリプトを順に実行するオーケストレーター"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import logistic_regression_split
import logistic_regression_loo
import svm_split
import svm_loo
import compare_results


def run_all() -> None:
    print("=" * 60)
    print("Step 1/5: Logistic Regression — 7:2:1 split")
    print("=" * 60)
    logistic_regression_split.main()

    print()
    print("=" * 60)
    print("Step 2/5: Logistic Regression — LOO")
    print("=" * 60)
    logistic_regression_loo.main()

    print()
    print("=" * 60)
    print("Step 3/5: SVM — 7:2:1 split")
    print("=" * 60)
    svm_split.main()

    print()
    print("=" * 60)
    print("Step 4/5: SVM — LOO")
    print("=" * 60)
    svm_loo.main()

    print()
    print("=" * 60)
    print("Step 5/5: Cross-method comparison")
    print("=" * 60)
    compare_results.main()

    print()
    print("All steps completed. Results saved to data/outputs/")


if __name__ == "__main__":
    run_all()
