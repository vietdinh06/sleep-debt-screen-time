"""Train and evaluate the two-stage fatigue pipeline from the command line.

Usage:
    python scripts/train_pipeline.py [--data data/bedtime_screentime_sleep_debt.csv]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sleep_debt.data import DEFAULT_DATA_PATH, STAGE2_TARGET, load_and_preprocess  # noqa: E402
from sleep_debt.features import prepare_model_data  # noqa: E402
from sleep_debt.pipeline import fit_two_stage, predict_two_stage  # noqa: E402


def report(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"  {name:<24} RMSE={rmse:8.4f}  R2={r2_score(y_true, y_pred):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train the two-stage fatigue pipeline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args()

    df = load_and_preprocess(args.data)
    X_train, X_test, _, _, y_train, y_test = prepare_model_data(df)
    stage1_models, stage2_model = fit_two_stage(X_train, y_train)

    print("Stage 1 holdout performance:")
    for target, model in stage1_models.items():
        report(target, y_test[target], model.predict(X_test))

    print("\nStage 2 holdout performance:")
    report(STAGE2_TARGET, y_test[STAGE2_TARGET], predict_two_stage(stage1_models, stage2_model, X_test))


if __name__ == "__main__":
    main()
