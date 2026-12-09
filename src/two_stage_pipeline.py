"""Two-stage XGBoost pipeline for predicting next-day fatigue.

Reproduces the final pipeline from notebooks/sleep_debt_analysis.ipynb:

  Stage 1: predict intermediate sleep metrics (latency, total sleep, deep %, REM %)
           from pre-sleep behaviour and demographics.
  Stage 2: predict next_day_fatigue_score from the same features plus the
           Stage 1 predictions.

Usage:
    python src/two_stage_pipeline.py --data data/bedtime_screentime_sleep_debt.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

CATEGORICAL_COLS = ["gender", "chronotype", "primary_bedtime_app", "occupation_type"]

# Dropped: user_id is an identifier; morning_alarm_snoozes correlates ~0.88 with
# fatigue and is only observed the next morning, so it would leak the target.
DROP_COLS = ["user_id", "morning_alarm_snoozes"]

RENAME_COLS = {
    "primary_bedtime_app_Instagram / Reddit": "IG/Reddit",
    "primary_bedtime_app_Messaging / Chat": "Messaging",
    "primary_bedtime_app_News / Reading": "News/Reading",
    "primary_bedtime_app_Streaming (Netflix/Hulu)": "Streaming Services",
    "primary_bedtime_app_TikTok / Reels": "TikTok/Reels",
    "primary_bedtime_app_YouTube": "YouTube",
    "gender_Female": "is_female",
    "gender_Male": "is_male",
    "gender_Non-Binary": "is_nb",
    "occupation_type_Corporate 9-to-5": "corporate",
    "occupation_type_Freelance / Creative": "freelancer",
    "occupation_type_Healthcare / Shift Worker": "healthcare",
    "occupation_type_Remote Tech": "remote_tech",
    "occupation_type_Student": "student",
    "chronotype_Intermediate": "intermediate",
    "chronotype_Morning Lark": "morning_lark",
    "chronotype_Night Owl": "night_owl",
}

STAGE1_TARGETS = ["sleep_latency_min", "total_sleep_min", "deep_sleep_pct", "rem_sleep_pct"]
STAGE2_TARGET = "next_day_fatigue_score"
STRATIFY_COL = "sleep_debt_category"

# Best parameters from the GridSearchCV run in the notebook.
XGB_PARAMS = {
    "learning_rate": 0.1,
    "max_depth": 3,
    "n_estimators": 100,
    "random_state": 42,
    "n_jobs": -1,
}


def load_and_preprocess(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, dtype=int)
    df["total_sleep_hours"] *= 60  # keep all durations in minutes
    df = df.rename(columns={"total_sleep_hours": "total_sleep_min"})
    df = df.drop(columns=DROP_COLS).rename(columns=RENAME_COLS)
    return df


def add_interaction_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["phone_minutes_x_brightness"] = X["bedtime_phone_minutes"] * X["screen_brightness_pct"]
    X["phone_minutes_x_caffeine"] = X["bedtime_phone_minutes"] * X["caffeine_post_5pm_mg"]
    return X


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    X = df.drop(columns=STAGE1_TARGETS + [STAGE2_TARGET, STRATIFY_COL])
    y = df[STAGE1_TARGETS + [STAGE2_TARGET]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=df[STRATIFY_COL]
    )
    return add_interaction_features(X_train), add_interaction_features(X_test), y_train, y_test


def fit_two_stage(X_train: pd.DataFrame, y_train: pd.DataFrame):
    stage1_models = {}
    X_meta = X_train.copy()
    for target in STAGE1_TARGETS:
        model = XGBRegressor(**XGB_PARAMS).fit(X_train, y_train[target])
        stage1_models[target] = model
        X_meta[f"pred_{target}"] = model.predict(X_train)
    stage2_model = XGBRegressor(**XGB_PARAMS).fit(X_meta, y_train[STAGE2_TARGET])
    return stage1_models, stage2_model


def predict_two_stage(stage1_models, stage2_model, X: pd.DataFrame) -> np.ndarray:
    X_meta = X.copy()
    for target, model in stage1_models.items():
        X_meta[f"pred_{target}"] = model.predict(X)
    return stage2_model.predict(X_meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/bedtime_screentime_sleep_debt.csv"))
    args = parser.parse_args()

    df = load_and_preprocess(args.data)
    X_train, X_test, y_train, y_test = split(df)
    stage1_models, stage2_model = fit_two_stage(X_train, y_train)

    print("Stage 1 holdout performance:")
    for target, model in stage1_models.items():
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test[target], preds))
        print(f"  {target:<20} RMSE={rmse:8.4f}  R2={r2_score(y_test[target], preds):.4f}")

    preds = predict_two_stage(stage1_models, stage2_model, X_test)
    rmse = np.sqrt(mean_squared_error(y_test[STAGE2_TARGET], preds))
    print("\nStage 2 (next-day fatigue) holdout performance:")
    print(f"  RMSE={rmse:.4f}  R2={r2_score(y_test[STAGE2_TARGET], preds):.4f}")


if __name__ == "__main__":
    main()
