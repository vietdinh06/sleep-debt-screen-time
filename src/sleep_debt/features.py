"""Feature engineering and scaling."""

import pandas as pd
from sklearn.preprocessing import StandardScaler

NUMERICAL_FEATURES = [
    "age",
    "bedtime_phone_minutes",
    "screen_brightness_pct",
    "caffeine_post_5pm_mg",
    "physical_activity_min",
]
INTERACTION_FEATURES = ["phone_minutes_x_brightness", "phone_minutes_x_caffeine"]


def add_interaction_features(X: pd.DataFrame) -> pd.DataFrame:
    """Screen time x brightness and screen time x evening caffeine (Experiment 1, the winner)."""
    X = X.copy()
    X["phone_minutes_x_brightness"] = X["bedtime_phone_minutes"] * X["screen_brightness_pct"]
    X["phone_minutes_x_caffeine"] = X["bedtime_phone_minutes"] * X["caffeine_post_5pm_mg"]
    return X


def scale(X_train: pd.DataFrame, X_test: pd.DataFrame, columns):
    """Standard-scale `columns` (fit on train only). Returns scaled copies for linear models."""
    scaler = StandardScaler()
    X_train_scaled, X_test_scaled = X_train.copy(), X_test.copy()
    X_train_scaled[columns] = scaler.fit_transform(X_train[columns])
    X_test_scaled[columns] = scaler.transform(X_test[columns])
    return X_train_scaled, X_test_scaled


def prepare_model_data(df: pd.DataFrame):
    """Split, add interaction features and scale: the state the notebooks reach before tuning.

    Returns X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test.
    """
    from .data import split

    X_train, X_test, y_train, y_test = split(df)
    X_train, X_test = add_interaction_features(X_train), add_interaction_features(X_test)
    X_train_scaled, X_test_scaled = scale(X_train, X_test, NUMERICAL_FEATURES + INTERACTION_FEATURES)
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test
