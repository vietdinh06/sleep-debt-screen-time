"""Two-stage XGBoost pipeline: sleep metrics first, then next-day fatigue."""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .data import STAGE1_TARGETS, STAGE2_TARGET

# Best parameters from the GridSearchCV run in notebooks/03_model_tuning.ipynb.
XGB_PARAMS = {
    "learning_rate": 0.1,
    "max_depth": 3,
    "n_estimators": 100,
    "random_state": 42,
    "n_jobs": -1,
}


def fit_two_stage(X_train: pd.DataFrame, y_train: pd.DataFrame, params=XGB_PARAMS):
    """Fit one Stage 1 model per sleep metric, then Stage 2 on features + Stage 1 predictions."""
    stage1_models = {}
    X_meta = X_train.copy()
    for target in STAGE1_TARGETS:
        model = XGBRegressor(**params).fit(X_train, y_train[target])
        stage1_models[target] = model
        X_meta[f"pred_{target}"] = model.predict(X_train)
    stage2_model = XGBRegressor(**params).fit(X_meta, y_train[STAGE2_TARGET])
    return stage1_models, stage2_model


def add_stage1_predictions(stage1_models, X: pd.DataFrame) -> pd.DataFrame:
    X_meta = X.copy()
    for target, model in stage1_models.items():
        X_meta[f"pred_{target}"] = model.predict(X)
    return X_meta


def predict_two_stage(stage1_models, stage2_model, X: pd.DataFrame) -> np.ndarray:
    return stage2_model.predict(add_stage1_predictions(stage1_models, X))
