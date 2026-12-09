"""Loading, preprocessing and splitting the Kaggle sleep debt dataset."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "bedtime_screentime_sleep_debt.csv"

CATEGORICAL_COLS = ["gender", "chronotype", "primary_bedtime_app", "occupation_type"]

# user_id is an identifier; morning_alarm_snoozes correlates ~0.88 with fatigue
# and is only observed the next morning, so it would leak the target.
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


def load_raw(path=DEFAULT_DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals, convert sleep to minutes, drop ID/leaky columns."""
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, dtype=int)
    df["total_sleep_hours"] *= 60
    df = df.rename(columns={"total_sleep_hours": "total_sleep_min"})
    return df.drop(columns=DROP_COLS).rename(columns=RENAME_COLS)


def load_and_preprocess(path=DEFAULT_DATA_PATH) -> pd.DataFrame:
    return preprocess(load_raw(path))


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """80/20 split stratified on sleep_debt_category. Returns X_train, X_test, y_train, y_test."""
    X = df.drop(columns=STAGE1_TARGETS + [STAGE2_TARGET, STRATIFY_COL])
    y = df[STAGE1_TARGETS + [STAGE2_TARGET]]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=df[STRATIFY_COL])
