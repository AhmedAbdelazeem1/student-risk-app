"""Feature preparation used by the Student Early-Warning application."""
from __future__ import annotations

TARGET_COLUMNS = ("G1", "G2", "G3")
DERIVED_COLUMNS = ("alcohol", "parent_edu")


def add_derived_features(data):
    """Return a copy with the same engineered columns used by app.py."""
    df = data.copy()
    required = {"Dalc", "Walc", "Medu", "Fedu"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns required for feature engineering: {missing}")

    df["alcohol"] = df["Dalc"] + df["Walc"]
    df["parent_edu"] = df["Medu"] + df["Fedu"]
    return df


def get_model_features(data):
    """Return all predictor columns, excluding the three grade columns."""
    return [column for column in data.columns if column not in TARGET_COLUMNS]
