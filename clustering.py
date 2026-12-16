"""Utilities for loading and using the saved behavior-clustering model."""
from __future__ import annotations
import joblib

CLUSTER_FEATURES = [
    "studytime", "failures", "absences", "goout",
    "Dalc", "Walc", "freetime", "traveltime",
]


def load_clusterer(model_path="kmeans.joblib"):
    return joblib.load(model_path)


def predict_clusters(model, data):
    """Assign cluster IDs using the same eight behavior features used in training."""
    missing = [column for column in CLUSTER_FEATURES if column not in data.columns]
    if missing:
        raise ValueError(f"Missing clustering features: {missing}")
    return model.predict(data[CLUSTER_FEATURES])
