"""Utilities for loading and using the saved risk-classification model."""
from __future__ import annotations
import joblib

RISK_ORDER = ("At risk", "Average", "Good")


def load_classifier(model_path="model_cls.joblib"):
    return joblib.load(model_path)


def predict_risk(model, features):
    """Return predicted labels and, when supported, class probabilities."""
    labels = model.predict(features)
    probabilities = None
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(features)
        probabilities = []
        classes = list(model.classes_)
        for row in raw:
            probabilities.append({
                label: float(row[classes.index(label)]) if label in classes else 0.0
                for label in RISK_ORDER
            })
    return labels, probabilities
