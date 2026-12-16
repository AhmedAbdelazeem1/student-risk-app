"""Utilities for loading and using the saved final-grade regression model."""
from __future__ import annotations
import joblib


def load_regressor(model_path="model_reg.joblib"):
    return joblib.load(model_path)


def predict_grade(model, features):
    """Predict numerical final grades (G3)."""
    return model.predict(features)
