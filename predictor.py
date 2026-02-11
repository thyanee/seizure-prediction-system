# modules/predictor.py

import joblib
import numpy as np

def load_model(model_path: str):
    """Load the trained seizure detection model."""
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        raise RuntimeError(f"Error loading model: {e}")

def predict(model, data):
    """Run predictions on EEG data (expects dataframe or ndarray)."""
    if 'y' in data.columns:
        X = data.drop('y', axis=1)
    else:
        X = data

    predictions = model.predict(X)
    probabilities = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    return predictions, probabilities
