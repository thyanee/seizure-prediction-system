# modules/data_handler.py

import pandas as pd

def load_csv(path: str) -> pd.DataFrame:
    """Load EEG data from a CSV file."""
    try:
        df = pd.read_csv(path)
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to load CSV: {e}")

def validate_data(df: pd.DataFrame, feature_count: int = 178) -> bool:
    """Validate that the dataset contains the expected features."""
    if df.shape[1] != feature_count and 'y' not in df.columns:
        raise ValueError("Invalid EEG data: Expected 178 features (+ optional 'y' label)")
    return True
