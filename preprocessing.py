# modules/preprocessing.py

import pandas as pd
from sklearn.preprocessing import normalize

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize EEG signal features while preserving label column (if present).
    """
    try:
        if 'y' in df.columns:
            features = df.drop('y', axis=1)
            labels = df['y']
            normalized = pd.DataFrame(normalize(features))
            normalized['y'] = labels.values
        else:
            normalized = pd.DataFrame(normalize(df))

        return normalized

    except Exception as e:
        raise ValueError(f"Preprocessing failed: {e}")
