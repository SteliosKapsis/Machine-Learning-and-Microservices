from typing import List, Tuple
import pandas as pd

# Σταθερό set 12 χαρακτηριστικών που κρατάμε μετά το cleaning
TARGET_FEATURES: List[str] = [
    'radius_mean', 'texture_mean', 'smoothness_mean', 'compactness_mean',
    'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'smoothness_se', 'compactness_se', 'symmetry_se', 'fractal_dimension_se'
]

def preprocess_like_old(df: pd.DataFrame, target_col: str = "diagnosis") -> Tuple[pd.DataFrame, List[str]]:
    """Εφαρμόζει ακριβώς το cleaning που έχουμε συμφωνήσει (όπως στον παλιό trainer)."""
    df = df.copy()

    # 1) Drop unneeded columns
    for col in ['id', 'Unnamed: 32']:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    # 2) diagnosis -> binary {M:1, B:0} αν είναι αντικείμενο
    if df[target_col].dtype == 'object':
        df[target_col] = df[target_col].map({'M': 1, 'B': 0})

    # 3) Drop "worst" columns
    worst_cols = [
        'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
        'smoothness_worst', 'compactness_worst', 'concavity_worst',
        'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
    ]
    df.drop(columns=[c for c in worst_cols if c in df.columns], errors='ignore', inplace=True)

    # 4) Drop perimeter/area (mean & se)
    pa_cols = ['perimeter_mean', 'perimeter_se', 'area_mean', 'area_se']
    df.drop(columns=[c for c in pa_cols if c in df.columns], errors='ignore', inplace=True)

    # 5) Drop concavity/concave points (mean & se)
    conc_cols = ['concavity_mean', 'concavity_se', 'concave points_mean', 'concave points_se']
    df.drop(columns=[c for c in conc_cols if c in df.columns], errors='ignore', inplace=True)

    # 6) Validate & order
    missing = [c for c in TARGET_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Λείπουν αναμενόμενα features μετά το cleaning: {missing}")

    cols = TARGET_FEATURES + [target_col]
    cleaned = df[cols].copy()
    cleaned[target_col] = cleaned[target_col].astype(int)

    return cleaned, TARGET_FEATURES
