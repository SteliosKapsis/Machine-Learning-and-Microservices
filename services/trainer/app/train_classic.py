import os
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# -----------------------
# ENV / Paths
# -----------------------
DATA_DIR = os.getenv("DATA_DIR", "/data")
MODELS_DIR = os.getenv("MODELS_DIR", "/models")
TARGET = os.getenv("TARGET_COLUMN", "diagnosis")
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
EXPECTED_FEATURES = int(os.getenv("EXPECTED_FEATURES", "12"))

CLASSIC_DIR = Path(MODELS_DIR) / "classic"
CLASSIC_DIR.mkdir(parents=True, exist_ok=True)
Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)

# -----------------------
# Load cleaned dataset (NO preprocessing here)
# -----------------------
def load_cleaned_dataset() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    cleaned_csv = Path(DATA_DIR, "cleaned_data.csv")
    if not cleaned_csv.exists():
        raise FileNotFoundError("cleaned_data.csv not found in /data. Run the preprocessor service first.")

    df = pd.read_csv(cleaned_csv)
    if TARGET not in df.columns:
        raise ValueError(f"TARGET_COLUMN='{TARGET}' missing from cleaned_data.csv")

    fo_path = Path(MODELS_DIR, "feature_order.json")
    if fo_path.exists():
        feature_order = json.loads(fo_path.read_text(encoding="utf-8"))
        missing = [c for c in feature_order if c not in df.columns]
        if missing:
            raise ValueError(f"Missing features in cleaned_data.csv: {missing}")
        X_df = df[feature_order].copy()
    else:
        feature_order = [c for c in df.columns if c != TARGET]
        X_df = df[feature_order].copy()
        fo_path.write_text(json.dumps(feature_order, indent=2), encoding="utf-8")

    if EXPECTED_FEATURES and X_df.shape[1] != EXPECTED_FEATURES:
        raise ValueError(f"Expected {EXPECTED_FEATURES} features, got {X_df.shape[1]}: {list(X_df.columns)}")

    X = X_df.values
    y = df[TARGET].astype(int).values
    return X, y, feature_order

# -----------------------
# Train classic models (each saved as Pipeline[Scaler -> Estimator])
# -----------------------
def main():
    print(f"[trainer:classic] DATA_DIR={DATA_DIR} MODELS_DIR={MODELS_DIR} TARGET={TARGET}")

    X, y, feature_order = load_cleaned_dataset()

    # Save feature order for reference
    with open(Path(MODELS_DIR, "feature_order.json"), "w", encoding="utf-8") as f:
        json.dump(feature_order, f, indent=2)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    def pipe(est):
        return Pipeline([("scaler", StandardScaler()), ("clf", est)])

    models = {
        "logreg": pipe(LogisticRegression(max_iter=1000, n_jobs=None)),
        "decisiontree": pipe(DecisionTreeClassifier(random_state=RANDOM_STATE)),
        "randomforest": pipe(RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)),
        "knn": pipe(KNeighborsClassifier(n_neighbors=7)),
        "naivebayes": pipe(GaussianNB()),
        "svm": pipe(SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE)),
    }

    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        metrics[name] = {"accuracy": float(acc)}
        joblib.dump(model, CLASSIC_DIR / f"{name}.pkl")
        print(f"[trainer:classic] {name} acc={acc:.4f}")

    # ---- NEW: classic_metadata.json ----
    classic_meta = {
        "target": TARGET,
        "feature_order": feature_order,
        "expected_features": EXPECTED_FEATURES,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "models": sorted(list(models.keys()))
    }
    Path(MODELS_DIR, "classic_metadata.json").write_text(json.dumps(classic_meta, indent=2), encoding="utf-8")

    # metrics
    with open(Path(MODELS_DIR, "classic_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("[trainer:classic] done.")

if __name__ == "__main__":
    main()
