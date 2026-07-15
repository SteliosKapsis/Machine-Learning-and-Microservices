import os
import json
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
import joblib

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import StandardScaler

DATA_DIR = os.getenv("DATA_DIR", "/data")
MODELS_DIR = os.getenv("MODELS_DIR", "/models")
TARGET = os.getenv("TARGET_COLUMN", "diagnosis")
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
EPOCHS = int(os.getenv("EPOCHS", "25"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
VALIDATION_SPLIT = float(os.getenv("VALIDATION_SPLIT", "0.15"))

DEEP_DIR = Path(MODELS_DIR) / "deep"
DEEP_DIR.mkdir(parents=True, exist_ok=True)

def load_clean() -> Tuple[pd.DataFrame, List[str]]:
    cleaned = Path(DATA_DIR, "cleaned_data.csv")
    if not cleaned.exists():
        raise FileNotFoundError("cleaned_data.csv not found. Run preprocessor first.")

    df = pd.read_csv(cleaned)
    if TARGET not in df.columns:
        raise ValueError(f"TARGET_COLUMN='{TARGET}' missing from cleaned_data.csv")

    order_path = Path(MODELS_DIR, "feature_order.json")
    if order_path.exists():
        feature_order = json.loads(order_path.read_text(encoding="utf-8"))
        missing = [c for c in feature_order if c not in df.columns]
        if missing:
            raise ValueError(f"Missing expected features in cleaned_data.csv: {missing}")
        X_df = df[feature_order].copy()
    else:
        feature_order = [c for c in df.columns if c != TARGET]
        X_df = df[feature_order].copy()

    if X_df.shape[1] != 12:
        raise ValueError(f"Expected 12 features, got {X_df.shape[1]}: {list(X_df.columns)}")

    return X_df, feature_order

def build_mlp(input_dim: int) -> tf.keras.Model:
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(64, activation="relu")(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return model

def build_cnn(input_dim: int) -> tf.keras.Model:
    inputs = layers.Input(shape=(input_dim, 1))
    x = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return model

def main():
    print(f"[trainer:deep] DATA_DIR={DATA_DIR} MODELS_DIR={MODELS_DIR}")
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    X_df, feature_order = load_clean()
    y = pd.read_csv(Path(DATA_DIR, "cleaned_data.csv"))[TARGET].astype(int).values

    # Deep-only scaler
    deep_scaler = StandardScaler()
    Xs = deep_scaler.fit_transform(X_df.values).astype("float32")
    joblib.dump(deep_scaler, DEEP_DIR / "scaler.joblib")

    n_features = Xs.shape[1]
    if n_features != 12:
        raise ValueError(f"Expected 12 input features after scaling, got {n_features}")

    es = callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss")

    # --- MLP ---
    mlp = build_mlp(n_features)
    hist_mlp = mlp.fit(
        Xs, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=[es],
        verbose=2
    )
    mlp.save(DEEP_DIR / "mlp_model.keras")
    # evaluate on whole Xs/y for quick summary metrics (μικρή παρέκκλιση αλλά οκ για metadata)
    mlp_loss, mlp_acc, mlp_auc = mlp.evaluate(Xs, y, verbose=0)

    # --- CNN ---
    Xcnn = np.expand_dims(Xs, axis=-1)  # (N, F, 1)
    cnn = build_cnn(n_features)
    hist_cnn = cnn.fit(
        Xcnn, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=[es],
        verbose=2
    )
    cnn.save(DEEP_DIR / "cnn_model.keras")
    cnn_loss, cnn_acc, cnn_auc = cnn.evaluate(Xcnn, y, verbose=0)

    # ---- NEW: deep_metrics.json ----
    deep_metrics = {
        "mlp": {"loss": float(mlp_loss), "accuracy": float(mlp_acc), "auc": float(mlp_auc)},
        "cnn": {"loss": float(cnn_loss), "accuracy": float(cnn_acc), "auc": float(cnn_auc)}
    }
    Path(MODELS_DIR, "deep_metrics.json").write_text(json.dumps(deep_metrics, indent=2), encoding="utf-8")

    # (υπάρχον) metadata
    meta = {
        "n_features": n_features,
        "feature_order": feature_order,
        "target": TARGET,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "validation_split": VALIDATION_SPLIT,
        "random_state": RANDOM_STATE
    }
    Path(MODELS_DIR, "deep_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("[trainer:deep] saved mlp_model.keras & cnn_model.keras and deep scaler")
    print("[trainer:deep] wrote deep_metrics.json & deep_metadata.json")
    print("[trainer:deep] done.")

    try:
        import requests
        requests.post("http://api:8000/admin/reload_models", timeout=2)
    except Exception:
        pass


if __name__ == "__main__":
    main()
