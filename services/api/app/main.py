import os
import logging
from typing import Dict, List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from tensorflow.keras.models import load_model

from .schemas import TumorFeatures
from .io.publisher import publish_to_rabbitmq

# -----------------------
# Logging
# -----------------------
logging.basicConfig(
    filename="app.log",
    filemode="a",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# -----------------------
# App
# -----------------------
app = FastAPI(
    title="Breast Cancer Classifier API",
    description="Classify tumors as benign or malignant using ML and DL models.",
    version="1.1"
)

# -----------------------
# Paths / ENV
# -----------------------
MODELS_DIR = os.getenv("MODELS_DIR", "/models")
CLASSIC_DIR = os.path.join(MODELS_DIR, "classic")
DEEP_DIR = os.path.join(MODELS_DIR, "deep")
DEEP_SCALER_PATHS: List[str] = [
    os.path.join(DEEP_DIR, "scaler.joblib"),
    os.path.join(DEEP_DIR, "scaler.pkl"),
]

# -----------------------
# Load Models & Deep Scaler
# -----------------------
deep_scaler = None  # μόνο για deep μοντέλα

def _load_deep_scaler() -> None:
    """(Re)load deep-only scaler from deep directory."""
    global deep_scaler
    deep_scaler = None
    for p in DEEP_SCALER_PATHS:
        if os.path.exists(p):
            try:
                deep_scaler = joblib.load(p)
                logger.info(f"Loaded deep scaler from {p}")
                return
            except Exception as e:
                logger.warning(f"Deep scaler found but failed to load at {p}: {e}")
    logger.info("No deep scaler loaded (classic pipelines do not need it).")

def _load_models() -> Dict[str, object]:
    """(Re)load classic & deep models. Classic are Pipelines (include scaler)."""
    models: Dict[str, object] = {}

    # --- Classic models (Pipelines) ---
    names = ["logreg", "decisiontree", "randomforest", "knn", "naivebayes", "svm"]
    for n in names:
        p = os.path.join(CLASSIC_DIR, f"{n}.pkl")
        if not os.path.exists(p):
            logger.warning(f"Classic model file not found for {n}: {p}")
            continue
        try:
            models[n] = joblib.load(p)
            logger.info(f"Loaded classic model: {n} from {p}")
        except Exception as e:
            logger.warning(f"Skipping classic model {n} ({p}): {e}")

    # --- Deep models (.keras / .h5) ---
    deep_candidates = {
        "mlp": ["mlp_model.keras", "mlp.keras", "mlp.h5"],
        "cnn": ["cnn_model.keras", "cnn.keras", "cnn.h5"],
    }
    for key, files in deep_candidates.items():
        loaded = False
        for fname in files:
            path = os.path.join(DEEP_DIR, fname)
            if os.path.exists(path):
                try:
                    models[key] = load_model(path)
                    logger.info(f"Loaded deep model: {key} from {path}")
                    loaded = True
                    break
                except Exception as e:
                    logger.warning(f"Found {path} but failed to load {key}: {e}")
        if not loaded:
            logger.info(f"No deep model loaded for '{key}'. Checked: {files}")

    return models

# Initial load
_load_deep_scaler()
MODELS = _load_models()

# -----------------------
# Utils
# -----------------------
def _predict_with_model(model_name: str, features: np.ndarray):
    """
    Classic: saved as sklearn Pipeline (handles its own scaling).
    Deep (mlp/cnn): requires deep_scaler -> transform -> predict.
    """
    if model_name not in MODELS:
        logger.warning(f"Model not found: {model_name}")
        raise HTTPException(status_code=404, detail="Model not found")

    model = MODELS[model_name]
    x = np.asarray([features], dtype=float)

    if model_name in ("mlp", "cnn"):
        if deep_scaler is None:
            raise HTTPException(status_code=503, detail="Deep scaler not loaded. Train deep first.")
        xs = deep_scaler.transform(x)
        if model_name == "cnn":
            xs = xs.reshape(1, xs.shape[1], 1)
        prob = float(model.predict(xs, verbose=0)[0][0])
        pred = int(prob >= 0.5)
    else:
        # classic pipeline
        pred = int(model.predict(x)[0])
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(x)[0][1])
        else:
            # πιθανό μοντέλο χωρίς proba (π.χ. SVM χωρίς probability) - αλλά εμείς βάλαμε probability=True
            try:
                score = float(model.decision_function(x)[0])
                prob = 1 / (1 + np.exp(-score))
            except Exception:
                prob = float(pred)

    label = "Malignant" if pred == 1 else "Benign"
    return pred, prob, label

# -----------------------
# Routes
# -----------------------
@app.get("/health")
def health_check():
    status = "ok" if len(MODELS) > 0 else "degraded"
    deep_ready = (("mlp" in MODELS) or ("cnn" in MODELS)) and (deep_scaler is not None)
    return {
        "status": status,
        "models_loaded": sorted(list(MODELS.keys())),
        "deep_ready": bool(deep_ready)
    }

@app.get("/version")
def version_info():
    return {
        "api_version": "1.1",
        "models_available": sorted(list(MODELS.keys()))
    }

@app.post("/admin/reload_models")
def admin_reload_models():
    """Reload deep scaler (if present) and all models without restarting the container."""
    _load_deep_scaler()
    global MODELS
    MODELS = _load_models()
    status = "ok" if len(MODELS) > 0 else "degraded"
    deep_ready = (("mlp" in MODELS) or ("cnn" in MODELS)) and (deep_scaler is not None)
    return {"status": status, "models_loaded": sorted(list(MODELS.keys())), "deep_ready": bool(deep_ready)}

@app.post("/predict/{model_name}")
def predict(model_name: str, features: TumorFeatures):
    pred, prob, label = _predict_with_model(model_name, np.array(features.data, dtype=float))
    logger.info(f"Prediction - model={model_name} pred={pred} prob={prob:.4f} label={label}")
    return {"prediction": pred, "probability": prob, "label": label, "model": model_name}

@app.post("/predict_and_send/{model_name}")
def predict_and_send(model_name: str, features: TumorFeatures):
    pred, prob, label = _predict_with_model(model_name, np.array(features.data, dtype=float))
    payload = {"model": model_name, "prediction": pred, "probability": prob, "label": label}
    publish_to_rabbitmq(payload)
    logger.info(f"Sent to RabbitMQ - {payload}")
    return {"message": "Prediction sent to RabbitMQ.", "result": payload}

@app.post("/predict_all_models")
def predict_all_models(features: TumorFeatures):
    if not MODELS:
        raise HTTPException(status_code=503, detail="Models not loaded. Train and/or reload.")
    results = []
    for name in sorted(MODELS.keys()):
        pred, prob, label = _predict_with_model(name, np.array(features.data, dtype=float))
        results.append({"model": name, "prediction": pred, "probability": prob, "label": label})
    logger.info("Batch predictions done for all models.")
    return {"results": results}

@app.post("/predict_and_send_all_models")
def predict_and_send_all_models(features: TumorFeatures):
    """
    Κάνει predict με ΟΛΑ τα μοντέλα και στέλνει ΕΝΑ μήνυμα στο RabbitMQ για ΚΑΘΕ μοντέλο.
    Επιστρέφει σύνοψη με όσα εστάλησαν.
    """
    if not MODELS:
        raise HTTPException(status_code=503, detail="Models not loaded. Train and/or reload.")
    sent = []
    for name in sorted(MODELS.keys()):
        pred, prob, label = _predict_with_model(name, np.array(features.data, dtype=float))
        payload = {"model": name, "prediction": pred, "probability": prob, "label": label}
        publish_to_rabbitmq(payload)
        sent.append(payload)
    logger.info(f"Sent {len(sent)} predictions to RabbitMQ.")
    return {"message": f"Sent {len(sent)} predictions to RabbitMQ.", "results": sent}
