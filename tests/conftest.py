import os
import sys
import types
import importlib

import numpy as np
import pytest
from fastapi.testclient import TestClient


# --------- Fakes used by the tests ---------
class FakeScaler:
    def transform(self, X):
        return np.array(X, dtype=float)


class FakeClassicModel:
    def predict(self, X):
        return np.array([1])

    def predict_proba(self, X):
        return np.array([[0.4, 0.6]])


class FakeDeepModel:
    def __init__(self, p=0.7):
        self._p = p

    def predict(self, X, verbose=0):
        return np.array([[self._p]], dtype=float)


@pytest.fixture()
def app_client(monkeypatch, tmp_path_factory):
    # ---------- 1) Στήσε προσωρινό MODELS_DIR με τα filenames που περιμένει το app ----------
    models_dir = tmp_path_factory.mktemp("models")
    classic_dir = models_dir / "classic"
    deep_dir = models_dir / "deep"
    classic_dir.mkdir()
    deep_dir.mkdir()

    # touch scaler + classic + deep αρχεία (αν τα κοιτάει το app στο startup)
    (models_dir / "scaler.joblib").write_bytes(b"")
    for name in ["svm", "knn", "logreg", "randomforest", "decisiontree", "naivebayes"]:
        (classic_dir / f"{name}.pkl").write_bytes(b"")
    for name in ["mlp", "cnn"]:
        (deep_dir / f"{name}.keras").write_bytes(b"")

    # ---------- 2) Περιβάλλον ----------
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("RABBITMQ_HOST", "rabbitmq")
    monkeypatch.setenv("RABBITMQ_QUEUE", "ml_results")
    for flag in ("ENABLE_DEEP", "USE_DEEP", "DEEP_ENABLED"):
        monkeypatch.setenv(flag, "1")

    # ---------- 3) Patches loaders ΠΡΙΝ το import του main ----------
    import joblib

    def fake_joblib_load(path):
        path = str(path)
        if path.endswith("scaler.joblib"):
            return FakeScaler()
        return FakeClassicModel()

    monkeypatch.setattr(joblib, "load", fake_joblib_load, raising=True)

    try:
        from tensorflow.keras import models as keras_models
        monkeypatch.setattr(keras_models, "load_model", lambda p: FakeDeepModel(0.7), raising=True)
    except Exception:
        # Stub tensorflow αν λείπει
        tf_mod = types.ModuleType("tensorflow")
        keras_mod = types.ModuleType("tensorflow.keras")
        models_mod = types.ModuleType("tensorflow.keras.models")
        def _fake_load_model(p): return FakeDeepModel(0.7)
        models_mod.load_model = _fake_load_model
        sys.modules["tensorflow"] = tf_mod
        sys.modules["tensorflow.keras"] = keras_mod
        sys.modules["tensorflow.keras.models"] = models_mod

    # ---------- 4) Import/reload του app ΜΕΤΑ τα patches ----------
    module_path = "services.api.app.main"
    if module_path in sys.modules:
        del sys.modules[module_path]
    main = importlib.import_module(module_path)

    # ---------- 5) ΡΗΤΗ ΑΡΧΙΚΟΠΟΙΗΣΗ για να μην δίνει 503/AttributeError ----------
    # Flat registry με ΟΛΑ τα ονόματα που χρησιμοποιούν τα endpoints
    MODELS_FLAT = {
        # classic
        "svm": FakeClassicModel(),
        "knn": FakeClassicModel(),
        "logreg": FakeClassicModel(),
        "randomforest": FakeClassicModel(),
        "decisiontree": FakeClassicModel(),
        "naivebayes": FakeClassicModel(),
        # deep
        "mlp": FakeDeepModel(0.7),
        "cnn": FakeDeepModel(0.6),
    }
    # Βάλε flat MODELS στο module (αυτό κοιτάει το _predict_with_model)
    main.MODELS = MODELS_FLAT

    # Δώσε και deep_scaler ώστε το _predict_with_model για mlp/cnn να μην 503-άρει
    main.deep_scaler = FakeScaler()

    # (Προαιρετικά) Αν το app χρησιμοποιεί app.state:
    if hasattr(main, "app") and hasattr(main.app, "state"):
        st = main.app.state
        st.models = MODELS_FLAT.copy()
        st.deep_models = {"mlp": MODELS_FLAT["mlp"], "cnn": MODELS_FLAT["cnn"]}
        st.classic_models = {k: v for k, v in MODELS_FLAT.items() if k not in ("mlp", "cnn")}
        st.models_available = list(MODELS_FLAT.keys())

    # Άναψε πιθανά flags / readiness checks
    for flag in ("DEEP_ENABLED", "deep_enabled", "ENABLE_DEEP", "USE_DEEP",
                 "deep_available", "deep_ready", "is_deep_ready", "deep_loaded", "DEEP_LOADED"):
        if hasattr(main, flag):
            try:
                val = getattr(main, flag)
                if callable(val):
                    monkeypatch.setattr(main, flag, lambda: True, raising=True)
                else:
                    setattr(main, flag, True)
            except Exception:
                pass

    # Αν υπάρχει helper accessor, κάν’ τον να γυρίζει από το flat dict
    if hasattr(main, "get_deep_model"):
        monkeypatch.setattr(main, "get_deep_model",
                            lambda name: MODELS_FLAT.get(name), raising=True)

    # ---------- 6) Mock publisher ώστε να μη χρειάζεται broker ----------
    calls = {"sent": []}
    def fake_publish(payload): calls["sent"].append(payload)

    if hasattr(main, "publish_to_rabbitmq"):
        monkeypatch.setattr(main, "publish_to_rabbitmq", fake_publish, raising=True)
    else:
        setattr(main, "publish_to_rabbitmq", fake_publish)

    # ---------- 7) Test client ----------
    client = TestClient(main.app)
    return client, calls