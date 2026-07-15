import pytest

# 12 χαρακτηριστικά, όπως ορίζεται στο schema
SAMPLE = {
    "data": [1.0, 2.5, 0.3, 4.1, 5.2, 6.0, 0.7, 8.8, 9.1, 10.0, 11.2, 12.3]
}

def test_predict_classic(app_client):
    client, _ = app_client
    r = client.post("/predict/knn", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "knn"
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["label"] in ("Benign", "Malignant")

def test_predict_deep(app_client):
    client, _ = app_client
    r = client.post("/predict/mlp", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "mlp"
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0

def test_predict_and_send_publishes(app_client):
    client, calls = app_client
    r = client.post("/predict_and_send/svm", json=SAMPLE)
    assert r.status_code == 200
    data = r.json()
    assert data["message"] == "Prediction sent to RabbitMQ."
    # βεβαιώσου ότι ο publisher κλήθηκε
    assert len(calls["sent"]) == 1
    sent = calls["sent"][0]
    assert sent["model"] == "svm"
    assert "prediction" in sent and "probability" in sent and "label" in sent

def test_predict_all_models(app_client):
    client, _ = app_client
    r = client.post("/predict_all_models", json=SAMPLE)
    assert r.status_code == 200
    data = r.json()
    results = data["results"]
    # περιμένουμε 8 (6 classic + 2 deep) αν όλα φορτώθηκαν από τα fakes
    assert len(results) >= 6
    names = {x["model"] for x in results}
    assert {"svm", "mlp", "cnn"}.issubset(names)

@pytest.mark.parametrize("bad_len", [0, 5, 11, 13, 20])
def test_validation_rejects_wrong_length(app_client, bad_len):
    client, _ = app_client
    bad = {"data": [0.0] * bad_len}
    r = client.post("/predict/svm", json=bad)
    # Pydantic validation error
    assert r.status_code == 422
