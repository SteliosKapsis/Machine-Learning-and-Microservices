def test_health_endpoint(app_client):
    client, _ = app_client
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    # περιμένουμε να έχουν φορτωθεί τα βασικά κλειδιά
    assert "svm" in data["models_loaded"]
    assert "mlp" in data["models_loaded"]
    assert "cnn" in data["models_loaded"]

def test_version_endpoint(app_client):
    client, _ = app_client
    r = client.get("/version")
    assert r.status_code == 200
    data = r.json()
    assert "models_available" in data
    assert "api_version" in data
