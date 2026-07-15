# Breast Cancer Classifier — Microservices (API · Trainer · Worker)

A unified 3-service solution as in Topics 1 & 2:

- **api**: FastAPI for predictions (single or batch) and sending results to RabbitMQ.
- **trainer**: Trains classic & deep models and stores artifacts to a shared volume.
- **worker**: Consumes predictions from RabbitMQ (logging/persistence).
- **rabbitmq**: Broker (`rabbitmq:3-management`) with web UI.

---

## Project structure

```
.
├─ services/
│ ├─ api/
│ │ ├─ app/
│ │ │ ├─ main.py
│ │ │ ├─ schemas.py
│ │ │ └─ io/publisher.py
│ │ ├─ requirements.txt
│ │ └─ Dockerfile
│ ├─ trainer/
│ │ ├─ app/
│ │ │ ├─ train_classic.py
│ │ │ └─ train_deep.py
│ │ ├─ requirements.txt
│ │ └─ Dockerfile
│ └─ worker/
│ ├─ app/consumer.py
│ ├─ requirements.txt
│ └─ Dockerfile
├─ shared/
│ ├─ data/ # put the dataset here (data.csv or cleaned_data.csv)
│ └─ models/ # empty initially — populated by the trainer
├─ tests/
│ ├─ conftest.py
│ ├─ test_api_health.py
│ ├─ test_predict_endpoints.py
│ └─ (optional) test_publisher_unit.py
├─ docker-compose.yml
└─ README.md
```

**Artifacts produced by the trainer (in `shared/models/`):**

```
/models/
├─ scaler.joblib
├─ classic/
│ ├─ logreg.pkl
│ ├─ decisiontree.pkl
│ ├─ randomforest.pkl
│ ├─ knn.pkl
│ ├─ naivebayes.pkl
│ └─ svm.pkl
└─ deep/
├─ mlp_model.keras
└─ cnn_model.keras
```

---

## Prerequisites

- Docker & Docker Compose
- Optional for local execution: Python 3.11 + `venv`
- CSV dataset with a **binary target** (e.g. 0/1 or B/M) in `shared/data/data.csv`
  (If you already have `cleaned_data.csv`, you can place it there directly.)

---

## Quick start with Docker Compose

1) Place the dataset:
```
shared/data/data.csv
```

2) Build:
```bash
docker compose build
```

3) Run the trainer (once, to generate the models):
```bash
docker compose run --rm trainer
```

4) Start rabbitmq + api + worker:
```bash
docker compose up -d rabbitmq api worker
```

5) Check the API:
```bash
curl http://localhost:8000/health
curl -X POST "http://localhost:8000/predict/svm" \
  -H "Content-Type: application/json" \
  -d '{"data":[1,2,3,4,5,6,7,8,9,10,11,12]}'
```

RabbitMQ UI: http://localhost:15672 (user/pass: guest/guest)

## Local execution (only RabbitMQ in Docker)

Start RabbitMQ:
```bash
docker run -d --name rabbitmq \
  -p 5672:5672 -p 15672:15672 rabbitmq:3-management
```

Trainer (locally):
```bash
cd services/trainer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export DATA_DIR="$(pwd)/../../shared/data"
export MODELS_DIR="$(pwd)/../../shared/models"

python -u app/train_classic.py
python -u app/train_deep.py
```

API (locally):
```bash
cd ../../services/api
pip install -r requirements.txt

export MODELS_DIR="$(pwd)/../../shared/models"
export RABBITMQ_HOST="localhost"
export RABBITMQ_QUEUE="ml_results"

uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Worker (optional, locally):
```bash
cd ../../services/worker
pip install -r requirements.txt

export RABBITMQ_HOST="localhost"
export RABBITMQ_QUEUE="ml_results"
export OUTPUT_JSONL="$(pwd)/../../shared/data/predictions.jsonl"

python -u app/consumer.py
```

## Endpoints

- `GET /health` → status & available models
- `GET /version` → API info
- `POST /predict/{model_name}` → prediction with a specific model
- `POST /predict_and_send/{model_name}` → prediction and send to RabbitMQ
- `POST /predict_all_models` → predictions for all available models

Body schema:
```json
{
  "data": [12 numbers]
}
```

The default schema expects 12 features. If your features are different, adjust the preprocessing or the schema (`schemas.py`).

## Environment Variables

| Service | Variable | Default | Description |
|---|---|---|---|
| trainer | DATA_DIR | /data | Input data folder |
| trainer | MODELS_DIR | /models | Artifacts output |
| trainer | TARGET_COLUMN | target | Target column name |
| trainer | TEST_SIZE | 0.2 | Test split ratio |
| trainer | RANDOM_STATE | 42 | Seed |
| trainer | EPOCHS | 25 | Deep training epochs |
| trainer | BATCH_SIZE | 32 | Deep batch size |
| trainer | VALIDATION_SPLIT | 0.15 | Deep val split |
| api | MODELS_DIR | /models | Artifacts location (read-only) |
| api | RABBITMQ_HOST | rabbitmq | Broker host |
| api | RABBITMQ_QUEUE | ml_results | Queue name |
| worker | RABBITMQ_HOST | rabbitmq | Broker host |
| worker | RABBITMQ_QUEUE | ml_results | Queue name |
| worker | OUTPUT_JSONL | /data/predictions.jsonl | Optional persistent storage |

## Tests

From the root:
```bash
pip install -r services/api/requirements.txt -r services/trainer/requirements.txt -r services/worker/requirements.txt pytest
PYTHONPATH=services pytest -q
```

The tests monkeypatch the model/scaler loads so they run without real artifacts or a broker.

## Common issues & Tips

- **Artifacts not found**: make sure you ran the trainer and that `shared/models` is correctly mounted to `/models` in the api.
- **RabbitMQ host**: locally use `localhost`, in Docker networks use `rabbitmq`.
- **TensorFlow packages**: keep only `tensorflow` (not `tensorflow-cpu` at the same time).
- **Feature schema**: if your dataset produces ≠12 numeric features, adjust either the preprocessing in the trainer or the schema in the API.

Cleanup:
```bash
docker compose down -v   # stops & cleans volumes (careful: you lose the artifacts)
```
