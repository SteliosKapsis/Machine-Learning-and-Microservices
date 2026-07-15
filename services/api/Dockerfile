FROM python:3.11-slim

WORKDIR /app

# app code
COPY app ./app
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Το MODELS_DIR θα γίνει mount από docker-compose (read-only)
ENV MODELS_DIR=/models
ENV RABBITMQ_HOST=rabbitmq
ENV RABBITMQ_QUEUE=ml_results

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
