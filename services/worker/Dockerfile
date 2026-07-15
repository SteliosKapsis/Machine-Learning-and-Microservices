FROM python:3.11-slim

WORKDIR /app

COPY app ./app
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

ENV RABBITMQ_HOST=rabbitmq
ENV RABBITMQ_QUEUE=ml_results
# Αν θες να γράφει τα αποτελέσματα σε volume:
ENV OUTPUT_JSONL=/data/predictions.jsonl

CMD ["python", "-u", "app/consumer.py"]
