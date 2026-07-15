FROM python:3.11-slim

WORKDIR /app

COPY app ./app
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

ENV DATA_DIR=/data
ENV MODELS_DIR=/models
ENV TARGET_COLUMN=diagnosis

EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
