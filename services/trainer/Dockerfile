FROM python:3.11-slim

WORKDIR /app

COPY app ./app
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

ENV DATA_DIR=/data
ENV MODELS_DIR=/models
#ENV TARGET_COLUMN=diagnosis
ENV TEST_SIZE=0.2
ENV RANDOM_STATE=42
ENV EPOCHS=25
ENV BATCH_SIZE=32
ENV VALIDATION_SPLIT=0.15

# Από προεπιλογή: τρέξε και τα δύο sequentially
CMD ["bash", "-lc", "python -u app/train_classic.py && python -u app/train_deep.py"]
