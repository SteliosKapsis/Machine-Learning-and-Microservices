import os
import json
import time
import logging
import pika
from pathlib import Path
from jsonschema import validate, ValidationError


RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "rabbitmq")
RABBITMQ_QUEUE = os.getenv("RABBITMQ_QUEUE", "ml_results")
OUTPUT_JSONL = os.getenv("OUTPUT_JSONL", "/data/predictions.jsonl")  # προαιρετικό mount

# ΝΕΟ: τυπικό schema για το prediction payload
PREDICTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["model", "prediction", "probability", "label", "timestamp"],
    "properties": {
        "model": {"type": "string", "minLength": 1},
        "prediction": {"type": "integer", "enum": [0, 1]},
        "probability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "label": {"type": "string", "enum": ["Benign", "Malignant"]},
        # Αν θες πιο αυστηρά, μπορείς: {"type":"string","format":"date-time"}
        # αλλά χρειάζεται format checker. Για απλότητα κρατάμε απλό string.
        "timestamp": {"type": "string", "minLength": 1}
    }
}

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger("worker")


def ensure_connection(retries: int = 20, delay: int = 3) -> pika.BlockingConnection:
    for attempt in range(1, retries + 1):
        try:
            log.info(f"Connecting to RabbitMQ at {RABBITMQ_HOST} (attempt {attempt}/{retries})")
            conn = pika.BlockingConnection(pika.ConnectionParameters(host=RABBITMQ_HOST))
            log.info("Connected.")
            return conn
        except Exception as e:
            log.warning(f"Connection failed: {e}")
            time.sleep(delay)
    raise RuntimeError("Could not connect to RabbitMQ")


def validate_payload(payload: dict) -> tuple[bool, str]:
    """
    Ελαφρύ validation για να αποφύγουμε 'χαλασμένα' payloads στο JSONL.
    Επιστρέφει (ok, reason). Σε ok=False, reason περιγράφει το σφάλμα.
    """
    required = {"model", "prediction", "probability", "label", "timestamp"}
    missing = required - set(payload.keys())
    if missing:
        return False, f"missing keys: {sorted(missing)}"

    # τύποι
    if not isinstance(payload["model"], str):
        return False, "model must be str"
    if not isinstance(payload["prediction"], (int, bool)):  # bool οκ γιατί είναι subclass int
        return False, "prediction must be int (0/1)"
    if not isinstance(payload["probability"], (int, float)):
        return False, "probability must be number"
    if not isinstance(payload["label"], str):
        return False, "label must be str"
    if not isinstance(payload["timestamp"], str):
        return False, "timestamp must be str (ISO)"

    # τιμές
    pred = int(payload["prediction"])
    if pred not in (0, 1):
        return False, "prediction must be 0 or 1"

    prob = float(payload["probability"])
    if not (0.0 <= prob <= 1.0):
        return False, "probability must be in [0,1]"

    if payload["label"] not in ("Benign", "Malignant"):
        return False, "label must be 'Benign' or 'Malignant'"

    return True, "ok"


def persist_jsonl(payload: dict) -> None:
    try:
        p = Path(OUTPUT_JSONL)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception as e:
        log.warning(f"Could not write to {OUTPUT_JSONL}: {e}")


def main():
    conn = ensure_connection()
    channel = conn.channel()
    # durable queue ώστε να επιβιώνει restart του broker
    channel.queue_declare(queue=RABBITMQ_QUEUE, durable=True)

    log.info(f"Waiting for messages on queue '{RABBITMQ_QUEUE}' ...")

    def on_message(ch, method, properties, body: bytes):
        try:
            msg = json.loads(body.decode("utf-8"))
        except Exception as e:
            log.error(f"Bad JSON payload (not JSON): {e}; body={body!r}")
            ch.basic_ack(delivery_tag=method.delivery_tag)
            return

        # ΝΕΟ: jsonschema validation
        try:
            validate(instance=msg, schema=PREDICTION_SCHEMA)
        except ValidationError as ve:
            log.warning(f"Invalid prediction payload (schema): {ve.message}; payload={msg!r}")
            # Απορρίπτουμε χωρίς requeue για να μη «κολλήσει» το σύστημα
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
            return

        log.info(f"✅ Prediction accepted: {msg}")
        persist_jsonl(msg)

        # Επιτυχής επεξεργασία → ack
        ch.basic_ack(delivery_tag=method.delivery_tag)

    # manual acks για αξιοπιστία
    channel.basic_qos(prefetch_count=10)
    channel.basic_consume(queue=RABBITMQ_QUEUE, on_message_callback=on_message, auto_ack=False)

    try:
        channel.start_consuming()
    except KeyboardInterrupt:
        log.info("Stopping consumer...")
    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
