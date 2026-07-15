# api/app/io/publisher.py
import os
import json
import asyncio
from typing import Dict, Any

import aio_pika
from aio_pika import Message, DeliveryMode


RABBITMQ_URL   = os.getenv("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672/")
RABBITMQ_QUEUE = os.getenv("RABBITMQ_QUEUE", "ml_results")

# retries & backoff
RETRIES = int(os.getenv("PUBLISH_RETRIES", "5"))
BACKOFF = float(os.getenv("PUBLISH_BACKOFF", "1.0"))  # seconds, exponential


async def _publish_async(payload: Dict[str, Any]) -> None:
    """
    Ασύγχρονο publish με aio-pika, robust σύνδεση και επίμονη (persistent) παράδοση.
    Κάνει declare την ουρά αν δεν υπάρχει και χρησιμοποιεί default exchange (direct to queue).
    """
    attempt = 0
    body = json.dumps(payload).encode("utf-8")

    while True:
        try:
            # robust connection => auto-reconnect
            conn = await aio_pika.connect_robust(RABBITMQ_URL)
            async with conn:
                channel = await conn.channel()
                # publisher confirms προαιρετικά: await channel.set_qos(prefetch_count=10)
                queue = await channel.declare_queue(
                    RABBITMQ_QUEUE, durable=True
                )

                # publish μέσω default exchange κατευθείαν στην ουρά
                await channel.default_exchange.publish(
                    Message(
                        body,
                        delivery_mode=DeliveryMode.PERSISTENT  # persistent message
                    ),
                    routing_key=queue.name,
                )
            return  # success
        except Exception as e:
            attempt += 1
            if attempt > RETRIES:
                # Προωθούμε το σφάλμα μετά τα retries
                raise
            # exponential backoff
            await asyncio.sleep(BACKOFF * (2 ** (attempt - 1)))


def publish_to_rabbitmq(payload: Dict[str, Any]) -> None:
    """
    Συγχρονικό wrapper για να μη σπάσουν υπάρχοντες κώδικες/tests που κάνουν monkeypatch
    σε sync συνάρτηση. Αν τρέχει ήδη event loop (FastAPI), δημιουργεί task και επιστρέφει.
    Διαφορετικά, τρέχει το async publish μέχρι να ολοκληρωθεί.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # Δεν υπάρχει loop → τρέχουμε κανονικά
        asyncio.run(_publish_async(payload))
    else:
        # Υπάρχει ήδη loop (π.χ. μέσα σε async endpoint) → fire-and-wait προαιρετικά
        # Αν θέλεις να περιμένεις την ολοκλήρωση εδώ, κάνε:
        #   return loop.run_until_complete(_publish_async(payload))  # ΔΕΝ επιτρέπεται σε running loop
        # Άρα επιλέγουμε fire-and-forget ή await εκεί που τη καλείς (αν την κάνεις async).
        loop.create_task(_publish_async(payload))
