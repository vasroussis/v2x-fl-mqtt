
"""
client/fl_client.py  --  Federated Learning participant node.

Import path resolution
----------------------
PYTHONPATH=/shared:/app is set in the container (via Dockerfile ENV).

  from mqtt_client import BaseMQTTClient   ->  /shared/mqtt_client.py
  import config                            ->  /app/config.py  (mounted from project root)

Data Partitioning Strategy
--------------------------
All clients share the same PARTITION_SEED, which drives a single deterministic
global shuffle of the full dataset index list.  Each client then takes its own
non-overlapping contiguous slice of that shuffled list based on DATA_PARTITION_ID
and TOTAL_CLIENTS.  This guarantees:

  * Perfect non-overlap – no sample is seen by more than one client.
  * Even distribution  – every client trains on ~(N / TOTAL_CLIENTS) samples.
  * Reproducibility    – the same seed always produces the same split.
  * IID-by-default     – the shuffle randomises label order across shards.
"""

from __future__ import annotations

import io
import logging
import os
import random
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from PIL import Image
import paho.mqtt.client as mqtt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import config
from mqtt_client import BaseMQTTClient

torch.set_num_threads(config.TORCH_NUM_THREADS)
torch.set_num_interop_threads(1)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model definition (keep in sync with server/fl_server.py)
# ---------------------------------------------------------------------------
class SimpleCNN(nn.Module):
    """Lightweight CNN for traffic sign classification."""

    def __init__(self, num_classes: int = 43) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CachedGTSRBDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        source: Dataset,
        indices: list[int],
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        resize = transforms.Resize((32, 32))
        self.transform = transform
        self.samples: list[tuple[Image.Image, int]] = []

        for index in indices:
            image, label = source[index]
            self.samples.append((resize(image), int(label)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, label = self.samples[index]
        return self.transform(image), label


# ---------------------------------------------------------------------------
# Partitioner – standalone utility so it can be tested independently
# ---------------------------------------------------------------------------
def build_partition_indices(
    dataset_size: int,
    partition_id: int,
    total_clients: int,
    seed: int,
) -> list[int]:
    """
    Deterministic, non-overlapping dataset partitioner.

    Steps
    -----
    1. Build a full index range [0, dataset_size).
    2. Shuffle it with *seed* so every node sees the same shuffled order.
    3. Slice the shuffled list into *total_clients* equal chunks.
    4. Return the chunk at position *partition_id*.

    The last shard absorbs any remainder (dataset_size % total_clients extra
    samples), keeping the split perfectly exhaustive.

    Parameters
    ----------
    dataset_size   : total number of samples in the original dataset.
    partition_id   : zero-based index for this client (0 … total_clients-1).
    total_clients  : total number of FL clients.
    seed           : global RNG seed shared by all clients.

    Returns
    -------
    Sorted list of sample indices assigned to this client.
    """
    if not (0 <= partition_id < total_clients):
        raise ValueError(
            f"partition_id={partition_id} is out of range for "
            f"total_clients={total_clients}"
        )

    indices = list(range(dataset_size))
    rng = random.Random(seed)          # isolated RNG – does not affect global state
    rng.shuffle(indices)

    shard_size = dataset_size // total_clients
    start = partition_id * shard_size
    # Last partition absorbs remainder
    end = start + shard_size if partition_id < total_clients - 1 else dataset_size

    return sorted(indices[start:end])   # sorted for reproducible DataLoader order


# ---------------------------------------------------------------------------
# FL Client
# ---------------------------------------------------------------------------
class FLClient(BaseMQTTClient):
    """
    Federated Learning participant.

    Lifecycle
    ---------
    1. on_message(TOPIC_REQUIREMENTS) -> init dataset shard + model, then join
    2. on_message(TOPIC_GLOBAL_PARAMS/<round>) -> queue local training
    3. worker thread -> publish round-scoped update without blocking MQTT I/O
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("broker_host", config.MQTT_BROKER_HOST)
        kwargs.setdefault("broker_port", config.MQTT_BROKER_PORT)
        kwargs.setdefault("keepalive", config.MQTT_KEEPALIVE)
        super().__init__(**kwargs)

        # Training config from centralized config module
        self.partition_id  = config.DATA_PARTITION_ID
        self.total_clients = config.TOTAL_CLIENTS
        self.local_epochs  = config.LOCAL_EPOCHS
        self.batch_size    = config.BATCH_SIZE
        self.lr            = config.LEARNING_RATE
        self.momentum      = config.MOMENTUM
        self.weight_decay  = config.WEIGHT_DECAY
        self.partition_seed = config.PARTITION_SEED
        self.device        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model: nn.Module | None = None
        self.dataloader: DataLoader | None = None
        self._requirements: dict = {}
        self._dataset_ready = False
        self.samples_count = 0
        self._training_rounds: set[str] = set()
        self._training_round_order: deque[str] = deque(maxlen=64)
        self._training_rounds_lock = threading.Lock()
        self._training_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"{self.client_id}-training",
        )

        logger.info(
            "[FLClient] id=%s  partition=%d/%d  epochs=%d  device=%s",
            self.client_id, self.partition_id, self.total_clients,
            self.local_epochs, self.device,
        )

    # ------------------------------------------------------------------
    # Subscriptions
    # ------------------------------------------------------------------
    def topics_to_subscribe(self) -> list[str]:
        return [
            config.TOPIC_REQUIREMENTS,
            f"{config.TOPIC_GLOBAL_PARAMS}/#",
        ]

    # ------------------------------------------------------------------
    # Connection hook
    # ------------------------------------------------------------------
    def on_connected(self) -> None:
        if self._dataset_ready:
            self._publish_join()

    def _publish_join(self) -> None:
        join_payload = {
            "client_id":    self.client_id,
            "partition_id": self.partition_id,
            "total_clients": self.total_clients,
            "samples_count": self.samples_count,
            "status":       "active",
            "device":       str(self.device),
            "timestamp":    time.time(),
        }
        self.publish(config.TOPIC_JOIN, join_payload, qos=config.QOS_AT_LEAST_ONCE)
        logger.info(
            "[JOIN] vehicle=%s samples=%d status=active topic=%s",
            self.client_id, self.samples_count, config.TOPIC_JOIN,
        )

    # ------------------------------------------------------------------
    # Message dispatcher
    # ------------------------------------------------------------------
    def on_message(self, topic: str, payload: Any, msg: mqtt.MQTTMessage) -> None:
        if topic == config.TOPIC_REQUIREMENTS:
            self._handle_requirements(payload)
        elif topic.startswith(f"{config.TOPIC_GLOBAL_PARAMS}/"):
            round_id = topic[len(config.TOPIC_GLOBAL_PARAMS) + 1:]
            if not round_id or "/" in round_id:
                logger.warning("[PARAMS] Ignoring malformed round topic '%s'", topic)
                return
            if not isinstance(payload, bytes):
                logger.error("[PARAMS] Expected bytes payload, got %s", type(payload))
                return
            with self._training_rounds_lock:
                if round_id in self._training_rounds:
                    logger.info("[PARAMS] Ignoring duplicate round %s", round_id)
                    return
                if len(self._training_round_order) == self._training_round_order.maxlen:
                    self._training_rounds.discard(self._training_round_order[0])
                self._training_round_order.append(round_id)
                self._training_rounds.add(round_id)
            future = self._training_executor.submit(
                self._handle_global_params, payload, round_id
            )
            future.add_done_callback(self._log_training_failure)
        elif topic == config.TOPIC_LEAVE:
            logger.info("[LEAVE] Peer departed: %s", payload)
        else:
            logger.debug("[MSG] Unhandled topic '%s'", topic)

    @staticmethod
    def _log_training_failure(future: Future[Any]) -> None:
        error = future.exception()
        if error is not None:
            logger.error(
                "[TRAIN] Background round failed: %s",
                error,
                exc_info=(type(error), error, error.__traceback__),
            )

    # ------------------------------------------------------------------
    # Handler: training requirements
    # ------------------------------------------------------------------
    def _handle_requirements(self, payload: dict) -> None:
        logger.info("[REQ] Received training requirements: %s", payload)
        self._requirements = payload
        self.local_epochs = int(payload.get("local_epochs", self.local_epochs))
        if not self._dataset_ready:
            self._init_dataset()
            self._init_model()
            self._dataset_ready = True
        if self._connected:
            self._publish_join()

    # ------------------------------------------------------------------
    # Handler: global model weights -> trigger local training
    # ------------------------------------------------------------------
    def _handle_global_params(self, payload: bytes, round_id: str) -> None:
        if self.model is None:
            logger.warning("[PARAMS] Model not initialised yet; skipping round.")
            return

        logger.info("[ROUND %s] Loading global model weights ...", round_id)
        state_dict = torch.load(io.BytesIO(payload), map_location=self.device)
        self.model.load_state_dict(state_dict)

        update = self._train_local()
        self._publish_update(update, round_id)

    # ------------------------------------------------------------------
    # Dataset initialisation using the non-overlapping partitioner
    # ------------------------------------------------------------------
    def _init_dataset(self) -> None:
        # Override total_clients with server-reported value if present
        total_clients = self._requirements.get("total_clients", self.total_clients)

        transform = transforms.Compose([
            transforms.RandomAffine(
                degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1),
            ),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2,
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        full_dataset = datasets.GTSRB(
            root="./data", split="train", download=False,
        )

        indices = build_partition_indices(
            dataset_size=len(full_dataset),
            partition_id=self.partition_id,
            total_clients=total_clients,
            seed=self.partition_seed,
        )

        logger.info(
            "[DATASET] Caching %d resized training images in RAM ...",
            len(indices),
        )
        cached_dataset = CachedGTSRBDataset(full_dataset, indices, transform)
        self.dataloader = DataLoader(
            cached_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        self.samples_count = len(indices)
        logger.info(
            "[DATASET] vehicle=%s partition=%d/%d samples=%d "
            "(seed=%d, total=%d)",
            self.client_id, self.partition_id, total_clients, len(indices),
            self.partition_seed, len(full_dataset),
        )

    # ------------------------------------------------------------------
    # Model initialisation
    # ------------------------------------------------------------------
    def _init_model(self) -> None:
        num_classes = self._requirements.get("num_classes", config.NUM_CLASSES)
        self.model  = SimpleCNN(num_classes=num_classes).to(self.device)
        logger.info("[MODEL] SimpleCNN (classes=%d) on %s", num_classes, self.device)

    # ------------------------------------------------------------------
    # Local training
    # ------------------------------------------------------------------
    def _train_local(self) -> dict:
        assert self.model is not None and self.dataloader is not None, \
            "Dataset and model must be initialised before training."

        self.model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )

        total_loss, correct, total = 0.0, 0, 0
        for epoch in range(self.local_epochs):
            epoch_loss, epoch_correct, epoch_total = 0.0, 0, 0
            for images, labels in self.dataloader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss    = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                batch_n          = labels.size(0)
                epoch_loss      += loss.item() * batch_n
                epoch_correct   += (outputs.argmax(1) == labels).sum().item()
                epoch_total     += batch_n

            avg_loss = epoch_loss / epoch_total
            acc      = epoch_correct / epoch_total
            logger.info(
                "[TRAIN] epoch=%d/%d  loss=%.4f  acc=%.4f",
                epoch + 1, self.local_epochs, avg_loss, acc,
            )

            total_loss += epoch_loss
            correct    += epoch_correct
            total      += epoch_total

        final_loss = total_loss / total
        final_acc  = correct / total

        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)

        return {
            "weights":     buffer.getvalue(),
            "num_samples":  self.samples_count,
            "loss":        final_loss,
            "accuracy":    final_acc,
        }

    # ------------------------------------------------------------------
    # Publish local update (binary weights + JSON metadata)
    # ------------------------------------------------------------------
    def _publish_update(self, update: dict, round_id: str) -> None:
        # Keep weights and metadata on client- and round-specific topics.
        self.publish(
            topic   = f"{config.TOPIC_LOCAL_UPDATE}/{round_id}/weights/{self.client_id}",
            payload = update["weights"],
            qos     = config.QOS_AT_LEAST_ONCE,
        )
        meta_topic = f"{config.TOPIC_LOCAL_UPDATE}/{round_id}/meta/{self.client_id}"
        self.publish(
            topic   = meta_topic,
            payload = {
                "client_id":    self.client_id,
                "round_id":     round_id,
                "partition_id": self.partition_id,
                "num_samples":  update["num_samples"],
                "loss":         update["loss"],
                "accuracy":     update["accuracy"],
                "timestamp":    time.time(),
            },
            qos = config.QOS_AT_LEAST_ONCE,
        )
        logger.info(
            "[UPDATE] Published local update: %d bytes, loss=%.4f, acc=%.4f",
            len(update["weights"]), update["loss"], update["accuracy"],
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    client = FLClient(client_id=os.environ.get("CLIENT_ID"))
    client.run_forever()
