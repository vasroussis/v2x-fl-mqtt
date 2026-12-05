
"""
server/fl_server.py  --  Central FL aggregation server.

Import path resolution (PYTHONPATH=/shared:/app)
-------------------------------------------------
  from mqtt_client import BaseMQTTClient  ->  /shared/mqtt_client.py
  import config                           ->  /app/config.py
"""

from __future__ import annotations

import copy
import io
import logging
import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import paho.mqtt.client as mqtt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

import config
from mqtt_client import BaseMQTTClient

torch.set_num_threads(config.TORCH_NUM_THREADS)
torch.set_num_interop_threads(1)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mirror of the client-side model (must stay in sync with fl_client.py)
# ---------------------------------------------------------------------------
class SimpleCNN(nn.Module):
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


# ---------------------------------------------------------------------------
# FL Server
# ---------------------------------------------------------------------------
class FLServer(BaseMQTTClient):
    """
    Central aggregation server.

    Lifecycle
    ---------
    1. on_connected()  -> broadcast training requirements (retained)
    2. _handle_join()  -> track active clients; start round when threshold met
    3. _handle_update() -> pair round/client updates and metadata
    4. _start_round()  -> distribute current global model
    5. _aggregate()    -> weighted FedAvg -> next round
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("broker_host", config.MQTT_BROKER_HOST)
        kwargs.setdefault("broker_port", config.MQTT_BROKER_PORT)
        kwargs.setdefault("keepalive", config.MQTT_KEEPALIVE)
        super().__init__(**kwargs)

        self.min_clients      = config.MIN_CLIENTS_FOR_ROUND
        self.agg_timeout      = config.ROUND_TIMEOUT_SEC
        self.fl_round         = 0

        # Active cluster:  client_id -> join metadata dict
        self.active_clients: dict[str, dict] = {}

        # Per-round state is shared between the MQTT callback and main thread.
        self._round_lock = threading.RLock()
        self._active_round_id: str | None = None
        self._round_clients: set[str] = set()
        self._update_weights: dict[str, bytes] = {}
        self._update_meta:    dict[str, dict]  = {}
        self._round_start_ts: float | None     = None

        self.device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_model = SimpleCNN(config.NUM_CLASSES).to(self.device)
        self._test_loader = self._load_test_loader()
        self._evaluation_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rsu-evaluation"
        )
        self._evaluation_lock = threading.Lock()
        self._evaluation_future: Future[None] | None = None
        self._evaluation_round: int | None = None
        self._last_evaluated_round = 0
        self._latest_aggregated_round = 0
        self._shutting_down = False
        logger.info("[SERVER] FLServer initialised on %s", self.device)

    # ------------------------------------------------------------------
    # Subscriptions
    # ------------------------------------------------------------------
    def topics_to_subscribe(self) -> list[str]:
        return [
            config.TOPIC_JOIN,
            config.TOPIC_LEAVE,
            f"{config.TOPIC_LOCAL_UPDATE}/#",
        ]

    # ------------------------------------------------------------------
    # Connection hook
    # ------------------------------------------------------------------
    def on_connected(self) -> None:
        self._broadcast_requirements()

    # ------------------------------------------------------------------
    # Message dispatcher
    # ------------------------------------------------------------------
    def on_message(self, topic: str, payload: Any, msg: mqtt.MQTTMessage) -> None:
        with self._round_lock:
            if self._shutting_down:
                return
            if topic == config.TOPIC_JOIN:
                self._handle_join(payload)
            elif topic == config.TOPIC_LEAVE:
                self._handle_leave(payload)
            elif topic.startswith(f"{config.TOPIC_LOCAL_UPDATE}/"):
                self._handle_update(topic, payload)
            else:
                logger.debug("[MSG] Unhandled topic '%s'", topic)

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def _handle_join(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            logger.warning("[JOIN] Rejected malformed registration payload")
            return
        cid = payload.get("client_id")
        if not cid:
            logger.warning("[JOIN] Rejected registration without client_id")
            return
        samples_count = payload.get("samples_count")
        if (
            not isinstance(samples_count, int)
            or isinstance(samples_count, bool)
            or samples_count < config.MIN_LOCAL_SAMPLES
        ):
            logger.warning(
                "[JOIN] Rejected vehicle=%s samples_count=%s min_local_samples=%d",
                cid, samples_count, config.MIN_LOCAL_SAMPLES,
            )
            return
        self.active_clients[cid] = payload
        logger.info(
            "[JOIN] vehicle=%s samples=%d status=%s active_vehicles=%s",
            cid, samples_count, payload.get("status", "unknown"),
            sorted(self.active_clients),
        )

        if (
            self._active_round_id is None
            and len(self.active_clients) >= self.min_clients
        ):
            self._start_round()

    def _handle_leave(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        cid = payload.get("client_id")
        if cid:
            was_active = cid in self.active_clients
            was_in_round = cid in self._round_clients
            if not was_active and not was_in_round:
                logger.debug("[LEAVE] Ignoring departure from inactive vehicle=%s", cid)
                return
            self.active_clients.pop(cid, None)
            if was_in_round:
                self._round_clients.discard(cid)
                self._update_weights.pop(cid, None)
                self._update_meta.pop(cid, None)
            reason = payload.get("reason", "unspecified")
            event = "LWT" if reason == "unexpected_disconnect" else "LEAVE"
            logger.info(
                "[%s] vehicle=%s reason=%s active_vehicles=%s round=%d in_round=%s",
                event, cid, reason, sorted(self.active_clients), self.fl_round,
                was_in_round,
            )
            if was_in_round and self._active_round_id is not None:
                if len(self._round_clients) < self.min_clients:
                    logger.warning(
                        "[ROUND %d] Cancelled after departure: remaining_round_vehicles=%s "
                        "required=%d",
                        self.fl_round, sorted(self._round_clients), self.min_clients,
                    )
                    self._clear_round()
                    if len(self.active_clients) >= self.min_clients:
                        self._start_round()
                else:
                    self._aggregate_if_complete()

    def _handle_update(self, topic: str, payload: Any) -> None:
        suffix = topic[len(config.TOPIC_LOCAL_UPDATE) + 1:]
        parts = suffix.split("/")
        if len(parts) != 3:
            logger.warning("[UPDATE] Ignoring malformed update topic '%s'", topic)
            return

        round_id, kind, client_id = parts
        if round_id != self._active_round_id:
            logger.info("[UPDATE] Ignoring stale update for round %s", round_id)
            return
        if client_id not in self._round_clients:
            logger.warning("[UPDATE] Ignoring update from unexpected client '%s'", client_id)
            return

        if kind == "weights" and isinstance(payload, bytes):
            self._update_weights[client_id] = payload
        elif kind == "meta" and isinstance(payload, dict):
            if payload.get("client_id") != client_id:
                logger.warning("[UPDATE] Client ID does not match update topic '%s'", topic)
                return
            if payload.get("round_id") != round_id:
                logger.warning("[UPDATE] Round ID does not match update topic '%s'", topic)
                return
            num_samples = payload.get("num_samples")
            expected_samples = self.active_clients[client_id]["samples_count"]
            if (
                not isinstance(num_samples, int)
                or isinstance(num_samples, bool)
                or num_samples != expected_samples
            ):
                logger.warning("[UPDATE] Invalid sample count from client '%s'", client_id)
                return
            self._update_meta[client_id] = payload
        else:
            logger.warning("[UPDATE] Invalid payload for update topic '%s'", topic)
            return

        if client_id in self._update_weights and client_id in self._update_meta:
            meta = self._update_meta[client_id]
            logger.info(
                "[UPDATE] '%s'  loss=%.4f  acc=%.4f  samples=%d",
                client_id,
                meta.get("loss", 0.0),
                meta.get("accuracy", 0.0),
                meta["num_samples"],
            )
            self._aggregate_if_complete()

    # ------------------------------------------------------------------
    # Round management
    # ------------------------------------------------------------------
    def _broadcast_requirements(self) -> None:
        req = {
            "task_id":       config.TASK_ID,
            "input_shape":   config.INPUT_SHAPE,
            "num_classes":   config.NUM_CLASSES,
            "min_local_samples": config.MIN_LOCAL_SAMPLES,
            "local_epochs":  config.LOCAL_EPOCHS,
            "round_timeout_sec": config.ROUND_TIMEOUT_SEC,
            "total_clients": config.TOTAL_CLIENTS,
            "model":         "SimpleCNN",
            "partition_seed": config.PARTITION_SEED,
            "timestamp":     time.time(),
        }
        # retain=True so late-joining clients receive the spec immediately
        self.publish(config.TOPIC_REQUIREMENTS, req, qos=config.QOS_AT_LEAST_ONCE, retain=True)
        logger.info("[REQ] Published retained requirements: %s", req)

    def _start_round(self) -> None:
        if self._active_round_id is not None or len(self.active_clients) < self.min_clients:
            return

        self.fl_round       += 1
        round_id = uuid.uuid4().hex
        self._active_round_id = round_id
        self._round_clients = set(self.active_clients)
        self._update_weights = {}
        self._update_meta    = {}
        self._round_start_ts = time.time()
        logger.info(
            "[ROUND %d] Starting id=%s active_vehicles=%s",
            self.fl_round, round_id, sorted(self._round_clients),
        )

        buffer = io.BytesIO()
        torch.save(self.global_model.state_dict(), buffer)
        self.publish(
            topic   = f"{config.TOPIC_GLOBAL_PARAMS}/{round_id}",
            payload = buffer.getvalue(),
            qos     = config.QOS_AT_LEAST_ONCE,
        )
        logger.info(
            "[ROUND %d] Distributed global model (%d bytes)",
            self.fl_round, buffer.tell(),
        )

    # ------------------------------------------------------------------
    # FedAvg aggregation:  w_global = sum_i (n_i / N) * w_i
    # ------------------------------------------------------------------
    def _aggregate(self, client_ids: set[str]) -> None:
        round_number = self.fl_round
        round_start_ts = self._round_start_ts

        n_updates = len(client_ids)
        logger.info("[AGG] Aggregating %d client updates (FedAvg) ...", n_updates)

        total_samples    = sum(
            self._update_meta[cid]["num_samples"] for cid in client_ids
        )
        aggregated_state = None

        for cid in sorted(client_ids):
            raw = self._update_weights[cid]
            n_i    = self._update_meta[cid]["num_samples"]
            weight = n_i / total_samples

            state_dict = torch.load(io.BytesIO(raw), map_location=self.device)

            if aggregated_state is None:
                aggregated_state = {k: v * weight for k, v in state_dict.items()}
            else:
                for k in aggregated_state:
                    aggregated_state[k] += state_dict[k] * weight

        self.global_model.load_state_dict(aggregated_state)
        elapsed = time.time() - (round_start_ts or time.time())
        self._clear_round()
        self._latest_aggregated_round = round_number
        evaluation_scheduled = self._schedule_global_evaluation(round_number)
        logger.info(
            "[ROUND %d] Complete vehicles=%d duration_sec=%.2f total_samples=%d "
            "global_loss=%s global_accuracy=%s active_vehicles=%s",
            round_number, n_updates, elapsed, total_samples,
            "pending" if evaluation_scheduled else "skipped",
            "pending" if evaluation_scheduled else "skipped",
            sorted(self.active_clients),
        )

        if len(self.active_clients) >= self.min_clients:
            self._start_round()
        else:
            logger.info("[SERVER] Cluster below threshold – waiting for more clients.")

    def _aggregate_if_complete(self) -> None:
        if self._active_round_id is None:
            return
        received = (
            self._round_clients
            & self._update_weights.keys()
            & self._update_meta.keys()
        )
        if len(received) == len(self._round_clients) and len(received) >= self.min_clients:
            self._aggregate(set(received))

    def _clear_round(self) -> None:
        self._active_round_id = None
        self._round_clients = set()
        self._update_weights = {}
        self._update_meta = {}
        self._round_start_ts = None

    def _load_test_loader(self) -> DataLoader:
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        test_dataset = datasets.GTSRB(
            root="./data", split="test", download=False,
        )
        images = torch.empty((len(test_dataset), 3, 32, 32), dtype=torch.float32)
        labels = torch.empty(len(test_dataset), dtype=torch.long)
        for index in range(len(test_dataset)):
            image, label = test_dataset[index]
            images[index] = transform(image)
            labels[index] = label

        logger.info(
            "[EVAL] Cached %d test images in RAM; batch_size=%d",
            len(test_dataset), config.EVAL_BATCH_SIZE,
        )
        return DataLoader(
            TensorDataset(images, labels),
            batch_size=config.EVAL_BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

    def _evaluate_global_model(self, model: nn.Module) -> tuple[float, float]:
        model.eval()
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.inference_mode():
            for images, labels in self._test_loader:
                outputs = model(images.to(self.device))
                labels_on_device = labels.to(self.device)
                total_loss += criterion(outputs, labels_on_device).item() * labels.size(0)
                correct += (outputs.argmax(1).cpu() == labels).sum().item()
                total += labels.size(0)
        return total_loss / total, correct / total

    def _schedule_global_evaluation(
        self, round_number: int, *, force: bool = False
    ) -> bool:
        if not force and round_number % config.EVAL_EVERY_N_ROUNDS != 0:
            logger.info(
                "[EVAL] Skipping round %d; evaluating every %d rounds",
                round_number, config.EVAL_EVERY_N_ROUNDS,
            )
            return False

        with self._evaluation_lock:
            if self._last_evaluated_round >= round_number:
                return False
            if (
                self._evaluation_future is not None
                and not self._evaluation_future.done()
            ):
                logger.warning(
                    "[EVAL] Skipping round %d; round %d evaluation is still running",
                    round_number, self._evaluation_round,
                )
                return False

            evaluation_model = copy.deepcopy(self.global_model)
            future = self._evaluation_executor.submit(
                self._run_global_evaluation, evaluation_model, round_number
            )
            self._evaluation_future = future
            self._evaluation_round = round_number
            return True

    def _run_global_evaluation(self, model: nn.Module, round_number: int) -> None:
        try:
            global_loss, global_accuracy = self._evaluate_global_model(model)
        except Exception:
            logger.exception(
                "[ROUND %d] Global evaluation failed", round_number
            )
            return

        logger.info(
            "[ROUND %d] global_loss=%.4f global_accuracy=%.4f",
            round_number, global_loss, global_accuracy,
        )
        with self._evaluation_lock:
            self._last_evaluated_round = max(
                self._last_evaluated_round, round_number
            )

    def _shutdown_evaluations(self) -> None:
        with self._round_lock:
            self._shutting_down = True
            final_round = self._latest_aggregated_round

        try:
            with self._evaluation_lock:
                active_future = self._evaluation_future
            if active_future is not None:
                active_future.result()

            if final_round > self._last_evaluated_round:
                self._schedule_global_evaluation(final_round, force=True)
                with self._evaluation_lock:
                    final_future = self._evaluation_future
                if final_future is not None:
                    final_future.result()
        finally:
            self._evaluation_executor.shutdown(wait=True)

    # ------------------------------------------------------------------
    # Main loop  (also enforces aggregation timeout)
    # ------------------------------------------------------------------
    def main_loop(self) -> None:
        logger.info("[SERVER] Entering main loop")
        try:
            while True:
                time.sleep(5)
                with self._round_lock:
                    if (
                        self._active_round_id is not None
                        and self._round_start_ts is not None
                        and time.time() - self._round_start_ts > self.agg_timeout
                    ):
                        received = (
                            self._round_clients
                            & self._update_weights.keys()
                            & self._update_meta.keys()
                        )
                        if len(received) >= self.min_clients:
                            logger.warning(
                                "[ROUND %d] Timeout – aggregating with %d/%d updates",
                                self.fl_round, len(received), len(self._round_clients),
                            )
                            self._aggregate(set(received))
                        else:
                            logger.warning(
                                "[ROUND %d] Timeout – discarding round with %d/%d updates; "
                                "%d required",
                                self.fl_round, len(received), len(self._round_clients),
                                self.min_clients,
                            )
                            self._clear_round()
                            if len(self.active_clients) >= self.min_clients:
                                self._start_round()
        finally:
            self._shutdown_evaluations()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    server = FLServer(client_id=os.environ.get("CLIENT_ID", "fl_server"))
    server.run_forever()
