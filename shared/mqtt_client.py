"""
shared/mqtt_client.py  –  Shared transport layer for the FL Middleware.

This module lives in shared/ and is mounted into EVERY container at runtime,
eliminating code duplication between the server and client packages.

All topic strings, QoS values, and broker settings are imported from
config.py (mounted at /app/config.py inside each container).
"""

from __future__ import annotations

import json
import logging
import signal
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any

import paho.mqtt.client as mqtt

import config  # config.py mounted at /app/config.py; /app is on PYTHONPATH

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base MQTT FL Client
# ---------------------------------------------------------------------------
class BaseMQTTClient(ABC):
    """
    Abstract base that handles transport-level concerns (connect, LWT,
    subscribe, reconnect) so that subclasses can focus on FL logic.

    All configuration is pulled from the centralized config module.

    Parameters
    ----------
    client_id : str | None
        Unique identifier for this node. Defaults to a random UUID prefix.
    broker_host : str
        Overrides config.MQTT_BROKER_HOST when provided.
    broker_port : int
        Overrides config.MQTT_BROKER_PORT when provided.
    keepalive : int
        Overrides config.MQTT_KEEPALIVE when provided.
    """

    def __init__(
        self,
        client_id: str | None = None,
        broker_host: str | None = None,
        broker_port: int | None = None,
        keepalive: int | None = None,
    ) -> None:
        self.client_id   = client_id or f"fl_node_{uuid.uuid4().hex[:8]}"
        self.broker_host = broker_host or config.MQTT_BROKER_HOST
        self.broker_port = broker_port or config.MQTT_BROKER_PORT
        self.keepalive   = keepalive   or config.MQTT_KEEPALIVE
        self._connected  = False

        self._mqtt = mqtt.Client(
            client_id=self.client_id,
            clean_session=False,   # preserve subscriptions across reconnects
            protocol=mqtt.MQTTv311,
        )
        self._configure_callbacks()
        self._configure_lwt()

    # ------------------------------------------------------------------
    # LWT (Last Will & Testament)
    # ------------------------------------------------------------------
    def _configure_lwt(self) -> None:
        """
        Register a will message on config.TOPIC_LEAVE.

        The broker publishes this automatically when the TCP connection is
        lost without a clean DISCONNECT – i.e. the client crashed or was
        forcibly disconnected.
        """
        will_payload = json.dumps({
            "client_id": self.client_id,
            "reason":    "unexpected_disconnect",
            "timestamp": time.time(),
        })
        self._mqtt.will_set(
            topic=config.TOPIC_LEAVE,
            payload=will_payload,
            qos=config.QOS_AT_LEAST_ONCE,
            retain=False,
        )
        logger.info("[LWT] Configured will on '%s'", config.TOPIC_LEAVE)

    # ------------------------------------------------------------------
    # Paho callbacks
    # ------------------------------------------------------------------
    def _configure_callbacks(self) -> None:
        self._mqtt.on_connect    = self._on_connect
        self._mqtt.on_disconnect = self._on_disconnect
        self._mqtt.on_message    = self._on_message
        self._mqtt.on_subscribe  = self._on_subscribe
        self._mqtt.on_publish    = self._on_publish

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: dict,
        rc: int,
    ) -> None:
        reason = mqtt.connack_string(rc)
        if rc == mqtt.CONNACK_ACCEPTED:
            self._connected = True
            logger.info("[CONNECT] %s connected  (rc=%d: %s)", self.client_id, rc, reason)
            self._subscribe_all()
            self.on_connected()
        else:
            logger.error("[CONNECT] %s refused    (rc=%d: %s)", self.client_id, rc, reason)

    def _on_disconnect(
        self,
        client: mqtt.Client,
        userdata: Any,
        rc: int,
    ) -> None:
        self._connected = False
        if rc == 0:
            logger.info("[DISCONNECT] %s disconnected cleanly.", self.client_id)
        else:
            logger.warning(
                "[DISCONNECT] %s lost connection (rc=%d). Paho will retry.",
                self.client_id, rc,
            )
        self.on_disconnected(rc)

    def _on_message(
        self,
        client: mqtt.Client,
        userdata: Any,
        msg: mqtt.MQTTMessage,
    ) -> None:
        logger.debug("[MSG] <- topic='%s'  qos=%d  retain=%s", msg.topic, msg.qos, msg.retain)
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Raw binary payload (e.g. serialised tensor bytes)
            payload = msg.payload

        self.on_message(msg.topic, payload, msg)

    def _on_subscribe(
        self,
        client: mqtt.Client,
        userdata: Any,
        mid: int,
        granted_qos: list[int],
    ) -> None:
        logger.debug("[SUBSCRIBE] mid=%d  granted_qos=%s", mid, granted_qos)

    def _on_publish(
        self,
        client: mqtt.Client,
        userdata: Any,
        mid: int,
    ) -> None:
        logger.debug("[PUBLISH] mid=%d delivered", mid)

    # ------------------------------------------------------------------
    # Subscription management
    # ------------------------------------------------------------------
    def _subscribe_all(self) -> None:
        """Subscribe to every topic returned by topics_to_subscribe()."""
        topics = self.topics_to_subscribe()
        if not topics:
            return
        sub_list = [(t, config.TOPIC_QOS.get(t, config.QOS_AT_LEAST_ONCE)) for t in topics]
        self._mqtt.subscribe(sub_list)
        for topic, qos in sub_list:
            logger.info("[SUBSCRIBE] <- '%s'  qos=%d", topic, qos)

    # ------------------------------------------------------------------
    # Publish helpers
    # ------------------------------------------------------------------
    def publish(
        self,
        topic: str,
        payload: dict | bytes | str,
        qos: int = config.QOS_AT_LEAST_ONCE,
        retain: bool = False,
    ) -> mqtt.MQTTMessageInfo:
        """Serialise *payload* to JSON (if dict) and publish."""
        if isinstance(payload, dict):
            raw = json.dumps(payload).encode("utf-8")
        elif isinstance(payload, str):
            raw = payload.encode("utf-8")
        else:
            raw = payload   # already bytes

        info = self._mqtt.publish(topic, raw, qos=qos, retain=retain)
        logger.debug("[PUBLISH] -> topic='%s'  qos=%d  bytes=%d", topic, qos, len(raw))
        return info

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------
    def connect(self) -> None:
        """
        Connect to the broker and start the MQTT network loop.

        Uses loop_start() so that network I/O runs in a background thread,
        letting the main thread handle FL training / aggregation logic.
        """
        logger.info(
            "[CONNECT] %s -> %s:%d  (keepalive=%ds)",
            self.client_id, self.broker_host, self.broker_port, self.keepalive,
        )
        self._mqtt.connect(
            host=self.broker_host,
            port=self.broker_port,
            keepalive=self.keepalive,
        )
        self._mqtt.loop_start()

    def disconnect(self) -> None:
        """
        Gracefully disconnect.

        Publishes a clean departure to TOPIC_LEAVE BEFORE the MQTT session ends,
        so the broker suppresses the LWT message.
        """
        leave_payload = {
            "client_id": self.client_id,
            "reason":    "graceful_disconnect",
            "timestamp": time.time(),
        }
        publish_info = self.publish(
            config.TOPIC_LEAVE, leave_payload, qos=config.QOS_AT_LEAST_ONCE
        )
        publish_info.wait_for_publish(timeout=2.0)
        if not publish_info.is_published():
            logger.warning("[LEAVE] Departure publish did not complete before disconnect")
        self._mqtt.disconnect()
        self._mqtt.loop_stop()
        logger.info("[DISCONNECT] %s disconnected gracefully.", self.client_id)

    def wait_for_connection(self, timeout: float = 30.0) -> bool:
        """Block until connected or *timeout* seconds elapses."""
        deadline = time.time() + timeout
        while not self._connected and time.time() < deadline:
            time.sleep(0.1)
        return self._connected

    def run_forever(self) -> None:
        """Connect and block until KeyboardInterrupt / SIGTERM."""
        previous_sigterm_handler = signal.signal(signal.SIGTERM, self._handle_sigterm)
        try:
            self.connect()
            if not self.wait_for_connection():
                raise RuntimeError(
                    f"Could not connect to {self.broker_host}:{self.broker_port}"
                )
            self.main_loop()
        except KeyboardInterrupt:
            logger.info("Shutting down %s ...", self.client_id)
        finally:
            if self._connected:
                self.disconnect()
            signal.signal(signal.SIGTERM, previous_sigterm_handler)

    @staticmethod
    def _handle_sigterm(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    # ------------------------------------------------------------------
    # Abstract interface – subclasses implement these
    # ------------------------------------------------------------------
    @abstractmethod
    def topics_to_subscribe(self) -> list[str]:
        """Return the list of MQTT topics this node subscribes to."""

    @abstractmethod
    def on_message(self, topic: str, payload: Any, msg: mqtt.MQTTMessage) -> None:
        """Called for every inbound message after JSON-decoding."""

    def on_connected(self) -> None:
        """Called once the broker ACKs the connection. Override as needed."""

    def on_disconnected(self, rc: int) -> None:
        """Called on disconnect. Override to add cleanup logic."""

    def main_loop(self) -> None:
        """
        Override to implement a blocking main loop (e.g. training rounds).

        Default: idle sleep, all work delegated to message callbacks.
        """
        logger.info("%s entering idle loop (all work is callback-driven).", self.client_id)
        while True:
            time.sleep(1)
