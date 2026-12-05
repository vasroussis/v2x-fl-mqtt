# =============================================================================
#  config.py  –  Centralized configuration for the FL Middleware
#
#  This file is the SINGLE SOURCE OF TRUTH for every setting in the system.
#  Values are read from environment variables (injected via .env / docker-compose),
#  with sensible defaults so the code also runs locally without Docker.
#
#  Mount path inside containers: /app/config.py
#  Import anywhere with:  import config
# =============================================================================

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# MQTT Broker
# ---------------------------------------------------------------------------
MQTT_BROKER_HOST: str = os.getenv("MQTT_BROKER_HOST", "localhost")
MQTT_BROKER_PORT: int = int(os.getenv("MQTT_BROKER_PORT", "1883"))
MQTT_BROKER_PORT_TLS: int = int(os.getenv("MQTT_BROKER_PORT_TLS", "8883"))
MQTT_BROKER_PORT_WS: int = int(os.getenv("MQTT_BROKER_PORT_WS", "8083"))
MQTT_KEEPALIVE: int = int(os.getenv("MQTT_KEEPALIVE", "60"))

# ---------------------------------------------------------------------------
# MQTT Topic Hierarchy  (edit here → propagates to all nodes automatically)
# ---------------------------------------------------------------------------
TOPIC_REQUIREMENTS:  str = os.getenv("TOPIC_REQUIREMENTS",  "fl/requirements")
TOPIC_JOIN:          str = os.getenv("TOPIC_JOIN",          "fl/join")
TOPIC_LEAVE:         str = os.getenv("TOPIC_LEAVE",         "fl/leave")
TOPIC_GLOBAL_PARAMS: str = os.getenv("TOPIC_GLOBAL_PARAMS", "fl/global-weights")
TOPIC_LOCAL_UPDATE:  str = os.getenv("TOPIC_LOCAL_UPDATE",  "fl/updates")

# ---------------------------------------------------------------------------
# QoS levels
# ---------------------------------------------------------------------------
QOS_AT_MOST_ONCE:  int = 0   # fire-and-forget   (heartbeats / metrics)
QOS_AT_LEAST_ONCE: int = 1   # reliable delivery (join / leave / params)
QOS_EXACTLY_ONCE:  int = 2   # guaranteed once   (critical control msgs)

# Default QoS per topic
TOPIC_QOS: dict[str, int] = {
    TOPIC_REQUIREMENTS:  QOS_AT_LEAST_ONCE,
    TOPIC_JOIN:          QOS_AT_LEAST_ONCE,
    TOPIC_LEAVE:         QOS_AT_LEAST_ONCE,
    TOPIC_GLOBAL_PARAMS: QOS_AT_LEAST_ONCE,
    TOPIC_LOCAL_UPDATE:  QOS_AT_LEAST_ONCE,
}

# ---------------------------------------------------------------------------
# Federated Learning – global settings
# ---------------------------------------------------------------------------
TOTAL_CLIENTS:          int   = int(os.getenv("TOTAL_CLIENTS",          "3"))
MIN_CLIENTS_FOR_ROUND:  int   = int(os.getenv("MIN_CLIENTS_FOR_ROUND",  "2"))
MIN_LOCAL_SAMPLES:      int   = int(os.getenv("MIN_LOCAL_SAMPLES",       "100"))
ROUND_TIMEOUT_SEC:      float = float(os.getenv(
    "ROUND_TIMEOUT_SEC", os.getenv("AGGREGATION_TIMEOUT_S", "900")
))
TASK_ID:                str   = os.getenv("TASK_ID", "traffic_sign_recognition_v1")
INPUT_SHAPE:            list[int] = [3, 32, 32]
NUM_CLASSES:            int   = int(os.getenv("NUM_CLASSES",             "43"))
DATASET:                str   = os.getenv("DATASET", "GTSRB")

# ---------------------------------------------------------------------------
# Federated Learning – client-side training
# ---------------------------------------------------------------------------
LOCAL_EPOCHS:      int = int(os.getenv("LOCAL_EPOCHS",      "2"))
BATCH_SIZE:        int = int(os.getenv("BATCH_SIZE",         "64"))
LEARNING_RATE:     float = float(os.getenv("LEARNING_RATE", "0.01"))
MOMENTUM:          float = float(os.getenv("MOMENTUM",       "0.9"))
WEIGHT_DECAY:      float = float(os.getenv("WEIGHT_DECAY",   "0.0001"))
TORCH_NUM_THREADS: int   = int(os.getenv("TORCH_NUM_THREADS", "1"))
EVAL_EVERY_N_ROUNDS: int = int(os.getenv("EVAL_EVERY_N_ROUNDS", "1"))
EVAL_BATCH_SIZE: int    = int(os.getenv("EVAL_BATCH_SIZE", "256"))

if EVAL_EVERY_N_ROUNDS < 1:
    raise ValueError("EVAL_EVERY_N_ROUNDS must be at least 1")
if EVAL_BATCH_SIZE < 1:
    raise ValueError("EVAL_BATCH_SIZE must be at least 1")

# ---------------------------------------------------------------------------
# Data partitioning
# ---------------------------------------------------------------------------
DATA_PARTITION_ID: int  = int(os.getenv("DATA_PARTITION_ID", "0"))
# Seed for the global shuffle that creates reproducible non-overlapping splits
PARTITION_SEED:    int  = int(os.getenv("PARTITION_SEED",    "42"))
