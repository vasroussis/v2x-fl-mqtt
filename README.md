# Collaborative Traffic Sign Recognition over MQTT

A Docker Compose prototype for **Collaborative Traffic Sign Recognition under
Dynamic Node Churn**. Connected vehicles train locally on CPU-only GTSRB
partitions and send model updates to an RSU / regional edge server for weighted
Federated Averaging (FedAvg). EMQX routes MQTT messages and publishes Last Will
and Testament (LWT) messages; it does not aggregate models.

## Architecture

```text
                      Docker Compose network
                  ┌──────────────────────────┐
                  │                          │
                  │ requirements / weights  │
            ┌─────▼────────┐           ┌─────┴──────┐
            │ emqx-broker  │◄─────────►│ rsu-server │
            │ MQTT gateway│ joins /    │ weighted   │
            └─────▲────────┘ updates    │ FedAvg     │
                  │                     └────────────┘
          ┌───────┼────────┐
      ┌───┴────┐ ┌┴────────┐ ┌┴────────┐
      │vehicle-1│ │vehicle-2│ │vehicle-3│
      │ shard 0 │ │ shard 1 │ │ shard 2 │
      └─────────┘ └─────────┘ └─────────┘
```

Compose starts the broker, RSU, three vehicles, and a one-shot GTSRB
initializer. The initializer downloads the train and test splits once into the
shared host `./data` directory. It fetches missing test labels and repairs an
incomplete train or test image extraction. Vehicles mount that directory
read-only and use deterministic, non-overlapping shards of the training split.

## System Characteristics

### Roles and coordination

The design uses centralized round coordination with decentralized local
training. The RSU maintains the active-vehicle registry, selects the
participants for each round, broadcasts the current model, and performs
weighted FedAvg. EMQX is only the MQTT transport gateway: it routes messages
and publishes configured LWT messages, but it does not select participants or
aggregate model updates.

Rounds are synchronous with respect to their selected cohort. The RSU snapshots
the active vehicles when a round starts; vehicles that join during that round
are eligible for the next one. A round starts when at least
`MIN_CLIENTS_FOR_ROUND` valid vehicles are registered.

### Communication and participation

Control messages and update metadata are JSON over MQTT. Serialized model
weights are sent as binary payloads on round- and vehicle-specific topics.
Topics use QoS 1, and the requirements document is retained so a newly
connected vehicle can receive the current task configuration. Raw images and
labels are not transmitted.

Vehicles may leave gracefully or disappear unexpectedly. A graceful shutdown
publishes a leave event; an unexpected connection loss causes EMQX to publish
the vehicle's LWT. The RSU removes a departing vehicle from the current round:
it can aggregate once enough remaining participants have submitted updates, or
cancel the round if the minimum cannot be met. At the round deadline, complete
updates are aggregated only if at least the minimum number of vehicles have
responded; otherwise the round is discarded.

### Data, compute, and evaluation

Each configured vehicle trains on a deterministic, disjoint shard of the GTSRB
training split. This is a simulation of per-vehicle data ownership, not strict
data isolation: all containers can access the same host dataset directory, and
the shard assignment is performed in client code. Training runs on CPU in the
provided image; each vehicle is limited to 0.5 CPU by default and one PyTorch
thread. The RSU evaluates the global model on the GTSRB test split after
aggregation and logs accuracy asynchronously.

### Prototype boundaries

Compose defines three vehicle services; churn experiments stop, restart, or
kill these configured vehicles rather than automatically discovering or
creating arbitrary vehicles. The active registry, round state, and global model
are held in RSU memory and are not checkpointed. The shared dataset mount is
for convenience in this local prototype and does not provide production-grade
privacy or storage isolation. MQTT authentication and TLS are not configured.

## Quick Start

Requirements: Docker Desktop with the Linux container engine and internet access
on the first run to download the container dependencies and GTSRB.

```powershell
docker compose up --build
```

The initial image build and GTSRB download may take several minutes. Inspect
service status and structured logs with:

```powershell
docker compose ps
docker compose logs -f rsu-server vehicle-1 vehicle-2 vehicle-3
```

If GTSRB initialization reports an incomplete dataset, stop FL services, remove
only the cached GTSRB directory, and initialize it again:

```powershell
docker compose stop rsu-server vehicle-1 vehicle-2 vehicle-3
Remove-Item -LiteralPath .\data\gtsrb -Recurse -Force
docker compose run --rm gtsrb-init
docker compose up -d --force-recreate rsu-server vehicle-1 vehicle-2 vehicle-3
```

The initializer verifies all 43 training classes and 26,640 training images
before the FL services start. Removing the dataset directory deletes its local
archives and extracted images; initialization downloads them again as needed.
Restarting the RSU also resets the in-memory global model.

Open the EMQX dashboard at <http://localhost:18083>. Dashboard credentials are
configured in `.env`.

## Churn Experiments

- **Baseline:** Start all services and observe repeated federated rounds.
- **Graceful leave and rejoin:** Stop a vehicle, then start it again:

  ```powershell
  docker compose stop vehicle-3
  docker compose up -d vehicle-3
  ```

  The vehicle publishes `fl/leave` on SIGTERM and registers again after
  reconnecting.
- **Tunnel drop:** Abruptly kill a vehicle container:

  ```powershell
  docker kill vehicle-3
  ```

  EMQX publishes its configured LWT on `fl/leave`. The RSU removes the vehicle
  from the active round and either proceeds with remaining participants or
  cancels the round if fewer than the required minimum remain. Restart it with
  `docker compose up -d vehicle-3`.

## Dataset and Model

GTSRB images are resized to `32 x 32` RGB and normalized to `[-1, 1]`. The
lightweight `SimpleCNN` takes `[3, 32, 32]` input and predicts 43 traffic sign
classes. The same shared `./data` mount is used by the vehicles for training
and by the RSU for test-set accuracy evaluation.

The training split is deterministically shuffled and divided into
`TOTAL_CLIENTS` disjoint shards using `PARTITION_SEED`. Each vehicle reports its
`samples_count` when joining. The RSU rejects registrations below
`MIN_LOCAL_SAMPLES`. Images and labels remain in the shared data directory;
only model weights and training metadata are sent over MQTT. Training applies
random affine and color augmentation plus SGD weight decay to improve
generalization; evaluation uses the unaugmented test images. Each vehicle
caches its resized shard in RAM at startup and applies augmentation on demand.

## MQTT Topics and Payloads

| Topic | Publisher | Subscriber | Content |
|---|---|---|---|
| `fl/requirements` | RSU | Vehicles | Retained JSON task and training metadata |
| `fl/join` | Vehicles | RSU | `client_id`, `samples_count`, `status`, partition metadata |
| `fl/leave` | Vehicles / EMQX LWT | RSU | Graceful or unexpected departure |
| `fl/global-weights/<round_id>` | RSU | Vehicles | Serialized global model weights |
| `fl/updates/<round_id>/weights/<client_id>` | Vehicle | RSU | Serialized local model weights |
| `fl/updates/<round_id>/meta/<client_id>` | Vehicle | RSU | Sample count, loss, accuracy, and IDs |

The retained `fl/requirements` JSON includes task ID
`traffic_sign_recognition_v1`, `input_shape: [3, 32, 32]`, `num_classes: 43`,
`min_local_samples`, `local_epochs`, and `round_timeout_sec`.

## Round Lifecycle

1. The RSU publishes retained requirements. A vehicle prepares its local
   partition and joins with its local sample count.
2. When at least `MIN_CLIENTS_FOR_ROUND` valid vehicles are active, the RSU
   broadcasts global weights with a unique round ID.
3. Vehicles train locally for `LOCAL_EPOCHS` and publish weights plus metadata.
   Training runs on a worker thread so MQTT callbacks remain responsive.
4. The RSU computes sample-count-weighted FedAvg. After each completed round it
   logs the elapsed time and asynchronously evaluates the global model on the
   GTSRB test split.
5. A graceful leave or LWT removes that vehicle from both the active set and
   current round. If the remaining round participants cannot meet the minimum,
   the round is cancelled instead of waiting for the departed vehicle.

If `round_timeout_sec` elapses, the RSU aggregates complete updates if the
minimum number of vehicles has responded; otherwise it discards the round and
waits for sufficient participation.

## Configuration and Logs

Configuration is centralized in `config.py` and may be overridden by
environment variables in `.env`.

| Setting | Default | Purpose |
|---|---:|---|
| `TOTAL_CLIENTS` | `3` | Number of configured dataset partitions |
| `MIN_CLIENTS_FOR_ROUND` | `2` | Minimum participants required to start or aggregate |
| `MIN_LOCAL_SAMPLES` | `100` | Minimum vehicle shard size accepted at join |
| `ROUND_TIMEOUT_SEC` | `900` | Maximum wait for a round |
| `LOCAL_EPOCHS` | `2` | Local training passes per round |
| `BATCH_SIZE` | `64` | Training and evaluation batch size |
| `LEARNING_RATE` | `0.01` | SGD learning rate |
| `MOMENTUM` | `0.9` | SGD momentum |
| `WEIGHT_DECAY` | `0.0001` | SGD L2 regularization |
| `PARTITION_SEED` | `42` | Reproducible dataset partition seed |

Logs include timestamps, vehicle join/leave/LWT events, active vehicle IDs,
round numbers, completion duration, global loss, and global accuracy. FL
containers are not CPU-quota-limited by default; their PyTorch/OpenMP thread
count is controlled by `TORCH_NUM_THREADS`.

## Local Prototype Security

This Compose setup is for local development. Do not expose the broker or
dashboard publicly with development credentials. TLS and MQTT authentication
are not configured for the FL nodes.
