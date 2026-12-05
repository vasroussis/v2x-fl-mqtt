# Federated Traffic Sign Recognition over MQTT

This repository contains an executable prototype for studying federated
learning in a small, dynamic vehicular network. Three simulated vehicles
train local models on separate GTSRB data shards. A roadside unit (RSU)
coordinates training rounds, aggregates the updates with Federated Averaging
(FedAvg), and evaluates the resulting global model. EMQX provides MQTT
messaging; it does not perform training or aggregation.

The project demonstrates the end-to-end workflow and vehicle churn behavior.
It is a local research prototype, not a production deployment or a guarantee
of privacy: all containers can access the shared host dataset directory.

## At a Glance

- **Dataset:** German Traffic Sign Recognition Benchmark (GTSRB), with 43
  classes, 26,640 training images, and 12,630 test images.
- **Participants:** Three simulated vehicles, each assigned a deterministic,
  disjoint shard of 8,880 training images.
- **Coordinator:** One RSU that selects participants, distributes global
  weights, aggregates local updates, and evaluates the global model.
- **Transport:** EMQX broker carrying control messages and model updates over
  MQTT.
- **Learning method:** Synchronous FedAvg with a lightweight CNN.
- **Churn experiments:** Gracefully stop, restart, or abruptly kill a vehicle
  and observe how the RSU handles departures and incomplete rounds.

## Architecture

```mermaid
flowchart LR
    Data["Shared GTSRB data<br/>training split + test split"]

    subgraph Vehicles["Vehicle clients"]
        V1["vehicle-1<br/>shard 0"]
        V2["vehicle-2<br/>shard 1"]
        V3["vehicle-3<br/>shard 2"]
    end

    Broker["EMQX broker<br/>MQTT transport"]
    RSU["RSU server<br/>round coordination · FedAvg · evaluation"]

    Data -->|"local training shard"| V1
    Data -->|"local training shard"| V2
    Data -->|"local training shard"| V3
    Data -->|"test split"| RSU

    V1 -->|"join · local update"| Broker
    V2 -->|"join · local update"| Broker
    V3 -->|"join · local update"| Broker
    Broker -->|"routes client messages"| RSU
    RSU -->|"requirements · global weights"| Broker
    Broker -->|"routes global messages"| V1
    Broker -->|"routes global messages"| V2
    Broker -->|"routes global messages"| V3
```

Compose starts the broker, RSU, three vehicles, and a one-shot GTSRB
initializer. The initializer downloads the train and test splits once into the
shared host `./data` directory. It fetches missing test labels and repairs an
incomplete train or test image extraction. After full validation, it stores a
small validation cache in `./data/gtsrb`; subsequent starts skip the per-image
scan when the source archives, labels, and extraction directories are
unchanged. A full check reports progress while it scans. To force a full check
after manually changing data or suspecting corruption, stop the FL services and
run:

```powershell
docker compose run --rm --no-deps gtsrb-init python prepare_data.py --force-verify
```

Vehicles mount the dataset read-only and use deterministic, non-overlapping
shards of the training split.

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
provided image. There is no per-container CPU quota by default; PyTorch,
OpenMP, and MKL thread counts are configurable. The RSU evaluates the global
model asynchronously on the unaugmented GTSRB test split.

### Prototype boundaries

Compose defines three vehicle services; churn experiments stop, restart, or
kill these configured vehicles rather than automatically discovering or
creating arbitrary vehicles. The active registry, round state, and global model
are held in RSU memory and are not checkpointed. The shared dataset mount is
for convenience in this local prototype and does not provide production-grade
privacy or storage isolation. MQTT authentication and TLS are not configured.

## Quick Start

Requirements: Docker Desktop with the Linux container engine and internet access
on the first run to download the container dependencies and GTSRB. Run these
commands from the repository root:

```powershell
docker compose up --build
```

The first dataset validation checks every extracted image and may take several
minutes on a Windows bind mount; it reports progress. After successful
validation, a cache in `data/gtsrb` lets later initializations skip that
per-image scan when the dataset metadata is unchanged. The RSU and vehicles
start after the one-shot initializer completes.

In another PowerShell terminal, check service status and follow logs:

```powershell
docker compose ps
docker compose logs -f rsu-server vehicle-1 vehicle-2 vehicle-3
```

For a smoke test, confirm that the broker is healthy, all three vehicles and
the RSU are `Up`, the RSU logs client updates and FedAvg aggregation, and
numeric global loss and accuracy are eventually reported. To follow only
evaluated metrics from the current container's available logs:

```powershell
docker compose logs -f rsu-server |
  Select-String 'global_loss=\d+(\.\d+)?\s+global_accuracy=\d+(\.\d+)?'
```

Press `Ctrl+C` to stop following logs; this does not stop the containers.

If GTSRB initialization reports an incomplete dataset, stop FL services, remove
only the cached GTSRB directory, and initialize it again:

```powershell
docker compose stop rsu-server vehicle-1 vehicle-2 vehicle-3
Remove-Item -LiteralPath .\data\gtsrb -Recurse -Force
docker compose run --rm --no-deps gtsrb-init
docker compose up -d --force-recreate rsu-server vehicle-1 vehicle-2 vehicle-3
```

For a full integrity check without deleting the dataset, stop the FL services
and run:

```powershell
docker compose run --rm --no-deps gtsrb-init python prepare_data.py --force-verify
```

The initializer repairs incomplete extractions when possible. Removing
`data/gtsrb` deletes its local archives and extracted images; initialization
downloads them again as needed. Restarting the RSU resets the in-memory global
model because model checkpoints are not persisted.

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

Let Cₜ be the clients selected for round t, and let nᵢ be the number of local
training examples held by client i. The RSU weights each submitted model by
its client's sample count:

<p align="center">
  <strong>
    w<sub>global</sub><sup>(t+1)</sup>
    = ∑<sub>i ∈ Cₜ</sub>
    ( n<sub>i</sub> / ∑<sub>j ∈ Cₜ</sub> n<sub>j</sub> )
    · w<sub>i</sub><sup>(t+1)</sup>
  </strong>
</p>

Evaluation runs on a background worker. To prevent a slow evaluator from
building an unbounded queue of model snapshots, the RSU skips a due evaluation
if another is still running. Skipped rounds are logged; the latest aggregated
round is evaluated on graceful RSU shutdown if it has not already been
evaluated.

## Example Run and Results

The following screenshots document one local run on **5 December 2026**. They
are operational evidence from that run, not benchmark guarantees. Accuracy
and timing can vary with hardware, software versions, and configuration.
This single run demonstrates system operation; it is not a statistically
controlled comparison. Stronger performance claims should use repeated runs
and suitable baselines.

The global metrics are calculated on the GTSRB test split, not on the clients'
training batches. In this example, global test accuracy increased from 35.00%
in round 1 to 92.34% in round 13:

| Round | Global test loss | Global test accuracy |
|---:|---:|---:|
| 1 | 2.1001 | 35.00% |
| 5 | 0.5141 | 84.27% |
| 10 | 0.3123 | 91.10% |
| 13 | 0.2769 | 92.34% |

![Global test loss and accuracy logged across training rounds](docs/images/global-evaluation.png)

*Figure 1. Global evaluation metrics from rounds 1–12. The round 13 result is
visible in Figure 2.*

![Round lifecycle showing model distribution, local training, client updates, aggregation, and round 13 evaluation](docs/images/round-lifecycle.png)

*Figure 2. Example round lifecycle. Three vehicles each contribute 8,880
examples; round 14 is shown in progress.*

![Docker Compose containers showing the RSU and three vehicles running and the broker healthy](docs/images/docker-containers.png)

*Figure 3. Service status during the example run.*

![Docker resource usage snapshot during local vehicle training](docs/images/resource-usage.png)

*Figure 4. Host-specific Docker CPU and memory snapshot during training; these
values are illustrative, not controlled performance measurements.*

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
| `BATCH_SIZE` | `64` | Local training batch size |
| `LEARNING_RATE` | `0.01` | SGD learning rate |
| `MOMENTUM` | `0.9` | SGD momentum |
| `WEIGHT_DECAY` | `0.0001` | SGD L2 regularization |
| `PARTITION_SEED` | `42` | Reproducible dataset partition seed |
| `EVAL_EVERY_N_ROUNDS` | `1` | Evaluate every Nth completed round; latest completed round is evaluated on graceful shutdown |
| `EVAL_BATCH_SIZE` | `256` | Batch size for cached test-set evaluation |

Logs include timestamps, vehicle join/leave/LWT events, active vehicle IDs,
round numbers, completion duration, global loss, and global accuracy. FL
containers are not CPU-quota-limited by default; their PyTorch/OpenMP thread
count is controlled by `TORCH_NUM_THREADS`. The RSU caches the preprocessed
test split in RAM at startup. If an evaluation is already running, a due
evaluation is skipped rather than queued, bounding evaluation model snapshots
to one in-flight copy; skipped rounds are marked in the RSU logs.

## Local Prototype Security

This Compose setup is for local development. Do not expose the broker or
dashboard publicly with development credentials. TLS and MQTT authentication
are not configured for the FL nodes.
