# Dynamic Pub/Sub Federated Learning Middleware

A local Docker Compose prototype for federated learning with MQTT. One EMQX
broker connects a central aggregation server to three training clients. Clients
train a CNN on local MNIST partitions and send model updates—not image data—to
the server for weighted Federated Averaging (FedAvg).

## Architecture

```text
                       Docker Compose network
                   ┌──────────────────────────┐
                   │                          │
                   │   requirements/model     │
             ┌─────▼─────┐              ┌─────┴────┐
             │  EMQX     │◄────────────►│ FL server│
             │  broker  │ updates/join  │  FedAvg  │
             └─────▲─────┘              └──────────┘
                   │
             ┌─────┴─────────────────────┐
             │             │              │
        ┌────▼────┐  ┌─────▼───┐    ┌─────▼───┐
        │ Client 1│  │ Client 2│    │ Client 3│
        │ shard 0 │  │ shard 1 │    │ shard 2 │
        └─────────┘  └─────────┘    └─────────┘
```

Compose starts EMQX, the FL server, three FL clients, and a one-shot MNIST
initializer. The server builds the shared `fl-mqtt-edge:latest` image from the
root `Dockerfile`; the other FL services reuse it.

## Project Layout

```text
.
├── docker-compose.yml       # Broker, server, clients, and dataset initializer
├── Dockerfile               # Shared CPU-only FL image
├── .dockerignore
├── .env                     # Runtime configuration
├── config.py                # Central Python configuration
├── data/                    # Host dataset directory, populated on first run
├── shared/
│   └── mqtt_client.py       # Shared MQTT transport
├── client/
│   ├── fl_client.py         # Client model, partitioning, training, updates
│   ├── prepare_data.py      # Downloads MNIST train and test splits
│   └── requirements.txt
└── server/
    ├── fl_server.py         # Global model and FedAvg aggregation
    └── requirements.txt
```

The source, shared MQTT helper, central config, and dataset are mounted into
the relevant containers. Client CPU and PyTorch thread limits are configurable
in `.env`.

## Requirements and Quick Start

- Docker Desktop with the Linux container engine running.
- Internet access on the first run to download the image dependencies and MNIST.

From the project directory, start the system:

```powershell
docker compose up --build
```

The first build installs the CPU-only PyTorch dependencies and can take several
minutes. `dataset_init` downloads MNIST into the host `./data` folder; clients
wait for that initializer to finish before starting. Later runs reuse the
downloaded dataset.

To inspect service status or follow logs from another terminal:

```powershell
docker compose ps
docker compose logs -f fl_server fl_client_1 fl_client_2 fl_client_3
```

Open the EMQX dashboard at <http://localhost:18083>. Its development
credentials are configured by `EMQX_DASHBOARD_USER` and
`EMQX_DASHBOARD_PASSWORD` in `.env`.

Press **Ctrl+C** in the `docker compose up` terminal to stop the services.
Federated rounds continue automatically while the services are running.

## MNIST Data and Partitions

`client/prepare_data.py` downloads both MNIST splits:

- **Training split:** 60,000 labeled images. This is the only split currently
  used for client training.
- **Test split:** 10,000 labeled images. It is downloaded but is not currently
  used for model evaluation.
- **Validation split:** The project does not currently create one.

All clients mount the same host `./data` folder read-only. Each client
deterministically selects a different, non-overlapping 20,000-example subset
of the 60,000 training examples using its `DATA_PARTITION_ID` and the shared
`PARTITION_SEED`. This is a federated-learning simulation: the code uses
different client subsets, but the dataset files are physically present in a
shared host folder and are not isolated per client.

The MNIST images and labels are not published over MQTT. The clients read
their local subsets from the mounted dataset and transmit model parameters
and training metadata.

## MQTT Topics and Message Flow

| Topic | Publisher | Subscriber | Content |
|---|---|---|---|
| `fl/system/requirements` | Server | Clients | Retained training configuration |
| `fl/clients/join` | Clients | Server | Client ID, partition ID, and device |
| `fl/clients/leave` | Clients / EMQX LWT | Server | Graceful or unexpected departure |
| `fl/model/global_parameters/<round_id>` | Server | Clients | Serialized global model weights |
| `fl/clients/updates/<round_id>/weights/<client_id>` | Client | Server | Serialized local model weights |
| `fl/clients/updates/<round_id>/meta/<client_id>` | Client | Server | Sample count, loss, accuracy, and IDs |

A round proceeds as follows:

1. The server publishes retained training requirements. A client initializes
   its model and training partition, then registers with the server.
2. When at least `MIN_CLIENTS_FOR_ROUND` clients have joined, the server sends
   the current global weights with a unique round ID.
3. Each client loads those weights and trains locally for `LOCAL_EPOCHS`.
   Training runs on a worker thread so MQTT callbacks can keep processing
   messages.
4. Each client publishes its weights and metadata on topics containing both
   the round ID and client ID. The server ignores stale or unexpected updates.
5. The server applies sample-count-weighted FedAvg and starts the next round.

The round-specific topics keep updates from different clients and rounds from
being confused. A round timeout defaults to 900 seconds. If it expires, the
server aggregates only complete updates when at least the configured minimum
number of clients have responded; otherwise it discards that round.

## Federated Averaging

The server weights each client's model by the number of local training samples
represented by its update:

$$w_{\mathrm{global}} = \sum_{i=1}^{K} \frac{n_i}{N} w_i,
\qquad N = \sum_{i=1}^{K} n_i$$

Here, $K$ is the number of updates included in the round, $w_i$ is client
$i$'s locally trained model, and $n_i$ is that client's sample count.

## CPU and Training Configuration

The shared image uses CPU-only PyTorch. By default, each client is limited to
one CPU core's half (`CLIENT_CPU_LIMIT=0.5`) and one PyTorch intra-op thread
(`TORCH_NUM_THREADS=1`). Across three clients, the Compose CPU limit totals at
most 1.5 cores. Adjust these values in `.env`; tighter limits reduce CPU use
but can make rounds take longer.

Other useful `.env` settings include:

| Setting | Default | Purpose |
|---|---:|---|
| `TOTAL_CLIENTS` | `3` | Number of configured clients |
| `MIN_CLIENTS_FOR_ROUND` | `2` | Minimum joined clients needed to start a round |
| `AGGREGATION_TIMEOUT_S` | `900` | Maximum wait for a round's client updates |
| `LOCAL_EPOCHS` | `3` | Local passes over each client's partition |
| `BATCH_SIZE` | `32` | Client training batch size |
| `LEARNING_RATE` | `0.01` | SGD learning rate |
| `MOMENTUM` | `0.9` | SGD momentum |
| `PARTITION_SEED` | `42` | Seed used to create reproducible partitions |

With `MIN_CLIENTS_FOR_ROUND=2`, a round may start with two clients if the third
has not joined yet. Set it to `3` if a round must wait for all three clients.

## MQTT Broker Security

The Compose setup is intended for local development. Do not expose the broker
or dashboard publicly with development credentials. EMQX 5.7 reports
`EMQX_AUTHENTICATION__ENABLE` as an unknown environment variable; it is not a
supported way to turn MQTT authentication on or off. Configure an MQTT
authenticator using EMQX 5.7's supported Dashboard or configuration workflow
before deploying beyond a local prototype. The development Erlang cookie
warning should also be addressed before using EMQX in a cluster or production.

TLS and authentication are not configured for the FL clients in this
prototype.

## LWT (Last Will and Testament)

Each MQTT client registers a Last Will on `fl/clients/leave`. If it loses its
connection unexpectedly, EMQX publishes the will so the server can remove the
client from the active set. On a graceful shutdown, the client publishes a
departure message before disconnecting.

## Possible Extensions

- Use the downloaded MNIST test split to report model accuracy after each
  round.
- Add a validation split for development-time model selection.
- Replace the `SimpleCNN` model in both client and server.
- Store client datasets separately if strict data isolation is required.
- Implement and test EMQX authentication and TLS for non-local deployments.
- Replace the IID partitioner with a non-IID split for heterogeneous data.
