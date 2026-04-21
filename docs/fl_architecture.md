# Federated Learning: Adaptive Server–Client Architecture

## Overview

This system implements **adaptive federated learning** using the Flower framework.  
Unlike the previous architecture that used only **FedAvg**, this system dynamically switches between:

- **FedAvg**
- **FedProx**

The switching decision is made by an **AI Orchestrator Agent** based on training metrics from the server and clients.

The system consists of:

- **1 Federated Server**
- **3 Federated Clients**
- **AI Orchestrator Service**

---

# Server (server_adaptive.py)

## Role

The server coordinates the federated learning process by:

- Aggregating client model updates
- Monitoring training metrics
- Sending metrics to an AI agent
- Routing the next round to either **FedAvg or FedProx**

---

## Adaptive Strategy

The server extends Flower's FedAvg strategy:

```python
class CustomAdaptiveStrategy(fl.server.strategy.FedAvg)
```

Each round the server:

1. Aggregates client weights
2. Updates the global model
3. Computes training statistics
4. Sends metrics to the AI orchestrator
5. Receives the next algorithm decision

---

## Metrics Computed

The server tracks:

- **Global weight norm**
- **Change in weight norm (Δ norm)**
- **Client weight norms**
- **Client accuracies**
- **Global accuracy (weighted average)**

Example log:

```
[SERVER] Round 4 | Weight norm: 41.92 | Δ norm: 0.23
```

Global accuracy is computed as:

```
global_accuracy =
Σ(client_accuracy × samples) / total_samples
```

---

## AI Orchestrator Decision

At the end of each round the server sends metrics to the orchestrator:

```
POST http://localhost:8000/decide
```

Example payload:

```
{
  round,
  global_weight_norm,
  delta_norm,
  global_accuracy,
  client_metrics,
  current_algorithm
}
```

The orchestrator returns:

```
"fed avg"
or
"fed prox"
```

---

## Algorithm Routing

Based on the AI decision:

### FedAvg

```
current_algorithm = "fedavg"
mu = 0
```

### FedProx

```
current_algorithm = "fedprox"
mu = 0.07
```

This configuration is sent to clients before the next round.

---

## Fit Configuration Sent to Clients

Before each round the server sends:

```
{
  server_round
  algorithm
  mu
}
```

- **algorithm** → training mode (FedAvg or FedProx)  
- **mu** → proximal coefficient for FedProx

---

## Server Configuration

```
num_rounds = 10
clients = 3
fraction_fit = 1.0
```

All clients participate in every round.

---

# Client (client_adaptive.py)

Each client follows the same architecture but uses its **own local dataset**.

---

## Local Setup

Clients load:

```
clientX_images.npy
clientX_labels.npy
```

Training configuration:

```
EPOCHS = 1
BATCH_SIZE = 8
```

Model:

```
create_medical_cnn()
```

---

## Persistent Optimizers

Two optimizers are maintained across rounds:

```
optimizer_fedavg
optimizer_prox
```

The optimizers are **not recreated each round** so that Adam momentum is preserved.

---

## Adaptive Training Logic

During training the client reads the server configuration:

```
algorithm
mu
```

### FedAvg Mode

Standard local training:

```
loss = cross_entropy
```

Gradients are applied using Adam.

---

### FedProx Mode

FedProx adds a proximal regularization term:

```
loss = cross_entropy + (μ / 2) || w − w_global ||²
```

This penalizes large deviations from the global model and stabilizes training under non-IID data.

---

## Client Metrics Sent to Server

After training each client returns:

```
{
  weight_norm
  client_id
  accuracy
}
```

These metrics allow the server and AI orchestrator to analyze training behavior.

---

## Client Workflow

For each federated round:

1. Receive global model weights  
2. Receive algorithm configuration  
3. Train locally (FedAvg or FedProx)  
4. Compute local metrics  
5. Send updated weights and metrics to the server  

---

# Key Idea

Instead of using a fixed optimization algorithm, the system **dynamically selects the best federated training strategy using an AI agent**.  
This allows the system to respond to training instability, client drift, or convergence issues during runtime.