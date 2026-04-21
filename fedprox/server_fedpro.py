import flwr as fl
import numpy as np
from centralized import create_medical_cnn
from typing import List, Tuple

# Create global model
global_model = create_medical_cnn()

# Metrics storage
global_weight_norms = []
global_weight_deltas = []
global_accuracies = []   # ✅ NEW


class CustomFedProx(fl.server.strategy.FedAvg):
    """
    FedProx Server:
    Aggregation remains FedAvg-style weighted averaging.
    Proximal regularization happens on the CLIENT side.
    """

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ):
        # Standard FedAvg aggregation
        aggregated = super().aggregate_fit(server_round, results, failures)

        if aggregated is None:
            print("No successful client updates this round.")
            return None

        parameters, metrics = aggregated

        # Convert parameters to numpy arrays
        weights = fl.common.parameters_to_ndarrays(parameters)

        # Update global model
        global_model.set_weights(weights)

        # ----- Weight norm -----
        flat = np.concatenate([w.flatten() for w in weights])
        norm = np.linalg.norm(flat)

        # ----- Delta norm -----
        if len(global_weight_norms) > 0:
            delta = abs(norm - global_weight_norms[-1])
        else:
            delta = 0.0

        global_weight_norms.append(norm)
        global_weight_deltas.append(delta)

        # ----- Global Accuracy (NEW) -----
        client_metrics_list = []

        for client_proxy, fit_res in results:
            if fit_res.metrics:
                client_metrics_list.append({
                    "num_samples": fit_res.num_examples,
                    "accuracy": fit_res.metrics.get("accuracy", 0.0)
                })

        total_samples = sum(m["num_samples"] for m in client_metrics_list)

        if total_samples > 0:
            global_acc = sum(
                m["accuracy"] * m["num_samples"] for m in client_metrics_list
            ) / total_samples
        else:
            global_acc = 0.0

        global_accuracies.append(global_acc)

        # ----- Logging -----
        print(
            f"[SERVER - FedProx] Round {server_round} | "
            f"Weight norm: {norm:.2f} | "
            f"Δ norm: {delta:.2f} | "
            f"Global Acc: {global_acc:.4f}"
        )

        return parameters, metrics


def fit_config(server_round):
    return {"server_round": server_round}


strategy = CustomFedProx(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=3,
    min_evaluate_clients=3,
    min_available_clients=3,
    on_fit_config_fn=fit_config,
)

# Start server
fl.server.start_server(
    server_address="localhost:8080",
    config=fl.server.ServerConfig(num_rounds=25),
    strategy=strategy,
)

# Save metrics
np.save("fedprox_global_weight_norms.npy", global_weight_norms)
np.save("fedprox_global_weight_deltas.npy", global_weight_deltas)
np.save("fedprox_global_accuracies.npy", global_accuracies)  # ✅ NEW