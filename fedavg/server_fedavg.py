import flwr as fl
import numpy as np
from centralized import create_medical_cnn
from typing import List, Tuple

global_model = create_medical_cnn()

global_weight_norms = []
global_weight_deltas = []
global_accuracies = []   # ✅ NEW

class CustomFedAvg(fl.server.strategy.FedAvg):

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ):
        aggregated = super().aggregate_fit(server_round, results, failures)

        if aggregated is None:
            return None

        parameters, metrics = aggregated

        weights = fl.common.parameters_to_ndarrays(parameters)
        global_model.set_weights(weights)

        # ----- Norm -----
        flat = np.concatenate([w.flatten() for w in weights])
        norm = np.linalg.norm(flat)

        if len(global_weight_norms) > 0:
            delta = abs(norm - global_weight_norms[-1])
        else:
            delta = 0.0

        global_weight_norms.append(norm)
        global_weight_deltas.append(delta)

        # ----- Global Accuracy -----
        total_samples = 0
        weighted_acc = 0.0

        for _, fit_res in results:
            acc = fit_res.metrics.get("accuracy", 0.0)
            n = fit_res.num_examples

            weighted_acc += acc * n
            total_samples += n

        global_acc = weighted_acc / total_samples if total_samples > 0 else 0.0
        global_accuracies.append(global_acc)

        print(
            f"[SERVER - FedAvg] Round {server_round} | "
            f"Norm: {norm:.2f} | Δ: {delta:.2f} | "
            f"Global Acc: {global_acc:.4f}"
        )

        return parameters, metrics


def fit_config(server_round):
    return {"server_round": server_round}


strategy = CustomFedAvg(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=3,
    min_evaluate_clients=3,
    min_available_clients=3,
    on_fit_config_fn=fit_config,
)

fl.server.start_server(
    server_address="localhost:8080",
    config=fl.server.ServerConfig(num_rounds=25),
    strategy=strategy,
)

np.save("fedavg_global_weight_norms.npy", global_weight_norms)
np.save("fedavg_global_weight_deltas.npy", global_weight_deltas)
np.save("fedavg_global_accuracies.npy", global_accuracies)