import flwr as fl
import numpy as np
from centralized import create_medical_cnn
from typing import List, Tuple, Dict, Optional
import requests
from log.shared_logger import log_entry, clear_log
import uvicorn 

# Clear log at start of server
clear_log()

# Create global model
global_model = create_medical_cnn()

# Metrics storage
global_weight_norms = []
global_weight_deltas = []

# Global state for orchestration
current_algorithm = "fedavg"
proximal_mu = 0.0


# ---------- GLOBAL STATE FOR API ----------
global_state = {
    "round": 0,
    "next_algorithm": "fedavg",
    "mu": 0.0,
    "global_weight_norm": 0.0,
    "delta_norm": 0.0,
    "weight_norm_history": [],
    "delta_norm_history": [],
    "client_metrics": []
}


from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import threading

api_app = FastAPI()

api_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@api_app.get("/metrics")
def get_metrics():
    weight_history = [
        {"round": i + 1, "norm": val}
        for i, val in enumerate(global_state["weight_norm_history"])
    ]

    delta_history = [
        {"round": i + 1, "delta": val}
        for i, val in enumerate(global_state["delta_norm_history"])
    ]

    return {
        "round": global_state["round"],
        "global_weight_norm": global_state["global_weight_norm"],
        "delta_norm": global_state["delta_norm"],
        "weight_norm_history": weight_history,
        "delta_norm_history": delta_history
    }

@api_app.get("/clients")
def get_clients():
    return global_state["client_metrics"]


@api_app.get("/decision")
def get_decision():
    algo = global_state["next_algorithm"]

    # Convert to frontend format
    if algo == "fedprox":
        algo = "FedProx"
    else:
        algo = "FedAvg"

    return {
        "next_algorithm": algo,
        "mu": global_state["mu"]
    }


@api_app.get("/state")
def get_full_state():
    return global_state

def start_api():
    uvicorn.run(api_app, host="0.0.0.0", port=9000)


class CustomAdaptiveStrategy(fl.server.strategy.FedAvg):

    def get_stability(self,delta):
        if delta > 1.0:
            return "high"
        elif delta > 0.5:
            return "medium"
        else:
            return "low"
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ):
        global current_algorithm, proximal_mu

        aggregated_weights = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated_weights is None:
            return None

        parameters, metrics_aggregated = aggregated_weights

        # Convert parameters to numpy weights
        weights = fl.common.parameters_to_ndarrays(parameters)

        # Set global model weights
        global_model.set_weights(weights)

        # Compute weight norm
        flat = np.concatenate([w.flatten() for w in weights])
        norm = np.linalg.norm(flat)
        norm = float(norm)

        # Compute delta
        if len(global_weight_norms) > 0:
            delta = abs(norm - global_weight_norms[-1])
        else:
            delta = 0.0

        global_weight_norms.append(norm)
        global_weight_deltas.append(delta)

        if current_algorithm == "fedprox":
            print(
                f"[SERVER - FedProx] Round {server_round} | "
                f"Weight norm: {norm:.2f} | "
                f"Δ norm: {delta:.2f}"
            )
        else:
             print(
                f"[SERVER] Round {server_round} | "
                f"Weight norm: {norm:.2f} | "
                f"Δ norm: {delta:.2f}"
            )
        
        client_metrics_list = []
        for client_proxy, fit_res in results:
            if fit_res.metrics:
                client_metrics_list.append({
                    "client_id": fit_res.metrics.get("client_id", "Unknown"),
                    "num_samples": fit_res.num_examples,
                    "weight_norm": round(fit_res.metrics.get("weight_norm", 0.0), 2),
                    "local_accuracy": round(fit_res.metrics.get("accuracy", 0.0), 2)  # Will be 0.0 if not passed during fit
                })
        
        # Calculate global accuracy (weighted average)
        total_samples = sum(m["num_samples"] for m in client_metrics_list)
        if total_samples > 0:
            global_acc = sum(m["local_accuracy"] * m["num_samples"] for m in client_metrics_list) / total_samples
        else:
            global_acc = 0.0
        
        metrics_for_llm = {
        "round": server_round,
        "current_algorithm": current_algorithm,

        # current round
        "global_weight_norm": round(norm, 2),
        "delta_norm": round(delta, 2),

        # full training history
        "weight_norm_history": [round(x, 2) for x in global_weight_norms],
        "delta_norm_history": [round(x, 2) for x in global_weight_deltas],

        "client_metrics": client_metrics_list
        }

        log_entry(server_round, "SERVER", metrics_for_llm)
        

        global_state["round"] = server_round
        global_state["global_weight_norm"] = round(norm, 2)
        global_state["delta_norm"] = round(delta, 2)
        global_state["weight_norm_history"] = global_weight_norms.copy()
        global_state["delta_norm_history"] = global_weight_deltas.copy()
        global_state["client_metrics"] = client_metrics_list

        global_state["stability"] = self.get_stability(delta)

        # Intercept before aggregation finalization by querying the Live Orchestrator Service
        import time
        
        decision_str = "fed avg" # Default fallback
        print("\n[SERVER] Waiting for AI Orchestrator to analyze metrics and make a decision...")
        
        while True:
            try:
                # We do not set a timeout, so it will wait as long as the HTTP connection is open.
                # If the AI takes 2 minutes to think, the server just hangs here natively holding the clients in 'wait' states.
                response = requests.post("http://localhost:8000/decide", json=metrics_for_llm, timeout=None)
                if response.status_code == 200:
                    decision_str = response.json().get("decision", "fed avg")
                    log_entry(server_round, "SERVER", f"Orchestrator decision: {decision_str.upper()}")
                    break # Success, exit the waiting loop
                else:
                    print(f"[SERVER] Orchestrator returned status {response.status_code}. Retrying in 5 seconds...")
                    time.sleep(5)
            except requests.exceptions.ConnectionError:
                # The Orchestrator microservice might not be booted up yet.
                print("[SERVER] AI Orchestrator unreachable. Is 'orchestrator_service.py' running? Retrying in 5 seconds...")
                time.sleep(5)
            except Exception as e:
                print(f"[SERVER] Unexpected error contacting Orchestrator: {e}. Retrying in 5 seconds...")
                time.sleep(5)
        
        # Explicit Server-Side Routing Logic
        if decision_str == "fed prox":
            current_algorithm = "fedprox"
            proximal_mu = 0.07 #Set the user-requested MU for the next round
            print(f"\n[AGENT ORCHESTRATOR] Round {server_round} concluded. Next Round routed to: FED PROX (mu={proximal_mu})\n")
        else:
            current_algorithm = "fedavg"
            proximal_mu = 0.0
            print(f"\n[AGENT ORCHESTRATOR] Round {server_round} concluded. Next Round routed to: FED AVG\n")


        # AFTER setting current_algorithm

        global_state["next_algorithm"] = current_algorithm
        global_state["mu"] = proximal_mu

        return parameters, metrics_aggregated

def fit_config(server_round: int):
    """
    This configuration is sent to all clients before they start the round.
    """
    global current_algorithm, proximal_mu
    return {
        "server_round": server_round,
        "algorithm": current_algorithm,
        "mu": float(proximal_mu)
    }

strategy = CustomAdaptiveStrategy(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=3,
    min_evaluate_clients=3,
    min_available_clients=3,
    on_fit_config_fn=fit_config,
)

if __name__ == "__main__":


    threading.Thread(target=start_api, daemon=True).start()

    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=4),
        strategy=strategy,
    )

    np.save("adaptive_global_weight_norms.npy", global_weight_norms)
    np.save("adaptive_global_weight_deltas.npy", global_weight_deltas)