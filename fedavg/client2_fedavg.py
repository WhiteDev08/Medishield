import flwr as fl
import tensorflow as tf
from centralized import create_medical_cnn
import numpy as np

CLIENT_ID = "Client-2"  # change per client
EPOCHS = 1
BATCH_SIZE = 8

def weight_stats(weights):
    return {
        "mean": float(np.mean([np.mean(w) for w in weights])),
        "norm": float(np.linalg.norm(np.concatenate([w.flatten() for w in weights])))
    }

# ---------- Load + Split ----------
x = np.load("client2_images.npy")
y = np.load("client2_labels.npy")

np.random.seed(42)

indices = np.arange(len(x))
np.random.shuffle(indices)

x = x[indices]
y = y[indices]

split_idx = int(0.8 * len(x))

x_train, x_test = x[:split_idx], x[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"[{CLIENT_ID}] Train: {len(x_train)}, Test: {len(x_test)}")

# ---------- Model ----------
model = create_medical_cnn()
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

log_file = open(f"fedavg_{CLIENT_ID.lower()}_metrics.txt", "w")

# ---------- Client ----------
class Client(fl.client.NumPyClient):

    def get_parameters(self, config):
        return model.get_weights()

    def fit(self, parameters, config):
        round_num = config.get("server_round", 0)

        model.set_weights(parameters)

        model.fit(
            x_train,
            y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0
        )

        after = weight_stats(model.get_weights())

        # ----- TEST evaluation -----
        loss, acc = model.evaluate(x_test, y_test, verbose=0)

        msg = (
            f"Round {round_num} | "
            f"Weight norm: {after['norm']:.2f} | "
            f"Test Acc: {acc:.4f}\n"
        )

        print(msg.strip())
        log_file.write(msg)
        log_file.flush()

        return model.get_weights(), len(x_train), {
            "weight_norm": after["norm"],
            "accuracy": float(acc),
            "client_id": CLIENT_ID
        }

    def evaluate(self, parameters, config):
        model.set_weights(parameters)
        loss, acc = model.evaluate(x_test, y_test, verbose=0)
        return loss, len(x_test), {"accuracy": float(acc)}


fl.client.start_numpy_client(
    server_address="localhost:8080",
    client=Client()
)

log_file.close()