import flwr as fl
import tensorflow as tf
from centralized import create_medical_cnn
import numpy as np
from log.shared_logger import log_entry

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(4)

CLIENT_ID = "Client-2"
EPOCHS = 1
BATCH_SIZE = 8

# ---------- Weight Statistics ----------
def weight_stats(weights):
    return {
        "mean": float(np.mean([np.mean(w) for w in weights])),
        "norm": float(np.linalg.norm(np.concatenate([w.flatten() for w in weights])))
    }

# ---------- Load Local Data ----------
x = np.load("client2_images.npy")
y = np.load("client2_labels.npy")


np.random.seed(42)

# Shuffle before split
indices = np.arange(len(x))
np.random.shuffle(indices)

x = x[indices]
y = y[indices]

# 80-20 split
split_idx = int(0.8 * len(x))

x_train, x_test = x[:split_idx], x[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"[{CLIENT_ID}] Train size: {len(x_train)}, Test size: {len(x_test)}")
if len(x_train) == 0:
    raise ValueError(f"{CLIENT_ID} dataset is empty!")

# Create tf dataset for FedProx manual loop
train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_dataset = train_dataset.shuffle(len(x_train)).batch(BATCH_SIZE)

# ---------- Create Model ----------
model = create_medical_cnn()

# Shared loss function
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

# Persistent optimizers — NEVER recreate these inside fit functions
# Recreating resets Adam momentum/state, causing weights to diverge each round
optimizer_fedavg = tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)
optimizer_prox   = tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)

log_file = open(f"adaptive_{CLIENT_ID.lower()}_metrics.txt", "w")

def fedavg_fit(parameters):
    """
    FedAvg local training using a persistent Adam optimizer.
    Uses manual GradientTape so the optimizer state (momentum) is
    preserved across rounds — fixes the weight divergence bug.
    """
    model.set_weights(parameters)

    epoch_losses = []
    for epoch in range(EPOCHS):
        batch_losses = []
        for batch_x, batch_y in train_dataset:
            with tf.GradientTape() as tape:
                predictions = model(batch_x, training=True)
                loss = loss_fn(batch_y, predictions)

            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer_fedavg.apply_gradients(
                zip(gradients, model.trainable_variables)
            )
            batch_losses.append(float(loss))

        epoch_loss = float(np.mean(batch_losses))
        epoch_losses.append(epoch_loss)

    avg_loss = float(np.mean(epoch_losses))
    print(f"[{CLIENT_ID}] FedAvg training loss: {avg_loss:.4f}")
    return model.get_weights(), avg_loss

def fedprox_fit(parameters, mu):
    """
    Exact logic from client_fedpro.py
    """
    model.set_weights(parameters)

    global_weights = [
        tf.convert_to_tensor(w) for w in model.trainable_variables
    ]

    epoch_losses = []
    for epoch in range(EPOCHS):
        batch_losses = []
        for batch_x, batch_y in train_dataset:

            with tf.GradientTape() as tape:
                predictions = model(batch_x, training=True)
                loss = loss_fn(batch_y, predictions)

                prox_term = 0.0
                for w, w_global in zip(model.trainable_variables, global_weights):
                    prox_term += tf.reduce_sum(
                        tf.square(w - tf.cast(w_global, w.dtype))
                    )

                loss += (mu / 2.0) * prox_term

            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer_prox.apply_gradients(zip(gradients, model.trainable_variables))
            batch_losses.append(float(loss))

        epoch_loss = float(np.mean(batch_losses))
        epoch_losses.append(epoch_loss)

    avg_loss = float(np.mean(epoch_losses))
    print(f"[{CLIENT_ID}] FedProx training loss: {avg_loss:.4f}")
    return model.get_weights(), avg_loss


# ---------- Federated Client ----------
class AdaptiveClient(fl.client.NumPyClient):

    def get_parameters(self, config):
        return model.get_weights()

    def fit(self, parameters, config):
        round_num = config.get("server_round", 0)
        algorithm = config.get("algorithm", "fedavg")
        mu = float(config.get("mu", 0.0))

        log_entry(round_num, CLIENT_ID, f"Starting round | Mode: {algorithm.upper()} | MU: {mu}")

        if algorithm == "fedprox":
            new_weights, loss = fedprox_fit(parameters, mu)
        else:
            new_weights, loss = fedavg_fit(parameters)

        after = weight_stats(new_weights)

        msg = (
            f"Round {round_num} | "
            f"Algorithm: {algorithm.upper()} | "
            f"Loss: {loss:.4f} | "
            f"Weight mean: {after['mean']:.6f} | "
            f"Weight norm: {after['norm']:.2f}\n"
        )
        log_entry(round_num, CLIENT_ID, msg.strip())

        print(msg.strip())
        log_file.write(msg)
        log_file.flush()

        # ----- Evaluate locally to send accuracy to server -----
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        eval_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(BATCH_SIZE)
        for bx, by in eval_ds:
            preds = model(bx, training=False)
            total_loss += float(loss_fn(by, preds)) * len(bx)
            total_correct += int(tf.reduce_sum(tf.cast(
                tf.equal(tf.argmax(preds, axis=1), by), tf.float32)).numpy())
            total_samples += len(bx)
        acc = total_correct / total_samples

        return new_weights, len(x_train), {
        "weight_norm": after["norm"],
        "client_id": CLIENT_ID,
        "accuracy": float(acc)
        }

    def evaluate(self, parameters, config):
        model.set_weights(parameters)

        eval_dataset = tf.data.Dataset.from_tensor_slices((x_test, y_test))
        eval_dataset = eval_dataset.batch(BATCH_SIZE)

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_x, batch_y in eval_dataset:
            predictions = model(batch_x, training=False)
            batch_loss = loss_fn(batch_y, predictions)

            total_loss += float(batch_loss) * len(batch_x)

            preds = tf.argmax(predictions, axis=1)
            total_correct += int(tf.reduce_sum(
                tf.cast(tf.equal(preds, batch_y), tf.float32)
            ).numpy())

            total_samples += len(batch_x)

        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples

        return float(avg_loss), total_samples, {
            "accuracy": float(accuracy)
        }

if __name__ == "__main__":
    # ---------- Start Client ----------
    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=AdaptiveClient()
    )
    log_file.close()