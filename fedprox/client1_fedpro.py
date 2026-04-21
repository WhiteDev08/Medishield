import flwr as fl
import tensorflow as tf
from centralized import create_medical_cnn
import numpy as np
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(4)

CLIENT_ID = "Client-1"
EPOCHS = 1
BATCH_SIZE = 8
MU = 0.07   # Proximal strength (FedProx hyperparameter)


# ---------- Weight Statistics ----------
def weight_stats(weights):
    return {
        "mean": float(np.mean([np.mean(w) for w in weights])),
        "norm": float(np.linalg.norm(np.concatenate([w.flatten() for w in weights])))
    }


# ---------- Load Local Data ----------
x = np.load("client1_images.npy")
y = np.load("client1_labels.npy")

# Reproducibility
np.random.seed(42)

# Shuffle
indices = np.arange(len(x))
np.random.shuffle(indices)

x = x[indices]
y = y[indices]

# Split
split_idx = int(0.8 * len(x))

x_train, x_test = x[:split_idx], x[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"[{CLIENT_ID}] Train size: {len(x_train)}, Test size: {len(x_test)}")

if len(x_train) == 0:
    raise ValueError("Client-1 dataset is empty!")

# Create tf dataset
train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_dataset = train_dataset.shuffle(len(x_train)).batch(BATCH_SIZE)


# ---------- Create Model ----------
model = create_medical_cnn()
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

log_file = open("fedprox_client1_metrics.txt", "w")


# ---------- Federated Client ----------
class Client(fl.client.NumPyClient):

    def get_parameters(self, config):
        return model.get_weights()

    def fit(self, parameters, config):
        round_num = config.get("server_round", 0)

        print(f"[{CLIENT_ID}] Starting round {round_num}")

        # Set global weights
        model.set_weights(parameters)

        # Store global weights for proximal term
        global_weights = [
            tf.convert_to_tensor(w) for w in model.trainable_variables
        ]

        # ----- FedProx Training -----
        for epoch in range(EPOCHS):
            for batch_x, batch_y in train_dataset:

                with tf.GradientTape() as tape:
                    predictions = model(batch_x, training=True)
                    loss = loss_fn(batch_y, predictions)

                    # Proximal term
                    prox_term = 0.0
                    for w, w_global in zip(model.trainable_variables, global_weights):
                        prox_term += tf.reduce_sum(
                            tf.square(w - tf.cast(w_global, w.dtype))
                        )

                    loss += (MU / 2.0) * prox_term

                gradients = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        # ----- Weight stats -----
        after = weight_stats(model.get_weights())

        # ----- Evaluate on TEST set (FIXED) -----
        total_correct = 0
        total_samples = 0

        eval_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(BATCH_SIZE)

        for bx, by in eval_ds:
            preds = model(bx, training=False)
            total_correct += int(tf.reduce_sum(
                tf.cast(tf.equal(tf.argmax(preds, axis=1), by), tf.float32)
            ).numpy())
            total_samples += len(bx)

        acc = total_correct / total_samples if total_samples > 0 else 0.0

        # ----- Logging -----
        msg = (
            f"Round {round_num} | "
            f"Weight mean: {after['mean']:.6f} | "
            f"Weight norm: {after['norm']:.2f} | "
            f"Test Accuracy: {acc:.4f}\n"
        )

        print(msg.strip())
        log_file.write(msg)
        log_file.flush()

        # ----- Return to server -----
        return model.get_weights(), len(x_train), {
            "weight_norm": after["norm"],
            "accuracy": float(acc),
            "client_id": CLIENT_ID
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
            loss = loss_fn(batch_y, predictions)

            total_loss += loss.numpy() * len(batch_x)

            preds = tf.argmax(predictions, axis=1)
            total_correct += tf.reduce_sum(
                tf.cast(tf.equal(preds, batch_y), tf.float32)
            ).numpy()

            total_samples += len(batch_x)

        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples

        return float(avg_loss), total_samples, {
            "accuracy": float(accuracy)
        }



# ---------- Start Client ----------
fl.client.start_numpy_client(
    server_address="localhost:8080",
    client=Client()
)

log_file.close()