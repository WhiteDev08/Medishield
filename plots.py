import numpy as np
import matplotlib.pyplot as plt
import re

# -----------------------------
# Utility: read client log file
# -----------------------------
def read_client_metrics(file_path):
    rounds = []
    means = []
    norms = []

    with open(file_path, "r") as f:
        for line in f:
            match = re.search(
                r"Round (\d+).*Weight mean: ([\d\.-]+).*Weight norm: ([\d\.-]+)",
                line,
            )
            if match:
                rounds.append(int(match.group(1)))
                means.append(float(match.group(2)))
                norms.append(float(match.group(3)))

    return rounds, means, norms


# ======================================================
# ================= FEDAVG ANALYSIS ====================
# ======================================================

print("Loading FedAvg results...")

fedavg_global_norms = np.load("fedavg_global_weight_norms.npy")
fedavg_global_deltas = np.load("fedavg_global_weight_deltas.npy")
rounds_fedavg = np.arange(1, len(fedavg_global_norms) + 1)

fa_r1, fa_m1, fa_n1 = read_client_metrics("fedavg_client1_metrics.txt")
fa_r2, fa_m2, fa_n2 = read_client_metrics("fedavg_client2_metrics.txt")
fa_r3, fa_m3, fa_n3 = read_client_metrics("fedavg_client3_metrics.txt")

# ---- Plot 1: Global Weight Norm vs Rounds (FedAvg) ----
plt.figure()
plt.plot(rounds_fedavg, fedavg_global_norms, marker="o")
plt.xlabel("Federated Rounds")
plt.ylabel("Global Weight Norm")
plt.title("FedAvg - Global Weight Norm vs Rounds")
plt.grid(True)
plt.show()

# ---- Plot 2: Global Weight Change (FedAvg) ----
plt.figure()
plt.plot(rounds_fedavg, fedavg_global_deltas, marker="o")
plt.xlabel("Federated Rounds")
plt.ylabel("Δ Global Weight Norm")
plt.title("FedAvg - Global Weight Change per Round")
plt.grid(True)
plt.show()

# ---- Plot 3: Client-wise Weight Norm (FedAvg) ----
plt.figure()
plt.plot(fa_r1, fa_n1, label="Client 1")
plt.plot(fa_r2, fa_n2, label="Client 2")
plt.plot(fa_r3, fa_n3, label="Client 3")
plt.xlabel("Federated Rounds")
plt.ylabel("Weight Norm")
plt.title("FedAvg - Client-wise Weight Norm")
plt.legend()
plt.grid(True)
plt.show()

# ---- Plot 4: Client-wise Weight Mean (FedAvg) ----
plt.figure()
plt.plot(fa_r1, fa_m1, label="Client 1")
plt.plot(fa_r2, fa_m2, label="Client 2")
plt.plot(fa_r3, fa_m3, label="Client 3")
plt.xlabel("Federated Rounds")
plt.ylabel("Weight Mean")
plt.title("FedAvg - Client-wise Weight Mean")
plt.legend()
plt.grid(True)
plt.show()


# ======================================================
# ================= FEDPROX ANALYSIS ===================
# ======================================================

print("Loading FedProx results...")

fedprox_global_norms = np.load("fedprox_global_weight_norms.npy")
fedprox_global_deltas = np.load("fedprox_global_weight_deltas.npy")
rounds_fedprox = np.arange(1, len(fedprox_global_norms) + 1)

fp_r1, fp_m1, fp_n1 = read_client_metrics("fedprox_client1_metrics.txt")
fp_r2, fp_m2, fp_n2 = read_client_metrics("fedprox_client2_metrics.txt")
fp_r3, fp_m3, fp_n3 = read_client_metrics("fedprox_client3_metrics.txt")

# ---- Plot 5: Global Weight Norm vs Rounds (FedProx) ----
plt.figure()
plt.plot(rounds_fedprox, fedprox_global_norms, marker="o")
plt.xlabel("Federated Rounds")
plt.ylabel("Global Weight Norm")
plt.title("FedProx - Global Weight Norm vs Rounds")
plt.grid(True)
plt.show()

# ---- Plot 6: Global Weight Change (FedProx) ----
plt.figure()
plt.plot(rounds_fedprox, fedprox_global_deltas, marker="o")
plt.xlabel("Federated Rounds")
plt.ylabel("Δ Global Weight Norm")
plt.title("FedProx - Global Weight Change per Round")
plt.grid(True)
plt.show()

# ---- Plot 7: Client-wise Weight Norm (FedProx) ----
plt.figure()
plt.plot(fp_r1, fp_n1, label="Client 1")
plt.plot(fp_r2, fp_n2, label="Client 2")
plt.plot(fp_r3, fp_n3, label="Client 3")
plt.xlabel("Federated Rounds")
plt.ylabel("Weight Norm")
plt.title("FedProx - Client-wise Weight Norm")
plt.legend()
plt.grid(True)
plt.show()

# ---- Plot 8: Client-wise Weight Mean (FedProx) ----
plt.figure()
plt.plot(fp_r1, fp_m1, label="Client 1")
plt.plot(fp_r2, fp_m2, label="Client 2")
plt.plot(fp_r3, fp_m3, label="Client 3")
plt.xlabel("Federated Rounds")
plt.ylabel("Weight Mean")
plt.title("FedProx - Client-wise Weight Mean")
plt.legend()
plt.grid(True)
plt.show()


# ======================================================
# ========== FEDAVG vs FEDPROX COMPARISON ==============
# ======================================================

print("Generating comparison plots...")

# ---- Plot 9: Global Norm Comparison ----
plt.figure()
plt.plot(rounds_fedavg, fedavg_global_norms, marker="o", label="FedAvg")
plt.plot(rounds_fedprox, fedprox_global_norms, marker="o", label="FedProx")
plt.xlabel("Federated Rounds")
plt.ylabel("Global Weight Norm")
plt.title("FedAvg vs FedProx - Global Weight Norm")
plt.legend()
plt.grid(True)
plt.show()

# ---- Plot 10: Global Delta Comparison ----
plt.figure()
plt.plot(rounds_fedavg, fedavg_global_deltas, marker="o", label="FedAvg")
plt.plot(rounds_fedprox, fedprox_global_deltas, marker="o", label="FedProx")
plt.xlabel("Federated Rounds")
plt.ylabel("Δ Global Weight Norm")
plt.title("FedAvg vs FedProx - Global Weight Change")
plt.legend()
plt.grid(True)
plt.show()

# ---- Plot 11: Convergence Stability ----
fedavg_delta_change = np.abs(np.diff(fedavg_global_norms))
fedprox_delta_change = np.abs(np.diff(fedprox_global_norms))
rounds_delta = np.arange(2, len(fedavg_global_norms) + 1)

plt.figure()
plt.plot(rounds_delta, fedavg_delta_change, marker="o", label="FedAvg")
plt.plot(rounds_delta, fedprox_delta_change, marker="o", label="FedProx")
plt.xlabel("Federated Rounds")
plt.ylabel("|Δ Weight Norm|")
plt.title("FedAvg vs FedProx - Convergence Stability")
plt.legend()
plt.grid(True)
plt.show()


print("All plots generated successfully.")



# import numpy as np
# import matplotlib.pyplot as plt
# import re

# # -----------------------------
# # Utility: read client log file
# # -----------------------------
# def read_client_metrics(file_path):
#     rounds = []
#     means = []
#     norms = []

#     with open(file_path, "r") as f:
#         for line in f:
#             match = re.search(
#                 r"Round (\d+).*Weight mean: ([\d\.-]+).*Weight norm: ([\d\.-]+)",
#                 line
#             )
#             if match:
#                 rounds.append(int(match.group(1)))
#                 means.append(float(match.group(2)))
#                 norms.append(float(match.group(3)))

#     return rounds, means, norms


# # =============================
# # 1. GLOBAL SERVER ANALYSIS
# # =============================

# global_norms = np.load("global_weight_norms.npy")
# global_deltas = np.load("global_weight_deltas.npy")
# rounds = np.arange(1, len(global_norms) + 1)

# # ---- Plot 1: Global Weight Norm vs Rounds ----
# plt.figure()
# plt.plot(rounds, global_norms, marker="o")
# plt.xlabel("Federated Rounds")
# plt.ylabel("Global Weight Norm")
# plt.title("Global Weight Norm vs Federated Rounds")
# plt.grid(True)
# plt.show()

# # ---- Plot 2: Global Weight Change (Delta) ----
# plt.figure()
# plt.plot(rounds, global_deltas, marker="o")
# plt.xlabel("Federated Rounds")
# plt.ylabel("Δ Global Weight Norm")
# plt.title("Global Weight Change per Round")
# plt.grid(True)
# plt.show()


# # =============================
# # 2. CLIENT-WISE WEIGHT NORMS
# # =============================

# r1, m1, n1 = read_client_metrics("client1_metrics.txt")
# r2, m2, n2 = read_client_metrics("client2_metrics.txt")
# r3, m3, n3 = read_client_metrics("client3_metrics.txt")

# # ---- Plot 3: Client-wise Weight Norm Comparison ----
# plt.figure()
# plt.plot(r1, n1, label="Client 1")
# plt.plot(r2, n2, label="Client 2")
# plt.plot(r3, n3, label="Client 3")
# plt.xlabel("Federated Rounds")
# plt.ylabel("Weight Norm")
# plt.title("Client-wise Weight Norm Comparison")
# plt.legend()
# plt.grid(True)
# plt.show()


# # =============================
# # 3. CLIENT-WISE WEIGHT MEANS
# # =============================

# # ---- Plot 4: Client-wise Weight Mean ----
# plt.figure()
# plt.plot(r1, m1, label="Client 1")
# plt.plot(r2, m2, label="Client 2")
# plt.plot(r3, m3, label="Client 3")
# plt.xlabel("Federated Rounds")
# plt.ylabel("Weight Mean")
# plt.title("Client-wise Weight Mean Across Rounds")
# plt.legend()
# plt.grid(True)
# plt.show()


# # =============================
# # 4. CONVERGENCE STABILITY
# # =============================

# # ---- Plot 5: Absolute Change in Global Weights ----
# delta_change = np.abs(np.diff(global_norms))
# rounds_delta = np.arange(2, len(global_norms) + 1)

# plt.figure()
# plt.plot(rounds_delta, delta_change, marker="o")
# plt.xlabel("Federated Rounds")
# plt.ylabel("|Δ Weight Norm|")
# plt.title("Global Model Convergence Stability")
# plt.grid(True)
# plt.show()


# # =============================
# # 5. CLIENT DATA IMBALANCE
# # =============================

# c1_y = np.load("client1_labels.npy")
# c2_y = np.load("client2_labels.npy")
# c3_y = np.load("client3_labels.npy")

# def class_counts(y):
#     unique, counts = np.unique(y, return_counts=True)
#     result = {0: 0, 1: 0}
#     for u, c in zip(unique, counts):
#         result[int(u)] = c
#     return result

# c1 = class_counts(c1_y)
# c2 = class_counts(c2_y)
# c3 = class_counts(c3_y)

# labels = ["Benign (0)", "Malignant (1)"]
# x = np.arange(len(labels))
# width = 0.25

# # ---- Plot 6: Client-wise Class Distribution ----
# plt.figure()
# plt.bar(x - width, [c1[0], c1[1]], width, label="Client 1")
# plt.bar(x,         [c2[0], c2[1]], width, label="Client 2")
# plt.bar(x + width, [c3[0], c3[1]], width, label="Client 3")

# plt.xlabel("Class")
# plt.ylabel("Number of Samples")
# plt.title("Client-wise Class Imbalance (Non-IID)")
# plt.xticks(x, labels)
# plt.legend()
# plt.grid(True, axis="y")
# plt.show()


# # =============================
# # 6. SUMMARY PRINT (OPTIONAL)
# # =============================

# print("===== DATA SUMMARY =====")
# print("Client 1:", c1)
# print("Client 2:", c2)
# print("Client 3:", c3)
# print("========================")


