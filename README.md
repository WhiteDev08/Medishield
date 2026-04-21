# 🏥 Medishield AI  
### Adaptive Federated Learning Framework with Agentic Intelligence for Healthcare

---

## 📌 Overview

**Medishield AI** is an advanced healthcare AI system that combines:

- **Adaptive Federated Learning (FL)** for privacy-preserving model training  
- **Agentic AI architecture** for intelligent coordination and explainability  
- **Sequential Retrieval-Augmented Generation (RAG)** for contextual medical reasoning  

The system is designed to operate in **real-world non-IID healthcare environments**, where data is distributed, heterogeneous, and privacy-sensitive.

---

## 🎯 Objectives

- Address **non-IID challenges** in Federated Learning  
- Improve convergence over traditional **FedAvg**  
- Introduce **adaptive training strategies** across rounds  
- Enable **intelligent orchestration and explainability** using AI agents  
- Integrate **context-aware reasoning** using RAG  

---

## 🧠 Dataset

We use the **BreakHis Dataset (Breast Cancer Histopathological Images)**.

### Key Details
- Binary Classification:
  - **Benign (0)**  
  - **Malignant (1)**  
- Multi-magnification: 40X, 100X, 200X, 400X  
- Converted from multi-class → binary for real-world screening  

---

## ⚙️ Data Preprocessing

### Image Processing
- Resize → **224 × 224**

### Normalization
- Scale `[0,255] → [0,1]`

### Gaussian Noise Injection
- Mean = 0, Std = 0.05  
- Simulates real-world medical variability  

### Non-IID Federated Split

| Client | Benign | Malignant | Scenario |
|--------|--------|-----------|----------|
| C1     | 80%    | 20%       | Screening Center |
| C2     | 20%    | 80%       | Oncology Hospital |
| C3     | 50%    | 50%       | General Hospital |

- Non-IID, imbalanced, disjoint data distribution  

---

## 🏗️ System Architecture

### 🖥️ Federated Learning Layer

#### Clients
- Train on local private datasets  
- Use **Adam optimizer**  
- Share model weights (not data)

#### Server
- Aggregates client models  
- Updates global model  
- Coordinates training rounds  

---

### 🤖 Agentic AI Layer

#### 1. Orchestrator Agent
- Central decision-making component of the system  
- Operates **after each federated learning round**  

### Core Responsibility:
The orchestrator **dynamically selects the aggregation strategy** between:
- **FedAvg** → Standard averaging (efficient, fast convergence in stable settings)  
- **FedProx** → Adds proximal term (handles client drift in non-IID settings)  

### Decision Criteria:
The selection is based on:
- Client loss divergence  
- Gradient/weight variance across clients  
- Stability of previous rounds  

### Behavior:
- If training is **stable** → uses **FedAvg**  
- If high **client drift / instability detected** → switches to **FedProx**  

👉 This enables:
- Better convergence  
- Robustness to non-IID data  
- Adaptive training across rounds  

---

#### 2. Explanation Agent
- Converts model predictions into **human-understandable explanations**  
- Enhances transparency for clinical usage  

---
#### 3. Sequential RAG Pipeline (Pinecone)

- Uses **Pinecone vector database** for retrieval  
- Implements **system-aware contextual reasoning (not external knowledge retrieval)**  

### What is Stored:
We store three key internal documents:
1. **Centralized Model Information**
2. **System Architecture Description**
3. **Dataset & Preprocessing Details**

👉 This ensures the LLM has full awareness of:
- Model behavior  
- System design  
- Data distribution  

---

### Role in Orchestrator Agent:

After each round:
1. Collect client metrics:
   - Loss divergence  
   - Weight/gradient variance  
   - Training stability  

2. Query RAG to retrieve relevant system context  

3. Combine:
   - Retrieved context  
   - Current metrics  
   - Decision rules  

4. LLM predicts the best aggregation strategy:
   - **FedAvg** → Stable conditions  
   - **FedProx** → High client drift / non-IID instability  

👉 This makes the decision:
- Context-aware  
- Adaptive  
- Grounded in system understanding  

---

### Role in Explanation Agent:

After all rounds:
- Queries same RAG knowledge base  
- Uses:
  - Training behavior  
  - Algorithm switches  
  - System + dataset context  

👉 Generates a final report explaining:
- Why specific algorithms were chosen  
- Impact of non-IID data  
- Overall system performance  

---

### Key Insight:

👉 This is **not traditional RAG for external knowledge retrieval**  

It acts as:
> A **system-awareness layer** that helps agents understand, reason, and make intelligent decisions within the federated learning pipeline

---

## 🔄 Workflow

1. Initialize global model  
2. Distribute model to clients  
3. Clients perform local training  
4. Send updates to server  
5. Orchestrator Agent chooses the algorithm for next round  
6. Server aggregates models 
7. Repeat for multiple rounds  
8. Explanation Agent + RAG generates insights

---

## 📊 Experimental Setup

- ~1600 images total  
- ~532 images per client  
- Controlled dataset for:
  - Faster experimentation  
  - Strong non-IID simulation  
  - Fair benchmarking  

---

## 📈 Results

- Adaptive FL has its advantages over **FedAvg** and **Fedprox** 
- Better convergence under non-IID settings  
- Improved stability across training rounds  
- Enhanced interpretability via Explanation Agent + RAG  

---

## 🛠️ Tech Stack

- Python  
- PyTorch / TensorFlow  
- NumPy, OpenCV  
- Pinecone (Vector Database)  
- LLM-based agents  

---

## ❓ Design Justifications

### Why Adaptive FL?
Standard FL struggles with **client drift** in non-IID settings.

### Why Agentic Layer?
To introduce:
- Intelligence in training decisions  
- Explainability  
- System-level adaptability  

### Why RAG?
Medical AI requires **context-backed explanations**, not just predictions.

---

## 📌 Conclusion

Medishield AI demonstrates that combining:

- **Adaptive Federated Learning**  
- **Agentic orchestration**  
- **Sequential RAG reasoning**  

results in a **robust, explainable, and real-world-ready healthcare AI system**.


---

## 🖥️ Frontend Dashboard

<img width="1732" height="898" alt="Screenshot 2026-04-05 152540" src="https://github.com/user-attachments/assets/2387760b-94c8-41c1-abe9-c78f6157422b" />
<br><br>
<img width="1667" height="895" alt="Screenshot 2026-04-05 152546" src="https://github.com/user-attachments/assets/851defd0-2c49-4486-a7cb-9e7e8149a9de" />

