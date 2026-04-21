import os
import json
from flask import Flask, request, jsonify
from dotenv import load_dotenv

# Load explicitly from .env file
load_dotenv()

from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore


os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")

app = Flask(__name__)

# Initialize RAG components
index_name = "fl-explainer-index"

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = PineconeVectorStore(
    index_name=index_name,
    embedding=embeddings
)
llm = ChatGroq(model="llama-3.3-70b-versatile")

def controlled_retrieval(query: str):
    """
    Retrieves from each knowledge category separately.
    Guarantees full-system awareness.
    """
    arch_docs = vectorstore.similarity_search(query, k=2, filter={"category": "architecture"})
    fl_docs = vectorstore.similarity_search(query, k=2, filter={"category": "fl_flow"})
    data_docs = vectorstore.similarity_search(query, k=2, filter={"category": "data_distribution"})

    return arch_docs, fl_docs, data_docs

@app.route('/decide', methods=['POST'])
def decide():
    metrics = request.json
    print(f"\n[API received metrics for Round {metrics.get('round', '?')}]")
    print("[Orchestrator] Retrieving architectural context from Pinecone...")

    query = "Explain FedAvg vs FedProx handling of non-IID data, weight divergence, and convergence stability."
    arch_docs, fl_docs, data_docs = controlled_retrieval(query)
    
    context = "\n\n".join([d.page_content for d in arch_docs + fl_docs + data_docs])
    
    prompt = f"""
    You are an expert AI Orchestrator controlling a Federated Learning system.

    Your task is to choose the aggregation algorithm for the next training round.

    Available algorithms:
    - fedavg : Standard Federated Averaging. Best when training is stable and client updates are similar.
    - fedprox : Federated Proximal Optimization. Adds a proximal penalty to stabilize training when client updates diverge or data is highly non-IID.

    --------------------------------------------------
    ARCHITECTURAL KNOWLEDGE BASE
    {context}

    --------------------------------------------------
    CURRENT ROUND METRICS
    {json.dumps(metrics, indent=2)}

    --------------------------------------------------
    METRIC DEFINITIONS

    delta_norm
    Magnitude of divergence between client model updates.

    accuracy
    Current global model accuracy.

    prev_accuracy
    Accuracy from the previous training round.

    loss
    Current global model loss.

    prev_loss
    Loss from the previous round.

    client_update_variance
    Variance across client updates. High values indicate heterogeneous clients.

    gradient_divergence
    Difference between client gradients.

    participation_rate
    Fraction of clients participating in the round.

    --------------------------------------------------
    STRICT DECISION RULES

    Use the following reasoning rules to choose the algorithm.

    WARM-UP PHASE:

    1. If round <= 2 → choose fedavg to allow initial model learning.

    INSTABILITY SIGNALS (prefer fedprox):

    2. If delta_norm > 10.0
    3. If accuracy < prev_accuracy
    4. If loss > prev_loss
    5. If client_update_variance is high
    6. If gradient_divergence is high
    7. If participation_rate < 0.5
    8. If training metrics oscillate or fluctuate between rounds

    STABLE TRAINING SIGNALS (prefer fedavg):

    9. delta_norm is small (<= 10)
    10. accuracy >= prev_accuracy
    11. loss <= prev_loss
    12. client_update_variance is low
    13. gradient_divergence is low
    14. participation_rate >= 0.5
    15. delta_norm has been decreasing across multiple recent rounds
    16. loss has been steadily decreasing across multiple rounds

    FINAL DECISION POLICY

    If multiple instability signals appear → choose fedprox.

    If training appears stable for several rounds → choose fedavg.

    If the system was previously unstable but metrics are now stabilizing → switch back to fedavg.

    If signals conflict or you are uncertain → choose fedprox because it stabilizes non-IID training.

    --------------------------------------------------
    OUTPUT FORMAT (CRITICAL)

    Return EXACTLY one word.

    fedprox
    or
    fedavg

    Do not output explanations.
    Do not output punctuation.
    Do not output multiple words.
    Do not output sentences.
"""
    
    try:
        response = llm.invoke(prompt)
        decision = response.content.strip().lower()
        
        # Clean up any potential extra spaces or punctuation
        decision = decision.replace(".", "").replace('"', '').replace("'", "")
        
        if "prox" in decision:
            final_decision = "fed prox"
        elif "avg" in decision:
            final_decision = "fed avg"
        else:
            final_decision = "fed avg"  # default fallback
            
        print(f"[Orchestrator] Output generated: {final_decision.upper()}")
        return jsonify({"decision": final_decision}), 200

    except Exception as e:
        print(f"[Agent Orchestrator Error] Failed to parse LLM decision: {e}")
        return jsonify({"decision": "fed avg"}), 500

if __name__ == '__main__':
    print("Starting Live Orchestrator Service on port 8000...")
    app.run(host='0.0.0.0', port=8000)
