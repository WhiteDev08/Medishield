# explainer_agent.py

import os
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pdf_generator import generate_bordered_pdf

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

index_name = "fl-explainer-index"

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorstore = PineconeVectorStore(
    index_name=index_name,
    embedding=embeddings
)

llm = ChatGroq(model="llama-3.1-8b-instant")


def controlled_retrieval(query: str):
    """
    Retrieves from each knowledge category separately.
    Guarantees full-system awareness.
    """

    arch_docs = vectorstore.similarity_search(
        query,
        k=2,
        filter={"category": "architecture"}
    )

    fl_docs = vectorstore.similarity_search(
        query,
        k=2,
        filter={"category": "fl_flow"}
    )

    data_docs = vectorstore.similarity_search(
        query,
        k=2,
        filter={"category": "data_distribution"}
    )

    return arch_docs, fl_docs, data_docs


def explain_training(runtime_metrics: dict):

    query = f"""
        You are analyzing a federated learning training round.

        The system contains:
        - A CNN-based medical image classifier
        - FedAvg aggregation at the central server
        - Non-IID, imbalanced, and disjoint client datasets
        - Weight norm and delta tracking for monitoring convergence

        Given the following runtime metrics:

        {runtime_metrics}

        Retrieve information relevant to:
        - CNN architecture effects on weight magnitude
        - How FedAvg aggregation influences global weight norms
        - How non-IID and imbalanced data affect convergence behavior
        - What weight norm changes (delta) indicate about stability or anomalies

        Focus on system-level behavior, not generic ML explanations.
    """

    arch_docs, fl_docs, data_docs = controlled_retrieval(query)

    arch_context = "\n\n".join([d.page_content for d in arch_docs])
    fl_context = "\n\n".join([d.page_content for d in fl_docs])
    data_context = "\n\n".join([d.page_content for d in data_docs])

    return arch_context, fl_context, data_context


def generate_explantion(arch_context, fl_context, data_context, runtime_metrics):
    from prompts import explainer_prompt

    formatted_prompt=explainer_prompt.format(
        arch_context=arch_context,
        fl_context=fl_context,
        data_context=data_context,
        runtime_metrics=runtime_metrics
    )
    response = llm.invoke(formatted_prompt)
    return response.content


def pipeline(runtime_metrics: dict):
    print("retrieving relevant KB context...")
    arch_context, fl_context, data_context = explain_training(runtime_metrics)
    print("retrieved relevant KB context!")
    print("generating explanation...")
    explanation = generate_explantion(arch_context, fl_context, data_context, runtime_metrics)
    print("generated explanation!")
    print("generating PDF report...")
    generate_bordered_pdf(explanation)
    print("generated PDF report!")
    return explanation



sample_metrics = {
    "round_1": {
        "round": 1,
        "global_weight_norm": 51.3,
        "delta_norm": 0.0,
        "global_accuracy": 0.5067,
        "Algorithm": "FedAVG",
        "client_metrics": [
            {
                "client_id": "Client-1",
                "num_samples": 532,
                "weight_norm": 49.8,
                "local_accuracy": 0.22
            },
            {
                "client_id": "Client-2",
                "num_samples": 532,
                "weight_norm": 53.06,
                "local_accuracy": 0.8
            },
            {
                "client_id": "Client-3",
                "num_samples": 532,
                "weight_norm": 55.28,
                "local_accuracy": 0.5
            }
        ]
    },
    "round_2": {
        "round": 2,
        "global_weight_norm": 71.37,
        "delta_norm": 20.08,
        "global_accuracy": 0.7,
        "Algorithm": "FedAVG",
        "client_metrics": [
            {
                "client_id": "Client-2",
                "num_samples": 532,
                "weight_norm": 73.43,
                "local_accuracy": 0.8
            },
            {
                "client_id": "Client-3",
                "num_samples": 532,
                "weight_norm": 77.19,
                "local_accuracy": 0.5
            },
            {
                "client_id": "Client-1",
                "num_samples": 532,
                "weight_norm": 67.87,
                "local_accuracy": 0.8
            }
        ]
    }
         
}


result=pipeline(sample_metrics)
# # print("=== EXPLANATION ===")
# # print(result)