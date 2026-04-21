# ingest_kb.py

import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

index_name = "fl-explainer-index"
loader = DirectoryLoader("docs/", glob="**/*.md")
documents = loader.load()

# 🔥 Add clean metadata category based on filename
for doc in documents:
    source = doc.metadata["source"]

    if "cnn_architecture" in source:
        doc.metadata["category"] = "architecture"
    elif "fl_architecture" in source:
        doc.metadata["category"] = "fl_flow"
    elif "data_distribution" in source:
        doc.metadata["category"] = "data_distribution"
    else:
        doc.metadata["category"] = "general"

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

docs = text_splitter.split_documents(documents)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorstore = PineconeVectorStore.from_documents(
    docs,
    embeddings,
    index_name=index_name,
)

print("KB Ingested with metadata categories!")