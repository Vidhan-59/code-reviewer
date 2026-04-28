"""
chroma.py — ChromaDB client setup and collection management.

Collections:
  - codebase_index : stores chunked repo files as embeddings
  - review_history : stores past review results for learning
"""

import os
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

# Collections
CODEBASE_COLLECTION = "codebase_index"
REVIEW_HISTORY_COLLECTION = "review_history"


def get_client() -> chromadb.PersistentClient:
    """Return a persistent ChromaDB client."""
    return chromadb.PersistentClient(
        path=CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )


def get_embedding_function():
    """Return sentence-transformer embedding function (runs locally, no API key needed)."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


def get_codebase_collection(client: chromadb.PersistentClient = None):
    """Get or create the codebase index collection."""
    if client is None:
        client = get_client()
    return client.get_or_create_collection(
        name=CODEBASE_COLLECTION,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def get_review_history_collection(client: chromadb.PersistentClient = None):
    """Get or create the review history collection."""
    if client is None:
        client = get_client()
    return client.get_or_create_collection(
        name=REVIEW_HISTORY_COLLECTION,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def reset_codebase_collection():
    """Delete and recreate the codebase collection. Use when re-indexing."""
    client = get_client()
    try:
        client.delete_collection(CODEBASE_COLLECTION)
    except Exception:
        pass
    return get_codebase_collection(client)