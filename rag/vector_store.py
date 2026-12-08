
import chromadb

from config import CHROMA_DB_DIR, COLLECTION_NAME


def get_collection():
    """Connect to the local persistent ChromaDB collection."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def add_chunks(chunks, embeddings):
    """Store document chunks, embeddings and metadata."""
    if not chunks:
        return

    collection = get_collection()

    collection.add(
        ids=[
            f"{chunk['metadata']['document_id']}_{index}"
            for index, chunk in enumerate(chunks)
        ],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=embeddings,
        metadatas=[chunk["metadata"] for chunk in chunks]
    )


def search_chunks(query_embedding, top_k=3):
    """Retrieve the most relevant chunks for a question."""
    collection = get_collection()

    if collection.count() == 0:
        return []

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count())
    )

    return results

def calculate_cosine_similarity(query_embedding, chunk_embeddings):
    """Calculate cosine similarity between a question and document chunks."""
    import numpy as np

    query = np.array(query_embedding)
    chunks = np.array(chunk_embeddings)

    query_norm = np.linalg.norm(query)
    chunk_norms = np.linalg.norm(chunks, axis=1)

    similarities = np.dot(chunks, query) / (
        chunk_norms * query_norm
    )

    return similarities.tolist()
