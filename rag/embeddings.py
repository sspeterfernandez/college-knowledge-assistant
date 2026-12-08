
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL


_model = None


def get_embedding_model():
    """Load the embedding model once and reuse it."""
    global _model

    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)

    return _model


def generate_embeddings(texts):
    """Convert a list of text chunks into embedding vectors."""
    model = get_embedding_model()
    embeddings = model.encode(texts)

    return embeddings.tolist()
