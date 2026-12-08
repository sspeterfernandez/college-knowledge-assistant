
from config import CHUNK_SIZE, CHUNK_OVERLAP


def create_chunks(pages, filename, document_id):
    """
    Split extracted PDF pages into overlapping text chunks.
    Preserve filename, page number and document ID.
    """
    chunks = []

    for page in pages:
        text = page["text"].replace("\n", " ").strip()

        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        "filename": filename,
                        "document_id": document_id,
                        "page": page["page"]
                    }
                })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks
