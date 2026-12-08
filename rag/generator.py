
import ollama

from config import OLLAMA_MODEL


def generate_answer(question, retrieved_results):
    """
    Generate an answer using only the retrieved document context.
    """

    documents = retrieved_results.get("documents", [[]])[0]
    metadatas = retrieved_results.get("metadatas", [[]])[0]

    if not documents:
        return "I could not find relevant information in the uploaded documents."

    context_parts = []

    for document, metadata in zip(documents, metadatas):
        filename = metadata.get("filename", "Unknown document")
        page = metadata.get("page", "Unknown")

        context_parts.append(
            f"[Source: {filename}, Page {page}]\n{document}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a College Knowledge Assistant.

Answer the student's question using ONLY the information
provided in the document context.

Rules:
- Do not invent or assume information.
- If the answer is not available in the context, say:
  "I could not find this information in the uploaded documents."
- Keep the answer concise and clear.
- Cite supporting sources using this exact format:
  [Source: filename, Page X]

DOCUMENT CONTEXT:
{context}

STUDENT QUESTION:
{question}

ANSWER:
"""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        think=False,
        options={
            "num_predict": 200,
            "temperature": 0
        }
    )

    return response["message"]["content"].strip()
