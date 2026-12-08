
import chromadb
import ollama
from sentence_transformers import SentenceTransformer

# 1. Load embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Connect to existing ChromaDB
client = chromadb.PersistentClient(path="./college_db")

collection = client.get_collection(
    name="college_handbook"
)

print("Knowledge base loaded:", collection.count(), "chunks")


def ask_question(question):

    # 3. Convert question into embedding
    question_embedding = embedding_model.encode(
        [question]
    ).tolist()

    # 4. Retrieve relevant chunks
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=3
    )

    retrieved_chunks = results["documents"][0]
    metadata = results["metadatas"][0]

    # 5. Prepare context with page references
    context = ""

    for i, chunk in enumerate(retrieved_chunks):
        page = metadata[i]["page"]
        context += f"\n[Page {page}]\n{chunk}\n"

    print("\nRetrieved context:")
    print(context)

    # 6. Ask local LLM to generate answer
    prompt = f"""
You are a College Knowledge Assistant.

Answer the student's question using ONLY the
information in the provided college handbook context.

Rules:
- Do not invent information.
- If the answer is not in the context, say:
  "I could not find this information in the handbook."
- Keep the answer concise.
- Cite the source using the format [Source: Page X].
- Only cite pages that support your answer.

HANDBOOK CONTEXT:
{context}

STUDENT QUESTION:
{question}

ANSWER:
"""
    response = ollama.chat(
    model="qwen3.5:4b",
    messages=[{"role": "user", "content": prompt}],
    think=False,
    options={
        "num_predict": 150,
        "temperature": 0
    }
)
    
    print("\nCollege Knowledge Assistant:")
    print(response["message"]["content"])


# 7. Ask a question
if __name__ == "__main__":

    question = input("\nAsk a question about the college: ")

    ask_question(question)
