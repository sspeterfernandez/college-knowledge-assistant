
import pymupdf
import chromadb
from sentence_transformers import SentenceTransformer

PDF_PATH = "documents/fictional_college_student_handbook.pdf"

# 1. Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Extract text from PDF
print("Reading college handbook...")
document = pymupdf.open(PDF_PATH)

chunks = []
chunk_size = 500
overlap = 100

for page_number, page in enumerate(document):
    text = page.get_text().replace("\n", " ")

    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()

        if chunk:
            chunks.append({
                "text": chunk,
                "page": page_number + 1
            })

        start += chunk_size - overlap

print("Total chunks:", len(chunks))

# 3. Generate embeddings
print("Generating embeddings...")

texts = [chunk["text"] for chunk in chunks]
embeddings = model.encode(texts).tolist()

# 4. Create persistent ChromaDB database
client = chromadb.PersistentClient(path="./college_db")

collection = client.get_or_create_collection(
    name="college_handbook"
)

# 5. Store chunks, embeddings and metadata
# Clear previous demo records before rebuilding
existing = collection.get()

if existing["ids"]:
    collection.delete(ids=existing["ids"])

collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=texts,
    embeddings=embeddings,
    metadatas=[
        {"page": chunk["page"]}
        for chunk in chunks
    ]
)

print("\nKnowledge base created successfully!")
print("Stored chunks:", collection.count())
