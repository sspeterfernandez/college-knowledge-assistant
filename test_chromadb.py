
import chromadb
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Sample college information
documents = [
    "Students must maintain 75 percent attendance.",
    "The college library is open from 8 AM to 8 PM.",
    "Semester examinations are conducted twice a year.",
    "Students can apply for merit-based scholarships."
]

# Generate embeddings
embeddings = model.encode(documents).tolist()

# Create local ChromaDB database
client = chromadb.PersistentClient(path="./college_db")

# Create a collection
collection = client.get_or_create_collection(
    name="college_handbook"
)

# Store documents and vectors
collection.add(
    ids=["doc1", "doc2", "doc3", "doc4"],
    documents=documents,
    embeddings=embeddings
)

print("Documents stored successfully!")

# Search using a question
question = "What is the minimum attendance requirement?"
query_embedding = model.encode([question]).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=2
)

print("\nQuestion:", question)
print("\nRetrieved documents:")

for document in results["documents"][0]:
    print("-", document)
