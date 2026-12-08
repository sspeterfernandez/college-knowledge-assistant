
from sentence_transformers import SentenceTransformer

print("Loading embedding model...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentences = [
    "Students must maintain 75 percent attendance.",
    "The college library is open from 8 AM to 8 PM.",
    "Semester examinations are conducted twice a year.",
    "Students can apply for merit-based scholarships."
]

embeddings = model.encode(sentences)

print("\nNumber of sentences:", len(sentences))
print("Embedding dimensions:", embeddings.shape)

for i, sentence in enumerate(sentences):
    print(f"\nSentence {i+1}: {sentence}")
    print("First 10 vector values:", embeddings[i][:10])
