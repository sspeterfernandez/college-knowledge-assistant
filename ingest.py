
import pymupdf

PDF_PATH = "documents/fictional_college_student_handbook.pdf"

# Step 1: Open PDF
document = pymupdf.open(PDF_PATH)

print("Total pages:", len(document))

# Step 2: Extract text page by page
all_pages = []

for page_number, page in enumerate(document):
    text = page.get_text()

    if text.strip():
        all_pages.append({
            "page": page_number + 1,
            "text": text
        })

# Step 3: Split text into chunks
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

chunks = []

for page in all_pages:
    text = page["text"].replace("\n", " ")
    
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "page": page["page"]
            })

        start += CHUNK_SIZE - CHUNK_OVERLAP

# Step 4: Display results
print("\nTotal extracted pages:", len(all_pages))
print("Total chunks created:", len(chunks))

for index, chunk in enumerate(chunks[:5]):
    print(f"\n--- Chunk {index + 1} | Page {chunk['page']} ---")
    print(chunk["text"])
