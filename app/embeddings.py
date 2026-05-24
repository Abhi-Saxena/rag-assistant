from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load PDF
pdf_path = "data/pdfs/Abhishek-Saxena-CV.pdf"

reader = PdfReader(pdf_path)

text = ""

# Extract text
for page in reader.pages:
    text += page.extract_text()

# Chunk settings
chunk_size = 500

chunks = []

# Create chunks
for i in range(0, len(text), chunk_size):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

# Generate embeddings
embeddings = model.encode(chunks)

# Print results
for index, embedding in enumerate(embeddings):
    print(f"\n--- EMBEDDING {index + 1} ---\n")
    print(f"Chunk Text:\n{chunks[index][:200]}")

    print("\nVector Length:")
    print(len(embedding))

    print("\nFirst 10 Numbers:")
    print(embedding[:10])