from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# LOAD PDF
# -----------------------------

pdf_path = "data/pdfs/Abhishek-Saxena-CV.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    text += page.extract_text()

# -----------------------------
# CREATE CHUNKS
# -----------------------------

chunk_size = 500

chunks = []

for i in range(0, len(text), chunk_size):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

# -----------------------------
# GENERATE EMBEDDINGS
# -----------------------------

embeddings = model.encode(chunks)

# -----------------------------
# INITIALIZE CHROMADB
# -----------------------------

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_or_create_collection(
    name="pdf_collection"
)

# -----------------------------
# STORE CHUNKS + EMBEDDINGS
# -----------------------------

for index, chunk in enumerate(chunks):

    collection.add(
        documents=[chunk],
        embeddings=[embeddings[index].tolist()],
        ids=[f"chunk_{index}"]
    )

print("\nEmbeddings stored successfully in ChromaDB.")