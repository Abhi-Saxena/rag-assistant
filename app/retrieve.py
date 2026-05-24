from sentence_transformers import SentenceTransformer
import chromadb

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# CONNECT TO CHROMADB
# -----------------------------

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection(
    name="pdf_collection"
)

# -----------------------------
# USER QUESTION
# -----------------------------

query = "What is the leave policy?"

# -----------------------------
# GENERATE QUERY EMBEDDING
# -----------------------------

query_embedding = model.encode(query)

# -----------------------------
# SEARCH CHROMADB
# -----------------------------

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=2
)

# -----------------------------
# PRINT RESULTS
# -----------------------------

print("\nQUESTION:\n")
print(query)

print("\nTOP MATCHING CHUNKS:\n")

for index, document in enumerate(results['documents'][0]):

    print(f"\n--- RESULT {index + 1} ---\n")
    print(document)