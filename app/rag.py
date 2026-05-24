from sentence_transformers import SentenceTransformer
import chromadb
import ollama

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

query = input("Ask your question: ")

# -----------------------------
# GENERATE QUERY EMBEDDING
# -----------------------------

query_embedding = model.encode(query)

# -----------------------------
# RETRIEVE RELEVANT CHUNKS
# -----------------------------

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3
)

retrieved_chunks = results['documents'][0]

# -----------------------------
# BUILD CONTEXT
# -----------------------------

context = "\n\n".join(retrieved_chunks)

# -----------------------------
# CREATE PROMPT
# -----------------------------

prompt = f"""
You are a helpful AI assistant.

Answer the question ONLY using the provided context.

If the answer is not in the context, say:
"I could not find the answer in the document."

Context:
{context}

Question:
{query}

Answer:
"""

# -----------------------------
# SEND TO OLLAMA
# -----------------------------

response = ollama.chat(
    model='llama3',
    messages=[
        {
            'role': 'user',
            'content': prompt
        }
    ]
)

# -----------------------------
# PRINT RESPONSE
# -----------------------------

print("\nAI ANSWER:\n")

print(response['message']['content'])