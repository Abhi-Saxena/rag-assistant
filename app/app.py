import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
import ollama
import os

# -----------------------------
# PAGE TITLE
# -----------------------------

st.title("AI RAG Document Assistant")

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# INITIALIZE CHROMADB
# -----------------------------

client = chromadb.PersistentClient(path="chroma_db")

# Delete old collection to avoid duplicate ID errors
try:
    client.delete_collection("pdf_collection")
except:
    pass

# Create fresh collection
collection = client.get_or_create_collection(
    name="pdf_collection"
)

# -----------------------------
# PDF UPLOAD
# -----------------------------

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)

# -----------------------------
# PROCESS PDF
# -----------------------------

if uploaded_file is not None:

    # Save uploaded PDF temporarily
    temp_path = f"temp_{uploaded_file.name}"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded successfully.")

    # Read PDF
    reader = PdfReader(temp_path)

    text = ""

    for page in reader.pages:
        text += page.extract_text()

    # Chunking
    chunk_size = 500

    chunks = []

    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)

    # Generate embeddings
    embeddings = model.encode(chunks)

    # Store in ChromaDB
    for index, chunk in enumerate(chunks):

        collection.add(
            documents=[chunk],
            embeddings=[embeddings[index].tolist()],
            ids=[f"{uploaded_file.name}_{index}"]
        )

    st.success("Embeddings stored in ChromaDB.")

    # Remove temp file
    os.remove(temp_path)

# -----------------------------
# QUESTION INPUT
# -----------------------------

query = st.text_input("Ask a question about the document")

# -----------------------------
# PROCESS QUESTION
# -----------------------------

if query:

    # Generate query embedding
    query_embedding = model.encode(query)

    # Retrieve relevant chunks
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=3
    )

    retrieved_chunks = results['documents'][0]

    # Build context
    context = "\n\n".join(retrieved_chunks)

    # Prompt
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

    # Send to Ollama
    response = ollama.chat(
        model='llama3',
        messages=[
            {
                'role': 'user',
                'content': prompt
            }
        ]
    )

    # Display answer
    st.subheader("AI Answer")

    st.write(response['message']['content'])