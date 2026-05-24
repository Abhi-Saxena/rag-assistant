from pypdf import PdfReader

# Load PDF
pdf_path = "data/pdfs/Abhishek-Saxena-CV.pdf"

reader = PdfReader(pdf_path)

text = ""

# Extract text from all pages
for page in reader.pages:
    text += page.extract_text()

# Chunk settings
chunk_size = 500

# Store chunks
chunks = []

# Create chunks
for i in range(0, len(text), chunk_size):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

# Print chunks
for index, chunk in enumerate(chunks):
    print(f"\n--- CHUNK {index + 1} ---\n")
    print(chunk)