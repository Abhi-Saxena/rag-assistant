from pypdf import PdfReader

pdf_path = "data/pdfs/Abhishek-Saxena-CV.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    text += page.extract_text()

print("\nEXTRACTED TEXT:\n")
print(text)