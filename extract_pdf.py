import sys
from pypdf import PdfReader

def extract_pdf(pdf_path, output_path):
    reader = PdfReader(pdf_path)
    text = "".join(page.extract_text() for page in reader.pages)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

if __name__ == "__main__":
    extract_pdf("NeuralNetworkProject_spring2026.pdf", "pdf_text.txt")
