"""Make the two small sample PDFs used by the tests and the demo.

Both texts are part of this repository: the MIT licence (LICENSE) and a short
note on how the app works, written for this example. Needs fpdf2.

    python examples/make_sample_pdfs.py
"""
from pathlib import Path

from fpdf import FPDF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

HOW_IT_WORKS = """How the app works

Step one, reading. The app opens every PDF you upload and pulls out the text of each page with PyPDF2. Scanned pages that hold only pictures give no text, so they cannot be searched.

Step two, chunking. The text is cut into pieces of at most 1000 characters. Each piece shares 200 characters with the piece before it, so a sentence that falls on a border is not lost.

Step three, embedding. Every piece is turned into a list of 384 numbers by the sentence-transformers model all-MiniLM-L6-v2, running on the CPU. Pieces with similar meaning get similar numbers.

Step four, the index. The numbers go into a FAISS index kept in memory. Nothing is written to disk, so the index is rebuilt each time you click Process.

Step five, answering. When you ask a question, the app finds the three pieces closest to it and passes them, with the chat so far, to the language model. In the original setup the model is Mistral-7B-v0.1, called through the Hugging Face Hub with your own token. The model writes the answer from those three pieces only.
"""


def write_pdf(path, text):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for paragraph in text.strip().split("\n\n"):
        pdf.multi_cell(0, 6, paragraph.replace("\n", " "))
        pdf.ln(3)
    pdf.output(str(path))


if __name__ == "__main__":
    write_pdf(HERE / "how-it-works.pdf", HOW_IT_WORKS)
    write_pdf(HERE / "mit-licence.pdf", (ROOT / "LICENSE").read_text())
    print("wrote", HERE / "how-it-works.pdf", "and", HERE / "mit-licence.pdf")
