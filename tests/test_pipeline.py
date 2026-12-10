"""Tests for the PDF reading, chunking and retrieval steps in main.py.

The retrieval test downloads the small embedding model all-MiniLM-L6-v2
(about 90 MB) the first time. No Hugging Face token and no 7B model are needed.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.pop("HUGGINGFACEHUB_API_TOKEN", None)
os.environ.pop("LOCAL_LLM_MODEL", None)

import main  # noqa: E402

EXAMPLES = ROOT / "examples"
PDFS = [EXAMPLES / "how-it-works.pdf", EXAMPLES / "mit-licence.pdf"]


def open_pdfs():
    return [open(p, "rb") for p in PDFS]


def test_reads_text_from_every_pdf():
    text = main.get_pdf_text(open_pdfs())
    assert "How the app works" in text
    assert "MIT License" in text


def test_pages_are_separated_by_a_newline():
    text = main.get_pdf_text(open_pdfs())
    # before the fix the two files were glued as "pieces only.MIT License"
    assert "pieces only.\nMIT License" in text


def test_chunks_are_at_most_1000_characters_and_overlap():
    text = main.get_pdf_text(open_pdfs())
    chunks = main.get_text_chunks(text)
    assert len(chunks) >= 3
    assert all(len(c) <= 1000 for c in chunks)
    # neighbouring chunks share text because chunk_overlap is 200
    assert any(chunks[i][-50:] in chunks[i + 1] for i in range(len(chunks) - 1))


@pytest.fixture(scope="module")
def vectorstore():
    text = main.get_pdf_text(open_pdfs())
    return main.get_vectorstore(main.get_text_chunks(text))


def test_embeddings_have_384_numbers(vectorstore):
    assert vectorstore.index.d == 384


# The app hands the 3 closest passages to the model, so the right passage must be
# among those 3.
@pytest.mark.parametrize("question, expected", [
    ("Can I sell copies of the software?", "sublicense, and/or sell"),
    ("Is the software provided with a warranty?", "WITHOUT WARRANTY"),
    ("How big is each piece of text?", "1000 characters"),
    ("Which model writes the answer?", "Mistral-7B-v0.1"),
])
def test_retrieval_finds_the_right_passage(vectorstore, question, expected):
    top = vectorstore.as_retriever(search_kwargs={"k": 3}).get_relevant_documents(question)
    assert any(expected in doc.page_content for doc in top)


def test_without_a_token_the_chain_is_refused_with_the_reason(vectorstore):
    with pytest.raises(main.MissingTokenError, match="No Hugging Face token found"):
        main.get_conversation_chain(vectorstore)


def test_chat_text_is_escaped_not_run_as_html():
    from htmlTemplates import bot_template
    out = main.render_message(bot_template, '<img src=x onerror="alert(1)">')
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in out
    assert "<img src=x" not in out
