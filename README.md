# Chat with your PDFs (Mistral-7B-v0.1)

A small Streamlit web app. You upload one or more PDF files, ask a question in plain words, and a language model writes the answer from the parts of your PDFs that match the question best. In the original setup the model is Mistral-7B-v0.1, called through the Hugging Face Hub.

Project page: https://rafsunsheikh.github.io/chat_with_multiple_docs/

I built this in October 2023 and wrote it up on Medium: [Building a Conversational Web Application for PDF Documents using Mistral-7B-v0.1](https://medium.com/gopenai/building-a-conversational-web-application-for-pdf-documents-using-mistral-7b-v0-1-f132ce75bdcf).

## How it works

1. **Reading.** PyPDF2 pulls the text out of every page of every PDF.
2. **Chunking.** The text is cut into pieces of at most 1000 characters. Each piece shares 200 characters with the one before it, so a sentence on a border is not lost.
3. **Embedding.** Each piece becomes a list of 384 numbers made by `sentence-transformers/all-MiniLM-L6-v2`, running on the CPU.
4. **Index.** The numbers go into a FAISS index kept in memory. Nothing is written to disk.
5. **Answering.** For each question the app finds the 3 closest pieces and gives them, with the chat so far, to the language model. LangChain's `ConversationalRetrievalChain` does this and keeps the chat history.

## Run it

Tested with Python 3.11 on macOS (Apple silicon) using the pinned versions in `requirements.txt`.

```bash
git clone https://github.com/rafsunsheikh/chat_with_multiple_docs.git
cd chat_with_multiple_docs
python3.11 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### With Mistral-7B (the original setup)

Make a Hugging Face access token, then create `.streamlit/secrets.toml` with one line:

```toml
HUGGINGFACEHUB_API_KEY = "your_hugging_face_token"
```

You can set the environment variable `HUGGINGFACEHUB_API_TOKEN` instead. Then start the app:

```bash
streamlit run main.py
```

`.streamlit/secrets.toml` is listed in `.gitignore`, so the token is not committed. Without a token the app shows a clear message instead of crashing.

### Without a token (a small local model)

Set `LOCAL_LLM_MODEL` to a small Hugging Face text-to-text model. It downloads once (about 1 GB for `google/flan-t5-base`) and then runs on your computer:

```bash
LOCAL_LLM_MODEL=google/flan-t5-base streamlit run main.py
```

This model is much weaker than Mistral-7B. It is there so you can try the app with no account.

### Using the app

1. Upload your PDFs in the sidebar.
2. Click **Process** and wait for "Documents processed successfully!".
3. Type a question in the box and press Enter.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q tests
```

The 10 tests use the two sample PDFs in `examples/` (rebuild them with `python examples/make_sample_pdfs.py`). They check reading, page separation, chunk size and overlap, the embedding size, that retrieval puts the right passage in the top 3, that the app refuses with a clear message when there is no token, and that chat text is escaped.

## What was checked, and what was not

On 10 December 2026:

- Installing the pinned versions worked after adding `pyarrow==14.0.2` (newer pyarrow needs NumPy 2).
- The tests passed: `10 passed`.
- The functions in `main.py` answered 6 questions about the sample PDFs with `google/flan-t5-base`: 5 right and 1 wrong (it said "200" when the piece size is 1000 characters).
- The Streamlit app ran in a browser with the same small model: upload, Process, and two questions answered correctly.
- Mistral-7B through the Hugging Face Hub was **not** run, because no token was used. Whether the older `HuggingFaceHub` endpoint in LangChain 0.0.353 still serves this model was not checked.

## Limits

- Scanned PDFs that hold only pictures give no text, so they cannot be searched.
- The index lives in memory. Clicking **Process** again builds a new one.
- With the Mistral-7B setup, your question and the 3 matching passages are sent to the Hugging Face Hub. With a local model nothing leaves your computer after the models are downloaded.

## Files

- `main.py`: the Streamlit app.
- `htmlTemplates.py`: the chat bubble styles.
- `requirements.txt`, `requirements-dev.txt`: pinned packages, and the extra test packages.
- `examples/`: two sample PDFs and the script that makes them.
- `tests/`: the tests.
- `docs/`: the project page.

## Credits

- [Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1) by Mistral AI, Apache 2.0.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) by the sentence-transformers team, Apache 2.0.
- [flan-t5-base](https://huggingface.co/google/flan-t5-base) by Google, Apache 2.0.
- [Streamlit](https://streamlit.io) (Apache 2.0), [LangChain](https://github.com/langchain-ai/langchain) (MIT), [FAISS](https://github.com/facebookresearch/faiss) (MIT), [PyPDF2](https://github.com/py-pdf/pypdf) (BSD 3-Clause).
- The project page uses the Sentient typeface by the Indian Type Foundry, under the ITF Free Font License.

## Licence

MIT. See [LICENSE](LICENSE).

## Contact

For questions or feedback, contact [rafsunsheikh116@gmail.com](mailto:rafsunsheikh116@gmail.com).
