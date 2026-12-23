# Document Q&A (RAG)

**Live demo:** https://goutham-rag.streamlit.app/

Ask questions about a PDF and get answers with page citations.

**Stack:** Python, ChromaDB, BGE embeddings, Streamlit, FreeLLMAPI

## How it works
PDF text is split into overlapping chunks and embedded. The 4 closest chunks
are sent to an LLM, which is told to answer only from them.

## Run
1. Start FreeLLMAPI and set `FREELLM_KEY` to your unified key.
2. `pip install openai chromadb sentence-transformers pypdf streamlit`
3. `streamlit run app.py`

## Limitations
- Scanned or image-only PDFs need OCR.
- Previously indexed documents stay in the index.
- Accuracy has not been formally evaluated yet.
