import streamlit as st

from rag import ingest, ask, new_store

if "store" not in st.session_state:
    st.session_state.store = new_store()

st.title("Document Q&A")
st.caption("Don't upload private files. Text is sent to a third-party LLM.")
f = st.file_uploader("Upload a PDF", type="pdf")
if f and st.button("Index"):
    if ingest(f, f.name, store=st.session_state.store):
        st.success("Indexed")
    else:
        st.error("No readable text. Scanned PDFs need OCR.")
q = st.text_input("Question")
if q:
    answer, sources = ask(q, store=st.session_state.store)
    st.write(answer)
    for i, s in enumerate(sources, 1):
        st.caption(f"[{i}] {s['source']}, page {s['page']}")