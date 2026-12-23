import streamlit as st
from rag import ingest, ask

st.title("Document Q&A")
f = st.file_uploader("Upload a PDF", type="pdf")
if f and st.button("Index"):
    ingest(f, f.name)
    st.success("Indexed")
q = st.text_input("Question")
if q:
    answer, sources = ask(q)
    st.write(answer)
    for i, s in enumerate(sources, 1):
        st.caption(f"[{i}] {s['source']}, page {s['page']}")