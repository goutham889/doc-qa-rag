import os
import chromadb
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

client = OpenAI(base_url="http://127.0.0.1:31415/v1",
                api_key=os.environ["FREELLM_KEY"])
emb = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient("db").get_or_create_collection(
    "docs", metadata={"hnsw:space": "cosine"})

def ingest(file, name, size=800, overlap=150):
    for p, page in enumerate(PdfReader(file).pages, 1):
        text = page.extract_text() or ""
        for i in range(0, len(text), size - overlap):
            chunk = text[i:i + size]
            col.upsert(ids=[f"{name}-{p}-{i}"], documents=[chunk],
                       embeddings=[emb.encode(chunk).tolist()],
                       metadatas=[{"source": name, "page": p}])

def ask(q, k=4):
    r = col.query(query_embeddings=[emb.encode(q).tolist()], n_results=k)
    docs, meta = r["documents"][0], r["metadatas"][0]
    if not docs:
        return "No text found. Index a text-based PDF first.", []
    ctx = "\n\n".join(f"[{i}] {d}" for i, d in enumerate(docs, 1))
    prompt = ("Answer only from the context and cite like [1]. "
              "If the answer isn't there, say you don't know.\n\n"
              f"{ctx}\n\nQuestion: {q}")
    res = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": prompt}])
    return res.choices[0].message.content, meta