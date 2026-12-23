import os
import requests
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "qwen2.5:0.5b")

st.set_page_config(page_title="RAG Чат-бот по документам", page_icon="📄")
st.title("📄 Проект 2: Чат-бот для ваших документов (RAG)")

def extract_text(uploaded_file) -> str:
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.getvalue().decode("utf-8", errors="ignore")

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    clean = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(clean):
        chunks.append(clean[start : start + chunk_size])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]

def retrieve_top_chunks(query: str, chunks: list[str], top_k: int = 3) -> list[str]:
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(chunks + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    top_indices = scores.argsort()[::-1][:top_k]
    return [chunks[i] for i in top_indices if scores[i] > 0]

def ask_rag_ollama(question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    prompt = (
        "Ответь на вопрос, используя ТОЛЬКО приведённый ниже контекст из документа.\n"
        "Если ответа нет в контексте, честно напиши 'В документе нет ответа на этот вопрос'.\n\n"
        f"КОНТЕКСТ:\n{context}\n\nВОПРОС: {question}"
    )
    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        timeout=60,
        json={
            "model": LOCAL_MODEL,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 250, "repeat_penalty": 1.15},
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()

uploaded = st.file_uploader("Загрузите PDF, TXT или MD файл", type=["pdf", "txt", "md"])
question = st.text_input("Задайте вопрос по содержимому документа:")

if uploaded and question:
    raw_text = extract_text(uploaded)
    chunks = chunk_text(raw_text)
    st.caption(f"Документ разбит на {len(chunks)} фрагментов (чанков).")
    hits = retrieve_top_chunks(question, chunks)
    if not hits:
        st.warning("Подходящих фрагментов не найдено.")
    else:
        with st.expander("Найденные фрагменты контекста"):
            for idx, h in enumerate(hits, 1):
                st.markdown(f"**Фрагмент {idx}:** {h}")
        with st.spinner("Генерирую ответ по документу..."):
            st.write("**Ответ:**", ask_rag_ollama(question, hits))
