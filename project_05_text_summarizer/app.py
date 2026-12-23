import os
import requests
import streamlit as st

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "qwen2.5:0.5b")

st.set_page_config(page_title="TL;DR Авто-суммаризатор", page_icon="📝")
st.title("📝 Проект 5: Авто-суммаризация текста (TL;DR-генератор)")

def split_into_chunks(text: str, max_chars: int = 1800) -> list[str]:
    """Разбивает длинный текст на фрагменты по абзацам/предложениям (стр. 19 гайда)."""
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    chunks, current = [], ""
    for p in paragraphs:
        if len(current) + len(p) + 1 <= max_chars:
            current = f"{current}\n{p}".strip()
        else:
            if current:
                chunks.append(current)
            current = p[:max_chars]
    if current:
        chunks.append(current)
    return chunks

def ollama_summarize(text: str, style: str) -> str:
    instruction = (
        "Сделай краткую выжимку (TL;DR) в виде 3-5 маркированных пунктов на русском языке."
        if style == "Список тезисов (Bullet points)"
        else "Сделай связный краткий пересказ (TL;DR) в 2-3 предложениях на русском языке."
    )
    prompt = f"{instruction}\nИспользуй ТОЛЬКО факты из текста ниже, ничего не выдумывай.\n\nТЕКСТ:\n{text}"
    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        timeout=90,
        json={
            "model": LOCAL_MODEL,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 250, "repeat_penalty": 1.15},
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()

raw_text = st.text_area("Вставьте длинную статью, конспект или расшифровку видео:", height=220)
style = st.radio("Формат резюме:", ["Связный абзац (2–3 предложения)", "Список тезисов (Bullet points)"])

if st.button("Сгенерировать TL;DR") and raw_text.strip():
    chunks = split_into_chunks(raw_text)
    st.caption(f"Исходный объём: {len(raw_text)} симв. | Фрагментов для обработки: {len(chunks)}")

    with st.spinner("Суммаризирую текст через локальную Ollama..."):
        if len(chunks) == 1:
            final_summary = ollama_summarize(chunks[0], style)
        else:
            # Map-Reduce: сначала сжимаем каждый фрагмент, затем объединяем итог
            partials = [ollama_summarize(ch, "Связный абзац (2–3 предложения)") for ch in chunks]
            final_summary = ollama_summarize("\n\n".join(partials), style)

    compression = round((1 - len(final_summary) / max(len(raw_text), 1)) * 100, 1)
    st.subheader("Итоговое резюме (TL;DR):")
    st.success(final_summary)
    st.caption(f"Итоговый размер: {len(final_summary)} симв. (сжатие на {compression}%)")
