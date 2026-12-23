# 5 AI-проектов на Python (Weekend AI Labs)

Практическая реализация 5 прикладных проектов из гайда *«5 AI-проектов, которые ты можешь собрать за выходные на Python»*, адаптированная под локальный запуск в Ubuntu (**Ollama** + Open-Source библиотеки + **Streamlit**).

## Быстрый старт
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Состав репозитория и запуск проектов
1. **Проект 1 — Голосовой AI-ассистент (`project_01_voice_assistant/app.py`):** распознавание речи (`SpeechRecognition`) -> генерация ответа (`Ollama`) -> синтез голоса (`gTTS`).
   Запуск: `streamlit run project_01_voice_assistant/app.py`
2. **Проект 2 — Чат-бот для документов (`project_02_doc_rag/app.py`):** локальный RAG по `PDF / TXT / MD` (`pypdf` + `TF-IDF` + `Ollama`).
   Запуск: `streamlit run project_02_doc_rag/app.py`
3. **Проект 3 — Генератор изображений по тексту (`project_03_text_to_image/app.py`):** генерация по промпту + автономный fallback-рендер (`Pillow`).
   Запуск: `streamlit run project_03_text_to_image/app.py`
4. **Проект 4 — Автоописание изображений (`project_04_image_captioning/app.py`):** анализ характеристик (`Pillow`) + описание через Ollama Vision (`moondream` / `llava`).
   Запуск: `streamlit run project_04_image_captioning/app.py`
5. **Проект 5 — Авто-суммаризатор текста (`project_05_text_summarizer/app.py`):** `TL;DR-генератор` с разбивкой длинных текстов на фрагменты (Map-Reduce).
   Запуск: `streamlit run project_05_text_summarizer/app.py`
