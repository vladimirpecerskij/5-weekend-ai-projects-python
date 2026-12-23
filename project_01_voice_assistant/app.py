import io
import os
import requests
import speech_recognition as sr
import streamlit as st
from gtts import gTTS

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "qwen2.5:0.5b")

st.set_page_config(page_title="Голосовой AI-ассистент", page_icon="🎙️")
st.title("🎙️ Проект 1: Голосовой AI-ассистент")

def transcribe_audio(wav_bytes: bytes) -> str:
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
        audio_data = recognizer.record(source)
    return recognizer.recognize_google(audio_data, language="ru-RU")

def ask_ollama(prompt: str) -> str:
    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        timeout=60,
        json={
            "model": LOCAL_MODEL,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 200, "repeat_penalty": 1.15},
            "messages": [
                {"role": "system", "content": "Ты голосовой ассистент. Отвечай кратко и по-русски."},
                {"role": "user", "content": prompt},
            ],
        },
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()

def synthesize_speech(text: str) -> bytes:
    buf = io.BytesIO()
    gTTS(text=text, lang="ru").write_to_fp(buf)
    buf.seek(0)
    return buf.read()

audio_input = st.audio_input("Запишите вопрос голосом")
text_fallback = st.text_input("Или введите вопрос текстом:")

user_text = transcribe_audio(audio_input.getvalue()) if audio_input else (text_fallback or None)
if user_text:
    st.write("**Запрос:**", user_text)
    reply = ask_ollama(user_text)
    st.write("**Ответ:**", reply)
    st.audio(synthesize_speech(reply), format="audio/mp3")
