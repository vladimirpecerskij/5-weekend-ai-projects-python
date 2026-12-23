import base64
import io
import os
import requests
import streamlit as st
from PIL import Image, ImageStat

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
VISION_MODEL = os.environ.get("VISION_MODEL", "moondream")

st.set_page_config(page_title="Автоописание изображений", page_icon="🖼️")
st.title("🖼️ Проект 4: Автоописание изображений (Image Captioning)")

def caption_with_ollama_vision(img_bytes: bytes, model_name: str) -> str:
    """Отправляет изображение в локальную Vision-модель Ollama (moondream / llava)."""
    b64_img = base64.b64encode(img_bytes).decode("utf-8")
    resp = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        timeout=90,
        json={
            "model": model_name,
            "prompt": "Describe this image concisely in 1-2 sentences.",
            "images": [b64_img],
            "stream": False,
        },
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()

def analyze_image_stats(img: Image.Image) -> dict:
    """Базовый локальный анализ изображения средствами Pillow (работает мгновенно на CPU)."""
    rgb = img.convert("RGB")
    stat = ImageStat.Stat(rgb)
    r, g, b = [round(x, 1) for x in stat.mean]
    brightness = round((0.299 * r + 0.587 * g + 0.114 * b) / 255 * 100, 1)
    return {
        "resolution": f"{img.width}x{img.height}",
        "mode": img.mode,
        "avg_rgb": (r, g, b),
        "brightness_pct": f"{brightness}%",
    }

uploaded = st.file_uploader("Загрузите изображение (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
vision_model = st.text_input("Имя Vision-модели в Ollama (например, moondream или llava):", value=VISION_MODEL)

if uploaded:
    raw_bytes = uploaded.getvalue()
    image = Image.open(io.BytesIO(raw_bytes))
    st.image(image, caption=uploaded.name, use_container_width=True)

    stats = analyze_image_stats(image)
    st.subheader("1. Базовые характеристики изображения (Pillow):")
    st.json(stats)

    if st.button("Сгенерировать текстовое описание (Caption)"):
        with st.spinner(f"Анализирую изображение через {vision_model}..."):
            try:
                caption = caption_with_ollama_vision(raw_bytes, vision_model)
                st.subheader("2. Описание от Vision-модели:")
                st.success(caption)
            except Exception as exc:
                st.warning(
                    f"Локальная Vision-модель '{vision_model}' не запущена в Ollama ({exc}). "
                    f"Чтобы включить нейросетевое описание, выполните: `ollama pull {vision_model}`."
                )
