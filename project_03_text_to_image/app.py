import io
import urllib.parse
import requests
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="Генератор изображений по тексту", page_icon="🎨")
st.title("🎨 Проект 3: Генератор изображений (Text-to-Image)")

prompt = st.text_input(
    "Опишите изображение (на английском для лучшего качества):",
    value="Sunrise over a Scottish landscape, oil painting style",
)
width = st.select_slider("Ширина (px):", options=[512, 768, 1024], value=768)
height = st.select_slider("Высота (px):", options=[512, 768], value=512)
seed = st.number_input("Seed (число для воспроизводимости):", min_value=1, max_value=999999, value=42)

def generate_image_api(text_prompt: str, w: int, h: int, seed_val: int) -> Image.Image:
    """Генерация через бесплатный HTTP-эндпоинт диффузионной модели (без локальной GPU)."""
    encoded = urllib.parse.quote(text_prompt)
    url = f"https://pollinations.ai{encoded}?width={w}&height={h}&seed={seed_val}&nologo=true"
    resp = requests.get(url, timeout=45)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content))

def fallback_preview(text_prompt: str, w: int, h: int) -> Image.Image:
    """Локальный fallback через Pillow, если внешний API недоступен."""
    img = Image.new("RGB", (w, h), color=(24, 34, 56))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, w - 20, h - 20], outline=(80, 180, 250), width=3)
    draw.text((40, 50), "Offline Preview (No GPU / API unreachable)", fill=(255, 220, 100))
    draw.text((40, 100), f"Prompt: {text_prompt[:70]}", fill=(230, 240, 255))
    return img

if st.button("Сгенерировать изображение"):
    with st.spinner("Генерирую изображение..."):
        try:
            image = generate_image_api(prompt, width, height, int(seed))
            st.success("Изображение успешно сгенерировано!")
        except Exception as exc:
            st.warning(f"Внешний API недоступен ({exc}), показан локальный превью-рендер.")
            image = fallback_preview(prompt, width, height)

        st.image(image, caption=prompt, use_container_width=True)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        st.download_button("Скачать PNG", data=buf.getvalue(), file_name="generated.png", mime="image/png")
