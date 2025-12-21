import streamlit as st
import requests
from PIL import Image
import io
import os

# Настройка страницы
st.set_page_config(page_title="CIFAR-10 Classifier", layout="centered")

st.title("🖼️ Классификатор изображений ResNet18")
st.write("Загрузи картинку, и нейросеть скажет, что на ней изображено (из 10 классов CIFAR-10).")

# URL FastAPI сервера
API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

# Загрузка файла
uploaded_file = st.file_uploader("Выберите изображение...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Отображаем загруженное фото
    image = Image.open(uploaded_file)
    st.image(image, caption="Загруженное изображение", width='stretch')
    
    # Кнопка для запуска предсказания
    if st.button("Распознать"):
        with st.spinner("Нейросеть думает..."):
            try:
                # Подготовка файла для отправки в FastAPI
                # Превращаем картинку обратно в байты
                img_byte_arr = io.BytesIO()
                image.save(img_byte_arr, format=image.format if image.format else "JPEG")
                img_byte_arr = img_byte_arr.getvalue()
                
                files = {"file": (uploaded_file.name, img_byte_arr, uploaded_file.type)}
                
                # Запрос к бэкенду
                response = requests.post(API_URL, files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # 4. Вывод результата
                    st.success(f"Это **{result['class'].upper()}**!")
                    st.metric("Уверенность", f"{result['confidence']*100:.2f}%")
                    
                    # 5. Красивый график всех вероятностей
                    st.write("### Вероятности по всем классам:")
                    probs = result["all_probabilities"]
                    # Сортируем для красоты
                    sorted_probs = dict(sorted(probs.items(), key=lambda item: item[1], reverse=True))
                    st.bar_chart(sorted_probs)
                    
                else:
                    st.error(f"Ошибка сервера: {response.status_code}")
            except Exception as e:
                st.error(f"Не удалось связаться с бэкендом: {e}")

st.divider()
st.caption("Стек: PyTorch, ResNet18, FastAPI, Streamlit")