import sys
import os
import streamlit as st
import torchtext

torchtext.disable_torchtext_deprecation_warning()

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio import environmental, gtzan, speech, urban
from image import five_model, cifar100, cifar_10, kyrgyz_26
from text import emotions, imdb_pos_neg, ag_news

model_info = {
    "Main": "Главная страница сайта. Здесь находится приветствие и краткое описание проекта.",
    "Speech": "Модель для распознавания речи и классификации аудио-команд.",
    "GTZAN": "Классификация музыкальных жанров (рок, хип-хоп, джаз, классика и другие).",
    "Environmental": "Определение звуков окружения (дождь, ветер, аплодисменты, транспорт).",
    "Urban": "Классификация городских шумов из набора UrbanSound8K.",
    "Five_image": "Модель для классификации изображений на 5 категорий.",
    "cifar10": "Классификация 10 категорий изображений CIFAR-10 (кошка, собака, авто и т.д.).",
    "cifar100": "Модель CIFAR-100: распознаёт 100 различных категорий изображений.",
    "emotions": "Определение эмоций человека по тексту.",
    "imdb": "Sentiment Analysis: определение положительных и отрицательных отзывов IMDB.",
    "ag_news": "Классификация новостей по четырём категориям (AG News).",
    "26_image": "Модель для классификации изображений на 26 категорий.",
}

with st.sidebar:
    st.header("📦 Выбор модели")

    name = st.radio(
        "Тандоо",
        list(model_info.keys()),
        index=0
    )

    st.markdown("---")
    st.subheader("📘 Описание модели")
    st.info(model_info[name])

if name == 'Main':
    st.title("🎉 Welcome to My AI Models Site")
    st.write("""
    Добро пожаловать!
    Здесь вы можете протестировать различные модели машинного обучения:

    - Классификация аудио
    - Распознавание речи
    - Определение музыки и окружающих шумов
    - Классификация изображений
    - Анализ текста и эмоций

    Выберите модель в левом меню, чтобы начать работу.
    """)

elif name == 'Speech':
    speech.detect_audio()

elif name == 'GTZAN':
    gtzan.detect_audio()

elif name == 'Environmental':
    environmental.environmental_audio()

elif name == 'Urban':
    urban.urban_audio()

elif name == 'Five_image':
    five_model.five_model_gr()

elif name == 'cifar100':
    cifar100.cifar_100()

elif name == 'cifar10':
    cifar_10.cifar_10_model()

elif name == '26_image':
    kyrgyz_26.twenty_six_model_rgb()


elif name == 'emotions':
    emotions.emotions_model()

elif name == 'imdb':
    imdb_pos_neg.imdb_model()

elif name == 'ag_news':
    ag_news.news_model()