# import sys
# import os
# import streamlit as st
# import torchtext
# torchtext.disable_torchtext_deprecation_warning()
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from audio import environmental, gtzan, speech, urban
# from image import five_model, cifar100, cifar_10
# from text import emotions, imdb_pos_neg, ag_news
#
#
# with st.sidebar:
#     st.header('Модель')
#     name = st.radio('Тандоо', ['Main', 'Speech', 'GTZAN', 'Environmental', 'Urban', 'Five_image', 'cifar10', 'cifar100', 'emotions', 'imdb', 'ag_news'],index=0)
#
#
# if name == 'Main':
#     st.title('🎉 Welcome to My AI Models Site')
#
#
# elif name == 'Speech':
#     speech.detect_audio()
#
#
# elif name == 'GTZAN':
#     gtzan.detect_audio()
#
#
# elif name == 'Environmental':
#     environmental.environmental_audio()
#
#
# elif name == 'Urban':
#     urban.urban_audio()
#
#
# elif name == 'Five_image':
#     five_model.five_model_gr()
#
#
# elif name == 'cifar100':
#     cifar100.cifar_100()
#
#
# elif name == 'cifar10':
#     cifar_10.cifar_10_model()
#
#
# elif name == 'emotions':
#     emotions.emotions_model()
#
#
# elif name == 'imdb':
#     imdb_pos_neg.imdb_model()
#
#
# elif name == 'ag_news':
#     ag_news.news_model()


#OPISANIE
# import sys
# import os
# import streamlit as st
# import torchtext
#
# torchtext.disable_torchtext_deprecation_warning()
#
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#
# from audio import environmental, gtzan, speech, urban
# from image import five_model, cifar100, cifar_10
# from text import emotions, imdb_pos_neg, ag_news
#
# # --- ОПИСАНИЕ МОДЕЛЕЙ ---
# model_info = {
#     "Main": "Главная страница сайта. Здесь находится приветствие и краткое описание проекта.",
#     "Speech": "Модель для распознавания речи и классификации аудио-команд.",
#     "GTZAN": "Классификация музыкальных жанров (рок, хип-хоп, джаз, классика и другие).",
#     "Environmental": "Определение звуков окружения (дождь, ветер, аплодисменты, транспорт).",
#     "Urban": "Классификация городских шумов из набора UrbanSound8K.",
#     "Five_image": "Модель для классификации изображений на 5 категорий.",
#     "cifar10": "Классификация 10 категорий изображений CIFAR-10 (кошка, собака, авто и т.д.).",
#     "cifar100": "Модель CIFAR-100: распознаёт 100 различных категорий изображений.",
#     "emotions": "Определение эмоций человека по тексту.",
#     "imdb": "Sentiment Analysis: определение положительных и отрицательных отзывов IMDB.",
#     "ag_news": "Классификация новостей по четырём категориям (AG News)."
# }
#
# # --- Сайдбар ---
# with st.sidebar:
#     st.header("📦 Выбор модели")
#
#     name = st.radio(
#         "Тандоо",
#         list(model_info.keys()),
#         index=0
#     )
#
#     st.markdown("---")
#     st.subheader("📘 Описание модели")
#     st.info(model_info[name])
#
# # --- Основная логика ---
# if name == 'Main':
#     st.title("🎉 Welcome to My AI Models Site")
#     st.write("""
#     Добро пожаловать!
#     Здесь вы можете протестировать различные модели машинного обучения:
#
#     - Классификация аудио
#     - Распознавание речи
#     - Определение музыки и окружающих шумов
#     - Классификация изображений
#     - Анализ текста и эмоций
#
#     Выберите модель в левом меню, чтобы начать работу.
#     """)
#
# elif name == 'Speech':
#     speech.detect_audio()
#
# elif name == 'GTZAN':
#     gtzan.detect_audio()
#
# elif name == 'Environmental':
#     environmental.environmental_audio()
#
# elif name == 'Urban':
#     urban.urban_audio()
#
# elif name == 'Five_image':
#     five_model.five_model_gr()
#
# elif name == 'cifar100':
#     cifar100.cifar_100()
#
# elif name == 'cifar10':
#     cifar_10.cifar_10_model()
#
# elif name == 'emotions':
#     emotions.emotions_model()
#
# elif name == 'imdb':
#     imdb_pos_neg.imdb_model()
#
# elif name == 'ag_news':
#     ag_news.news_model()

#DASBORD Simple
import sys
import os
import streamlit as st
import torchtext
torchtext.disable_torchtext_deprecation_warning()

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio import environmental, gtzan, speech, urban
from image import five_model, cifar100, cifar_10
from text import emotions, imdb_pos_neg, ag_news


# ---------- КРАСИВЫЕ СТИЛИ ----------
st.markdown("""
<style>
.card {
    padding: 20px;
    border-radius: 15px;
    background: #1f1f1f;
    border: 1px solid #333;
    transition: 0.2s;
    cursor: pointer;
}
.card:hover {
    border: 1px solid #5755f9;
    background: #262626;
}
.card h3 {
    margin-bottom: 10px;
}
.card-icon {
    font-size: 30px;
    margin-bottom: 5px;
}
</style>
""", unsafe_allow_html=True)


# ---------- СТРАНИЦЫ МОДЕЛЕЙ ----------
def page_main():
    st.title("🎉 Welcome to My AI Models Dashboard")
    st.write("""
    Добро пожаловать!
    Ниже представлены все модели нейронных сетей.
    Выберите любую карточку, чтобы открыть модель.
    """)

    cards = [
        ("Speech", "🗣️", "Распознавание речи"),
        ("GTZAN", "🎵", "Жанры музыки"),
        ("Environmental", "🌲", "Звуки окружения"),
        ("Urban", "🏙️", "Городские шумы"),
        ("Five_image", "🖼️", "5-классов изображений"),
        ("cifar10", "🐱", "10 классов изображений"),
        ("cifar100", "🔢", "100 классов изображений"),
        ("emotions", "😊", "Эмоции по тексту"),
        ("imdb", "🎬", "Sentiment анализ IMDB"),
        ("ag_news", "📰", "Классификация новостей"),
    ]

    col1, col2 = st.columns(2)

    for i, (key, icon, desc) in enumerate(cards):
        column = col1 if i % 2 == 0 else col2
        with column:
            if st.button(f"{icon}  {desc}", key=key):
                st.session_state["page"] = key


def router():
    page = st.session_state.get("page", "Main")

    if page == "Main":
        page_main()

    elif page == "Speech":
        speech.detect_audio()

    elif page == "GTZAN":
        gtzan.detect_audio()

    elif page == "Environmental":
        environmental.environmental_audio()

    elif page == "Urban":
        urban.urban_audio()

    elif page == "Five_image":
        five_model.five_model_gr()

    elif page == "cifar10":
        cifar_10.cifar_10_model()

    elif page == "cifar100":
        cifar100.cifar_100()

    elif page == "emotions":
        emotions.emotions_model()

    elif page == "imdb":
        imdb_pos_neg.imdb_model()

    elif page == "ag_news":
        ag_news.news_model()

    st.markdown("---")
    st.button("🏠 Вернуться в меню", on_click=lambda: st.session_state.update({"page": "Main"}))


# ---------- ЗАПУСК ----------
router()

#
# import sys
# import os
# import streamlit as st
# import torchtext
# torchtext.disable_torchtext_deprecation_warning()
#
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#
# from audio import environmental, gtzan, speech, urban
# from image import five_model, cifar100, cifar_10
# from text import emotions, imdb_pos_neg, ag_news
#
#
# # ----------------------------------------------------------
# #        ✨ 3D TILT CARD CSS + JS
# # ----------------------------------------------------------
# st.markdown("""
# <style>
# .dashboard {
#     display: flex;
#     flex-wrap: wrap;
#     gap: 20px;
# }
#
# .tilt-card {
#     width: 100%;
#     padding: 25px;
#     background: #1a1a1a;
#     border-radius: 18px;
#     border: 1px solid #333;
#     transition: 0.2s ease;
#     box-shadow: 0 0 0 rgba(0,0,0,0);
#     cursor: pointer;
#     transform-style: preserve-3d;
#     perspective: 800px;
# }
#
# .tilt-card:hover {
#     border: 1px solid #6a5acd;
#     box-shadow: 0 12px 35px rgba(106, 90, 205, 0.25);
# }
#
# .card-icon {
#     font-size: 34px;
# }
#
# .card-title {
#     font-size: 20px;
#     font-weight: 600;
#     margin-top: 10px;
# }
#
# .card-desc {
#     opacity: 0.8;
#     font-size: 14px;
# }
#
# .tilt-wrapper {
#     perspective: 900px;
# }
#
# </style>
#
# <script>
# document.addEventListener("DOMContentLoaded", function(){
#     const cards = document.querySelectorAll('.tilt-card');
#     cards.forEach(card => {
#         card.addEventListener('mousemove', (e) => {
#             const rect = card.getBoundingClientRect();
#             const x = e.clientX - rect.left - rect.width/2;
#             const y = e.clientY - rect.top - rect.height/2;
#             card.style.transform = `rotateY(${x/20}deg) rotateX(${-y/20}deg) scale(1.03)`;
#         });
#         card.addEventListener('mouseleave', () => {
#             card.style.transform = "rotateY(0deg) rotateX(0deg) scale(1)";
#         });
#     });
# });
# </script>
# """, unsafe_allow_html=True)
#
#
#
# # ----------------------------------------------------------
# #          ✨ ПАНЕЛЬ DASHBOARD
# # ----------------------------------------------------------
# def dashboard():
#     st.title("✨ AI Models Dashboard — 3D Edition")
#     st.write("Выберите модель — карточки в 3D!")
#
#     model_cards = [
#         ("Speech", "🗣️", "Распознавание речи"),
#         ("GTZAN", "🎵", "Классификация музыкальных жанров"),
#         ("Environmental", "🌲", "Определение звуков окружения"),
#         ("Urban", "🏙️", "Городские шумы"),
#         ("Five_image", "🖼️", "Классификация изображений (5 классов)"),
#         ("cifar10", "🐱", "10 классов CIFAR-10"),
#         ("cifar100", "🔢", "100 классов CIFAR-100"),
#         ("emotions", "😊", "Эмоции по тексту"),
#         ("imdb", "🎬", "Sentiment IMDB"),
#         ("ag_news", "📰", "Классификация новостей"),
#     ]
#
#     col1, col2 = st.columns(2)
#
#     for i, (key, icon, desc) in enumerate(model_cards):
#         col = col1 if i % 2 == 0 else col2
#         with col:
#             html = f"""
#             <div class="tilt-wrapper">
#                 <div class="tilt-card" onclick="fetch('/?model={key}', {{method: 'POST'}})">
#                     <div class="card-icon">{icon}</div>
#                     <div class="card-title">{key}</div>
#                     <div class="card-desc">{desc}</div>
#                 </div>
#             </div>
#             """
#             if st.button("", key=f"{key}_btn", help=f"Open {key}"):
#                 st.session_state["page"] = key
#             st.markdown(html, unsafe_allow_html=True)
#             st.markdown("<br>", unsafe_allow_html=True)
#
#
#
# # ----------------------------------------------------------
# #              ✨ ROUTER
# # ----------------------------------------------------------
# def router():
#     page = st.session_state.get("page", "Main")
#
#     if page == "Main":
#         dashboard()
#
#     elif page == "Speech":
#         speech.detect_audio()
#
#     elif page == "GTZAN":
#         gtzan.detect_audio()
#
#     elif page == "Environmental":
#         environmental.environmental_audio()
#
#     elif page == "Urban":
#         urban.urban_audio()
#
#     elif page == "Five_image":
#         five_model.five_model_gr()
#
#     elif page == "cifar10":
#         cifar_10.cifar_10_model()
#
#     elif page == "cifar100":
#         cifar100.cifar_100()
#
#     elif page == "emotions":
#         emotions.emotions_model()
#
#     elif page == "imdb":
#         imdb_pos_neg.imdb_model()
#
#     elif page == "ag_news":
#         ag_news.news_model()
#
#     st.markdown("---")
#     st.button("🏠 Назад в меню", on_click=lambda: st.session_state.update({"page": "Main"}))
#
#
# # ----------------------------------------------------------
# #                  ✨ RUN
# # ----------------------------------------------------------
# router()
#
