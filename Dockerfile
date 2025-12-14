# Базовый образ Python slim
FROM python:3.10-slim

# Настройки Python
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Рабочая директория
WORKDIR /app

# Установка системных зависимостей
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    gcc \
    g++ \
    curl \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Копируем и устанавливаем Python-зависимости
COPY req.txt .
RUN pip install --no-cache-dir -r req.txt

# Копируем исходники и архив моделей
COPY main.py .
COPY models.tar.gz .
COPY audio/ audio/
COPY image/ image/
COPY text/ text/

# Распаковываем архив моделей и удаляем архив
RUN tar -xzf models.tar.gz && rm models.tar.gz

# Открываем порт Streamlit
EXPOSE 8501

# Команда запуска Streamlit
CMD ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
