# 🖼️ Image Identifier Service (ResNet18)

![CI/CD Pipeline](https://github.com/W1zard70r/Image_identifier/actions/workflows/main.yml/badge.svg)
![Python Version](https://img.shields.io/badge/python-3.12-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

Энд-ту-энд сервис для классификации изображений на базе архитектуры **ResNet18** и датасета **CIFAR-10**. Проект включает в себя полный цикл: от обучения модели в Jupyter Notebook до деплоя микросервисной архитектуры.

## 🚀 Основные возможности
- **Deep Learning:** Классификация 10 типов объектов с использованием Transfer Learning.
- **REST API:** Высокопроизводительный асинхронный бэкенд на **FastAPI**.
- **Интерактивный UI:** Веб-интерфейс на **Streamlit** с визуализацией вероятностей.
- **Логирование в БД:** Хранение истории предсказаний в **PostgreSQL**.
- **CI/CD:** Автоматическая проверка кода (Linter, Tests, Docker Build) через GitHub Actions.
- **Контейнеризация:** Упаковка всей системы в **Docker Compose**.

---

## 🖥️ Интерфейс приложения

Ниже представлен процесс работы с веб-интерфейсом Streamlit: от загрузки изображения до получения результата классификации.

#### 1. Загрузка изображения и превью
![Интерфейс загрузки](docs/page1_screen.png)

#### 2. Результат классификации и визуализация вероятностей
![Результат предсказания](docs/page2_screen.png)

---

## 🏗️ Архитектура системы
Проект реализован по канонам микросервисной архитектуры:
1. **Backend (FastAPI):** Инференс модели PyTorch и API.
2. **Frontend (Streamlit):** Клиентский интерфейс.
3. **Database (PostgreSQL):** Хранилище логов.

---

## 🛠 Стек технологий
- **ML/DL:** PyTorch, Torchvision
- **Backend:** FastAPI, SQLAlchemy (Async), Uvicorn
- **Frontend:** Streamlit
- **DevOps/QA:** Docker, GitHub Actions, Pytest, Ruff (Linter)
- **Управление зависимостями:** [uv](https://github.com/astral-sh/uv)

---

## 📦 Инструкция по запуску

### 1. Подготовка (Обучение модели)
Веса модели (`.pth`) генерируются вручную:
1. Установите зависимости: `uv sync`
2. Запустите ноутбук `notebooks/train.ipynb`. Файл сохранится в `models/cifar_resnet18.pth`.

### 2. Запуск проекта
Выполните в корне проекта:
```bash
docker compose up --build
```
- **Frontend:** [http://localhost:8501](http://localhost:8501)
- **API (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)

### 3. Запуск тестов и линтера
Локальная проверка качества кода:
```bash
uvx ruff check .         # Линтер
uv run pytest tests/     # Юнит-тесты
```

---

## 📊 Работа с данными
Система автоматически сохраняет каждое предсказание. Просмотреть данные можно через любой SQL-клиент (DBeaver) с параметрами из `docker-compose.yml`.

#### Логи предсказаний в СУБД (DBeaver)
![Скриншот базы данных](docs/dbeaver_screen.png)

---

## 📈 Roadmap
- [x] **CI/CD:** Настройка автоматических проверок через GitHub Actions.
- [ ] **Explainable AI:** Интеграция Grad-CAM для визуализации "внимания" нейросети.
- [ ] **Optimization:** Конвертация модели в ONNX для ускорения инференса.
- [ ] **Monitoring:** Сбор метрик через Prometheus и Grafana.

---

## 👨‍💻 Автор
Силков Александр — [@W1zard70](https://github.com/W1zard70)
