FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dépendances (couche mise en cache)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Code de l'API, modèle entraîné et interface web
COPY app.py model_pipeline.py classifier.joblib ui.html client_exemple.json ./

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
