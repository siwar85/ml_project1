"""
app.py
API REST FastAPI exposant la fonction predict() du modèle Churn Modelling,
avec une interface web de test sur /ui.
"""

import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from model_pipeline import load_model, predict_model

MODEL_PATH = "classifier.joblib"
EXAMPLE_PATH = "client_exemple.json"
UI_PATH = "ui.html"

MESSAGES = {
    0: "Le client va rester à la banque.",
    1: "Attention : le client risque de quitter la banque.",
}

app = FastAPI(title="API Churn Modelling", version="1.1")

# Chargement du modèle entraîné depuis le disque, une seule fois au démarrage
model = load_model(MODEL_PATH)


@app.get("/")
def home():
    """Vérifie que l'API fonctionne."""
    return {"message": "API Churn Modelling opérationnelle"}


@app.get("/features")
def features():
    """Retourne les caractéristiques attendues par le modèle et des exemples."""
    columns = [str(name) for name in model.feature_names_in_]
    example = {}
    if os.path.exists(EXAMPLE_PATH):
        with open(EXAMPLE_PATH, encoding="utf-8") as file:
            example = json.load(file)
    return {"features": columns, "example": example}


@app.get("/ui", include_in_schema=False)
def ui():
    """Interface web de test de la prédiction."""
    return FileResponse(UI_PATH)


@app.post("/predict")
def predict(features: dict):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args: features (dict): dictionnaire contenant les caractéristiques du client.
    Returns: dict: la prédiction (0 ou 1) et un message explicatif.
    Raises: HTTPException: si une erreur survient pendant la prédiction.
    """
    try:
        prediction = predict_model(model, features)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return {"prediction": prediction, "message": MESSAGES[prediction]}
