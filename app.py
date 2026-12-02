"""
app.py
API REST FastAPI exposant la fonction predict() du modèle Churn Modelling.
"""

from fastapi import FastAPI, HTTPException

from model_pipeline import load_model, predict_model

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="API Churn Modelling", version="1.0")

# Chargement du modèle entraîné depuis le disque, une seule fois au démarrage
model = load_model(MODEL_PATH)


@app.get("/")
def home():
    """Vérifie que l'API fonctionne."""
    return {"message": "API Churn Modelling opérationnelle"}


@app.post("/predict")
def predict(features: dict):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args: features (dict): dictionnaire contenant les caractéristiques du client.
    Returns: dict: {"prediction": 0 ou 1} (1 = le client risque de partir).
    Raises: HTTPException: si une erreur survient pendant la prédiction.
    """
    try:
        prediction = predict_model(model, features)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return {"prediction": prediction}
