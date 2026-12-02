"""
model_pipeline.py
Fonctions modulaires du pipeline ML - Prédiction du churn bancaire.
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """
    Charge et prétraite les données.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine pour la reproductibilité.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    # 1. Chargement
    df = pd.read_csv(csv_path)

    # 2. Vérifications
    if df.isna().sum().sum() > 0:
        print("Valeurs manquantes détectées : suppression.")
        df = df.dropna()
    if df.duplicated().any():
        print("Doublons détectés : suppression.")
        df = df.drop_duplicates()

    # 3. Encodage de Gender
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # 4. Suppression des colonnes inutiles
    df = df.drop(columns=["Surname", "Geography", "RowNumber", "CustomerId"])

    # 5. Features / cible
    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    # 6. Split train / test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"Données préparées : {X_train.shape[0]} train / {X_test.shape[0]} test")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """
    Entraîne un modèle RandomForest.

    Args:
        X_train: features d'entraînement.
        y_train: cible d'entraînement.
        n_estimators (int): nombre d'arbres.
        random_state (int): graine pour la reproductibilité.

    Returns:
        RandomForestClassifier: modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    print("Modèle entraîné avec succès.")
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évalue le modèle sur le jeu de test.

    Args:
        model: modèle entraîné.
        X_test: features de test.
        y_test: cible de test.

    Returns:
        float: accuracy du modèle.
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy : {accuracy * 100:.2f} %")
    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))
    return accuracy


def save_model(model, path="classifier.joblib"):
    """
    Sauvegarde le modèle entraîné avec joblib.

    Args:
        model: modèle à sauvegarder.
        path (str): chemin du fichier de sortie.
    """
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans : {path}")


def load_model(path="classifier.joblib"):
    """
    Charge un modèle sauvegardé avec joblib.

    Args:
        path (str): chemin du fichier du modèle.

    Returns:
        modèle chargé.
    """
    model = joblib.load(path)
    print(f"Modèle chargé depuis : {path}")
    return model


def predict_model(model, features):
    """Prédit la classe (0 = reste client, 1 = quitte la banque) à partir d'un dict."""
    import pandas as pd

    columns = list(model.feature_names_in_)
    missing = [name for name in columns if name not in features]
    if missing:
        raise ValueError(f"Caractéristiques manquantes : {', '.join(missing)}")
    row = pd.DataFrame([features])[columns]
    return int(model.predict(row)[0])


MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "churn_modelling"
MLFLOW_MODEL_NAME = "churn_random_forest"


def log_to_mlflow(model, x_test, y_test, model_path=None):
    """Enregistre hyperparamètres, métriques, modèle et artefact dans MLflow."""
    import os

    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    predictions = model.predict(x_test)

    with mlflow.start_run() as run:
        # Hyperparamètres
        mlflow.log_param("model_type", type(model).__name__)
        for name, value in model.get_params().items():
            mlflow.log_param(name, value)

        # Métriques
        mlflow.log_metric("accuracy", accuracy_score(y_test, predictions))
        mlflow.log_metric("precision", precision_score(y_test, predictions))
        mlflow.log_metric("recall", recall_score(y_test, predictions))
        mlflow.log_metric("f1_score", f1_score(y_test, predictions))

        # Modèle (visible aussi dans l'onglet Models)
        mlflow.sklearn.log_model(
            model, "model", registered_model_name=MLFLOW_MODEL_NAME
        )

        # Artefact : le fichier du modèle sauvegardé
        if model_path and os.path.exists(model_path):
            mlflow.log_artifact(model_path)

        print(f"Run MLflow enregistré : {run.info.run_id}")
