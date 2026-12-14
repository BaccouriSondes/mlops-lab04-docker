import json
import os
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Chargement du modèle et des métadonnées
MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.pkl"))
METADATA_PATH = MODEL_PATH.with_name("metadata.json")

model = joblib.load(MODEL_PATH)
metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
CLASS_NAMES = metadata["classes"]

app = FastAPI(title="Iris classifier", version="1.0.0")


# Validation des données d'entrée
class IrisFeatures(BaseModel):
    sepal_length: float = Field(gt=0, lt=20)
    sepal_width: float = Field(gt=0, lt=20)
    petal_length: float = Field(gt=0, lt=20)
    petal_width: float = Field(gt=0, lt=20)


# Page d'accueil
@app.get("/")
def root():
    return {"message": "Iris classifier API. See /docs"}


# Vérification de l'état du service
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": metadata["model_type"],
        "test_accuracy": metadata["test_accuracy"],
        "sklearn_version": metadata["sklearn_version"]
    }


# Inférence
@app.post("/predict")
def predict(features: IrisFeatures):
    row = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]]

    class_id = int(model.predict(row)[0])
    proba = model.predict_proba(row)[0]

    return {
        "prediction": CLASS_NAMES[class_id],
        "class_id": class_id,
        "probabilities": {
            name: round(float(p), 3)
            for name, p in zip(CLASS_NAMES, proba)
        }
    }