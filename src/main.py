from fastapi import FastAPI
import joblib
import os

app = FastAPI()

# 1. Charger le modèle (L'exercice demande de charger l'artefact) [cite: 25]
MODEL_PATH = "models/model.pkl"

@app.get("/health") # Endpoint de santé [cite: 29]
def health():
    return {"status": "healthy"}

@app.post("/predict") # Endpoint de prédiction [cite: 30]
def predict(data: dict):
    if not os.path.exists(MODEL_PATH):
        return {"error": "Modèle non trouvé. Lancez d'abord l'entraînement."}
    
    model = joblib.load(MODEL_PATH)
    # Pour l'exemple, on prend les valeurs du JSON
    # Exemple d'entrée : {"features": [3, 22, 1, 0, 7.25, 0]}
    prediction = model.predict([data["features"]])
    return {"prediction": int(prediction)}