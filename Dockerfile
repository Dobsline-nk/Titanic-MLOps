# Image de base légère avec Python
FROM python:3.11-slim

# Dossier de travail dans le conteneur
WORKDIR /app

# Installation des dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie de tout le projet
COPY . .

# Entraînement du modèle pendant la construction de l'image
# Cela génère le fichier models/model.pkl à l'intérieur de l'image
RUN python src/train.py

# Exposition du port pour l'API
EXPOSE 8000

# Commande pour démarrer l'API
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]