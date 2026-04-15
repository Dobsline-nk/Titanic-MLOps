import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def train_model():
    # 1. Chargement du dataset
    # On suppose que vous avez téléchargé le fichier titanic.csv dans le dossier data/
    if not os.path.exists('data/titanic.csv'):
        print("Erreur : Le fichier data/titanic.csv est introuvable.")
        return
    df = pd.read_csv('data/titanic.csv')

    # 2. Prétraitement simple
    # Sélection des colonnes pertinentes
    features = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'Sex']
    X = df[features].copy()
    y = df['Survived']

    # Gestion des valeurs manquantes et conversion du texte en nombres
    X['Age'] = X['Age'].fillna(X['Age'].median())
    X['Fare'] = X['Fare'].fillna(X['Fare'].median())
    X['Sex'] = X['Sex'].map({'male': 0, 'female': 1})

    # 3. Séparation des données
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Entraînement du modèle
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 5. Évaluation (Sortie minimale attendue : métrique affichée)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"--- Entraînement Terminé ---")
    print(f"Accuracy du modèle : {accuracy:.4f}")

    # 6. Sauvegarde de l'artefact (Sortie minimale attendue : model.pkl)
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/model.pkl')
    print("Modèle sauvegardé avec succès dans le dossier 'models/'.")

if __name__ == "__main__":
    train_model()