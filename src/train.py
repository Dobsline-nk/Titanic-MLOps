import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

# 1. Chargement du dataset
# On utilise un dataset en ligne pour être sûr que GitHub y accède sans erreur
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
data = pd.read_csv(url)

# 2. Prétraitement simple
# On sélectionne quelques colonnes et on gère les valeurs manquantes
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
X = data[features]
y = data['Survived']

# Conversion du texte (Sex) en nombres
X['Sex'] = X['Sex'].map({'male': 0, 'female': 1})
# Remplissage des âges manquants par la moyenne
X['Age'] = X['Age'].fillna(X['Age'].mean())

# Division Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Entraînement du modèle
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Évaluation du modèle
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# SORTIE MINIMALE ATTENDUE : Affichage de la métrique
print(f"======================================")
print(f"Modèle entraîné avec succès !")
print(f"Accuracy du modèle : {accuracy:.2f}")
print(f"======================================")

# 5. Sauvegarde de l'artefact sur disque
# On s'assure que le dossier 'models' existe
os.makedirs('models', exist_ok=True)
with open('models/model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Artefact sauvegardé dans models/model.pkl")