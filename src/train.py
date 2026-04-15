import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

# Chargement
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
data = pd.read_csv(url)

# Prétraitement
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
X = data[features].copy()
y = data['Survived']

X['Sex'] = X['Sex'].map({'male': 0, 'female': 1})
X['Age'] = X['Age'].fillna(X['Age'].mean())

# --- C'EST ICI QUE LE TABLEAU EST GÉNÉRÉ ---
print("\n=== APERÇU DES DONNÉES PRÉTRAITÉES ===")
print(X.head())  # Affiche les 5 premières lignes
print("\n=== INFOS SUR LES DONNÉES ===")
print(X.info()
print("======================================\n")

# Entraînement
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Métriques
predictions = model.predict(X_test)
print(f"Accuracy du modèle : {accuracy_score(y_test, predictions):.2f}")
print("Vérification finale de la pipeline") # Commentaire de test