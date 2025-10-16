# Gaussian Naive Bayes con Iris

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1) CARGA DEL DATASET Y SELECCIÓN DE DATOS
iris = load_iris()
X = iris.data
y = iris.target
class_names = iris.target_names
feature_names = iris.feature_names


# 2) DIVISIÓN DE DATOS
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# 3) ENTRENAMIENTO
gnb = GaussianNB()
gnb.fit(X_train, y_train)

# 4) PREDICCIONES
y_pred = gnb.predict(X_test)

# 5) MÉTRICAS
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}\n")

print("Classification report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# 6) MATRÍZ DE CONFUSIÓN
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5.8, 4.6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=class_names,
    yticklabels=class_names,
    cmap="Blues"
)
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.title("Matriz de confusión - GaussianNB en Iris")
plt.tight_layout()
plt.show()