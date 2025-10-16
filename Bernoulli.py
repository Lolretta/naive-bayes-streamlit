# Bernoulli Naive Bayes con binarización por mediana (Breast Cancer - sklearn)

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1) CARGA DE DATASET Y SELCCIÓN DE DATOS
data = load_breast_cancer()
X = data.data            # 30 features numéricas
y = data.target          # 0=malignant, 1=benign
class_names = list(data.target_names)  # ['malignant', 'benign']

# 2) DIVISIÓN DE DATOS
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3) ENTRENAMIENTO CON DIVISIÓN BINARIA POR MEDIANA
medianas = np.median(X, axis=0)
X_train_bin = (X_train > medianas).astype(int)
X_test_bin  = (X_test  > medianas).astype(int)

# 4) ENTRENAMIENTO
bnb = BernoulliNB()
bnb.fit(X_train_bin, y_train)

# 5) PREDICCIÓN
y_pred = bnb.predict(X_test_bin)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}\n")

print("Classification report:")
print(classification_report(y_test, y_pred, target_names=class_names))

labels_order = [0, 1]  # malignant, benign
cm = confusion_matrix(y_test, y_pred, labels=labels_order)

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
plt.title("Matriz de confusión - BernoulliNB (Breast Cancer)")
plt.tight_layout()
plt.show()