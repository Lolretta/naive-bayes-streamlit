# Multinomial Naive Bayes (SPAM vs HAM)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1) CARGA DE DATOS
df = pd.read_csv("sms_spam_collection.csv")

# 2) SELECCIÓN DE DATOS
X = df["message"]
y = df["label"]  # 'ham' o 'spam'

# 3) DIVISIÓN DE DATOS
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 4) VECTORIZACIÓN (CONTEO)
vectorizer = CountVectorizer(stop_words="english")  # simple y efectivo
X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts  = vectorizer.transform(X_test)

# 5) ENTRENAMIENTO
clf = MultinomialNB()
clf.fit(X_train_counts, y_train)

# 6) PREDICCIÓN
y_pred = clf.predict(X_test_counts)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}\n")

labels_order = ["ham", "spam"]
print("Classification report:")
print(classification_report(y_test, y_pred, labels=labels_order, target_names=labels_order))

cm = confusion_matrix(y_test, y_pred, labels=labels_order)

plt.figure(figsize=(5.8, 4.6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=labels_order,
    yticklabels=labels_order,
    cmap="Blues"
)
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.title("Matriz de confusión - MultinomialNB (SMS Spam)")
plt.tight_layout()
plt.show()