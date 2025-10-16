# Modelos:
#  • GaussianNB (Iris)
#  • MultinomialNB (SMS Spam, csv local por defecto)
#  • BernoulliNB (Breast Cancer, binarización configurable)

import io
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ------------------------------
# Configuración de página y estilo
# ------------------------------
st.set_page_config(page_title="Naive Bayes – Demo UI", page_icon="🤖", layout="wide")

CUSTOM_CSS = """
<style>
/***** Tipografía y espacios *****/
html, body, [class*="css"]  { font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }

/***** Encabezados suaves *****/
h1, h2, h3 { letter-spacing: .2px; }

/***** Tarjetas *****/
.card {
  border-radius: 16px;
  padding: 18px 18px 12px 18px;
  background: #ffffff;
  border: 1px solid rgba(0,0,0,0.06);
  box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}
.card h3 { margin: 0 0 6px 0; font-weight: 600; }
.card .muted { color: #6b7280; font-size: 0.9rem; }

/***** Separadores *****/
.hr-soft { border: none; border-top: 1px solid rgba(0,0,0,0.08); margin: 10px 0 18px 0; }

/***** Etiquetas *****/
.badge { display: inline-block; padding: 3px 10px; border: 1px solid rgba(0,0,0,0.08); border-radius: 999px; font-size: 12px; color: #374151; background: #F8FAFC; }

/***** Footer *****/
.footer-note { color: #6b7280; font-size: 0.86rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ------------------------------
# Utilidades
# ------------------------------
@st.cache_data(show_spinner=False)
def load_spam_csv(path: str):
    df = pd.read_csv(path)
    return df


def plot_confusion(cm, labels, title):
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def make_download_button(text: str, filename: str, label: str):
    b = text.encode("utf-8")
    s = base64.b64encode(b).decode()
    href = f'<a download="{filename}" href="data:text/plain;base64,{s}" class="badge">{label}</a>'
    st.markdown(href, unsafe_allow_html=True)


# ------------------------------
# Sidebar global
# ------------------------------
st.sidebar.title("Panel de control")
st.sidebar.caption("Ajustes generales y ayuda")

with st.sidebar.expander("Guía rápida", expanded=True):
    st.write(
        "Esta demo compara tres variantes de Naive Bayes. Cambia el tamaño de prueba y la semilla para repetir resultados."
    )

# Controles globales (afectan los tres tabs en lo básico)
g_test_size = st.sidebar.slider("Proporción de test", min_value=0.1, max_value=0.4, value=0.25, step=0.05)
g_seed = st.sidebar.number_input("Semilla (random_state)", min_value=0, value=42, step=1)

st.sidebar.markdown("---")
spam_path = "sms_spam_collection.csv"

st.title("Demo interactiva de Naive Bayes")
st.caption("Gaussian (Iris) · Multinomial (SMS Spam) · Bernoulli (Breast Cancer)")

# Tabs principales
tabs = st.tabs([
    "GaussianNB",
    "MultinomialNB",
    "BernoulliNB"
])

# ------------------------------
# Tab 1: GaussianNB – Iris
# ------------------------------
with tabs[0]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("GaussianNB con Iris")
    st.markdown("clases: setosa, versicolor y virginica")
    
    # Controles específicos
    c1, c2 = st.columns(2)
    with c1:
        test_size = st.slider("Tamaño de test", 0.1, 0.4, g_test_size, 0.05, key="g_t1")
    with c2:
        seed = st.number_input("Semilla", 0, 10_000, g_seed, key="g_s1")

    iris = load_iris()
    X = iris.data
    y = iris.target
    class_names = list(iris.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Entrenar
    gnb = GaussianNB()
    gnb.fit(X_train, y_train)
    y_pred = gnb.predict(X_test)

    # Métricas
    acc = accuracy_score(y_test, y_pred)

    m1, m2 = st.columns(2)
    with m1:
        st.metric("Accuracy", f"{acc:.4f}")
    with m2:
        st.markdown('<span class="badge">Modelo: GaussianNB</span>', unsafe_allow_html=True)

    st.markdown('<hr class="hr-soft" />', unsafe_allow_html=True)

    # Reporte
    st.write("Classification report")
    cr_text = classification_report(y_test, y_pred, target_names=class_names)
    st.code(cr_text, language="text")
    make_download_button(cr_text, "report_gaussian_iris.txt", "Descargar reporte")

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    fig = plot_confusion(cm, class_names, "Matriz de confusión – GaussianNB · Iris")
    st.pyplot(fig)

    with st.expander("¿Qué está haciendo el modelo?"):
        st.write(
            "GaussianNB asume que cada característica sigue una distribución normal dentro de cada clase y aplica la regla de Bayes."
        )

    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------
# Tab 2: MultinomialNB – SMS Spam
# ------------------------------
with tabs[1]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("MultinomialNB con SMS Spam (ham vs spam)")
    st.caption("El CSV debe existir localmente con columnas: label, message")

    # Controles específicos
    c1, c2, c3 = st.columns([1,1,1])
    with c1:
        test_size = st.slider("Tamaño de test", 0.1, 0.4, g_test_size, 0.05, key="m_t1")
    with c2:
        seed = st.number_input("Semilla", 0, 10_000, g_seed, key="m_s1")
    with c3:
        max_features = st.number_input("Max features (0=sin límite)", min_value=0, value=5000, step=500)

    # Carga directa del CSV local
    df = load_spam_csv(spam_path)
    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Vectorización
    if max_features == 0:
        vectorizer = CountVectorizer(stop_words="english")
    else:
        vectorizer = CountVectorizer(stop_words="english", max_features=max_features)

    X_train_counts = vectorizer.fit_transform(X_train)
    X_test_counts = vectorizer.transform(X_test)

    # Entrenar
    clf = MultinomialNB()
    clf.fit(X_train_counts, y_train)
    y_pred = clf.predict(X_test_counts)

    acc = accuracy_score(y_test, y_pred)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Accuracy", f"{acc:.4f}")
    with m2:
        st.markdown('<span class="badge">Modelo: MultinomialNB</span>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<span class="badge">Vocabulario: {X_train_counts.shape[1]}</span>', unsafe_allow_html=True)

    st.markdown('<hr class="hr-soft" />', unsafe_allow_html=True)

    # Reporte
    labels_order = ["ham", "spam"] if set(y.unique()) == set(["ham", "spam"]) else sorted(y.unique())
    st.write("Classification report")
    cr_text = classification_report(y_test, y_pred, labels=labels_order, target_names=labels_order)
    st.code(cr_text, language="text")
    make_download_button(cr_text, "report_multinomial_spam.txt", "Descargar reporte")

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    fig = plot_confusion(cm, labels_order, "Matriz de confusión – MultinomialNB · SMS Spam")
    st.pyplot(fig)

    # Pruebas manuales
    st.markdown('<hr class="hr-soft" />', unsafe_allow_html=True)
    st.write("Pruebas manuales")
    ejemplos_texto = st.text_area(
        "Escribe uno o varios mensajes (uno por línea)",
        value=(
            "Congratulations! You won a free prize, click the link now!\n"
            "Hey bro, are we still meeting tomorrow?\n"
            "URGENT! Your account has been suspended, verify immediately"
        ), height=120
    )
    # --- CLASIFICACIÓN COMPLETA ---
    if st.button("Clasificar mensajes"):
        msgs = [line.strip() for line in ejemplos_texto.splitlines() if line.strip()]
        if msgs:
            X_new = vectorizer.transform(msgs)
            preds = clf.predict(X_new)
            probs = clf.predict_proba(X_new)
            out = io.StringIO()
            for m, p, pr in zip(msgs, preds, probs):
                out.write(f"Mensaje: {m}\nClasificación: {p}\nProbabilidades -> {clf.classes_[0]}: {pr[0]:.4f}, {clf.classes_[1]}: {pr[1]:.4f}\n")
                out.write("-" * 50 + "\n")
            st.code(out.getvalue(), language="text")
        else:
            st.warning("Escribe al menos un mensaje.")

    # --- TOP PALABRAS COMPLETO ---
    with st.expander("Top palabras por clase"):
        try:
            class_log_prob = clf.feature_log_prob_
            vocab = np.array(vectorizer.get_feature_names_out())
            order_spam = np.argsort(class_log_prob[labels_order.index("spam"), :] - class_log_prob[labels_order.index("ham"), :])[::-1]
            order_ham = np.argsort(class_log_prob[labels_order.index("ham"), :] - class_log_prob[labels_order.index("spam"), :])[::-1]
            top_k = 20
            st.write("Palabras indicativas de spam")
            st.write(", ".join(vocab[order_spam][:top_k]))
            st.write("Palabras indicativas de ham")
            st.write(", ".join(vocab[order_ham][:top_k]))
        except Exception as e:
            st.info("Entrena primero para ver términos indicativos.")


    with st.expander("¿Qué está haciendo el modelo?"):
        st.write("MultinomialNB asume conteos por palabra; aprende qué términos son más probables en ham o spam y aplica Bayes.")

    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------
# Tab 3: BernoulliNB – Breast Cancer
# ------------------------------
with tabs[2]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("BernoulliNB con Breast Cancer (binarización configurables)")

    # Controles específicos
    c1, c2, c3 = st.columns([1,1,1])
    with c1:
        test_size = st.slider("Tamaño de test", 0.1, 0.4, g_test_size, 0.05, key="b_t1")
    with c2:
        seed = st.number_input("Semilla", 0, 10_000, g_seed, key="b_s1")
    with c3:
        thresh_mode = st.selectbox("Umbral", ["Mediana (train)", "Cuantil (train)"])

    if thresh_mode == "Cuantil (train)":
        q = st.slider("Cuantil", 0.10, 0.90, 0.50, 0.05)
    else:
        q = 0.50

    data = load_breast_cancer()
    X = data.data
    y = data.target
    class_names = list(data.target_names)  # ['malignant', 'benign']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Binarización con estadísticas SOLO del train
    if thresh_mode == "Mediana (train)":
        thresholds = np.median(X_train, axis=0)
    else:
        thresholds = np.quantile(X_train, q, axis=0)

    X_train_bin = (X_train > thresholds).astype(int)
    X_test_bin = (X_test > thresholds).astype(int)

    # Entrenar
    bnb = BernoulliNB()
    bnb.fit(X_train_bin, y_train)
    y_pred = bnb.predict(X_test_bin)

    acc = accuracy_score(y_test, y_pred)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Accuracy", f"{acc:.4f}")
    with m2:
        st.markdown('<span class="badge">Modelo: BernoulliNB</span>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<span class="badge">Umbral: {thresh_mode}{" @ " + str(q) if thresh_mode.startswith("Cuantil") else ""}</span>', unsafe_allow_html=True)

    st.markdown('<hr class="hr-soft" />', unsafe_allow_html=True)

    # Reporte
    st.write("Classification report")
    cr_text = classification_report(y_test, y_pred, target_names=class_names)
    st.code(cr_text, language="text")
    make_download_button(cr_text, "report_bernoulli_bc.txt", "Descargar reporte")

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig = plot_confusion(cm, class_names, "Matriz de confusión – BernoulliNB · Breast Cancer")
    st.pyplot(fig)

    with st.expander("¿Qué está haciendo el modelo?"):
        st.write("BernoulliNB trabaja con variables binarias presencia/ausencia. Binarizamos cada feature respecto a un umbral del conjunto de entrenamiento.")

    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------
# Footer
# ------------------------------
st.markdown("---")
st.markdown(
    "<div class='footer-note'>Hecho por J. Retta, Y. Salazar, F. Juárez, M. Neri :). </div>",
    unsafe_allow_html=True,
)
