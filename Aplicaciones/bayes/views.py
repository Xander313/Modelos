from django.shortcuts import render
from django.http import HttpResponse
from functools import lru_cache
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Para generar imágenes en servidor
import matplotlib.pyplot as plt
import base64
from io import BytesIO

from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)


def index(request):
    return HttpResponse("APP Naive Bayes funcionando correctamente")


# ============================================================
#   CARGAR DATOS Y PREPROCESAR (solo 1 vez con caché)
# ============================================================
@lru_cache(maxsize=1)
def get_nb_model():

    df = pd.read_csv("Assets/bank-full.csv", sep=';')

    # BINARIAS yes/no → 1/0
    binarias = ["default", "housing", "loan"]
    for col in binarias:
        df[col] = df[col].map({"yes": 1, "no": 0})

    # SEPARAR X/Y
    X = df.drop("y", axis=1)
    y = LabelEncoder().fit_transform(df["y"])

    columnas_cat = ['job','marital','education','contact','month','poutcome']
    columnas_num = ['age','balance','day','duration','campaign','pdays','previous']

    # ONE HOT
    encoder = OneHotEncoder(handle_unknown='ignore')
    X_cat = encoder.fit_transform(X[columnas_cat]).toarray()

    # ESCALAR NUMÉRICAS
    scaler = StandardScaler()
    X_num = scaler.fit_transform(X[columnas_num])

    X_bin = X[binarias].values

    # UNION
    X_final = np.concatenate([X_num, X_bin, X_cat], axis=1)

    # TRAIN / TEST
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y, test_size=0.30, random_state=42
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "encoder": encoder,
        "scaler": scaler,
        "columnas_cat": columnas_cat,
        "columnas_num": columnas_num,
        "columnas_bin": binarias
    }


# ============================================================
#       FUNCIÓN PARA GENERAR IMÁGENES BASE64
# ============================================================
def img_to_base64():
    buffer = BytesIO()
    plt.savefig(buffer, format="png", bbox_inches="tight")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode()


# ============================================================
#               VISTA PRINCIPAL BAYES
# ============================================================
def bayes_index(request):

    datos = get_nb_model()

    X_train = datos["X_train"]
    X_test = datos["X_test"]
    y_train = datos["y_train"]
    y_test = datos["y_test"]

    # ENTRENAR GaussianNB
    modelo = GaussianNB()
    modelo.fit(X_train, y_train)

    # PREDICCIÓN GENERAL
    pred = modelo.predict(X_test)
    prob = modelo.predict_proba(X_test)[:,1]

    # ============================
    #     MÉTRICAS
    # ============================
    metricas = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, prob),
    }

    # ============================
    #  MATRIZ DE CONFUSIÓN (imagen)
    # ============================
    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(5,4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Matriz de Confusión - Naive Bayes")
    plt.colorbar()
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i,j], ha="center", va="center")
    cm_img = img_to_base64()
    plt.close()

    # ============================
    #      CURVA ROC (imagen)
    # ============================
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0,1], [0,1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Curva ROC - Naive Bayes")
    roc_img = img_to_base64()
    plt.close()

    # ========================================
    #     PROCESAR FORMULARIO DE PREDICCIÓN
    # ========================================
    prediccion = None
    probabilidad = None

    if request.method == "POST":

        entrada = {k: request.POST[k] for k in request.POST if k != "csrfmiddlewaretoken"}

        encoder = datos["encoder"]
        scaler = datos["scaler"]
        columnas_cat = datos["columnas_cat"]
        columnas_num = datos["columnas_num"]
        columnas_bin = datos["columnas_bin"]

        # BINARIAS
        for col in columnas_bin:
            entrada[col] = 1 if entrada[col] == "yes" else 0

        # NUMÉRICAS
        X_num = scaler.transform([[float(entrada[col]) for col in columnas_num]])

        # OHE
        X_cat = encoder.transform([[entrada[col] for col in columnas_cat]]).toarray()

        X_bin = [[entrada[col] for col in columnas_bin]]

        X_final = np.concatenate([X_num, X_bin, X_cat], axis=1)

        pred_val = modelo.predict(X_final)[0]
        prob_val = modelo.predict_proba(X_final)[0][1]

        prediccion = "YES" if pred_val == 1 else "NO"
        probabilidad = round(prob_val * 100, 2)

    # -------------------------------------------
    #   ENVIAR TODO AL TEMPLATE
    # -------------------------------------------
    return render(request, "bayes/bayes_index.html", {
        "metricas": metricas,
        "cm_img": cm_img,
        "roc_img": roc_img,
        "prediccion": prediccion,
        "probabilidad": probabilidad,
    })
