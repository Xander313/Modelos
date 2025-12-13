from django.shortcuts import render
from django.http import HttpResponse
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from django.http import HttpResponse
from functools import lru_cache




from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)
import matplotlib.pyplot as plt
import io
import base64


# Create your views here.

def index(request):
    return HttpResponse("APP KNN funcionando correctamente")

@lru_cache(maxsize=1)
def get_knn_model():

    df = pd.read_csv("Assets/bank-full.csv", sep=';')

    # ===== 1. Codificar binarias manualmente (yes/no → 1/0) =====
    binarias = ["default", "housing", "loan"]
    for col in binarias:
        df[col] = df[col].map({"yes": 1, "no": 0})

    # ===== 2. Separar X e y =====
    X = df.drop("y", axis=1)
    y = df["y"]

    # Label encode para la variable objetivo
    label_y = LabelEncoder()
    y = label_y.fit_transform(y)

    # ===== 3. Columnas categóricas multiclase =====
    columnas_cat = [
        'job',
        'marital',
        'education',
        'contact',
        'month',
        'poutcome'
    ]

    columnas_num = [
        'age','balance','day','duration',
        'campaign','pdays','previous'
    ]

    # ===== 4. One-Hot Encoding =====
    encoder = OneHotEncoder(handle_unknown='ignore')
    X_cat = encoder.fit_transform(X[columnas_cat]).toarray()

    # ===== 5. Escalado de numéricas =====
    scaler = StandardScaler()
    X_num = scaler.fit_transform(X[columnas_num])

    # ===== 6. Unir todo =====
    X_bin = X[binarias].values
    X_final = np.concatenate([X_num, X_bin, X_cat], axis=1)

    # ===== 7. División train/test =====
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
        "label_y": label_y,
        "columnas_cat": columnas_cat,
        "columnas_num": columnas_num,
        "columnas_bin": binarias
    }


def evaluar_knn(X_train, X_test, y_train, y_test, k, metric="euclidean"):
    modelo = KNeighborsClassifier(n_neighbors=k, metric=metric)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    return accuracy


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64


def evaluar_metricas(modelo, X_test, y_test):

    pred = modelo.predict(X_test)
    prob = modelo.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    # Matriz de confusión
    cm = confusion_matrix(y_test, pred)
    fig_cm, ax = plt.subplots()
    ax.imshow(cm, cmap='Blues')
    ax.set_title("Matriz de Confusión")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    cm_img = fig_to_base64(fig_cm)

    # Curva ROC
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_auc = auc(fpr, tpr)

    fig_roc, ax2 = plt.subplots()
    ax2.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    ax2.plot([0, 1], [0, 1], linestyle='--', color='gray')
    ax2.set_title("Curva ROC")
    ax2.set_xlabel("FPR")
    ax2.set_ylabel("TPR")
    ax2.legend()

    roc_img = fig_to_base64(fig_roc)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "cm_img": cm_img,
        "roc_img": roc_img
    }




def knn_index(request):

    datos = get_knn_model()

    X_train = datos["X_train"]
    X_test = datos["X_test"]
    y_train = datos["y_train"]
    y_test = datos["y_test"]

    # ------------------------------------
    # ENTRENAR MODELO BASE (k=9 euclidiana)
    # ------------------------------------
    modelo = KNeighborsClassifier(n_neighbors=9, metric="euclidean")
    modelo.fit(X_train, y_train)

    # ------------------------------------
    # MÉTRICAS GLOBALES DEL MODELO
    # ------------------------------------
    metricas = evaluar_metricas(modelo, X_test, y_test)

    # ------------------------------------
    # SI EL USUARIO HA ENVIADO EL FORMULARIO
    # ------------------------------------
    prediccion = None
    probabilidad = None

    if request.method == "POST":

        entrada = {key: request.POST[key] for key in request.POST if key != "csrfmiddlewaretoken"}

        encoder = datos["encoder"]
        scaler = datos["scaler"]
        columnas_cat = datos["columnas_cat"]
        columnas_num = datos["columnas_num"]
        columnas_bin = datos["columnas_bin"]

        # 1 — BINARIAS
        for col in columnas_bin:
            entrada[col] = 1 if entrada[col] == "yes" else 0

        # 2 — NUMÉRICAS ESCALADAS
        X_num = scaler.transform([[float(entrada[col]) for col in columnas_num]])

        # 3 — CATEGÓRICAS OHE
        X_cat = encoder.transform([[entrada[col] for col in columnas_cat]]).toarray()

        # 4 — UNIR EMPAQUETADO FINAL
        X_bin = [[entrada[col] for col in columnas_bin]]
        X_final = np.concatenate([X_num, X_bin, X_cat], axis=1)

        # 5 — PREDICCIÓN
        pred = modelo.predict(X_final)[0]
        prob = modelo.predict_proba(X_final)[0][1]

        prediccion = "YES" if pred == 1 else "NO"
        probabilidad = round(prob * 100, 2)

    # ------------------------------------
    # RENDERIZAR TODO EN EL MISMO TEMPLATE
    # ------------------------------------
    return render(request, "knn/knn_index.html", {
        "metricas": metricas,
        "prediccion": prediccion,
        "probabilidad": probabilidad,
    })


