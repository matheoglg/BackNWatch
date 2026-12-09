"""Medidas de postura y predicción con el modelo entrenado."""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.rutas import DATOS, MODELOS


def medidas(df):
    ancho_h = np.hypot(
        df["hombro_izq_x"] - df["hombro_der_x"],
        df["hombro_izq_y"] - df["hombro_der_y"],
    )
    ancho_h = ancho_h.replace(0, np.nan)
    medio_y = (df["hombro_izq_y"] + df["hombro_der_y"]) / 2
    return pd.DataFrame({
        "nariz_hombros": (medio_y - df["nariz_y"]) / ancho_h,
        "ancho_cara": np.hypot(
            df["oreja_izq_x"] - df["oreja_der_x"],
            df["oreja_izq_y"] - df["oreja_der_y"],
        )
        / ancho_h,
        "ancho_hombros": ancho_h,
    })


def entrenar(datos):
    """Random Forest balanceado sobre las medidas de postura."""
    X, y = medidas(datos), datos["etiqueta"]
    ok = X.notna().all(axis=1)
    modelo = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=1
    )
    return modelo.fit(X[ok], y[ok])


def cargar_modelo():
    """Carga modelo_postura.pkl; si falta o es de otra versión de scikit-learn, lo reentrena."""
    try:
        return joblib.load(MODELOS / "modelo_postura.pkl")
    except Exception:
        print(
            "modelo_postura.pkl no disponible: entrenando con"
            " datos/puntos_postura.csv ..."
        )
        modelo = entrenar(pd.read_csv(DATOS / "puntos_postura.csv"))
        joblib.dump(modelo, MODELOS / "modelo_postura.pkl")
        return modelo


_modelo = None


def predecir_postura(puntos):
    """'erguida' / 'inclinada' a partir de la salida de extraer_puntos(), o None."""
    global _modelo
    if puntos is None:
        return None
    if _modelo is None:
        _modelo = cargar_modelo()
    X = medidas(pd.DataFrame([puntos]))
    if X.isna().any(axis=None):
        return None
    return _modelo.predict(X)[0]