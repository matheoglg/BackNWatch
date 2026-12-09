"""Entrena el modelo de postura con datos/puntos_postura.csv y lo guarda en modelos/.

Uso: python -m src.entrenar_postura
"""

import joblib
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from src.postura import entrenar, medidas
from src.rutas import DATOS, MODELOS


def main():
    datos = pd.read_csv(DATOS / "puntos_postura.csv")
    tr, va = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=1).split(
            datos, datos["etiqueta"], datos["grupo"]
        )
    )
    modelo = entrenar(datos.iloc[tr])
    X_va = medidas(datos.iloc[va])
    ok = X_va.notna().all(axis=1)
    pred = modelo.predict(X_va[ok])
    print(
        classification_report(
            datos["etiqueta"].iloc[va][ok], pred, zero_division=0
        )
    )

    modelo = entrenar(datos)  # modelo final con todos los datos
    joblib.dump(modelo, MODELOS / "modelo_postura.pkl")
    print("Guardado en", MODELOS / "modelo_postura.pkl")


if __name__ == "__main__":
    main()