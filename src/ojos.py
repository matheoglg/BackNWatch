"""Detección de ojos abiertos / cerrados con la apertura del ojo (EAR)."""
import numpy as np

IZQ = (33, 160, 158, 133, 153, 144)
DER = (362, 385, 387, 263, 373, 380)
UMBRAL = 0.17          # medido en los videos del equipo: cerrados 0,06-0,14 / abiertos 0,19-0,30


def ear(lm, idx):
    p = [np.array([lm[i].x, lm[i].y]) for i in idx]
    d = np.linalg.norm
    return (d(p[1] - p[5]) + d(p[2] - p[4])) / (2 * d(p[0] - p[3]))


def ear_promedio(lm):
    return (ear(lm, IZQ) + ear(lm, DER)) / 2


def predecir_ojos(lm, umbral=UMBRAL):
    """'abiertos' / 'cerrados' a partir de los puntos del rostro, o None si no hay cara."""
    if lm is None:
        return None
    return "cerrados" if ear_promedio(lm) < umbral else "abiertos"
