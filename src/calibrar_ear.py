"""Muestra el EAR en vivo para elegir el umbral de ojos cerrados.

Uso:  python -m src.calibrar_ear [--camara 0]
Mira la cámara 5 s con los ojos abiertos, luego 5 s cerrados. Tecla q para salir.
Al salir imprime el promedio de cada tramo y un umbral sugerido.
"""
import argparse
import time

import cv2

from src.detectores import puntos_cara
from src.ojos import ear_promedio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camara", type=int, default=0)
    cap = cv2.VideoCapture(ap.parse_args().camara)
    inicio, abiertos, cerrados = time.time(), [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time() - inicio
        lm = puntos_cara(frame)
        fase = "ABIERTOS" if t < 5 else "CERRADOS" if t < 10 else "LISTO (q)"
        if lm is not None:
            e = ear_promedio(lm)
            (abiertos if t < 5 else cerrados if t < 10 else []).append(e)
            cv2.putText(frame, f"EAR {e:.2f}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)
        cv2.putText(frame, f"Ojos {fase}  {t:4.1f}s", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 200, 255), 2)
        cv2.imshow("Calibrar EAR - q para salir", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    if abiertos and cerrados:
        a, c = sum(abiertos) / len(abiertos), sum(cerrados) / len(cerrados)
        print(f"EAR abiertos {a:.3f} | cerrados {c:.3f} | umbral sugerido {(a + c) / 2:.2f}")


if __name__ == "__main__":
    main()
