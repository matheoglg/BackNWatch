"""Demo en vivo con la webcam (o con un video grabado).
Uso:
 python -m src.demo_vivo # webcam 0
 python -m src.demo_vivo --camara 1 # otra cámara
 python -m src.demo_vivo --video prueba.mp4 # video grabado (respaldo)
Tecla q para salir.
"""
import argparse
import time
import unicodedata

import cv2

from src.avisos import Avisador
from src.detectores import extraer_puntos, puntos_cara
from src.ojos import ear_promedio, predecir_ojos
from src.postura import predecir_postura

VERDE, ROJO, BLANCO, NEGRO = (60, 180, 75), (40, 40, 220), (255, 255, 255), (0, 0, 0)

def texto(img, msg, pos, color=BLANCO, escala=0.7):
    # OpenCV no dibuja tildes en todas las versiones: se quitan solo en pantalla
    msg = unicodedata.normalize("NFKD", msg).encode("ascii", "ignore").decode()
    cv2.putText(img, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, NEGRO, 4, cv2.LINE_AA)
    cv2.putText(img, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--video")
    ap.add_argument("--seg-ojos", type=float, default=2)
    ap.add_argument("--seg-postura", type=float, default=5)
    ap.add_argument("--sin-ventana", action="store_true", help="solo imprime en consola")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video if args.video else args.camara)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara o el video.")
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    avisador = Avisador(args.seg_ojos, args.seg_postura)
    ojos, postura, mensaje, hasta = "abiertos", "erguida", "", 0.0
    inicio, n = time.time(), 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.video:
            frame = cv2.flip(frame, 1) # efecto espejo en la webcam
        t = n / fps_video if args.video else time.time() - inicio
        n += 1

        lm = puntos_cara(frame)
        ojos = predecir_ojos(lm) or ojos # si no detecta, mantiene el anterior
        postura = predecir_postura(extraer_puntos(frame)) or postura

        for aviso in avisador.actualizar(ojos, postura, t):
            print(f"{t:6.1f} s {aviso}")
            mensaje, hasta = aviso, t + 3

        if args.sin_ventana:
            continue
        texto(frame, f"Postura: {postura}", (15, 35), ROJO if postura == "inclinada" else VERDE)
        texto(frame, f"Ojos: {ojos}", (15, 70), ROJO if ojos == "cerrados" else VERDE)
        if lm is not None:
            texto(frame, f"EAR: {ear_promedio(lm):.2f}", (15, 105), escala=0.55)
        texto(frame, f"inclinada {avisador.postura.duracion(t):4.1f}/{args.seg_postura:.0f} s",
            (15, frame.shape[0] - 45), escala=0.55)
        texto(frame, f"ojos cerrados {avisador.ojos.duracion(t):4.1f}/{args.seg_ojos:.0f} s",
            (15, frame.shape[0] - 15), escala=0.55)
        if t < hasta:
            cv2.rectangle(frame, (0, 120), (frame.shape[1], 175), ROJO, -1)
            texto(frame, mensaje, (20, 158), BLANCO, 0.9)
        cv2.imshow("BackNWatch - q para salir", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    main()

