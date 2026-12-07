"""Carga los modelos de MediaPipe y extrae los puntos del cuerpo y del rostro."""
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from src.rutas import MODELOS


PUNTOS = {"nariz": 0, "oreja_izq": 7, "oreja_der": 8, "hombro_izq": 11, "hombro_der": 12}

_pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=str(MODELOS / "pose_landmarker_full.task"))))
_cara = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=str(MODELOS / "face_landmarker.task")),
    num_faces=1, min_face_detection_confidence=0.3))


def a_mp(imagen_bgr):
    """Convierte un frame de OpenCV (BGR) al formato de MediaPipe."""
    return mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB))


def extraer_puntos(imagen_bgr):
    """Devuelve nariz, orejas y hombros (x, y normalizados) o None si no hay persona."""
    res = _pose.detect(a_mp(imagen_bgr))
    if not res.pose_landmarks:
        return None
    lm = res.pose_landmarks[0]
    return {f"{n}_{e}": getattr(lm[i], e) for n, i in PUNTOS.items() for e in ("x", "y")}


def puntos_cara(imagen_bgr):
    """Devuelve los 478 puntos del rostro o None si no hay cara."""
    res = _cara.detect(a_mp(imagen_bgr))
    return res.face_landmarks[0] if res.face_landmarks else None
