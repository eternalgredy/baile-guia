"""
Comparador de poses basado en OKS (Object Keypoint Similarity).

OKS es la métrica estándar del benchmark COCO para pose estimation:
  OKS = Σ exp(-d²ᵢ / (2s²kᵢ²)) · δ(vᵢ>0)  /  Σ δ(vᵢ>0)

  dᵢ  = distancia euclidea entre joint guía y cámara (coords normalizadas [0,1])
  s   = escala de la persona guía (√ área del bounding box corporal)
  kᵢ  = sigma por joint — qué tan "difícil" es ese joint (basado en COCO)

Por qué OKS supera la comparación por ángulos:
  - No es uniforme: un error de 5 cm en la muñeca pesa más que en la cadera
    porque kᵢ_muñeca < kᵢ_cadera (joints pequeños exigen más precisión)
  - Invariante a escala/traslación por la normalización con s
  - Penalización gausiana (exp), no lineal — errores grandes castigan mucho más
  - Misma escala de interpretación que COCO: OKS ≥ 0.5 es "detección válida"

Fuentes:
  Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014
  Ruggero et al., "Benchmarking and Error Diagnosis in Multi-Instance Pose
                   Estimation", ICCV 2017
"""
from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# Sigmas por keypoint — MediaPipe 33 landmarks
# Valores para landmarks COCO tomados directamente del paper (Tabla 1).
# Landmarks extra de MediaPipe (ojos internos/externos, dedos, talones)
# reciben el sigma del joint anatómicamente más cercano.
# Un sigma menor = joint más exigente = error de posición penaliza más.
# ---------------------------------------------------------------------------
_KPS_SIGMAS = np.array([
    0.026,  # 0  nose
    0.025,  # 1  left eye inner   (≈ eye)
    0.025,  # 2  left eye
    0.025,  # 3  left eye outer   (≈ eye)
    0.025,  # 4  right eye inner  (≈ eye)
    0.025,  # 5  right eye
    0.025,  # 6  right eye outer  (≈ eye)
    0.035,  # 7  left ear
    0.035,  # 8  right ear
    0.026,  # 9  mouth left       (≈ nose)
    0.026,  # 10 mouth right      (≈ nose)
    0.079,  # 11 left shoulder
    0.079,  # 12 right shoulder
    0.072,  # 13 left elbow
    0.072,  # 14 right elbow
    0.062,  # 15 left wrist
    0.062,  # 16 right wrist
    0.062,  # 17 left pinky       (≈ wrist)
    0.062,  # 18 right pinky      (≈ wrist)
    0.062,  # 19 left index       (≈ wrist)
    0.062,  # 20 right index      (≈ wrist)
    0.062,  # 21 left thumb       (≈ wrist)
    0.062,  # 22 right thumb      (≈ wrist)
    0.107,  # 23 left hip
    0.107,  # 24 right hip
    0.087,  # 25 left knee
    0.087,  # 26 right knee
    0.089,  # 27 left ankle
    0.089,  # 28 right ankle
    0.089,  # 29 left heel        (≈ ankle)
    0.089,  # 30 right heel       (≈ ankle)
    0.068,  # 31 left foot index
    0.068,  # 32 right foot index
], dtype=np.float64)

# OKS_i ≥ exp(-0.5) ≈ 0.607 → joint está dentro de 1 sigma → "ok"
# Equivale al umbral estándar de COCO para contar una detección como correcta.
_OK_THRESHOLD = float(np.exp(-0.5))  # ≈ 0.607

# Ventana de suavizado temporal (frames)
_WINDOW = 8

# Joints usados para el score de danza — excluye cara y dedos
# (más estables, representan las partes que el alumno controla en clase)
_DANCE_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

# Joints usados para estimar la escala s (esqueleto corporal central)
_SCALE_JOINTS = [11, 12, 23, 24, 25, 26, 27, 28]


# ---------------------------------------------------------------------------
# Funciones internas
# ---------------------------------------------------------------------------

def _person_scale(lms: list[dict]) -> float:
    """
    Escala de la persona = √(ancho × alto del bounding box corporal).
    Usa solo joints del torso/piernas para estabilidad.
    Retorna 1.0 si hay menos de 2 joints visibles.
    """
    pts = [
        (lms[i]["x"], lms[i]["y"])
        for i in _SCALE_JOINTS
        if i < len(lms) and lms[i]["visibility"] >= 0.3
    ]
    if len(pts) < 2:
        return 1.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    area = (max(xs) - min(xs)) * (max(ys) - min(ys))
    return float(np.sqrt(area)) if area > 1e-8 else 1.0


def _oks_frame(
    guide_lms: list[dict],
    cam_lms: list[dict],
) -> tuple[float, dict[int, str]]:
    """
    Calcula OKS sobre los joints de danza.

    Returns:
        (oks_mean, joint_status)   — oks_mean en [0, 1]
    """
    s = _person_scale(guide_lms)
    contributions: list[float] = []
    joint_status: dict[int, str] = {}

    for i in _DANCE_JOINTS:
        if i >= len(guide_lms) or i >= len(cam_lms):
            continue

        g = guide_lms[i]
        c = cam_lms[i]

        if g["visibility"] < 0.3 or c["visibility"] < 0.3:
            joint_status[i] = "hidden"
            continue

        dx = g["x"] - c["x"]
        dy = g["y"] - c["y"]
        d_sq = dx * dx + dy * dy

        k = float(_KPS_SIGMAS[i])
        denom = 2.0 * (s * k) ** 2

        oks_i = float(np.exp(-d_sq / denom)) if denom > 1e-12 else 0.0

        contributions.append(oks_i)
        joint_status[i] = "ok" if oks_i >= _OK_THRESHOLD else "off"

    if not contributions:
        return 0.0, joint_status

    return float(np.mean(contributions)), joint_status


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------

class PoseComparator:
    """
    Comparador con estado: OKS + media móvil temporal sobre una ventana
    deslizante de WINDOW frames para suavizar fluctuaciones frame a frame.
    """

    def __init__(self, window: int = _WINDOW):
        self._history: deque[float] = deque(maxlen=window)

    def compare(
        self,
        guide_lms: list[dict] | None,
        cam_lms: list[dict] | None,
    ) -> dict:
        """
        Compara la pose de la guía contra la de la cámara con OKS.

        Returns dict con:
          - 'score'        : float 0–1  (media móvil temporal, más estable)
          - 'instant_score': float 0–1  (OKS del frame actual)
          - 'joint_status' : {joint_idx: 'ok' | 'off' | 'hidden'}
          - 'valid'        : bool
        """
        _empty = {
            "score": float(np.mean(self._history)) if self._history else 0.0,
            "instant_score": 0.0,
            "joint_status": {},
            "valid": False,
        }

        if guide_lms is None or cam_lms is None:
            return _empty
        if len(guide_lms) < 29 or len(cam_lms) < 29:
            return _empty

        instant, joint_status = _oks_frame(guide_lms, cam_lms)

        self._history.append(instant)
        smooth = float(np.mean(self._history))

        return {
            "score": smooth,
            "instant_score": instant,
            "joint_status": joint_status,
            "valid": True,
        }

    def reset(self) -> None:
        self._history.clear()


# ---------------------------------------------------------------------------
# Wrapper sin estado (compatibilidad con tests existentes)
# ---------------------------------------------------------------------------

def compare_poses(
    guide_landmarks: list[dict] | None,
    camera_landmarks: list[dict] | None,
) -> dict:
    """Wrapper sin estado. Para comparaciones únicas (tests, etc.)."""
    return PoseComparator(window=1).compare(guide_landmarks, camera_landmarks)
