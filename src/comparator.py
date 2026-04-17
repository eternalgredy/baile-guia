import numpy as np

# Índices de landmarks para normalización del cuerpo
_LEFT_HIP = 23
_RIGHT_HIP = 24
_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12

# Umbral de distancia normalizada por el que un joint se considera "correcto"
_MATCH_THRESHOLD = 0.15

# Solo comparamos joints visibles e importantes para el baile
DANCE_JOINTS = [
    11, 12,  # hombros
    13, 14,  # codos
    15, 16,  # muñecas
    23, 24,  # caderas
    25, 26,  # rodillas
    27, 28,  # tobillos
    31, 32,  # pies
]


def _normalize(landmarks: list[dict]) -> np.ndarray | None:
    """
    Normaliza los landmarks al sistema de coordenadas relativo al cuerpo:
    - Origen = punto medio de las caderas
    - Escala = distancia entre hombros (ancho del torso)

    Returns array (33, 2) con (x, y) normalizados, o None si faltan puntos clave.
    """
    if landmarks is None or len(landmarks) < 33:
        return None

    lh = landmarks[_LEFT_HIP]
    rh = landmarks[_RIGHT_HIP]
    ls = landmarks[_LEFT_SHOULDER]
    rs = landmarks[_RIGHT_SHOULDER]

    # Necesitamos que los puntos base sean visibles
    if any(lm["visibility"] < 0.3 for lm in [lh, rh, ls, rs]):
        return None

    hip_center = np.array([(lh["x"] + rh["x"]) / 2, (lh["y"] + rh["y"]) / 2])
    shoulder_width = np.sqrt((ls["x"] - rs["x"]) ** 2 + (ls["y"] - rs["y"]) ** 2)

    if shoulder_width < 1e-6:
        return None

    coords = np.array([[lm["x"], lm["y"]] for lm in landmarks])
    normalized = (coords - hip_center) / shoulder_width
    return normalized


def compare_poses(
    guide_landmarks: list[dict] | None,
    camera_landmarks: list[dict] | None,
    threshold: float = _MATCH_THRESHOLD,
) -> dict:
    """
    Compara la pose de la guía contra la pose de la cámara.

    Returns dict con:
        - 'score': float 0.0–1.0 (1.0 = perfecta coincidencia)
        - 'joint_status': dict {joint_idx: 'ok' | 'off' | 'hidden'}
        - 'joint_distances': dict {joint_idx: float} distancias normalizadas
        - 'valid': bool (False si no hay suficientes datos)
    """
    guide_norm = _normalize(guide_landmarks)
    cam_norm = _normalize(camera_landmarks)

    joint_status = {j: "hidden" for j in DANCE_JOINTS}
    joint_distances = {j: 1.0 for j in DANCE_JOINTS}

    if guide_norm is None or cam_norm is None:
        return {"score": 0.0, "joint_status": joint_status, "joint_distances": joint_distances, "valid": False}

    distances = np.linalg.norm(guide_norm - cam_norm, axis=1)

    scored_joints = []
    for j in DANCE_JOINTS:
        g_vis = guide_landmarks[j]["visibility"]
        c_vis = camera_landmarks[j]["visibility"] if camera_landmarks else 0.0

        if g_vis < 0.4 or c_vis < 0.4:
            joint_status[j] = "hidden"
            continue

        d = float(distances[j])
        joint_distances[j] = d
        joint_status[j] = "ok" if d < threshold else "off"
        scored_joints.append(d)

    if not scored_joints:
        return {"score": 0.0, "joint_status": joint_status, "joint_distances": joint_distances, "valid": False}

    mean_dist = np.mean(scored_joints)
    score = float(np.clip(1.0 - mean_dist / threshold, 0.0, 1.0))

    return {"score": score, "joint_status": joint_status, "joint_distances": joint_distances, "valid": True}
