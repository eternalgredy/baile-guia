import cv2
import numpy as np

from .pose_extractor import landmark_to_pixel

# Conexiones entre landmarks que forman el esqueleto
SKELETON_CONNECTIONS: list[tuple[int, int]] = [
    # Torso
    (11, 12),  # hombros
    (11, 23),  # lado izquierdo
    (12, 24),  # lado derecho
    (23, 24),  # caderas
    # Brazo izquierdo
    (11, 13), (13, 15),
    # Brazo derecho
    (12, 14), (14, 16),
    # Pierna izquierda
    (23, 25), (25, 27), (27, 31),
    # Pierna derecha
    (24, 26), (26, 28), (28, 32),
    # Cabeza a hombros
    (0, 11), (0, 12),
]


def draw_skeleton(
    frame: np.ndarray,
    landmarks: list[dict],
    width: int,
    height: int,
    line_color: tuple = (0, 255, 255),
    joint_color: tuple = (255, 255, 0),
    line_thickness: int = 3,
    joint_radius: int = 5,
    visibility_threshold: float = 0.5,
    show_indices: bool = False,
) -> np.ndarray:
    """Dibuja el esqueleto (líneas de huesos y círculos en articulaciones) sobre el frame."""
    result = frame.copy()

    for start_idx, end_idx in SKELETON_CONNECTIONS:
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        lm_start = landmarks[start_idx]
        lm_end = landmarks[end_idx]
        if lm_start["visibility"] < visibility_threshold or lm_end["visibility"] < visibility_threshold:
            continue
        pt_start = landmark_to_pixel(lm_start, width, height)
        pt_end = landmark_to_pixel(lm_end, width, height)
        cv2.line(result, pt_start, pt_end, line_color, line_thickness, cv2.LINE_AA)

    for idx, lm in enumerate(landmarks):
        if lm["visibility"] < visibility_threshold:
            continue
        pt = landmark_to_pixel(lm, width, height)
        cv2.circle(result, pt, joint_radius, joint_color, -1, cv2.LINE_AA)
        if show_indices:
            cv2.putText(result, str(idx), (pt[0] + 6, pt[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    return result


def draw_silhouette(
    frame: np.ndarray,
    segmentation_mask: np.ndarray,
    color: tuple = (128, 0, 255),
    alpha: float = 0.3,
    threshold: float = 0.5,
) -> np.ndarray:
    """Alpha-blend una silueta coloreada sobre el frame usando la máscara de segmentación."""
    result = frame.copy()
    mask_binary = (segmentation_mask > threshold).astype(np.uint8)
    colored_overlay = np.full_like(frame, color, dtype=np.uint8)
    blended = cv2.addWeighted(frame, 1 - alpha, colored_overlay, alpha, 0)
    result[mask_binary == 1] = blended[mask_binary == 1]
    return result


def apply_rotoscopy(
    frame: np.ndarray,
    landmarks: list[dict] | None,
    segmentation_mask: np.ndarray | None,
    width: int,
    height: int,
    style: str = "full",
    line_color: tuple = (0, 255, 255),
    joint_color: tuple = (255, 255, 0),
    show_indices: bool = False,
) -> np.ndarray:
    """
    Aplica rotoscopía completa al frame.

    style: "full" | "skeleton_only" | "silhouette_only"
    """
    result = frame.copy()

    if style in ("full", "silhouette_only") and segmentation_mask is not None:
        result = draw_silhouette(result, segmentation_mask)

    if style in ("full", "skeleton_only") and landmarks is not None:
        result = draw_skeleton(
            result, landmarks, width, height,
            line_color=line_color,
            joint_color=joint_color,
            show_indices=show_indices,
        )

    return result
