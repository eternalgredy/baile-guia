import shutil
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from .rotoscopy import apply_rotoscopy


def generate_guide(
    input_video_path: str,
    output_video_path: str,
    style: str = "full",
    background: str = "original",
    model_complexity: int = 1,
    show_frame_counter: bool = True,
    show_landmark_indices: bool = False,
    codec: str = "mp4v",
    line_color: tuple = (0, 255, 255),
    joint_color: tuple = (255, 255, 0),
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> None:
    """
    Pipeline principal: video de entrada → video guía con rotoscopía.

    Args:
        input_video_path: ruta al video de baile de entrada
        output_video_path: ruta donde guardar el video guía generado
        style: "full" | "skeleton_only" | "silhouette_only"
        background: "original" | "black" | "blur"
        model_complexity: 0 (rápido), 1 (balanceado), 2 (preciso)
        show_frame_counter: mostrar contador de frames / tiempo en el HUD
        show_landmark_indices: mostrar índice numérico de cada landmark (modo debug)
        codec: fourcc para VideoWriter (mp4v para .mp4)
        line_color: color BGR de los huesos del esqueleto
        joint_color: color BGR de las articulaciones
    """
    input_path = Path(input_video_path)
    output_path = Path(output_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"No se pudo crear el VideoWriter en: {output_path}")

    mp_pose = mp.solutions.pose

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        enable_segmentation=True,
        smooth_segmentation=True,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        for frame_index in tqdm(range(total_frames), desc="Generando guía", unit="frame"):
            ret, bgr_frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            landmarks = None
            segmentation_mask = None

            if results.pose_landmarks:
                landmarks = [
                    {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                    for lm in results.pose_landmarks.landmark
                ]

            if results.segmentation_mask is not None:
                segmentation_mask = results.segmentation_mask

            base_frame = _prepare_background(bgr_frame, segmentation_mask, background)

            annotated = apply_rotoscopy(
                base_frame, landmarks, segmentation_mask,
                width, height, style=style,
                line_color=line_color, joint_color=joint_color,
                show_indices=show_landmark_indices,
            )

            if show_frame_counter:
                annotated = _overlay_hud(annotated, frame_index, total_frames, fps)

            writer.write(annotated)

    cap.release()
    writer.release()

    # Fusionar audio del video original (requiere ffmpeg)
    if _add_audio(str(output_path), str(input_path)):
        print(f"\nGuía generada con audio: {output_path}")
    else:
        print(f"\nGuía generada (sin audio — instala ffmpeg para incluirlo): {output_path}")


def _add_audio(guide_path: str, source_path: str) -> bool:
    """Copia el audio del video original al video guía usando ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    tmp = guide_path + ".audio_tmp.mp4"
    try:
        result = subprocess.run(
            [ffmpeg, "-y", "-i", guide_path, "-i", source_path,
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
             "-map", "0:v:0", "-map", "1:a:0", "-shortest", tmp],
            capture_output=True, timeout=300,
        )
        if result.returncode == 0 and Path(tmp).exists():
            shutil.move(tmp, guide_path)
            return True
    except Exception:
        pass
    Path(tmp).unlink(missing_ok=True)
    return False


def _prepare_background(
    frame: np.ndarray,
    segmentation_mask: np.ndarray | None,
    background: str,
) -> np.ndarray:
    """Modifica el fondo del frame según el modo seleccionado."""
    if background == "original" or segmentation_mask is None:
        return frame.copy()

    mask_binary = (segmentation_mask > 0.5).astype(np.uint8)

    if background == "black":
        result = np.zeros_like(frame)
        result[mask_binary == 1] = frame[mask_binary == 1]
        return result

    if background == "blur":
        blurred = cv2.GaussianBlur(frame, (55, 55), 0)
        result = blurred.copy()
        result[mask_binary == 1] = frame[mask_binary == 1]
        return result

    return frame.copy()


def _overlay_hud(
    frame: np.ndarray,
    frame_index: int,
    total_frames: int,
    fps: float,
) -> np.ndarray:
    """Dibuja el contador de frames y timestamp en la esquina superior izquierda."""
    result = frame.copy()
    seconds = frame_index / fps if fps > 0 else 0
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    text = f"Frame {frame_index + 1}/{total_frames}  {minutes:02d}:{secs:02d}"
    cv2.putText(result, text, (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(result, text, (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return result
