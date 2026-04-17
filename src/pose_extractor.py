from pathlib import Path

import cv2
import mediapipe as mp
from tqdm import tqdm


def extract_poses(
    video_path: str,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    model_complexity: int = 1,
) -> tuple[list[dict], dict]:
    """
    Extrae los 33 keypoints de pose MediaPipe por cada frame del video.

    Returns:
        poses: lista de dicts por frame con 'frame_index', 'landmarks', 'world_landmarks', 'segmentation_mask'
        video_meta: dict con 'fps', 'width', 'height', 'total_frames'
    """
    video_path = str(Path(video_path))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_meta = {"fps": fps, "width": width, "height": height, "total_frames": total_frames}

    mp_pose = mp.solutions.pose
    poses = []

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        enable_segmentation=True,
        smooth_segmentation=True,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        for frame_index in tqdm(range(total_frames), desc="Extrayendo poses", unit="frame"):
            ret, bgr_frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            landmarks = None
            world_landmarks = None
            segmentation_mask = None

            if results.pose_landmarks:
                landmarks = [
                    {
                        "x": lm.x,
                        "y": lm.y,
                        "z": lm.z,
                        "visibility": lm.visibility,
                    }
                    for lm in results.pose_landmarks.landmark
                ]

            if results.pose_world_landmarks:
                world_landmarks = [
                    {
                        "x": lm.x,
                        "y": lm.y,
                        "z": lm.z,
                        "visibility": lm.visibility,
                    }
                    for lm in results.pose_world_landmarks.landmark
                ]

            if results.segmentation_mask is not None:
                segmentation_mask = results.segmentation_mask.copy()

            poses.append(
                {
                    "frame_index": frame_index,
                    "landmarks": landmarks,
                    "world_landmarks": world_landmarks,
                    "segmentation_mask": segmentation_mask,
                }
            )

    cap.release()
    return poses, video_meta


def landmark_to_pixel(landmark: dict, width: int, height: int) -> tuple[int, int]:
    """Convierte coordenadas normalizadas (x, y) a píxeles."""
    return int(landmark["x"] * width), int(landmark["y"] * height)
