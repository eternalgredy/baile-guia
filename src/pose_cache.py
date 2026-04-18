"""
Cache de poses pre-computadas.

Guarda los resultados de MediaPipe en un archivo .poses.pkl junto al video,
para que el modo live solo corra MediaPipe en la cámara (más rápido y ligero).
"""
import pickle
from pathlib import Path

from .pose_extractor import extract_poses


def cache_path(video_path: str) -> Path:
    p = Path(video_path)
    return p.parent / (p.stem + ".poses.pkl")


def has_cache(video_path: str) -> bool:
    return cache_path(video_path).exists()


def compute_and_save(video_path: str, model_complexity: int = 1) -> tuple[list[dict], dict]:
    """
    Extrae poses de todo el video y las guarda en cache.
    Descarta segmentation_mask (muy pesada para serializar).
    Retorna (poses, meta).
    """
    print(f"Pre-computando poses de: {Path(video_path).name}")
    poses_full, meta = extract_poses(video_path, model_complexity=model_complexity)

    slim = [
        {
            "frame_index": p["frame_index"],
            "landmarks": p["landmarks"],
            "world_landmarks": p["world_landmarks"],
        }
        for p in poses_full
    ]

    data = {"poses": slim, "meta": meta, "model_complexity": model_complexity}
    cp = cache_path(video_path)
    with open(cp, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = cp.stat().st_size / 1_048_576
    print(f"Cache guardado: {cp.name}  ({size_mb:.1f} MB, {len(slim)} frames)")
    return slim, meta


def load(video_path: str) -> tuple[list[dict], dict] | None:
    """Carga poses desde cache. Retorna None si no existe."""
    cp = cache_path(video_path)
    if not cp.exists():
        return None
    with open(cp, "rb") as f:
        data = pickle.load(f)
    return data["poses"], data["meta"]
