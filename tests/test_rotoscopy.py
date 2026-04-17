import numpy as np
import pytest

from src.rotoscopy import draw_silhouette, draw_skeleton, apply_rotoscopy, SKELETON_CONNECTIONS


def _make_frame(h=100, w=100):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_landmarks(n=33, visibility=1.0):
    return [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": visibility} for _ in range(n)]


def test_skeleton_connections_valid_indices():
    for start, end in SKELETON_CONNECTIONS:
        assert 0 <= start < 33
        assert 0 <= end < 33


def test_draw_skeleton_returns_same_shape():
    frame = _make_frame()
    landmarks = _make_landmarks()
    result = draw_skeleton(frame, landmarks, 100, 100)
    assert result.shape == frame.shape


def test_draw_skeleton_low_visibility_skipped():
    frame = _make_frame()
    # Todos con visibility=0 → no se dibuja nada, el frame debe quedar negro
    landmarks = _make_landmarks(visibility=0.0)
    result = draw_skeleton(frame, landmarks, 100, 100)
    assert np.array_equal(result, frame)


def test_draw_silhouette_returns_same_shape():
    frame = _make_frame()
    mask = np.ones((100, 100), dtype=np.float32)
    result = draw_silhouette(frame, mask)
    assert result.shape == frame.shape


def test_apply_rotoscopy_skeleton_only():
    frame = _make_frame()
    landmarks = _make_landmarks()
    result = apply_rotoscopy(frame, landmarks, None, 100, 100, style="skeleton_only")
    assert result.shape == frame.shape


def test_apply_rotoscopy_no_landmarks():
    frame = _make_frame()
    result = apply_rotoscopy(frame, None, None, 100, 100, style="full")
    assert result.shape == frame.shape
