import numpy as np
import pytest

from src.pose_extractor import landmark_to_pixel


def test_landmark_to_pixel_center():
    lm = {"x": 0.5, "y": 0.5}
    assert landmark_to_pixel(lm, 640, 480) == (320, 240)


def test_landmark_to_pixel_origin():
    lm = {"x": 0.0, "y": 0.0}
    assert landmark_to_pixel(lm, 1920, 1080) == (0, 0)


def test_landmark_to_pixel_corner():
    lm = {"x": 1.0, "y": 1.0}
    assert landmark_to_pixel(lm, 100, 200) == (100, 200)


def test_extract_poses_missing_file():
    from src.pose_extractor import extract_poses
    with pytest.raises(FileNotFoundError):
        extract_poses("no_existe.mp4")
