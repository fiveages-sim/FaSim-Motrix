"""Camera topic mapping and rgb8 packing, without ROS or a renderer."""

from __future__ import annotations

import numpy as np
import pytest

from fasim_motrix.camera_bridge import CAMERA_TOPICS, rgb8_image_fields


def test_camera_topics_match_g1d_inference_names() -> None:
    mapping = {motrix: topic for motrix, topic, _frame in CAMERA_TOPICS}
    assert mapping == {
        "head_camera": "/head_camera/rgb",
        "dex1_left_camera": "/left_hand_camera/rgb",
        "dex1_right_camera": "/right_hand_camera/rgb",
    }


def test_rgb8_image_fields_packs_640x480() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[0, 0] = (10, 20, 30)
    height, width, data = rgb8_image_fields(image)
    assert (height, width) == (480, 640)
    assert data[:3] == bytes((10, 20, 30))
    assert len(data) == 480 * 640 * 3


def test_rgb8_image_fields_rejects_alpha() -> None:
    with pytest.raises(ValueError, match="HxWx3"):
        rgb8_image_fields(np.zeros((480, 640, 4), dtype=np.uint8))
