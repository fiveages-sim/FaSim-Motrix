"""SDG recorder layout and quaternion order, without a RenderApp."""

from __future__ import annotations

import json

import numpy as np

import numpy as np

from fasim_motrix.sdg_record import next_run_dir, resize_rgb, tcp_pose, xyzw_to_wxyz


def test_xyzw_to_wxyz_matches_isaac_frame_order() -> None:
    wxyz = xyzw_to_wxyz(np.array([0.1, 0.2, 0.3, 0.4]))
    assert wxyz.tolist() == [0.4, 0.1, 0.2, 0.3]


def test_next_run_dir_increments(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FASIM_SDG_DATA", str(tmp_path))
    first = next_run_dir("unitree_g1d", "sinopec_test_tube", "motrix_accept")
    first.mkdir(parents=True)
    (first / "session.json").write_text("{}", encoding="utf-8")
    second = next_run_dir("unitree_g1d", "sinopec_test_tube", "motrix_accept")
    assert first.name == "run_001"
    assert second.name == "run_002"
    assert json.loads((first / "session.json").read_text(encoding="utf-8")) == {}


def test_tcp_pose_moves_along_wrist_x() -> None:
    wrist = (1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0)
    pos, quat = tcp_pose(wrist, np.array([0.0415, 0.0, 0.0]))
    assert np.allclose(pos, [1.0415, 2.0, 3.0])
    assert np.allclose(quat, [1.0, 0.0, 0.0, 0.0])


def test_resize_rgb_drops_alpha_and_matches_training_size() -> None:
    image = np.zeros((720, 1290, 4), dtype=np.uint8)
    image[..., 0] = 40
    out = resize_rgb(image)
    assert out.shape == (480, 640, 3)
    assert int(out[0, 0, 0]) == 40
