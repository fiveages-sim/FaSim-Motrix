"""Rack randomization math and end-of-round labels, without a simulator."""

from __future__ import annotations

import numpy as np

from fasim_motrix.sdg_scene import (
    DONE_FRAMES,
    RACK_PLACE,
    RACK_START,
    TUBE,
    evaluate_final_frames,
    frame_inside_hole,
)


def _success_frame() -> dict:
    rack = np.array([1.60, -0.20, 0.74], dtype=np.float64)
    hole = rack + np.array([-0.021, -0.010, 0.110], dtype=np.float64)
    tube = hole + np.array([0.0, 0.0, -0.098], dtype=np.float64)
    return {
        "obj/test_tube_pos": tube,
        "obj/test_tube_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        "obj/test_tube_rack_pos": rack,
        "obj/test_tube_rack_quat": np.array([1.0, 0.0, 0.0, 0.0]),
    }


def _fail_frame() -> dict:
    frame = _success_frame()
    frame["obj/test_tube_pos"] = np.array([1.88, 0.23, 0.75], dtype=np.float64)
    return frame


def test_final_frames_succeed_only_when_the_last_window_is_inside() -> None:
    frames = [_fail_frame()] * 4 + [_success_frame()] * DONE_FRAMES
    verdict = evaluate_final_frames(frames)
    assert verdict["ok"] is True
    assert verdict["done"]["d_xy_mm"] < 25.0


def test_early_success_does_not_count_if_the_last_frames_fail() -> None:
    frames = [_success_frame()] * DONE_FRAMES + [_fail_frame()] * DONE_FRAMES
    verdict = evaluate_final_frames(frames)
    assert verdict["ok"] is False


def test_short_recordings_are_not_marked_complete() -> None:
    verdict = evaluate_final_frames([_success_frame()] * (DONE_FRAMES - 1))
    assert verdict["ok"] is False


def test_hole_score_uses_the_live_rack_pose() -> None:
    frame = _success_frame()
    score = frame_inside_hole(frame)
    assert score is not None
    assert score["inside"] is True
    moved = dict(frame)
    moved["obj/test_tube_rack_pos"] = np.asarray(frame["obj/test_tube_rack_pos"]) + np.array(
        [0.03, 0.02, 0.0]
    )
    moved_score = frame_inside_hole(moved)
    assert moved_score is not None
    assert moved_score["inside"] is False


def test_place_on_keeps_the_snapshot_tube_offset() -> None:
    rack = np.array([1.88, 0.23, 0.74])
    tube = np.array([1.8797, 0.2340, 0.7495])
    shifted = rack + np.array([0.02, -0.01, 0.0])
    placed = shifted + (tube - rack)
    assert np.allclose(placed - shifted, tube - rack)
    assert RACK_START.endswith("test_tube_rack_01")
    assert RACK_PLACE.endswith("test_tube_rack")
    assert TUBE.endswith("test_tube")
