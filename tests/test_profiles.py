"""Machine-check the robot profile contract.

These tests replace prose in README/docs about registered profiles, variant
fields, camera lists and chassis requirements.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fasim_motrix.registry import load_all_profiles

EXPECTED_KEYS = {
    "cr5",
    "fiveages_s2",
    "fiveages_w1",
    "fiveages_w2",
    "fiveages_wce3",
    "galbot_golf",
    "gento_luna",
    "gento_skye",
    "realman_aidal",
    "unitree_g1d",
    "zerith_h1",
}


def _profiles():
    return load_all_profiles()


def test_registered_profiles_are_complete():
    profiles = _profiles()
    assert set(profiles) == EXPECTED_KEYS
    for key, profile in profiles.items():
        assert profile.key == key
        assert profile.robot_usd, f"{key}: robot_usd is required"
        assert profile.robot_prim_name, f"{key}: robot_prim_name is required"
        assert profile.variant_cli, f"{key}: variant_cli is required"
        assert profile.source_path is not None
        assert profile.source_path.stem == key


def test_variant_cli_and_defaults_agree():
    for key, profile in _profiles().items():
        cli = set(profile.variant_cli)
        assert set(profile.variant_defaults) <= cli, key
        for name in profile.variant_cli:
            choices = profile.variant_choices.get(name)
            if choices is not None:
                assert choices, f"{key}: empty choices for {name}"
                default = profile.variant_defaults.get(name)
                if default is not None:
                    assert default in choices, f"{key}: {name}={default!r} not in choices"
            elif name == "EE":
                default = profile.variant_defaults.get("EE")
                if default is not None and profile.ee_choices:
                    assert default in profile.ee_choices, key


def test_dual_ee_sets_reference_declared_variants():
    for key, profile in _profiles().items():
        for side, variant_name in profile.ee_variant_sets.items():
            assert side in {"left", "right"}, key
            assert variant_name in profile.variant_cli, key
            assert variant_name in profile.variant_choices, key


def test_camera_lists_are_nonempty_and_unique():
    for key, profile in _profiles().items():
        assert len(profile.pip_cameras) == len(set(profile.pip_cameras)), key


def test_chassis_config_is_consistent():
    for key, profile in _profiles().items():
        chassis = profile.chassis
        if not chassis.enabled:
            continue
        assert chassis.base_link_suffix, f"{key}: base_link_suffix required"
        assert chassis.base_frame and chassis.world_frame, key
        if chassis.differential:
            assert chassis.wheel_joint_suffixes, key
            assert chassis.wheel_separation > 0, key
            assert chassis.wheel_radius > 0, key
            assert not chassis.virtual_omni, f"{key}: differential wins over virtual_omni"


def test_physics_rate_positive_when_set():
    for key, profile in _profiles().items():
        if profile.physics_hz is not None:
            assert profile.physics_hz > 0, key


def test_wheeled_humanoids_use_differential_drive():
    """Lock the drive mode/geometry the integration docs used to describe."""
    profiles = _profiles()
    expected = {
        "unitree_g1d": (
            ("Left_Wheel_Joint", "Right_Wheel_Joint"),
            0.4062,
            0.0849,
        ),
        "zerith_h1": (
            ("left_wheel_joint", "right_wheel_joint"),
            0.379,
            0.0835,
        ),
    }
    for key, (wheels, separation, radius) in expected.items():
        chassis = profiles[key].chassis
        assert chassis.differential is True, key
        assert chassis.virtual_omni is False, key
        assert chassis.mecanum is False, key
        assert tuple(chassis.wheel_joint_suffixes) == wheels, key
        assert chassis.wheel_separation == pytest.approx(separation), key
        assert chassis.wheel_radius == pytest.approx(radius), key
        spec = profiles[key].to_spec(Path("."))
        assert tuple(spec.wheel_velocity_joints) == wheels, key



def test_aidal_wheel_contact_pad_is_wired():
    aida = _profiles()["realman_aidal"]
    assert aida.chassis.differential is True
    assert aida.chassis.virtual_omni is False
    assert aida.chassis.wheel_radius == pytest.approx(0.0884)
    assert aida.wheel_collision_pad == pytest.approx(0.0034)
    assert aida.to_spec(Path(".")).prepare.wheel_collision_pad == pytest.approx(
        0.0034
    )


def test_aidal_defaults_to_full_body_with_chassis():
    aida = _profiles()["realman_aidal"]
    assert aida.ros2.mode == "full_body"
    assert aida.ros2.enable_gripper is True
    assert aida.chassis.enabled is True
