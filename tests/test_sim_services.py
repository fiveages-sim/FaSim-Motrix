"""Entity matching and USD attribute formatting. No ROS and no simulator."""

from __future__ import annotations

from fasim_motrix.sim_services import format_prim_attribute, resolve_entity


class _Quat:
    def GetReal(self) -> float:
        return 1.0

    def GetImaginary(self) -> tuple[float, float, float]:
        return (0.0, 0.0, 0.0)


def test_resolve_entity_exact_and_suffix() -> None:
    poses = {
        "FiveAges_W2/base_link": (1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0),
        "other/base_link": (9.0, 9.0, 9.0, 0.0, 0.0, 0.0, 1.0),
    }
    hit = resolve_entity("/World/FiveAges_W2/base_link", poses)
    assert hit is not None
    assert hit[0] == 1.0


def test_resolve_entity_unique_leaf() -> None:
    poses = {"base_link": (0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)}
    hit = resolve_entity("/World/FiveAges_W2/base_link", poses)
    assert hit is not None
    assert hit[2] == 0.3


def test_resolve_entity_does_not_use_a_different_path() -> None:
    poses = {"OtherRobot/base_link": (4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)}
    assert resolve_entity("/World/FiveAges_W2/base_link", poses) is None


def test_resolve_entity_ambiguous_leaf() -> None:
    poses = {
        "robot_a/base_link": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        "robot_b/base_link": (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    }
    assert resolve_entity("/World/missing/base_link", poses) is None


def test_format_prim_attribute_vector_and_quat() -> None:
    text, type_name = format_prim_attribute((0.1, -0.2, 0.3))
    assert text == "[0.1, -0.2, 0.3]"
    assert type_name
    quat, quat_type = format_prim_attribute(_Quat())
    assert quat == "[1, 0, 0, 0]"
    assert quat_type == "quat"
