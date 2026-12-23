"""``fasim-motrix`` CLI: list robots / run a registered profile."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fasim_motrix.paths import default_fasim_root, discover_envs
from fasim_motrix.profile import RobotProfile
from fasim_motrix.registry import list_robots, load_profile
from fasim_motrix.sdg_pack import pack_command
from fasim_motrix.sdg_record import capture_command
from fasim_motrix.session import run_session


def _add_variant_args(parser: argparse.ArgumentParser, profile: RobotProfile) -> None:
    for name in profile.variant_cli or list(profile.variant_defaults):
        attr = name.lower()
        # ``--robot`` is reserved for the registered profile key.
        flag = "--robot-variant" if name == "Robot" else f"--{attr.replace('_', '-')}"
        kwargs: dict = {
            "default": None,
            "dest": attr,
            "help": f"{name} variant override",
        }
        if name == "EE" and profile.ee_choices:
            kwargs["choices"] = list(profile.ee_choices)
        if name in profile.variant_choices:
            kwargs["choices"] = list(profile.variant_choices[name])
        elif name == "Physics":
            kwargs["choices"] = ["mujoco", "physx", "physics", "none"]
        parser.add_argument(flag, **kwargs)

    if profile.ee_variant_sets:
        # Convenience alias for dual-EE robots (sets both EE_Left / EE_Right).
        choices: list[str] = []
        for name in profile.ee_variant_sets.values():
            for value in profile.variant_choices.get(name, []):
                if value not in choices:
                    choices.append(value)
        parser.add_argument(
            "--ee",
            default=None,
            choices=choices or None,
            help="Set both EE_Left and EE_Right variants (--ee-left/--ee-right win)",
        )


def _build_run_parser(profile: RobotProfile) -> argparse.ArgumentParser:
    spec = profile.to_spec(default_fasim_root())
    envs = discover_envs(spec.env_dir) if spec.env_dir else {}
    default_env = profile.default_env if profile.default_env in envs else None

    parser = argparse.ArgumentParser(
        prog=f"fasim-motrix run --robot {profile.key}",
        description=f"Run {profile.label or profile.key} via fasim-motrix",
    )
    parser.add_argument("--usd", type=Path, default=None, help=f"default: {spec.robot_usd}")
    parser.add_argument(
        "--env",
        choices=sorted(envs) if envs else None,
        default=None,
        help=(
            "Env scene under the profile env_dir"
            + (f" (default {default_env})" if default_env else "")
        ),
    )
    parser.add_argument(
        "--robot-only",
        action="store_true",
        help="Ignore default_env; load robot_usd with variant_defaults",
    )
    _add_variant_args(parser, profile)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--no-mimic-equality", action="store_true")
    parser.add_argument("--grip", type=float, default=None)
    parser.add_argument("--ros2-control", action="store_true")
    parser.add_argument(
        "--ros2-robot",
        default="",
        help=f"emit --robot stem (default: profile {profile.ros2.robot or profile.key})",
    )
    parser.add_argument("--ros2-type", default="", help="Override EE / type for emit")
    parser.add_argument("--ros2-namespace", default="")
    parser.add_argument("--ros2-setup", default="")
    parser.add_argument(
        "--ros2-mode",
        default="",
        choices=("", "demo", "split_body", "full_body"),
        help=f"emit mode (default: profile {profile.ros2.mode})",
    )
    parser.add_argument(
        "--ros2-info-file",
        default="",
        help=(
            "Override OCS2 .info basename (e.g. fixed_base_tcp). "
            "Default reads USD ROS2ControlLaunch inputs:infoFile or profile."
        ),
    )
    parser.add_argument("--ros2-simple-position", action="store_true")
    parser.add_argument("--ros2-no-companions", action="store_true")
    parser.add_argument("--ros2-no-atm", action="store_true")
    parser.add_argument(
        "--chassis-bridge",
        action="store_true",
        help="Force-enable chassis TF/odom/cmd_vel bridge (default: profile chassis.enabled with --ros2-control)",
    )
    parser.add_argument(
        "--no-chassis-bridge",
        action="store_true",
        help="Disable chassis bridge even if the profile enables it",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--pip-cam",
        action="append",
        default=None,
        metavar="NAME",
        help=(
            "Scene camera for a PiP overlay (repeat up to 3 times). "
            "Default preference: left_hand_camera, head_camera_left, right_hand_camera. "
            "Switch live in the Cameras side panel."
        ),
    )
    parser.add_argument(
        "--camera-resolution",
        default="",
        metavar="WxH",
        help=(
            "Override sensor camera resolution as WxH (e.g. 640x480). "
            "Default aligns to USD RenderProduct / aperture."
        ),
    )
    parser.add_argument(
        "--pip-layout",
        choices=("vertical", "horizontal"),
        default="vertical",
        help=(
            "PiP stack orientation: vertical (top→bottom, lower-right) or "
            "horizontal (left→right along bottom). Also switchable in Cameras."
        ),
    )
    parser.add_argument(
        "--no-pip",
        action="store_true",
        help="Disable camera PiP overlays and the Cameras panel",
    )
    parser.add_argument(
        "--no-ros2-ui",
        action="store_true",
        help=(
            "With --ros2-control, skip the in-viewer Control tab "
            "(FSM / mode). Prefer a separate ros2-viser if you need full teleop."
        ),
    )
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument(
        "--fasim-root",
        type=Path,
        default=None,
        help="Override FASIM_ISAAC_ROOT for this run",
    )
    return parser


def cmd_list() -> None:
    keys = list_robots()
    if not keys:
        print("no robots registered (check configs/robots/ or FASIM_MOTRIX_ROBOTS_DIR)")
        return
    for key in keys:
        profile = load_profile(key)
        print(f"{key:20}  {profile.label}")


def cmd_run(argv: list[str]) -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--robot", required=True, help="Registered robot key")
    pre_args, rest = pre.parse_known_args(argv)
    profile = load_profile(pre_args.robot)
    parser = _build_run_parser(profile)
    args = parser.parse_args(rest)
    run_session(profile, args)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(
            "usage: fasim-motrix {list,run,capture,pack,auto} ...\n"
            "  fasim-motrix list\n"
            "  fasim-motrix run --robot cr5 --env fiveages\n"
            "  fasim-motrix run --robot galbot_golf --seconds 2\n"
            "  fasim-motrix capture start --robot unitree_g1d --task sinopec_test_tube\n"
            "  fasim-motrix pack ~/fasim_data/unitree_g1d/sinopec_test_tube/motrix_accept/raw/run_NNN\n"
            "  fasim-motrix auto --rounds 10 --batch motrix_auto\n"
        )
        return
    cmd = argv[0]
    if cmd == "list":
        cmd_list()
        return
    if cmd == "run":
        cmd_run(argv[1:])
        return
    if cmd == "capture":
        capture_command(argv[1:])
        return
    if cmd == "pack":
        pack_command(argv[1:])
        return
    if cmd == "auto":
        from fasim_motrix.sdg_auto import auto_command

        auto_command(argv[1:])
        return
    raise SystemExit(f"unknown command {cmd!r} (expected list|run|capture|pack|auto)")


if __name__ == "__main__":
    main()
