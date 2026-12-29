"""``fasim-motrix`` CLI: list robots / run a registered profile."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from fasim_motrix.paths import default_fasim_root, discover_envs
from fasim_motrix.profile import RobotProfile, apply_scene_profile_overlay
from fasim_motrix.registry import list_robots, load_all_profiles, load_profile
from fasim_motrix.session import run_session
from fasim_motrix.usd_launch import infer_robot_profile_key_from_usd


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
        help=f"Env scene under the profile env_dir (default: {default_env or 'none'})",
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
    nav2_group = parser.add_mutually_exclusive_group()
    nav2_group.add_argument(
        "--nav2",
        dest="nav2",
        action="store_const",
        const=True,
        default=None,
        help="Force-enable host Nav2 launch (default: auto from USD NavigationLaunch)",
    )
    nav2_group.add_argument(
        "--no-nav2",
        dest="nav2",
        action="store_const",
        const=False,
        help="Disable host Nav2 launch even when USD NavigationLaunch is enabled",
    )
    parser.add_argument(
        "--nav2-map",
        default="",
        help="Override Nav2 map YAML path",
    )
    parser.add_argument(
        "--nav2-profile",
        default="",
        choices=("", "default", "map_only"),
        help="Override Nav2 profile (default: USD NavigationLaunch inputs:nav2Profile)",
    )
    parser.add_argument(
        "--nav2-rviz",
        action="store_true",
        help="Launch nav2_rviz2 alongside Nav2",
    )
    parser.add_argument(
        "--scene-socket",
        default="",
        help="Unix socket path for SceneBridge RPC (default: auto when --ros2-control)",
    )
    parser.add_argument(
        "--no-scene-socket",
        action="store_true",
        help="Disable SceneBridge Unix socket server",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--realtime",
        action="store_true",
        help=(
            "With --headless, pace physics to wall-clock time (as the render loop does) "
            "instead of free-running. Use when external controllers / viewers "
            "(e.g. ovrtx_live_viewer) attach over ROS 2 or SceneBridge."
        ),
    )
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
        choices=("vertical", "horizontal", "off"),
        default="vertical",
        help=(
            "PiP stack orientation: vertical (top→bottom, lower-right), "
            "horizontal (left→right along bottom), or off (all hidden). "
            "Also switchable in Cameras."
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
    parser.add_argument(
        "--render-quality",
        choices=("quality", "performance"),
        default="",
        help=(
            "RenderApp preset: quality (default, shadows/SSAO/SSGI) or "
            "performance (max FPS). Also configurable via FASIM_MOTRIX_RENDER_QUALITY."
        ),
    )
    parser.add_argument(
        "--render-fps",
        type=float,
        default=0.0,
        help=(
            "Target RenderApp display FPS (default: 60). Lowering (e.g. 30) saves "
            "GPU time while physics stays at authored Hz. Also via FASIM_MOTRIX_RENDER_FPS."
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
    pre.add_argument("--robot", default="", help="Registered robot key")
    pre.add_argument("--usd", type=Path, default=None)
    pre_args, _ = pre.parse_known_args(argv)
    robot_key = str(pre_args.robot or "").strip()
    if not robot_key:
        if pre_args.usd is not None:
            usd_path = Path(pre_args.usd).expanduser().resolve()
            inferred = infer_robot_profile_key_from_usd(usd_path, load_all_profiles())
            if inferred:
                robot_key = inferred
                print(f"[fasim] inferred --robot {robot_key} from {usd_path.name}", flush=True)
        if not robot_key:
            raise SystemExit(
                "run requires --robot <key> (or --usd <scene.usda> from which robot can be inferred)"
            )
    profile = load_profile(robot_key)
    parser = _build_run_parser(profile)
    # Remove --robot from argv if present so _build_run_parser (which didn't declare it) succeeds,
    # while keeping --usd and all other flags intact.
    rest_parser = argparse.ArgumentParser(add_help=False)
    rest_parser.add_argument("--robot", default="")
    _, rest = rest_parser.parse_known_args(argv)
    args = parser.parse_args(rest)
    profile = apply_scene_profile_overlay(profile, getattr(args, "usd", None) or pre_args.usd)
    # SIGTERM (kill, launcher teardown, parent-death signal) and SIGHUP (closed
    # terminal) take the Ctrl+C path so run_session stops Nav2 / chassis / companions.
    for sig in _SHUTDOWN_SIGNALS:
        signal.signal(sig, _interrupt_on_signal)
    run_session(profile, args)


_SHUTDOWN_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def _interrupt_on_signal(signum: int, _frame: object) -> None:
    # The in-process rclcpp chains its own SIGTERM handler, so one kill can arrive
    # twice; a second interrupt would abort the teardown halfway. Only SIGKILL
    # can stop a hung teardown after this.
    for sig in _SHUTDOWN_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(
            "usage: fasim-motrix {list,run} ...\n"
            "  fasim-motrix list\n"
            "  fasim-motrix run --robot cr5 --env fiveages\n"
            "  fasim-motrix run --robot galbot_golf --seconds 2\n"
        )
        return
    cmd = argv[0]
    if cmd == "list":
        cmd_list()
        return
    if cmd == "run":
        cmd_run(argv[1:])
        return
    raise SystemExit(f"unknown command {cmd!r} (expected list|run)")


if __name__ == "__main__":
    main()
