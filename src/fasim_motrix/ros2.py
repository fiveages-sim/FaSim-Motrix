"""Optional in-process ros2_control helpers (requires motrix_ros2_control)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from fasim_motrix.profile import Ros2Profile

# Verbose JOINT/actuator mapping lines are only useful when debugging setup.
_DEBUG = os.environ.get("FASIM_MOTRIX_DEBUG", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


def host_bash(setup_bash: str | Path, inner: str) -> list[str]:
    """Build a ``bash -c`` command that sources ROS + workspace then runs ``inner``.

    Matches ``motrix_ros2_control.host_nodes`` so companion processes use the
    system Python / ROS Jazzy stack instead of the Motrix 3.13 venv.
    """
    setup = Path(setup_bash).expanduser()
    src_pkg = setup.resolve().parent.parent / "src" / "motrix_ros2_control"
    py_root = str(src_pkg) if (src_pkg / "motrix_ros2_control").is_dir() else ""
    py_export = f'export PYTHONPATH="{py_root}:$PYTHONPATH"; ' if py_root else ""
    return [
        "bash",
        "-c",
        "unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH; "
        "export PATH=/usr/bin:/bin; "
        + f'source /opt/ros/jazzy/setup.bash && source "{setup}" && '
        + py_export
        + inner,
    ]


def resolve_ros2_setup(explicit: str = "") -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("MOTRIX_ROS2_SETUP", "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(Path.home() / "ros2_ws/install/setup.bash")
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit(
        "ros2 setup.bash not found. Pass --ros2-setup or set MOTRIX_ROS2_SETUP "
        "(expected ~/ros2_ws/install/setup.bash)."
    )


def ensure_motrix_ros2_control_importable() -> None:
    setup = None
    try:
        setup = resolve_ros2_setup(os.environ.get("MOTRIX_ROS2_SETUP", ""))
    except SystemExit:
        pass
    if setup is not None:
        src_pkg = setup.parent.parent / "src" / "motrix_ros2_control"
        if (src_pkg / "motrix_ros2_control").is_dir():
            src_s = str(src_pkg)
            if src_s in sys.path:
                sys.path.remove(src_s)
            sys.path.insert(0, src_s)
        root = setup.parent
        for py_ver in (
            f"python{sys.version_info.major}.{sys.version_info.minor}",
            "python3.12",
        ):
            site = root / "lib" / py_ver / "site-packages"
            if site.is_dir() and str(site) not in sys.path:
                sys.path.append(str(site))
                break
    try:
        import motrix_ros2_control  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Cannot import motrix_ros2_control. Build it with the Motrix venv Python, e.g.\n"
            "  cd ~/ros2_ws && source /opt/ros/jazzy/setup.bash && \\\n"
            "  colcon build --packages-select motrix_ros2_control robot_common_launch \\\n"
            f"    --cmake-args -DPython3_EXECUTABLE={sys.executable}\n"
            f"Then source install/setup.bash. Underlying error: {exc}"
        ) from exc


def _infer_ee_type_from_registry(model) -> str:
    """Match the active hand against eef_control_registry side templates.

    Isaac launches select the EEF type explicitly and compose controllers from
    this registry; FaSim has no launch type, so match the template's joint list
    against the loaded model instead of keeping a hard-coded type whitelist.
    """
    try:
        import yaml
        from ament_index_python.packages import get_package_share_directory

        root = Path(get_package_share_directory("robot_common_launch"))
        registry = yaml.safe_load(
            (root / "config" / "eef_control_registry.yaml").read_text()
        ) or {}
    except Exception:
        return ""
    names = {str(n).rsplit("/", 1)[-1] for n in model.joint_names}
    for key, entry in registry.items():
        if str(key).startswith("_") or not isinstance(entry, dict):
            continue
        template = entry.get("template")
        package = entry.get("package")
        if not template or not package:
            continue
        try:
            base = Path(get_package_share_directory(str(package)))
            text = (base / template).read_text().replace("{side_}", "left_").replace("{side}", "left")
            data = yaml.safe_load(text) or {}
        except Exception:
            continue
        joints = []
        for value in data.values():
            if not isinstance(value, dict):
                continue
            params = value.get("ros__parameters") or {}
            joints = [str(j) for j in (params.get("joints") or [])]
            if joints:
                break
        if joints and all(j in names for j in joints):
            return str(key)
    return ""


def infer_ee_type_from_model(model) -> str:
    inferred = _infer_ee_type_from_registry(model)
    if inferred:
        return inferred
    names = " ".join(list(model.joint_names) + list(model.actuator_names)).lower()
    if "ag2f120" in names:
        return "AG2F120S"
    if "ag2f90" in names or "gripper_joint" in names:
        return "AG2F90-C"
    if "robotiq" in names or "finger_joint" in names:
        return "robotiq85"
    if "galbot_gripper" in names or "gripper_l_" in names or "gripper_r_" in names:
        return "galbot_gripper"
    return ""


def read_usd_ros2_info_file(
    usd_path: Path | str | None,
    *,
    robot_prim_name: str = "",
) -> str:
    """Read authored ``inputs:infoFile`` from ``ROS2ControlLaunch`` in a USD layer.

    Uses ``Sdf.Layer.FindOrOpen`` so local ``inputs:infoFile`` overrides (e.g.
    ``fixed_base_tcp`` in env `.usda` scenes) are read quickly without opening
    cloud payloads, even when ``ROS=none`` strips ``ROS_Control`` later.
    """
    if usd_path is None:
        return ""
    root_path = Path(usd_path)
    if not root_path.is_file():
        return ""

    from pxr import Sdf

    def _scan_layer(layer: Sdf.Layer, seen: set[str]) -> list[tuple[str, str]]:
        layer_id = str(layer.realPath or layer.identifier)
        if layer_id in seen:
            return []
        seen.add(layer_id)
        hits: list[tuple[str, str]] = []

        def walk(spec) -> None:
            if spec.name == "ROS2ControlLaunch":
                attr = spec.attributes.get("inputs:infoFile")
                val = getattr(attr, "default", None) if attr is not None else None
                if isinstance(val, str) and val.strip():
                    hits.append((str(spec.path), val.strip()))
            for child in spec.nameChildren:
                walk(child)

        walk(layer.pseudoRoot)
        if hits:
            return hits
        base_dir = Path(layer.realPath).parent if layer.realPath else root_path.parent
        for sub in layer.subLayerPaths:
            sub_str = str(sub).strip()
            if not sub_str or "://" in sub_str:
                continue
            sub_path = (base_dir / sub_str).resolve() if not Path(sub_str).is_absolute() else Path(sub_str)
            if not sub_path.is_file():
                continue
            sub_layer = Sdf.Layer.FindOrOpen(str(sub_path))
            if sub_layer is not None:
                hits = _scan_layer(sub_layer, seen)
                if hits:
                    return hits
        return []

    root_layer = Sdf.Layer.FindOrOpen(str(root_path))
    if root_layer is None:
        return ""
    matches = _scan_layer(root_layer, set())
    if not matches:
        return ""
    if robot_prim_name:
        token = f"/{robot_prim_name}/"
        for prim_path, value in matches:
            if token in prim_path:
                return value
    return matches[0][1]


def run_motrix_emit_control(
    *,
    robot: str,
    robot_type: str,
    namespace: str,
    setup_bash: Path,
    enable_gripper: bool,
    mode: str = "demo",
    simple_position: bool = False,
    info_file: str = "",
) -> dict:
    args = [
        "/usr/bin/python3",
        "-m",
        "motrix_ros2_control.emit_control",
        "--robot",
        robot,
        "--type",
        robot_type or "",
        "--namespace",
        namespace or "",
        "--mode",
        mode or "demo",
        "--enable-gripper",
        "true" if enable_gripper else "false",
        "--simple-position",
        "true" if simple_position else "false",
    ]
    info_clean = str(info_file or "").strip()
    if info_clean:
        args.extend(["--info-file", info_clean])
    src_pkg = setup_bash.parent.parent / "src" / "motrix_ros2_control"
    py_export = ""
    if (src_pkg / "motrix_ros2_control").is_dir():
        py_export = f'export PYTHONPATH="{src_pkg}:$PYTHONPATH"; '
    cmd = [
        "bash",
        "-c",
        "unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH; "
        "export PATH=/usr/bin:/bin; "
        + f'source /opt/ros/jazzy/setup.bash && source "{setup_bash}" && '
        + py_export
        + subprocess.list2cmdline(args),
    ]
    if _DEBUG:
        print(f"ros2 emit: {subprocess.list2cmdline(args)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(
            f"motrix_emit_control failed ({proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise SystemExit(f"motrix_emit_control produced no stdout:\n{proc.stderr}")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"motrix_emit_control JSON parse failed: {lines[-1]!r}\nstderr:\n{proc.stderr}"
        ) from exc
    if "yaml_path" not in payload or "robot_description_path" not in payload:
        raise SystemExit(f"motrix_emit_control payload missing keys: {payload!r}")
    if proc.stderr:
        print(proc.stderr.rstrip())
    return payload


def match_motrix_name(candidates: list[str], ros_name: str) -> str | None:
    if ros_name in candidates:
        return ros_name
    exact = [n for n in candidates if n.endswith("/" + ros_name)]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        print(
            f"ros2-control: WARNING ambiguous Motrix match for {ros_name!r}: "
            f"{[n.rsplit('/', 1)[-1] for n in exact]}"
        )
        return None
    # Underscore suffix (e.g. ros ``gripper_joint`` vs Motrix ``left_gripper_joint``)
    # is ambiguous on dual-arm robots — require a unique hit.
    suffix_hits = [n for n in candidates if n.endswith("_" + ros_name)]
    if len(suffix_hits) == 1:
        return suffix_hits[0]
    if len(suffix_hits) > 1:
        print(
            f"ros2-control: WARNING ambiguous Motrix match for {ros_name!r}: "
            f"{[n.rsplit('/', 1)[-1] for n in suffix_hits]} "
            f"(pass left_gripper_joint / right_gripper_joint explicitly)"
        )
        return None
    act = f"{ros_name}_actuator"
    act_hits = [
        n for n in candidates if n == act or n.endswith("/" + act) or n.endswith("_" + act)
    ]
    if len(act_hits) == 1:
        return act_hits[0]
    if len(act_hits) > 1:
        print(
            f"ros2-control: WARNING ambiguous Motrix actuator match for {ros_name!r}: "
            f"{[n.rsplit('/', 1)[-1] for n in act_hits]}"
        )
        return None
    return None


def _gripper_joint_candidates(
    activate: list[str],
    *,
    ros2_profile: Ros2Profile | None,
) -> list[str]:
    """Resolve dual-arm gripper joint names from activate list / profile."""
    names: list[str] = []
    for item in activate:
        low = item.lower()
        if "gripper" not in low:
            continue
        base = item
        for suffix in ("_controller", "_cmd", "_position_controller"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        if not base.endswith("_joint"):
            base = f"{base}_joint"
        if base not in names:
            names.append(base)
    if names:
        return names
    if ros2_profile is None:
        return ["gripper_joint"]
    out: list[str] = []
    for side, ee in (("left", ros2_profile.left_type), ("right", ros2_profile.right_type)):
        if ee:
            out.append(f"{side}_gripper_joint")
    if out:
        return out
    single = (ros2_profile.gripper_joint or "gripper_joint").strip()
    return [single] if single else []


def build_ros2_joint_maps(model, ros_joints: list[str]) -> dict[str, dict]:
    joint_names = list(model.joint_names)
    actuator_names = list(model.actuator_names)
    mapping: dict[str, dict] = {}
    for ros_name in ros_joints:
        jname = match_motrix_name(joint_names, ros_name)
        aname = match_motrix_name(actuator_names, ros_name)
        if jname is None:
            print(f"ros2-control: WARNING no Motrix joint for {ros_name!r}")
            continue
        joint = model.get_joint(jname)
        actuator = model.get_actuator(aname) if aname else None
        mapping[ros_name] = {
            "joint": joint,
            "joint_name": jname,
            "actuator": actuator,
            "actuator_name": aname,
        }
        if _DEBUG:
            print(
                f"ros2-control map: {ros_name} → joint={jname}"
                + (f" actuator={aname}" if aname else " (no actuator)")
            )
    if not mapping:
        raise SystemExit("ros2-control: failed to map any joints to the Motrix model")
    print(
        f"ros2-control: mapped {len(mapping)} joints "
        f"(set FASIM_MOTRIX_DEBUG=1 for per-joint lines)"
    )
    return mapping


def sync_state_to_buffers(mapping: dict, buffers: dict, data) -> None:
    for ros_name, entry in mapping.items():
        buf = buffers.get(ros_name)
        if buf is None:
            continue
        pos = np.asarray(entry["joint"].get_dof_pos(data), dtype=np.float64).reshape(-1)
        vel = np.asarray(entry["joint"].get_dof_vel(data), dtype=np.float64).reshape(-1)
        buf["pos_state"][0] = float(pos[0]) if pos.size else 0.0
        buf["vel_state"][0] = float(vel[0]) if vel.size else 0.0
        buf["eff_state"][0] = 0.0


def apply_commands_from_buffers(mapping: dict, buffers: dict, data) -> None:
    for ros_name, entry in mapping.items():
        actuator = entry.get("actuator")
        buf = buffers.get(ros_name)
        if actuator is None or buf is None:
            continue
        cmd = float(buf["pos_cmd"][0])
        if not np.isfinite(cmd):
            cmd = float(buf["pos_state"][0])
            buf["pos_cmd"][0] = cmd
        actuator.set_ctrl(data, cmd)


def init_command_buffers_from_state(buffers: dict) -> None:
    for buf in buffers.values():
        buf["pos_cmd"][0] = float(buf["pos_state"][0])
        buf["vel_cmd"][0] = 0.0
        buf["eff_cmd"][0] = 0.0


def _resolve_emit_type(args: Any, model, ros2_profile: Ros2Profile | None) -> str:
    cli_type = getattr(args, "ros2_type", "") or ""
    if cli_type:
        return cli_type
    if ros2_profile and ros2_profile.type_from == "ee":
        ee = getattr(args, "ee", None)
        if ee and ee != "none":
            return str(ee)
        inferred = infer_ee_type_from_model(model)
        if inferred:
            print(f"ros2-control: inferred EE type={inferred!r} from Motrix model")
            return inferred
        return ""
    if ros2_profile and ros2_profile.type:
        return ros2_profile.type
    inferred = infer_ee_type_from_model(model)
    if inferred:
        print(f"ros2-control: inferred EE type={inferred!r} from Motrix model")
    return inferred


def _resolve_enable_gripper(
    args: Any, ee_type: str, ros2_profile: Ros2Profile | None
) -> bool:
    if ros2_profile is None:
        return bool(ee_type) or getattr(args, "grip", None) is not None
    flag = ros2_profile.enable_gripper
    if flag is True:
        return True
    if flag is False:
        return False
    # auto
    return bool(ee_type) or getattr(args, "grip", None) is not None


def read_urdf_joint_limits(urdf_path: Path | str) -> dict[str, tuple[float, float]]:
    """Return {joint_name: (lower, upper)} for URDF joints with limits."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(str(urdf_path)).getroot()
    except Exception:
        return {}
    out: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        name = joint.get("name")
        limit = joint.find("limit")
        if not name or limit is None:
            continue
        lo = limit.get("lower")
        hi = limit.get("upper")
        if lo is None and hi is None:
            continue
        out[name] = (
            float(lo) if lo is not None else float("-inf"),
            float(hi) if hi is not None else float("inf"),
        )
    return out


def _read_wbc_task_frames(
    yaml_path: str | Path, setup_bash: Path, stem: str
) -> dict[str, str]:
    """Read eeFrame/eeFrame1/bodyFrame/headFrame from the OCS2 task .info file."""
    import re

    import yaml

    try:
        data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    params = (data.get("ocs2_wbc_controller") or {}).get("ros__parameters") or {}
    robot = str(params.get("robot_name") or stem)
    info = str(params.get("info_file_name") or "mobile_base_tcp")
    pkg = f"{robot}_description"
    candidates: list[Path] = []
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.append(
            Path(get_package_share_directory(pkg)) / "config" / "ocs2" / f"{info}.info"
        )
    except Exception:
        pass
    setup = Path(setup_bash).expanduser().resolve()
    prefix = setup.parent
    candidates.append(prefix / "share" / pkg / "config" / "ocs2" / f"{info}.info")
    task = next((c for c in candidates if c.is_file()), None)
    if task is None:
        src_root = prefix.parent / "src"
        if src_root.is_dir():
            hits = list(src_root.glob(f"**/{pkg}/config/ocs2/{info}.info"))
            task = hits[0] if hits else None
    if task is None:
        return {}
    text = task.read_text(encoding="utf-8", errors="replace")
    frames: dict[str, str] = {"task_file": str(task)}
    for key in ("baseFrame", "eeFrame", "eeFrame1", "bodyFrame", "headFrame"):
        m = re.search(rf'^\s*{key}\s+"([^"]+)"', text, re.MULTILINE)
        if m:
            frames[key] = m.group(1)
    return frames


def _filter_broadcaster_joints(yaml_path: str | Path, urdf_xml: str) -> None:
    """Drop joints the emitted URDF removed from joint_state_broadcaster.

    Some descriptions (Gento) keep gripper joints in the broadcaster config
    after emit strips them from the planning URDF; activating the broadcaster
    then fails on the missing state interface.
    """
    if not yaml_path:
        return
    import xml.etree.ElementTree as ET

    import yaml

    try:
        root = ET.fromstring(urdf_xml)
        urdf_joints = {
            str(j.get("name")) for j in root.findall("joint") if j.get("name")
        }
        path = Path(yaml_path)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        params = (data.get("joint_state_broadcaster") or {}).get(
            "ros__parameters"
        ) or {}
        joints = params.get("joints")
        if not joints:
            return
        filtered = [str(j) for j in joints if str(j) in urdf_joints]
        if len(filtered) == len(joints):
            return
        params["joints"] = filtered
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        print(
            "ros2-control: broadcaster filtered to URDF joints "
            f"({len(filtered)} of {len(joints)})"
        )
    except Exception as exc:
        print(f"ros2-control: broadcaster filter skipped: {exc}")


def setup_ros2_control(
    args,
    model,
    data,
    *,
    ros2_profile: Ros2Profile | None = None,
    usd_path: Path | None = None,
    robot_prim_name: str = "",
    frames_out: dict[str, str] | None = None,
    joint_limits_out: dict[str, tuple[float, float]] | None = None,
):
    """Emit config, bind buffers, bring up in-process CM + host companions.

    When ``ros2_profile`` is set, stem/mode/joints defaults come from the YAML
    registry instead of CR5 hardcodes.
    Returns (mcm, mapping, buffers, companions).
    """
    os.environ.setdefault("ROS_HOME", str(Path(tempfile.gettempdir()) / "motrix_ros_home"))
    Path(os.environ["ROS_HOME"], "log").mkdir(parents=True, exist_ok=True)

    ensure_motrix_ros2_control_importable()
    from motrix_ros2_control import MotrixControlManager, bind_motrix_joints
    from motrix_ros2_control.host_nodes import Ros2HostCompanions

    setup_bash = resolve_ros2_setup(getattr(args, "ros2_setup", "") or "")

    stem = (
        getattr(args, "ros2_robot", "") or ""
    ).strip() or (ros2_profile.robot if ros2_profile else "")
    if not stem:
        if ros2_profile is not None:
            raise SystemExit(
                "--ros2-control: profile has no ros2.robot; add one or pass "
                "--ros2-robot"
            )
        stem = "cr5"
    mode = (
        getattr(args, "ros2_mode", "") or ""
    ).strip() or (ros2_profile.mode if ros2_profile else "demo")
    namespace = getattr(args, "ros2_namespace", "") or (
        ros2_profile.namespace if ros2_profile else ""
    )

    ee_type = _resolve_emit_type(args, model, ros2_profile)
    enable_gripper = _resolve_enable_gripper(args, ee_type, ros2_profile)
    if not ee_type and enable_gripper and ros2_profile and ros2_profile.type:
        ee_type = ros2_profile.type
    if not ee_type and enable_gripper and (not ros2_profile or ros2_profile.type_from == "ee"):
        # Legacy CR5 smoke-test default when gripper requested without type.
        ee_type = "AG2F90-C"

    cli_info = str(getattr(args, "ros2_info_file", "") or "").strip()
    usd_info = (
        ""
        if cli_info
        else read_usd_ros2_info_file(usd_path, robot_prim_name=robot_prim_name)
    )
    prof_info = str(ros2_profile.info_file or "").strip() if ros2_profile else ""
    if cli_info:
        info_file, info_source = cli_info, "cli"
    elif usd_info:
        info_file, info_source = usd_info, "usd"
    elif prof_info:
        info_file, info_source = prof_info, "profile"
    else:
        info_file, info_source = "", ""
    if info_file:
        print(f"ros2-control: OCS2 info_file={info_file!r} ({info_source})")

    payload = run_motrix_emit_control(
        robot=stem,
        robot_type=ee_type,
        namespace=namespace or "",
        setup_bash=setup_bash,
        enable_gripper=enable_gripper,
        mode=mode or "demo",
        simple_position=bool(getattr(args, "ros2_simple_position", False)),
        info_file=info_file,
    )
    if frames_out is not None:
        frames_out.update(
            _read_wbc_task_frames(payload.get("yaml_path", ""), setup_bash, stem)
        )

    default_joints = list(ros2_profile.default_joints) if ros2_profile else [
        f"joint{i}" for i in range(1, 7)
    ]
    if payload.get("joints"):
        ros_joints = list(payload["joints"])
    elif default_joints:
        ros_joints = list(default_joints)
    else:
        raise SystemExit(
            "ros2-control: emit returned no joints and profile has no default_joints"
        )

    for gname in _gripper_joint_candidates(
        list(payload.get("activate") or []),
        ros2_profile=ros2_profile,
    ):
        if gname not in ros_joints:
            ros_joints.append(gname)

    mapping = build_ros2_joint_maps(model, ros_joints)
    buffers: dict = {}
    bind_motrix_joints(list(mapping.keys()), buffers)
    sync_state_to_buffers(mapping, buffers, data)
    init_command_buffers_from_state(buffers)

    urdf_path = Path(payload["robot_description_path"])
    urdf_xml = urdf_path.read_text(encoding="utf-8")
    _filter_broadcaster_joints(payload.get("yaml_path", ""), urdf_xml)
    if joint_limits_out is not None:
        joint_limits_out.update(read_urdf_joint_limits(urdf_path))
    ns = payload.get("namespace") or namespace or ""
    mcm = MotrixControlManager()
    mcm.setup(
        urdf_xml,
        payload["yaml_path"],
        namespace=ns,
        use_sim_time=True,
        publish_clock=True,
    )
    activate = list(payload.get("activate") or [])
    print(f"ros2-control activate: {activate}")
    mcm.activate(activate)

    companions = None
    if not getattr(args, "ros2_no_companions", False):
        companions = Ros2HostCompanions(
            setup_bash=setup_bash,
            namespace=ns,
            use_sim_time=True,
        )
        atm_params = payload.get("arms_target_manager_params") or None
        enable_atm = (not getattr(args, "ros2_no_atm", False)) and bool(atm_params)
        if not getattr(args, "ros2_no_atm", False) and not atm_params:
            print("ros2-control: ATM params missing from emit; skipping arms_target_manager")
        companions.start_all(
            urdf_xml=urdf_xml,
            arms_target_manager_params=atm_params,
            enable_atm=enable_atm,
        )
    return mcm, mapping, buffers, companions
