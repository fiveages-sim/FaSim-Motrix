"""Optional in-process ros2_control helpers (requires motrix_ros2_control)."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fasim_motrix import log
from fasim_motrix.sensors import ACTUATOR_FORCE_SENSOR_PREFIX

if TYPE_CHECKING:
    from fasim_motrix.profile import Ros2Profile

# Verbose JOINT/actuator mapping lines are only useful when debugging setup.
_DEBUG = os.environ.get("FASIM_MOTRIX_DEBUG", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


def _find_motrix_r2c_src(ws_root: Path) -> Path | None:
    """Locate motrix_ros2_control Python source dir in the ROS workspace."""
    for candidate in (
        ws_root / "src" / "arms_ros2_control" / "hardwares" / "motrix_ros2_control",
        ws_root / "src" / "motrix_ros2_control",
    ):
        if (candidate / "motrix_ros2_control").is_dir():
            return candidate
    return None


_HOST_ROS_ENV_CACHE: dict[tuple[str, str, str, str, str], dict[str, str]] = {}


def host_bash(setup_bash: str | Path, inner: str) -> list[str]:
    """Build a ``bash -c`` command that sources ROS + workspace then runs ``inner``.

    Matches ``motrix_ros2_control.host_nodes`` so companion processes use the
    system Python / ROS Jazzy stack instead of the Motrix 3.13 venv.
    """
    setup = Path(setup_bash).expanduser()
    src_pkg = _find_motrix_r2c_src(setup.resolve().parent.parent)
    py_root = str(src_pkg) if src_pkg is not None else ""
    py_export = f'export PYTHONPATH="{py_root}:$PYTHONPATH" && ' if py_root else ""
    return [
        "bash",
        "-c",
        "unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH; "
        "export PATH=/usr/bin:/bin; "
        + f'source /opt/ros/jazzy/setup.bash && source "{setup}" && '
        + py_export
        + inner,
    ]


def die_with_parent_preexec():
    """``preexec_fn`` that SIGTERMs a host companion when fasim-motrix dies.

    Companions run in their own sessions, so without this a SIGKILLed Motrix
    leaves Nav2 / chassis bridge running on the ROS graph. PDEATHSIG fires when
    the forking *thread* exits, so it is only armed from the main thread.
    """
    if threading.current_thread() is not threading.main_thread():
        return None
    parent = os.getpid()

    def _preexec() -> None:
        try:
            ctypes.CDLL(None, use_errno=True).prctl(1, 15)  # PR_SET_PDEATHSIG, SIGTERM
        except Exception:
            return
        if os.getppid() != parent:
            os.kill(os.getpid(), 15)

    return _preexec


def resolve_host_ros_env(setup_bash: str | Path) -> dict[str, str]:
    """Resolve and cache the sourced ROS 2 host environment in-process."""
    setup_resolved = str(Path(setup_bash).expanduser().resolve())
    cache_key = (
        setup_resolved,
        os.environ.get("ROS_DOMAIN_ID", ""),
        os.environ.get("RMW_IMPLEMENTATION", ""),
        os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE", ""),
        os.environ.get("ROS_HOME", ""),
    )
    cached = _HOST_ROS_ENV_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    proc = subprocess.run(
        host_bash(setup_bash, "env -0"),
        capture_output=True,
        check=True,
        timeout=15.0,
    )
    env: dict[str, str] = {}
    for entry in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0"):
        if "=" not in entry:
            continue
        k, v = entry.split("=", 1)
        if k:
            env[k] = v
    _HOST_ROS_ENV_CACHE[cache_key] = env
    return dict(env)


def resolve_host_executable(name: str, ros_env: dict[str, str]) -> str | None:
    """Resolve an executable using ``ros_env['PATH']``."""
    return shutil.which(name, path=ros_env.get("PATH"))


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
        src_pkg = _find_motrix_r2c_src(setup.resolve().parent.parent)
        if src_pkg is not None:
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
    if "rg75" in names:
        return "rg75"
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


_EMIT_CACHE_VERSION = 2
_EMIT_DEP_EXTS = frozenset(
    {".yaml", ".yml", ".xacro", ".urdf", ".xml", ".info", ".py", ".json"}
)
_EMIT_DEP_TEXT_REF_EXTS = frozenset({".xacro", ".urdf", ".xml", ".yaml", ".yml"})
_EMIT_DEP_SKIP_DIRS = frozenset(
    {"meshes", "meshes_dae", "textures", "__pycache__", ".git"}
)
_PLANNING_URDF_RE = re.compile(r"planning_urdf_path:\s*['\"]?([^'\"\n#]+)")
_FIND_PKG_RE = re.compile(r"\$\(find\s+([A-Za-z0-9_]+)\)")
_YAML_DESC_PKG_RE = re.compile(r"package:\s*['\"]?([A-Za-z0-9_]+_description)['\"]?")


def _emit_cache_root() -> Path | None:
    raw = os.environ.get("FASIM_MOTRIX_EMIT_CACHE", "").strip()
    if raw.lower() in ("0", "false", "off", "none"):
        return None
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "motrixsim" / "fasim_ros2_emit"


def _scan_desc_package_refs(path: str) -> list[str]:
    """Extract referenced ``$(find <pkg>)`` or ``package: <pkg>_description`` names."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    pkgs: list[str] = []
    for match in _FIND_PKG_RE.finditer(text):
        pkg = match.group(1).strip()
        if pkg and pkg not in pkgs:
            pkgs.append(pkg)
    for match in _YAML_DESC_PKG_RE.finditer(text):
        pkg = match.group(1).strip()
        if pkg and pkg not in pkgs:
            pkgs.append(pkg)
    return pkgs


def _emit_dependency_fingerprint(setup_bash: Path, *, robot: str = "") -> str:
    """Hash mtime/size of ROS control/description config files under workspace."""
    setup_resolved = setup_bash.resolve()
    install_dir = setup_resolved.parent
    ws_root = install_dir.parent
    entries: list[list[Any]] = []
    if setup_resolved.is_file():
        st = setup_resolved.stat()
        entries.append([str(setup_resolved), st.st_mtime_ns, st.st_size])

    base_roots: list[Path] = [
        install_dir / "motrix_ros2_control",
        ws_root / "src" / "arms_ros2_control" / "hardwares" / "motrix_ros2_control",
        ws_root / "src" / "motrix_ros2_control",
        install_dir / "robot_common_launch",
    ]
    robot_clean = (robot or "").strip()
    desc_roots: list[Path] = []
    if robot_clean:
        candidates: list[Path] = []
        for pattern in (
            f"{robot_clean}_description",
            f"{robot_clean}_common_description",
        ):
            p = install_dir / pattern
            if p.exists() and p not in candidates:
                candidates.append(p)
        for p in sorted(install_dir.glob(f"{robot_clean}_*_description")):
            if p.exists() and p not in candidates:
                candidates.append(p)
        desc_roots = candidates or sorted(install_dir.glob("*_description"))
    else:
        desc_roots = sorted(install_dir.glob("*_description"))

    queue: list[tuple[Path, bool]] = [(r, False) for r in base_roots] + [
        (r, True) for r in desc_roots
    ]
    queued_real_roots: set[str] = set()
    for root, _ in queue:
        if root.exists():
            queued_real_roots.add(os.path.realpath(root))

    seen_real_dirs: set[str] = set()
    seen_files: set[str] = set()
    idx = 0
    while idx < len(queue):
        root, follow_refs = queue[idx]
        idx += 1
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            real_dir = os.path.realpath(dirpath)
            if real_dir in seen_real_dirs:
                dirnames[:] = []
                continue
            seen_real_dirs.add(real_dir)
            dirnames[:] = sorted(d for d in dirnames if d not in _EMIT_DEP_SKIP_DIRS)
            for fn in sorted(filenames):
                ext = os.path.splitext(fn)[1].lower()
                if ext not in _EMIT_DEP_EXTS:
                    continue
                fp = os.path.join(dirpath, fn)
                if fp in seen_files:
                    continue
                seen_files.add(fp)
                try:
                    st = os.stat(fp)
                    entries.append([fp, st.st_mtime_ns, st.st_size])
                except OSError:
                    continue
                if follow_refs and ext in _EMIT_DEP_TEXT_REF_EXTS:
                    for pkg in _scan_desc_package_refs(fp):
                        pkg_dir = install_dir / pkg
                        if not pkg_dir.exists():
                            continue
                        real_pkg = os.path.realpath(pkg_dir)
                        if real_pkg not in queued_real_roots:
                            queued_real_roots.add(real_pkg)
                            queue.append((pkg_dir, True))

    entries.sort(key=lambda item: item[0])
    blob = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def _extract_planning_urdf_paths(yaml_text: str) -> list[str]:
    paths: list[str] = []
    for match in _PLANNING_URDF_RE.finditer(yaml_text):
        p = match.group(1).strip()
        if p and p not in paths:
            paths.append(p)
    return paths


def _emit_cache_lookup(cache_root: Path, key: str) -> tuple[dict, list[str]] | None:
    entry = cache_root / key
    meta_path = entry / "meta.json"
    yaml_cached = entry / "control.yaml"
    urdf_cached = entry / "robot.urdf"
    atm_cached = entry / "atm_params.yaml"
    if not (meta_path.is_file() and yaml_cached.is_file() and urdf_cached.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    has_atm = bool(meta.get("has_atm_params"))
    if has_atm and not atm_cached.is_file():
        return None
    for p in meta.get("planning_urdf_paths") or []:
        if not os.path.isfile(str(p)):
            return None

    try:
        fd, temp_yaml = tempfile.mkstemp(prefix="ros2_control_cached_", suffix=".yaml")
        os.close(fd)
        shutil.copyfile(yaml_cached, temp_yaml)
    except OSError:
        return None

    payload = dict(meta.get("payload") or {})
    if "yaml_path" not in payload or "robot_description_path" not in payload:
        try:
            os.unlink(temp_yaml)
        except OSError:
            pass
        return None
    payload["yaml_path"] = temp_yaml
    payload["robot_description_path"] = str(urdf_cached)
    payload["arms_target_manager_params"] = str(atm_cached) if has_atm else None
    try:
        os.utime(entry, None)
    except OSError:
        pass
    return payload, [str(w) for w in (meta.get("warnings") or [])]


def _emit_cache_store(
    cache_root: Path,
    key: str,
    payload: dict,
    warnings: list[str],
) -> None:
    yaml_src = Path(str(payload.get("yaml_path") or ""))
    urdf_src = Path(str(payload.get("robot_description_path") or ""))
    if not (yaml_src.is_file() and urdf_src.is_file()):
        return
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        return

    entry = cache_root / key
    tmp_dir = cache_root / f".{key}.{os.getpid()}.tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(yaml_src, tmp_dir / "control.yaml")
        shutil.copyfile(urdf_src, tmp_dir / "robot.urdf")
        atm_src_raw = payload.get("arms_target_manager_params")
        has_atm = False
        if atm_src_raw and Path(str(atm_src_raw)).is_file():
            shutil.copyfile(str(atm_src_raw), tmp_dir / "atm_params.yaml")
            has_atm = True

        yaml_text = yaml_src.read_text(encoding="utf-8", errors="replace")
        stored_payload = dict(payload)
        stored_payload["yaml_path"] = "control.yaml"
        stored_payload["robot_description_path"] = "robot.urdf"
        stored_payload["arms_target_manager_params"] = (
            "atm_params.yaml" if has_atm else None
        )
        meta = {
            "payload": stored_payload,
            "has_atm_params": has_atm,
            "planning_urdf_paths": _extract_planning_urdf_paths(yaml_text),
            "warnings": warnings,
        }
        (tmp_dir / "meta.json").write_text(
            json.dumps(meta, sort_keys=True), encoding="utf-8"
        )
        if entry.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            os.replace(tmp_dir, entry)
    except OSError:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    try:
        dirs = sorted(
            (d for d in cache_root.iterdir() if d.is_dir() and not d.name.startswith(".")),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        for old in dirs[16:]:
            shutil.rmtree(old, ignore_errors=True)
    except OSError:
        pass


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
    info_clean = str(info_file or "").strip()
    cache_root = None if log.is_debug() else _emit_cache_root()
    cache_key = ""
    if cache_root is not None:
        key_payload = {
            "v": _EMIT_CACHE_VERSION,
            "robot": robot,
            "robot_type": robot_type or "",
            "namespace": namespace or "",
            "setup_bash": str(setup_bash.resolve()),
            "enable_gripper": bool(enable_gripper),
            "mode": mode or "demo",
            "simple_position": bool(simple_position),
            "info_file": info_clean,
            "deps": _emit_dependency_fingerprint(setup_bash, robot=robot),
        }
        cache_key = hashlib.sha1(
            json.dumps(key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        hit = _emit_cache_lookup(cache_root, cache_key)
        if hit is not None:
            cached_payload, warnings = hit
            if warnings:
                print("\n".join(warnings))
            log.debug("ros2", f"emit cache hit ({cache_key})")
            return cached_payload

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
    if info_clean:
        args.extend(["--info-file", info_clean])
    if log.is_debug():
        log.debug("ros2", f"emit: {subprocess.list2cmdline(args)}")
    try:
        ros_env = resolve_host_ros_env(setup_bash)
        proc = subprocess.run(args, env=ros_env, capture_output=True, text=True, check=False)
    except Exception:
        cmd = host_bash(setup_bash, subprocess.list2cmdline(args))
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
    important: list[str] = []
    if proc.stderr:
        important = [
            ln
            for ln in proc.stderr.splitlines()
            if "[WARN]" in ln or "[ERROR]" in ln
        ]
        if log.is_debug():
            print(proc.stderr.rstrip())
        elif important:
            print("\n".join(important))
    if cache_root is not None and cache_key:
        _emit_cache_store(cache_root, cache_key, payload, important)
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


def _model_sensor_names(model) -> set[str]:
    """Return the set of sensor names declared on ``model`` (empty if unavailable)."""
    raw_sensors = getattr(model, "sensors", None)
    if raw_sensors is None:
        return set()
    try:
        return {str(getattr(s, "name", s)) for s in raw_sensors}
    except TypeError:
        return set()


def build_ros2_joint_maps(model, ros_joints: list[str]) -> dict[str, dict]:
    joint_names = list(model.joint_names)
    actuator_names = list(model.actuator_names)
    sensor_names = _model_sensor_names(model)
    mapping: dict[str, dict] = {}
    for ros_name in ros_joints:
        jname = match_motrix_name(joint_names, ros_name)
        aname = match_motrix_name(actuator_names, ros_name)
        if jname is None:
            print(f"ros2-control: WARNING no Motrix joint for {ros_name!r}")
            continue
        joint = model.get_joint(jname)
        actuator = model.get_actuator(aname) if aname else None
        raw_pos_idx = getattr(joint, "dof_pos_index", None)
        raw_vel_idx = getattr(joint, "dof_vel_index", None)
        dof_pos_index = (
            int(raw_pos_idx)
            if getattr(joint, "num_dof_pos", None) == 1 and isinstance(raw_pos_idx, (int, np.integer))
            else None
        )
        dof_vel_index = (
            int(raw_vel_idx)
            if getattr(joint, "num_dof_vel", None) == 1 and isinstance(raw_vel_idx, (int, np.integer))
            else None
        )
        raw_act_idx = getattr(actuator, "index", None) if actuator is not None else None
        actuator_index = int(raw_act_idx) if isinstance(raw_act_idx, (int, np.integer)) else None
        cand_sensor = f"{ACTUATOR_FORCE_SENSOR_PREFIX}{aname}" if aname else None
        effort_sensor_name = cand_sensor if (cand_sensor and cand_sensor in sensor_names) else None
        mapping[ros_name] = {
            "joint": joint,
            "joint_name": jname,
            "actuator": actuator,
            "actuator_name": aname,
            "dof_pos_index": dof_pos_index,
            "dof_vel_index": dof_vel_index,
            "actuator_index": actuator_index,
            "effort_sensor_name": effort_sensor_name,
        }
        log.debug(
            "ros2",
            f"map: {ros_name} → joint={jname}"
            + (f" actuator={aname}" if aname else " (no actuator)"),
        )
    if not mapping:
        raise SystemExit("ros2-control: failed to map any joints to the Motrix model")
    return mapping


def sync_state_to_buffers(mapping: dict, buffers: dict, data, *, model=None) -> None:
    dof_pos = None
    dof_vel = None
    if hasattr(data, "dof_pos") and hasattr(data, "dof_vel"):
        dof_pos = np.asarray(data.dof_pos, dtype=np.float64).reshape(-1)
        dof_vel = np.asarray(data.dof_vel, dtype=np.float64).reshape(-1)

    eff_model = model
    if eff_model is None:
        for entry in mapping.values():
            cand_model = getattr(entry.get("joint"), "model", None)
            if cand_model is not None:
                eff_model = cand_model
                break

    eff_ros_names: list[str] = []
    eff_sensor_names: list[str] = []
    for ros_name, entry in mapping.items():
        if ros_name not in buffers:
            continue
        sname = entry.get("effort_sensor_name")
        if isinstance(sname, str) and sname:
            eff_ros_names.append(ros_name)
            eff_sensor_names.append(sname)

    eff_by_name: dict[str, float] = {}
    if eff_model is not None and eff_sensor_names and hasattr(eff_model, "get_sensor_values"):
        eff_vals = np.asarray(eff_model.get_sensor_values(eff_sensor_names, data), dtype=np.float64).reshape(-1)
        for idx, ros_name in enumerate(eff_ros_names):
            if idx < eff_vals.size:
                val = float(eff_vals[idx])
                eff_by_name[ros_name] = val if np.isfinite(val) else 0.0

    for ros_name, entry in mapping.items():
        buf = buffers.get(ros_name)
        if buf is None:
            continue
        pos_idx = entry.get("dof_pos_index")
        vel_idx = entry.get("dof_vel_index")
        if (
            dof_pos is not None
            and dof_vel is not None
            and isinstance(pos_idx, int)
            and isinstance(vel_idx, int)
            and 0 <= pos_idx < dof_pos.size
            and 0 <= vel_idx < dof_vel.size
        ):
            buf["pos_state"][0] = float(dof_pos[pos_idx])
            buf["vel_state"][0] = float(dof_vel[vel_idx])
        else:
            pos = np.asarray(entry["joint"].get_dof_pos(data), dtype=np.float64).reshape(-1)
            vel = np.asarray(entry["joint"].get_dof_vel(data), dtype=np.float64).reshape(-1)
            buf["pos_state"][0] = float(pos[0]) if pos.size else 0.0
            buf["vel_state"][0] = float(vel[0]) if vel.size else 0.0
        buf["eff_state"][0] = eff_by_name.get(ros_name, 0.0)


def apply_commands_from_buffers(mapping: dict, buffers: dict, data) -> None:
    ctrls = None
    if hasattr(data, "actuator_ctrls"):
        ctrls = np.array(data.actuator_ctrls, copy=True)
    wrote_batch = False

    for ros_name, entry in mapping.items():
        actuator = entry.get("actuator")
        buf = buffers.get(ros_name)
        if actuator is None or buf is None:
            continue
        cmd = float(buf["pos_cmd"][0])
        if not np.isfinite(cmd):
            cmd = float(buf["pos_state"][0])
            buf["pos_cmd"][0] = cmd
        act_idx = entry.get("actuator_index")
        if ctrls is not None and isinstance(act_idx, int) and 0 <= act_idx < ctrls.size:
            ctrls[act_idx] = cmd
            wrote_batch = True
        else:
            actuator.set_ctrl(data, cmd)

    if wrote_batch and ctrls is not None:
        data.actuator_ctrls = ctrls


def init_command_buffers_from_state(buffers: dict) -> None:
    for buf in buffers.values():
        buf["pos_cmd"][0] = float(buf["pos_state"][0])
        buf["vel_cmd"][0] = 0.0
        buf["eff_cmd"][0] = 0.0


def _resolve_emit_type(
    args: Any,
    model,
    ros2_profile: Ros2Profile | None,
    *,
    usd_ee_type: str = "",
) -> str:
    cli_type = getattr(args, "ros2_type", "") or ""
    if cli_type:
        return cli_type
    if usd_ee_type:
        return usd_ee_type
    if ros2_profile and ros2_profile.type_from == "ee":
        ee = getattr(args, "ee", None)
        if ee and ee != "none":
            return str(ee)
        inferred = infer_ee_type_from_model(model)
        if inferred:
            log.detail("ros2", f"inferred EE type={inferred!r} from Motrix model")
            return inferred
        return ""
    if ros2_profile and ros2_profile.type:
        return ros2_profile.type
    inferred = infer_ee_type_from_model(model)
    if inferred:
        log.detail("ros2", f"inferred EE type={inferred!r} from Motrix model")
    return inferred


def _resolve_enable_gripper(
    args: Any,
    ee_type: str,
    ros2_profile: Ros2Profile | None,
    *,
    usd_enable_gripper: bool | None = None,
) -> bool:
    if ros2_profile is None:
        if usd_enable_gripper is not None:
            return bool(usd_enable_gripper)
        return bool(ee_type) or getattr(args, "grip", None) is not None
    flag = ros2_profile.enable_gripper
    if flag is True:
        return True
    if flag is False:
        return False
    # auto: honor USD ROS2ControlLaunch inputs:enableGripper if authored, else infer
    if usd_enable_gripper is not None and (bool(ee_type) or not usd_enable_gripper):
        return bool(usd_enable_gripper)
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
        log.detail(
            "ros2",
            f"broadcaster filtered to URDF joints ({len(filtered)} of {len(joints)})",
        )
    except Exception as exc:
        log.detail("ros2", f"broadcaster filter skipped: {exc}")


_DEFAULT_GRIPPER_FORCE_THRESHOLD = 20.0
_DEFAULT_GRIPPER_FORCE_FEEDBACK_RATIO = 0.1


def _urdf_effort_state_joints(urdf_xml: str) -> set[str]:
    """Return joint names that declare ``<state_interface name="effort"/>`` in ``<ros2_control>``."""
    import xml.etree.ElementTree as ET

    if not urdf_xml:
        return set()
    try:
        root = ET.fromstring(urdf_xml)
    except ET.ParseError:
        return set()
    effort_joints: set[str] = set()
    for rc in root.findall("ros2_control"):
        for joint in rc.findall("joint"):
            jname = str(joint.get("name") or "").strip()
            if not jname:
                continue
            for si in joint.findall("state_interface"):
                if str(si.get("name") or "").strip() == "effort":
                    effort_joints.add(jname)
                    break
    return effort_joints


def _soft_stop_env_settings() -> tuple[bool, float, float]:
    """Read ``FASIM_GRIPPER_*`` env overrides for simulation gripper soft-stop defaults."""
    raw_en = os.environ.get("FASIM_GRIPPER_SOFT_STOP", "1").strip().lower()
    enabled = raw_en not in ("0", "false", "no", "off")
    try:
        threshold = float(
            os.environ.get("FASIM_GRIPPER_FORCE_THRESHOLD", str(_DEFAULT_GRIPPER_FORCE_THRESHOLD))
            or _DEFAULT_GRIPPER_FORCE_THRESHOLD
        )
    except ValueError:
        threshold = _DEFAULT_GRIPPER_FORCE_THRESHOLD
    try:
        ratio = float(
            os.environ.get(
                "FASIM_GRIPPER_FORCE_FEEDBACK_RATIO",
                str(_DEFAULT_GRIPPER_FORCE_FEEDBACK_RATIO),
            )
            or _DEFAULT_GRIPPER_FORCE_FEEDBACK_RATIO
        )
    except ValueError:
        ratio = _DEFAULT_GRIPPER_FORCE_FEEDBACK_RATIO
    ratio = max(0.0, min(1.0, ratio))
    return enabled, threshold, ratio


def _apply_sim_gripper_soft_stop_defaults(yaml_path: str | Path, urdf_xml: str) -> list[str]:
    """Inject default soft-stop params into emitted controllers YAML when unconfigured."""
    if not yaml_path:
        return []
    enabled, force_threshold, force_feedback_ratio = _soft_stop_env_settings()
    if not enabled:
        return []
    effort_joints = _urdf_effort_state_joints(urdf_xml)
    if not effort_joints:
        return []

    import yaml

    try:
        path = Path(yaml_path)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        log.detail("ros2", f"gripper soft-stop default skipped (read): {exc}")
        return []
    if not isinstance(data, dict):
        return []

    cm_section = None
    for key, val in data.items():
        if key == "controller_manager" or str(key).endswith("/controller_manager"):
            if isinstance(val, dict):
                cm_section = val
                break
    cm_params = cm_section.get("ros__parameters") if isinstance(cm_section, dict) else None
    if not isinstance(cm_params, dict):
        return []

    modified: list[str] = []
    for ctrl_name, meta in cm_params.items():
        if not isinstance(meta, dict):
            continue
        ctrl_type = str(meta.get("type") or "").strip()
        if not ctrl_type.endswith("AdaptiveGripperController"):
            continue
        section = data.get(ctrl_name)
        if section is None:
            for key, val in data.items():
                if str(key).rsplit("/", 1)[-1] == ctrl_name and isinstance(val, dict):
                    section = val
                    break
        if not isinstance(section, dict):
            continue
        params = section.setdefault("ros__parameters", {})
        if not isinstance(params, dict):
            continue
        if "force_threshold" in params or "force_feedback_ratio" in params:
            continue
        joint_name = str(params.get("joint") or "gripper_joint").strip()
        if joint_name not in effort_joints:
            continue
        params["use_effort_interface"] = True
        params["force_threshold"] = force_threshold
        params["force_feedback_ratio"] = force_feedback_ratio
        params["require_closing_effort_sign"] = True
        modified.append(str(ctrl_name))

    if modified:
        try:
            path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            log.detail(
                "ros2",
                f"gripper soft-stop defaults enabled for {modified} "
                f"(threshold={force_threshold:g}N, ratio={force_feedback_ratio:g})",
            )
        except Exception as exc:
            log.detail("ros2", f"gripper soft-stop default skipped (write): {exc}")
            return []
    return modified


def configure_rclcpp_log_level(
    *, warn_only: bool | None = None, cdll_loader=None
) -> bool:
    """Quiet in-process rclcpp/controller_manager INFO chatter unless debugging."""
    use_warn = (not log.is_debug()) if warn_only is None else bool(warn_only)
    if not use_warn:
        return False
    loader = cdll_loader or ctypes.CDLL
    try:
        lib = loader("librcutils.so")
        lib.rcutils_logging_initialize()
        lib.rcutils_logging_set_default_logger_level(30)  # WARN
        return True
    except (OSError, AttributeError):
        return False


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
    summary_out: dict[str, Any] | None = None,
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

    from fasim_motrix.usd_launch import read_usd_ros2_control_config

    usd_cfg = read_usd_ros2_control_config(usd_path, robot_prim_name=robot_prim_name)
    setup_bash = resolve_ros2_setup(getattr(args, "ros2_setup", "") or "")

    stem = (
        (getattr(args, "ros2_robot", "") or "").strip()
        or usd_cfg.robot
        or (ros2_profile.robot if ros2_profile else "")
    )
    if not stem:
        if ros2_profile is not None:
            raise SystemExit(
                "--ros2-control: profile has no ros2.robot; add one or pass "
                "--ros2-robot"
            )
        stem = "cr5"
    mode = (
        (getattr(args, "ros2_mode", "") or "").strip()
        or usd_cfg.mode
        or (ros2_profile.mode if ros2_profile else "demo")
    )
    namespace = (
        (getattr(args, "ros2_namespace", "") or "").strip()
        or usd_cfg.namespace
        or (ros2_profile.namespace if ros2_profile else "")
    )

    ee_type = _resolve_emit_type(
        args, model, ros2_profile, usd_ee_type=usd_cfg.ee_type
    )
    enable_gripper = _resolve_enable_gripper(
        args, ee_type, ros2_profile, usd_enable_gripper=usd_cfg.enable_gripper
    )
    if not ee_type and enable_gripper and ros2_profile and ros2_profile.type:
        ee_type = ros2_profile.type
    if not ee_type and enable_gripper and (not ros2_profile or ros2_profile.type_from == "ee"):
        # Legacy CR5 smoke-test default when gripper requested without type.
        ee_type = "AG2F90-C"

    cli_info = str(getattr(args, "ros2_info_file", "") or "").strip()
    usd_info = (
        ""
        if cli_info
        else (usd_cfg.info_file or read_usd_ros2_info_file(usd_path, robot_prim_name=robot_prim_name))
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
    if info_file and summary_out is None:
        log.detail("ros2", f"OCS2 info_file={info_file!r} ({info_source})")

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
    if summary_out is None:
        log.detail("ros2", f"mapped {len(mapping)} joints (FASIM_MOTRIX_DEBUG=1 for per-joint lines)")
    buffers: dict = {}
    bind_motrix_joints(list(mapping.keys()), buffers)
    sync_state_to_buffers(mapping, buffers, data, model=model)
    init_command_buffers_from_state(buffers)

    urdf_path = Path(payload["robot_description_path"])
    urdf_xml = urdf_path.read_text(encoding="utf-8")
    _filter_broadcaster_joints(payload.get("yaml_path", ""), urdf_xml)
    _apply_sim_gripper_soft_stop_defaults(payload.get("yaml_path", ""), urdf_xml)
    if joint_limits_out is not None:
        joint_limits_out.update(read_urdf_joint_limits(urdf_path))
    ns = payload.get("namespace") or namespace or ""
    configure_rclcpp_log_level()
    mcm = MotrixControlManager()
    mcm.setup(
        urdf_xml,
        payload["yaml_path"],
        namespace=ns,
        use_sim_time=True,
        publish_clock=True,
    )
    activate = list(payload.get("activate") or [])
    if summary_out is None:
        log.detail("ros2", f"activate: {', '.join(activate) if activate else '(none)'}")
    mcm.activate(activate)

    companions = None
    companion_nodes: list[str] = []
    if not getattr(args, "ros2_no_companions", False):
        companions = Ros2HostCompanions(
            setup_bash=setup_bash,
            namespace=ns,
            use_sim_time=True,
        )
        atm_params = payload.get("arms_target_manager_params") or None
        usd_allow_atm = True if usd_cfg.enable_atm is None else bool(usd_cfg.enable_atm)
        enable_atm = (
            (not getattr(args, "ros2_no_atm", False))
            and usd_allow_atm
            and bool(atm_params)
        )
        if not getattr(args, "ros2_no_atm", False) and not atm_params:
            log.detail("ros2", "ATM params missing from emit; skipping arms_target_manager")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            companions.start_all(
                urdf_xml=urdf_xml,
                arms_target_manager_params=atm_params,
                enable_atm=enable_atm,
            )
        for line in buf.getvalue().splitlines():
            text = line.strip()
            if not text:
                continue
            if any(tok in text for tok in ("skipped", "WARN", "ERROR")):
                log.detail("ros2", text)
            else:
                log.debug("ros2", text)
        procs = getattr(companions, "_procs", {}) or {}
        for key, label in (("rsp", "robot_state_publisher"), ("atm", "arms_target_manager")):
            proc = procs.get(key)
            if proc is not None:
                companion_nodes.append(f"{label}(pid={proc.pid})")
        if summary_out is None and companion_nodes:
            log.detail("nodes", ", ".join(companion_nodes))

    if summary_out is not None:
        summary_out["mapped_joints"] = len(mapping)
        summary_out["activate"] = activate
        if info_file:
            summary_out["info_file"] = (info_file, info_source)
        if companion_nodes:
            summary_out["nodes"] = companion_nodes
    return mcm, mapping, buffers, companions
