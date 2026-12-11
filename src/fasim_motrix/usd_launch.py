"""Parse authored Isaac ROS 2 / Nav2 launch metadata from FaSim USD layers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from fasim_motrix.profile import RobotProfile

# Exact robot_common_launch EE keys that must preserve uppercase/hyphens.
_EE_TYPE_CASE_PRESERVE = frozenset(
    {"AG2F90-C", "AG2F90-C-Soft", "AG2F120S", "robotiq85"}
)


@dataclass(frozen=True)
class UsdRos2ControlConfig:
    """Authored ``ROS2ControlLaunch`` + USD EE variant metadata."""

    robot: str = ""
    ee_type: str = ""
    left_ee_type: str = ""
    right_ee_type: str = ""
    mode: str = ""
    info_file: str = ""
    arms: str = ""
    namespace: str = ""
    enable_gripper: bool | None = None
    enable_atm: bool | None = None


@dataclass(frozen=True)
class UsdNavigationConfig:
    """Authored ``NavigationLaunch`` metadata from a scene USD."""

    enabled: bool = False
    map_path: str = ""
    params_file: str = ""
    nav2_profile: str = "map_only"
    robot: str = ""
    scan_topic: str = "/scan"
    odom_topic: str = "/odom"
    use_sim_time: bool = True
    use_rviz: bool = False
    publish_map_world_tf: bool = True
    publish_map_odom_tf: bool = False
    launch_package: str = "robot_common_launch"
    launch_file: str = "navigation_isaac_gt.launch.py"
    extra_args: str = ""


def normalize_ee_type_key(selection: str) -> str:
    """Map a USD EE variant selection to a ``robot_common_launch`` type key."""
    name = str(selection or "").strip()
    if not name or name.lower() == "none":
        return ""
    if name in _EE_TYPE_CASE_PRESERVE:
        return name
    return name.lower()


def is_world_env_usd(usd_path: Path | str | None) -> bool:
    """Return True when ``usd_path`` is a scene USD whose defaultPrim is ``World``."""
    if usd_path is None:
        return False
    path = Path(usd_path)
    if not path.is_file():
        return False
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        return False
    return str(layer.defaultPrim or "").strip() == "World"


def _resolve_local_asset_ref(base_dir: Path, raw_asset: object) -> Path | None:
    text = str(raw_asset or "").strip()
    if not text or "://" in text or text.startswith(("http:", "https:", "omniverse:")):
        return None
    cand = Path(text).expanduser()
    if not cand.is_absolute():
        cand = (base_dir / cand).resolve()
    else:
        cand = cand.resolve()
    return cand if cand.is_file() else None


def _safe_variant_selections(spec) -> dict[str, str]:
    if spec.path == spec.layer.pseudoRoot.path:
        return {}
    if not spec.HasInfo("variantSelection"):
        return {}
    try:
        return {str(k): str(v) for k, v in spec.variantSelections.items()}
    except Exception:
        return {}


def _iter_local_layers_bfs(root_path: Path, *, include_payloads: bool = True) -> list[Any]:
    """Return local ``Sdf.Layer`` objects reachable from ``root_path`` (strongest first)."""
    from pxr import Sdf

    root_resolved = root_path.resolve()
    first = Sdf.Layer.FindOrOpen(str(root_resolved))
    if first is None:
        return []

    ordered: list[Any] = []
    seen: set[str] = set()
    # Queue holds (layer, composed_mount_path_for_default_prim).
    # For root/sublayers mount_path is ""; for payloads/refs on /World/FiveAges_W2
    # mount_path is "/World/FiveAges_W2" so variantSelections match exact composed paths.
    queue: list[tuple[Any, str]] = [(first, "")]
    selected_variants: dict[str, dict[str, str]] = {}

    def _composed_path(spec_path_s: str, default_prim: str, mount_path: str) -> str:
        clean = spec_path_s.split("{", 1)[0]
        if not mount_path:
            return clean
        if default_prim:
            dp = "/" + default_prim
            if clean == dp:
                return mount_path
            if clean.startswith(dp + "/"):
                return mount_path + clean[len(dp) :]
        return mount_path + clean

    while queue:
        layer, mount_path = queue.pop(0)
        layer_id = str(layer.realPath or layer.identifier)
        if layer_id in seen:
            continue
        seen.add(layer_id)
        ordered.append(layer)

        default_prim = str(layer.defaultPrim or "").strip()
        base_dir = Path(layer.realPath).parent if layer.realPath else root_resolved.parent
        for sub in layer.subLayerPaths:
            sub_path = _resolve_local_asset_ref(base_dir, sub)
            if sub_path is not None:
                sub_layer = Sdf.Layer.FindOrOpen(str(sub_path))
                if sub_layer is not None:
                    queue.append((sub_layer, mount_path))

        if not include_payloads:
            continue

        stack = list(layer.pseudoRoot.nameChildren.values())
        while stack:
            spec = stack.pop()
            cpath = _composed_path(str(spec.path), default_prim, mount_path)
            vsels = _safe_variant_selections(spec)
            if vsels:
                cur = selected_variants.setdefault(cpath, {})
                for k, v in vsels.items():
                    cur.setdefault(k, v)
            for ref in spec.referenceList.GetAddedOrExplicitItems():
                ref_path = _resolve_local_asset_ref(base_dir, ref.assetPath)
                if ref_path is not None:
                    ref_layer = Sdf.Layer.FindOrOpen(str(ref_path))
                    if ref_layer is not None:
                        queue.append((ref_layer, cpath))
            for payload in spec.payloadList.GetAddedOrExplicitItems():
                pay_path = _resolve_local_asset_ref(base_dir, payload.assetPath)
                if pay_path is not None:
                    pay_layer = Sdf.Layer.FindOrOpen(str(pay_path))
                    if pay_layer is not None:
                        queue.append((pay_layer, cpath))
            if spec.HasInfo("variantSetNames"):
                sel_map = selected_variants.get(cpath, {})
                for vset_name, vset in spec.variantSets.items():
                    chosen = sel_map.get(vset_name)
                    if chosen and chosen in vset.variants:
                        stack.append(vset.variants[chosen].primSpec)
                    elif not chosen:
                        for variant in vset.variants.values():
                            stack.append(variant.primSpec)
            stack.extend(spec.nameChildren.values())

    return ordered


def _walk_prim_specs(layer):
    stack = list(layer.pseudoRoot.nameChildren.values())
    while stack:
        spec = stack.pop()
        yield spec
        if spec.HasInfo("variantSetNames"):
            vsels = _safe_variant_selections(spec)
            for vset_name, vset in spec.variantSets.items():
                chosen = vsels.get(vset_name)
                if chosen and chosen in vset.variants:
                    stack.append(vset.variants[chosen].primSpec)
                elif not chosen:
                    for variant in vset.variants.values():
                        stack.append(variant.primSpec)
        stack.extend(spec.nameChildren.values())


def _authored_attr(spec, attr_name: str) -> Any:
    attr = spec.attributes.get(attr_name)
    if attr is None or not attr.HasDefaultValue():
        return None
    return attr.default


def _collect_node_attrs(
    usd_path: Path,
    *,
    node_name: str,
    robot_prim_name: str = "",
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Collect authored attributes on ``node_name`` across local USD layers.

    Strongest (root/sublayer) opinion wins per attribute; returns
    ``(attrs, authoring_layer_dir_by_attr)``.
    """
    layers = _iter_local_layers_bfs(usd_path, include_payloads=True)
    matched: list[tuple[str, Any, Path]] = []
    fallback: list[tuple[str, Any, Path]] = []
    token = f"/{robot_prim_name}/" if robot_prim_name else ""

    for layer in layers:
        layer_dir = Path(layer.realPath).parent if layer.realPath else usd_path.parent
        for spec in _walk_prim_specs(layer):
            if spec.name != node_name:
                continue
            path_s = str(spec.path)
            if token and token in path_s:
                matched.append((path_s, spec, layer_dir))
            else:
                fallback.append((path_s, spec, layer_dir))

    ordered_specs = matched if matched else fallback
    attrs: dict[str, Any] = {}
    attr_dirs: dict[str, Path] = {}
    for _path_s, spec, layer_dir in ordered_specs:
        for attr_name, attr_spec in spec.attributes.items():
            if not attr_name.startswith("inputs:"):
                continue
            if not attr_spec.HasDefaultValue():
                continue
            val = attr_spec.default
            if val is None:
                continue
            # Keep the strongest opinion that actually sets a non-empty value,
            # while still recording explicit False/0 booleans or empty strings if
            # nothing stronger exists.
            if attr_name not in attrs:
                attrs[attr_name] = val
                attr_dirs[attr_name] = layer_dir
            elif isinstance(attrs[attr_name], str) and not attrs[attr_name].strip():
                if isinstance(val, str) and val.strip():
                    attrs[attr_name] = val
                    attr_dirs[attr_name] = layer_dir
    return attrs, attr_dirs


def _resolve_usd_path_input(raw: Any, *, layer_dir: Path | None) -> str:
    if raw is None:
        return ""
    val = getattr(raw, "path", raw)
    text = str(val or "").strip()
    if not text:
        return ""
    expanded = Path(text).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    if layer_dir is not None:
        candidate = (layer_dir / expanded).resolve()
        if candidate.exists() or "/" in text or text.startswith("."):
            return str(candidate)
    return text


def _read_authored_ee_variants(
    usd_path: Path, *, robot_prim_name: str = ""
) -> tuple[str, str, str]:
    """Read authored ``EE`` / ``EE_Left`` / ``EE_Right`` variants on robot / arm prims."""
    layers = _iter_local_layers_bfs(usd_path, include_payloads=True)
    ee = ""
    left = ""
    right = ""
    left_names = {"left_arm", "arm_left"}
    right_names = {"right_arm", "arm_right"}

    for layer in layers:
        for spec in _walk_prim_specs(layer):
            path_s = str(spec.path)
            if robot_prim_name and f"/{robot_prim_name}" not in path_s and spec.name != robot_prim_name:
                continue
            vsels = _safe_variant_selections(spec)
            if not vsels:
                continue
            lname = spec.name.lower()
            if lname in left_names:
                if not left and "EE" in vsels:
                    left = normalize_ee_type_key(vsels["EE"])
            elif lname in right_names:
                if not right and "EE" in vsels:
                    right = normalize_ee_type_key(vsels["EE"])
            else:
                if not ee and "EE" in vsels:
                    ee = normalize_ee_type_key(vsels["EE"])
                if not left and "EE_Left" in vsels:
                    left = normalize_ee_type_key(vsels["EE_Left"])
                if not right and "EE_Right" in vsels:
                    right = normalize_ee_type_key(vsels["EE_Right"])
    return ee, left, right


def read_usd_ros2_control_config(
    usd_path: Path | str | None,
    *,
    robot_prim_name: str = "",
) -> UsdRos2ControlConfig:
    """Read ``ROS2ControlLaunch`` inputs and USD ``EE`` variants from ``usd_path``."""
    if usd_path is None:
        return UsdRos2ControlConfig()
    root_path = Path(usd_path)
    if not root_path.is_file():
        return UsdRos2ControlConfig()

    attrs, _ = _collect_node_attrs(
        root_path,
        node_name="ROS2ControlLaunch",
        robot_prim_name=robot_prim_name,
    )
    ee, left, right = _read_authored_ee_variants(
        root_path, robot_prim_name=robot_prim_name
    )

    type_input = str(attrs.get("inputs:type") or "").strip()
    if type_input:
        ee_type = type_input
        left_type = ""
        right_type = ""
    elif ee and not left and not right:
        ee_type = ee
        left_type = ""
        right_type = ""
    elif left or right:
        if left and not right:
            right = "none"
        elif right and not left:
            left = "none"
        left_type = left
        right_type = right
        ee_type = left if left and left == right else ""
    else:
        ee_type = ""
        left_type = ""
        right_type = ""

    enable_gripper: bool | None = None
    if "inputs:enableGripper" in attrs:
        enable_gripper = bool(attrs["inputs:enableGripper"])
    elif ee_type or left_type or right_type:
        enable_gripper = True

    enable_atm: bool | None = None
    if "inputs:enableArmsTargetManager" in attrs:
        enable_atm = bool(attrs["inputs:enableArmsTargetManager"])

    robot = str(attrs.get("inputs:robot") or "").strip()
    if robot == "robot":
        robot = "fiveages_w2"

    return UsdRos2ControlConfig(
        robot=robot,
        ee_type=ee_type,
        left_ee_type=left_type,
        right_ee_type=right_type,
        mode=str(attrs.get("inputs:mode") or "").strip(),
        info_file=str(attrs.get("inputs:infoFile") or "").strip(),
        arms=str(attrs.get("inputs:arms") or "").strip(),
        namespace=str(attrs.get("inputs:namespace") or "").strip(),
        enable_gripper=enable_gripper,
        enable_atm=enable_atm,
    )


def read_usd_navigation_config(
    usd_path: Path | str | None,
    *,
    robot_prim_name: str = "",
) -> UsdNavigationConfig:
    """Read ``NavigationLaunch`` configuration from ``usd_path``."""
    if usd_path is None:
        return UsdNavigationConfig()
    root_path = Path(usd_path)
    if not root_path.is_file():
        return UsdNavigationConfig()

    attrs, attr_dirs = _collect_node_attrs(
        root_path,
        node_name="NavigationLaunch",
        robot_prim_name=robot_prim_name,
    )
    if not attrs:
        return UsdNavigationConfig()

    robot = str(attrs.get("inputs:robot") or "").strip()
    if robot == "robot":
        robot = "fiveages_w2"

    map_path = _resolve_usd_path_input(
        attrs.get("inputs:map"),
        layer_dir=attr_dirs.get("inputs:map", root_path.parent),
    )
    params_file = _resolve_usd_path_input(
        attrs.get("inputs:paramsFile"),
        layer_dir=attr_dirs.get("inputs:paramsFile", root_path.parent),
    )

    return UsdNavigationConfig(
        enabled=bool(attrs.get("inputs:enabled", False)),
        map_path=map_path,
        params_file=params_file,
        nav2_profile=str(attrs.get("inputs:nav2Profile") or "map_only").strip() or "map_only",
        robot=robot,
        scan_topic=str(attrs.get("inputs:scanTopic") or "/scan").strip() or "/scan",
        odom_topic=str(attrs.get("inputs:odomTopic") or "/odom").strip() or "/odom",
        use_sim_time=bool(attrs.get("inputs:useSimTime", True)),
        use_rviz=bool(attrs.get("inputs:useRviz", False)),
        publish_map_world_tf=bool(attrs.get("inputs:publishMapWorldTf", True)),
        publish_map_odom_tf=bool(attrs.get("inputs:publishMapOdomTf", False)),
        launch_package=str(attrs.get("inputs:launchPackage") or "robot_common_launch").strip()
        or "robot_common_launch",
        launch_file=str(attrs.get("inputs:launchFile") or "navigation_isaac_gt.launch.py").strip()
        or "navigation_isaac_gt.launch.py",
        extra_args=str(attrs.get("inputs:extraArgs") or "").strip(),
    )


def infer_robot_profile_key_from_usd(
    usd_path: Path | str,
    profiles: Mapping[str, RobotProfile],
) -> str | None:
    """Infer a registered ``RobotProfile.key`` from a scene or robot USD."""
    path = Path(usd_path)
    if not path.is_file() or not profiles:
        return None

    # 1. ROS2ControlLaunch inputs:robot
    ctrl_cfg = read_usd_ros2_control_config(path)
    if ctrl_cfg.robot:
        if ctrl_cfg.robot in profiles:
            return ctrl_cfg.robot
        for key, prof in profiles.items():
            if prof.ros2.robot == ctrl_cfg.robot:
                return key

    # 2. Match top-level / child prim names against profile.robot_prim_name
    layers = _iter_local_layers_bfs(path, include_payloads=False)
    prim_names: set[str] = set()
    robot_variants: list[str] = []
    for layer in layers:
        for spec in _walk_prim_specs(layer):
            prim_names.add(spec.name)
            sel = _safe_variant_selections(spec).get("Robot")
            if sel and str(sel).strip().lower() != "none":
                val = str(sel).strip()
                if val == "robot":
                    if spec.name == "FiveAges_W2":
                        robot_variants.append("fiveages_w2")
                else:
                    robot_variants.append(val)

    for cand in robot_variants:
        if cand in profiles:
            return cand
        for key, prof in profiles.items():
            if prof.ros2.robot == cand:
                return key

    matches = [
        key
        for key, prof in sorted(profiles.items())
        if prof.robot_prim_name and prof.robot_prim_name in prim_names
    ]
    if len(matches) == 1:
        return matches[0]
    if matches:
        # Prefer exact stem match if multiple profiles share robot_prim_name.
        for key in matches:
            if key in path.as_posix().lower():
                return key
        return matches[0]
    return None
