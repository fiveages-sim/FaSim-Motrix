"""FaSim Isaac cloud asset mount (China CDN offline cache)."""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

_OSS_TO_CDN = (
    (
        "https://simready-cn.s3.oss-cn-shanghai.aliyuncs.com/",
        "https://assets.simready.cn/",
    ),
)
_DEFAULT_ISAAC_ASSET_VERSION = "6.2"
_DEFAULT_ISAAC_CDN_ROOT = f"https://assets.simready.cn/Assets/Isaac/{_DEFAULT_ISAAC_ASSET_VERSION}"
_ISAAC_VERSION_RE = re.compile(r"(/Assets/Isaac/)(\d+\.\d+)(/|$)")
_REL_PATH_KEY = "fasim_asset_root_rel_path"
_FALLBACKS_KEY = "fasim_asset_root_version_fallbacks"
_HTTP_HEADERS = {"User-Agent": "fasim-motrix/1.0"}
_USD_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz"}


def isaac_asset_cache_dir() -> Path:
    override = os.environ.get("MOTRIX_ISAAC_ASSET_CACHE")
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.append(Path.home() / ".cache" / "motrixsim" / "isaac_assets")
    candidates.append(Path(tempfile.gettempdir()) / "motrixsim_isaac_assets")
    last_error: Exception | None = None
    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            return path
        except OSError as exc:
            last_error = exc
    raise RuntimeError(f"cannot create Isaac asset cache dir: {last_error}")


def to_public_cdn(url: str) -> str:
    for oss, cdn in _OSS_TO_CDN:
        if url.startswith(oss):
            return cdn + url[len(oss) :]
    return url


def join_asset_root(root: str, rel: str) -> str:
    return f"{root.rstrip('/')}/{rel.lstrip('/')}"


def rewrite_isaac_version(root: str, version: str) -> str | None:
    match = _ISAAC_VERSION_RE.search(root)
    if not match:
        return None
    return _ISAAC_VERSION_RE.sub(rf"\g<1>{version}\g<3>", root, count=1)


def default_isaac_asset_root() -> str:
    for key in ("MOTRIX_ISAAC_ASSET_ROOT", "ISAACSIM_ASSET_ROOT"):
        value = os.environ.get(key)
        if value:
            return to_public_cdn(value.rstrip("/"))
    return _DEFAULT_ISAAC_CDN_ROOT


def http_exists(url: str, *, timeout: float = 8.0) -> bool:
    import requests

    public = to_public_cdn(url)
    try:
        response = requests.head(
            public, timeout=timeout, allow_redirects=True, headers=_HTTP_HEADERS
        )
        if response.status_code == 405:
            response = requests.get(
                public, timeout=timeout, stream=True, headers=_HTTP_HEADERS
            )
        return 200 <= int(response.status_code) < 400
    except requests.RequestException:
        return False


def http_download(url: str, dest: Path, *, retries: int = 3) -> bool:
    import requests

    public = to_public_cdn(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(public, timeout=60, headers=_HTTP_HEADERS)
            response.raise_for_status()
            dest.write_bytes(response.content)
            return True
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(0.5 * (2**attempt))
    print(f"asset: download failed {public}: {last_error}")
    return False


def cache_path_for_url(url: str, cache_dir: Path) -> Path:
    path = urlparse(to_public_cdn(url)).path.lstrip("/")
    return cache_dir.joinpath(*path.split("/")) if path else cache_dir / "asset.bin"


@contextlib.contextmanager
def silence_fd(fd: int = 2):
    """Mute C++ Tf diagnostics that write directly to stderr."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(fd)
    try:
        os.dup2(devnull, fd)
        yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)
        os.close(devnull)


def layer_unresolved_deps(local: Path) -> list[str]:
    from pxr import UsdUtils

    with silence_fd(2):
        _layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(local))
    return list(unresolved) + [str(a) for a in assets]


_BUILTIN_MDLS = frozenset(
    {
        "omnipbr.mdl",
        "omnipbr_opacity.mdl",
        "omniglass.mdl",
        "omniglass_opacity.mdl",
        "omnisurface.mdl",
        "omnisurfacelite.mdl",
        "omnihair.mdl",
        "omniemissive.mdl",
        "usdpreviewsurface.mdl",
        "aperturepbr_opacity.mdl",
        "aperturepbr_translucent.mdl",
        "pbr_clearcoat.mdl",
    }
)


def _mdl_texture_deps(mdl_path: Path) -> list[str]:
    """Return relative/file texture and local MDL module paths referenced in an MDL file."""
    import re

    try:
        text = mdl_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    deps = [
        match
        for match in re.findall(r'texture_(?:2d|3d|cube|ptex)\(\s*"([^"]+)"', text)
        if match and not match.startswith("::")
    ]
    for mod in re.findall(r'(?:using|import)\s+\.::([A-Za-z0-9_.:]+)', text):
        rel_mod = mod.split("::")[0]
        fname = f"{rel_mod}.mdl"
        if fname.lower() in _BUILTIN_MDLS or rel_mod in {"OmniUe4Base", "OmniUe4Function"}:
            continue
        candidate = f"./{fname}"
        if candidate not in deps:
            deps.append(candidate)
    return deps


def dep_to_cache_url(dep_s: str, local: Path, cache_dir: Path, host: str) -> str | None:
    raw = dep_s.replace("\\", "/")
    if Path(raw).name.lower() in _BUILTIN_MDLS:
        return None
    lower = raw.lower()
    if lower.endswith("/newton/enabled.usda") or lower.endswith("/mujoco/enabled.usda"):
        return None
    if any(token in lower for token in ("/instances_newton.", "/instances_mujoco.")):
        return None
    if raw.startswith(("http://", "https://")):
        return to_public_cdn(raw)

    cache_root = cache_dir.resolve()
    candidate = Path(raw)
    if candidate.is_absolute():
        abs_path = candidate.resolve()
    else:
        abs_path = (local.parent / raw).resolve()

    try:
        rel = abs_path.relative_to(cache_root)
    except ValueError:
        return None
    return f"{host}/{rel.as_posix()}"


def download_isaac_asset_tree(root_url: str, cache_dir: Path) -> Path | None:
    root_url = to_public_cdn(root_url)
    parsed = urlparse(root_url)
    host = f"{parsed.scheme}://{parsed.netloc}"
    queue = [root_url]
    seen: set[str] = set()
    failed = 0

    while queue:
        url = queue.pop()
        if url in seen:
            continue
        seen.add(url)
        local = cache_path_for_url(url, cache_dir)
        if not local.exists() and not http_download(url, local):
            failed += 1
            continue
        if not local.exists():
            continue
        suffix = local.suffix.lower()
        if suffix == ".mdl":
            deps = _mdl_texture_deps(local)
        elif suffix in _USD_SUFFIXES:
            deps = layer_unresolved_deps(local)
        else:
            continue

        for dep_s in deps:
            next_url = dep_to_cache_url(dep_s, local, cache_dir, host)
            if next_url:
                queue.append(next_url)

    local_root = cache_path_for_url(root_url, cache_dir)
    if not local_root.exists():
        return None
    if failed:
        print(f"asset: tree {local_root.name}: {len(seen)} urls, {failed} missing (continuing)")
    return local_root


def candidate_asset_roots(root: str, fallbacks: list[str]) -> list[str]:
    roots = [root.rstrip("/")]
    for version in fallbacks:
        rewritten = rewrite_isaac_version(root, str(version).strip())
        if rewritten and rewritten not in roots:
            roots.append(rewritten)
    return roots


def resolve_fasim_rel_url(
    rel: str,
    fallbacks: list[str],
    *,
    cache_dir: Path | None = None,
) -> str | None:
    root = default_isaac_asset_root()
    cdir = cache_dir if cache_dir is not None else isaac_asset_cache_dir()
    tried: list[str] = []
    for candidate_root in candidate_asset_roots(root, fallbacks):
        full = to_public_cdn(join_asset_root(candidate_root, rel))
        tried.append(full)
        if cache_path_for_url(full, cdir).is_file():
            return full
        if http_exists(full):
            return full
    print(f"asset: no reachable URL for {rel!r}; tried: {', '.join(tried)}")
    return None


def payload_asset_paths(prim) -> list[str]:
    op = prim.GetMetadata("payload")
    if not op:
        return []
    if hasattr(op, "GetAddedOrExplicitItems"):
        return [str(p.assetPath) for p in op.GetAddedOrExplicitItems()]
    paths: list[str] = []
    for attr in ("explicitItems", "prependedItems", "addedItems"):
        items = getattr(op, attr, None) or []
        paths.extend(str(getattr(p, "assetPath", p)) for p in items)
    return paths


def reference_asset_paths(prim) -> list[str]:
    op = prim.GetMetadata("references")
    if not op:
        return []
    if hasattr(op, "GetAddedOrExplicitItems"):
        return [str(r.assetPath) for r in op.GetAddedOrExplicitItems()]
    paths: list[str] = []
    for attr in ("explicitItems", "prependedItems", "addedItems"):
        items = getattr(op, attr, None) or []
        paths.extend(str(getattr(r, "assetPath", r)) for r in items)
    return paths


def set_local_payload(prim, local_path: Path) -> None:
    from pxr import Sdf

    payloads = prim.GetPayloads()
    payloads.ClearPayloads()
    payloads.AddPayload(Sdf.Payload(local_path.as_posix()))


def replace_remote_references(prim, cache_dir: Path) -> tuple[int, int]:
    """Download and rewrite remote ``http(s)://`` references on *prim* in place."""
    from pxr import Sdf

    op = prim.GetMetadata("references")
    if not op:
        return 0, 0
    items = (
        list(op.GetAddedOrExplicitItems())
        if hasattr(op, "GetAddedOrExplicitItems")
        else list(getattr(op, "explicitItems", None) or getattr(op, "prependedItems", None) or [])
    )
    if not items:
        return 0, 0
    if not any(str(r.assetPath).startswith(("http://", "https://")) for r in items):
        return 0, 0

    new_items: list = []
    rewritten = 0
    failed = 0
    for ref in items:
        ap = str(ref.assetPath)
        if ap.startswith(("http://", "https://")):
            url = to_public_cdn(ap)
            local = download_isaac_asset_tree(url, cache_dir)
            if local is None:
                failed += 1
                new_items.append(ref)
                print(f"asset: failed to materialize ref {url} for {prim.GetPath()}")
                continue
            new_items.append(
                Sdf.Reference(
                    assetPath=local.as_posix(),
                    primPath=ref.primPath,
                    layerOffset=ref.layerOffset,
                    customData=ref.customData,
                )
            )
            rewritten += 1
            print(f"asset: ref_rewritten {local.name} -> {prim.GetPath()}")
        else:
            new_items.append(ref)

    if rewritten:
        refs_api = prim.GetReferences()
        refs_api.ClearReferences()
        for item in new_items:
            refs_api.AddReference(item)
    return rewritten, failed


def mount_fasim_cloud_assets(stage) -> dict[str, int]:
    """Offline FaSim ``mount_asset_root``: CDN fetch + local payload/ref rewrite."""
    from pxr import Usd

    cache_dir = isaac_asset_cache_dir()
    stats = {"mounted": 0, "https_rewritten": 0, "failed": 0}
    print(f"asset: cache dir {cache_dir}")

    for _ in range(4):
        round_changes = 0
        for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
            if prim.IsPseudoRoot() or not prim.IsValid():
                continue

            rel = prim.GetCustomDataByKey(_REL_PATH_KEY)
            fallbacks_raw = prim.GetCustomDataByKey(_FALLBACKS_KEY) or []
            if isinstance(fallbacks_raw, str):
                fallbacks = [fallbacks_raw]
            else:
                fallbacks = [str(v) for v in fallbacks_raw]

            target_url: str | None = None
            if rel:
                existing_payloads = payload_asset_paths(prim)
                if not any(p and Path(p).is_absolute() and Path(p).exists() for p in existing_payloads):
                    target_url = resolve_fasim_rel_url(str(rel).strip(), fallbacks, cache_dir=cache_dir)
            else:
                for path in payload_asset_paths(prim):
                    if path.startswith(("http://", "https://")):
                        target_url = to_public_cdn(path)
                        break

            if target_url:
                local = download_isaac_asset_tree(target_url, cache_dir)
                if local is None:
                    stats["failed"] += 1
                    print(f"asset: failed to materialize {target_url} for {prim.GetPath()}")
                else:
                    set_local_payload(prim, local)
                    kind = "mounted" if rel else "https_rewritten"
                    stats[kind] += 1
                    round_changes += 1
                    print(f"asset: {kind} {local.name} -> {prim.GetPath()}")

            ref_rewritten, ref_failed = replace_remote_references(prim, cache_dir)
            stats["https_rewritten"] += ref_rewritten
            stats["failed"] += ref_failed
            round_changes += ref_rewritten

        if round_changes == 0:
            break

    return stats
