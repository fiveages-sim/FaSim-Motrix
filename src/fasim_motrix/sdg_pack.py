"""Pack one Motrix raw session into the Isaac episode npz layout.

``sdg.sh pack`` can read the same frames, but ``sdg.sh capture`` talks to
Isaac. This command stays on the Motrix side and writes

``<batch>/npz/run_NNN/episode.npz``

Images stay in ``raw/run_NNN/frames``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _batch_npz_path(session: Path) -> Path:
    if session.parent.name == "raw":
        return session.parent.parent / "npz" / session.name / "episode.npz"
    return session / "episode.npz"


def pack_session(session_dir: str | Path, robot_key: str = "unitree_g1d") -> Path:
    session = Path(session_dir).expanduser().resolve()
    isaac_root = Path(
        __import__("os").environ.get("FASIM_ISAAC_ROOT", str(Path.home() / "FaSim-Isaac"))
    )
    ext = isaac_root / "exts" / "fasim.replicator.sdg"
    if not ext.is_dir():
        raise SystemExit(f"FaSim-Isaac SDG extension not found: {ext}")
    if str(ext) not in sys.path:
        sys.path.insert(0, str(ext))
    from fasim.replicator.sdg.pack import pack_episode

    out = _batch_npz_path(session)
    packed = pack_episode(session, out, robot_key=robot_key)
    # Keep a copy beside the raw session for tools that look there.
    local = session / "episode.npz"
    if packed.resolve() != local.resolve():
        local.write_bytes(packed.read_bytes())
    _report(session, packed)
    return packed


def _report(session: Path, packed: Path) -> None:
    frames = sorted((session / "frames").glob("frame_*.npz"))
    if not frames:
        return
    with np.load(frames[0], allow_pickle=False) as first:
        keys = set(first.files)
        missing = [
            name
            for name in ("joint_pos", "joint_pos_cmd", "left_pos", "right_pos", "head_rgb")
            if name not in keys
        ]
        image = None
        if "head_rgb" in keys:
            image = tuple(int(v) for v in np.asarray(first["head_rgb"]).shape)
    meta = {}
    session_json = session / "session.json"
    if session_json.is_file():
        meta = json.loads(session_json.read_text(encoding="utf-8"))
    print(f"packed {packed}")
    print(f"  frames {len(frames)}  stop {meta.get('stop_reason')}  done {meta.get('done')}")
    if image is not None:
        print(f"  head_rgb {image}")
    if missing:
        print("  missing " + ", ".join(missing))
    else:
        print("  joint command, both end effectors, and head image are present")


def pack_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="fasim-motrix pack")
    parser.add_argument("session", help="raw/run_NNN directory")
    parser.add_argument("--robot", default="unitree_g1d")
    args = parser.parse_args(argv)
    pack_session(args.session, robot_key=args.robot)
