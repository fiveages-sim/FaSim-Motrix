"""Run repeated Motrix collection rounds against one live window.

Each round restores the scene, randomizes both racks, seats the tube on the
right rack, records at 20 fps, runs ``pick_tube_full``, labels the round from
the last frames, and packs the raw session. Failed rounds stay on disk.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from fasim_motrix.sdg_pack import pack_session
from fasim_motrix.sdg_record import data_root, send_command

_DEFAULT_WORKSPACE = (
    Path.home()
    / "FaSim-Isaac"
    / "environment"
    / "fa-project-usd"
    / "Sinopec"
    / "2026-10 Test Tube Picking"
    / "motion"
    / "G1D"
)


def _log(message: str) -> None:
    print(f"[auto] {message}", flush=True)


def find_motion_generation() -> str:
    found = shutil.which("motion-generation")
    if found:
        return found
    candidate = Path.home() / "lerobot_ros2" / ".venv" / "bin" / "motion-generation"
    if candidate.is_file():
        return str(candidate)
    raise SystemExit(
        "motion-generation is not on PATH. "
        "Source the lerobot_ros2 environment in this terminal first."
    )


def run_motion(workspace: Path, robot: str, task_key: str, scene: str, log_path: Path) -> int:
    command = [
        find_motion_generation(),
        "--workspace",
        str(workspace),
        "--robot",
        robot,
        "--task-key",
        task_key,
        "--scene",
        scene,
        "--no-reset",
        "--no-ensure-ros2-stack",
    ]
    _log("motion-generation " + " ".join(command[1:]))
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return int(proc.returncode)


def run_round(
    *,
    index: int,
    total: int,
    robot: str,
    task: str,
    batch: str,
    every: int,
    workspace: Path,
    motion_task: str,
    scene: str,
    seed: int,
) -> dict:
    summary: dict = {"round": index, "ok": False}
    _log("=" * 62)
    _log(f"round {index}/{total}")
    _log("=" * 62)

    reset = send_command({"cmd": "reset"}, timeout=10.0)
    if not reset.get("ok"):
        summary["failed_at"] = "reset"
        summary["error"] = reset.get("error")
        return summary

    randomize = send_command({"cmd": "randomize", "seed": seed}, timeout=15.0)
    if not randomize.get("ok"):
        summary["failed_at"] = "randomize"
        summary["error"] = randomize.get("error")
        return summary
    summary["seed"] = randomize.get("seed")
    summary["applied"] = randomize.get("applied")
    for item in randomize.get("applied") or []:
        target = item.get("target") or []
        if len(target) >= 3:
            _log(
                f"  {Path(str(item.get('prim'))).name:20s} "
                f"-> [{target[0]:.4f}, {target[1]:.4f}, {target[2]:.4f}]"
            )
    time.sleep(0.6)

    started = send_command(
        {
            "cmd": "start",
            "robot": robot,
            "task": task,
            "batch": batch,
            "every": every,
        },
        timeout=10.0,
    )
    if not started.get("ok"):
        summary["failed_at"] = "capture_start"
        summary["error"] = started.get("error")
        return summary
    out = Path(str(started.get("out") or ""))
    summary["out_dir"] = str(out)
    _log(f"recording {out}")

    motion_log = out / "motion.log"
    rc = run_motion(workspace, robot, motion_task, scene, motion_log)
    summary["motion_rc"] = rc
    if rc != 0:
        _log(f"motion exited {rc}; the round is still saved and labeled")

    stopped = send_command({"cmd": "stop", "reason": "motion_done"}, timeout=30.0)
    if not stopped.get("ok"):
        summary["failed_at"] = "capture_stop"
        summary["error"] = stopped.get("error")
        return summary
    frames = int(stopped.get("frames") or 0)
    reason = str(stopped.get("stop_reason") or "")
    summary["frames"] = frames
    summary["stop_reason"] = reason
    summary["done"] = stopped.get("done")
    summary["task_success"] = bool(frames > 0 and reason == "task_completed" and rc == 0)
    _log(f"stopped {frames} frame(s), stop_reason={reason}")

    if frames > 0:
        try:
            packed = pack_session(out, robot_key=robot)
            summary["packed"] = str(packed)
        except Exception as exc:  # noqa: BLE001
            summary["pack_error"] = str(exc)
            _log(f"pack failed: {exc}")
    summary["ok"] = frames > 0
    if summary["ok"] and not summary["task_success"]:
        _log("kept as a failed round; training should use stop_reason=task_completed only")
    return summary


def auto_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="fasim-motrix auto")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--robot", default="unitree_g1d")
    parser.add_argument("--task", default="sinopec_test_tube")
    parser.add_argument("--batch", default="motrix_auto")
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--scene", default="default")
    parser.add_argument("--motion-task", default="pick_tube_full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="G1D motion workspace. Defaults to the Sinopec G1D project.",
    )
    args = parser.parse_args(argv)
    isaac_root = Path(os.environ.get("FASIM_ISAAC_ROOT", str(Path.home() / "FaSim-Isaac")))
    workspace = args.workspace or (
        isaac_root
        / "environment"
        / "fa-project-usd"
        / "Sinopec"
        / "2026-10 Test Tube Picking"
        / "motion"
        / "G1D"
    )
    if not workspace.is_dir():
        workspace = _DEFAULT_WORKSPACE
    if not workspace.is_dir():
        raise SystemExit(f"motion workspace not found: {workspace}")

    status = send_command({"cmd": "status"}, timeout=5.0)
    if status.get("armed"):
        raise SystemExit("capture is already recording; stop it before auto collection")

    results = []
    total = max(1, int(args.rounds))
    for index in range(1, total + 1):
        seed = int(args.seed) if int(args.seed) else 0
        if seed:
            seed = seed + index - 1
        result = run_round(
            index=index,
            total=total,
            robot=args.robot,
            task=args.task,
            batch=args.batch,
            every=max(1, int(args.every)),
            workspace=workspace,
            motion_task=args.motion_task,
            scene=args.scene,
            seed=seed,
        )
        results.append(result)
        tag = "task_completed" if result.get("task_success") else result.get("stop_reason") or result.get("failed_at")
        _log(f"round {index}/{total} -> {tag}")

    out_dir = data_root() / args.robot / args.task / args.batch
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "auto_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    ok_n = sum(1 for item in results if item.get("ok"))
    success_n = sum(1 for item in results if item.get("task_success"))
    _log(f"finished {ok_n}/{len(results)} recorded, {success_n}/{len(results)} task_completed")
    _log(f"summary {summary_path}")
    _log("export only the task_completed runs, and only from this 20 fps batch")
