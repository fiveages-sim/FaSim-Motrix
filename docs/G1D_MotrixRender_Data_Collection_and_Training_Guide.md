# G1D MotrixRender Data Collection and Training Guide

Version: v0.2, 2026-12-28. Target workflow: Unitree G1D wheeled humanoid (Sinopec test-tube picking task `pick_tube_full`) on **MotrixRender / MotrixSim** — from repository setup and autonomous data collection to LeRobot export and ACT training.

This guide is written for developers reproducing the G1D MotrixRender pipeline on a new or handover PC. All commands assume Bash and repositories placed under `$HOME` (`~`), with no machine-specific user paths. Always quote paths that contain spaces.

**Verified scope**:
- Verified: G1D loading and ROS 2 control (OCS2 WBC) in MotrixRender, full `pick_tube_full` pick/handover/place, in-process 3-camera 640×480 RGB capture, dual-rack randomization and scene reset, failed-round retention and automatic labeling, `fasim-motrix auto` multi-round collection, offline `sdg.sh export` / `export-check`, GPU ACT 20-step smoke training, and a completed 80k ACT run on the 27-episode 12 fps set.
- Worked training set on the verified PC: `~/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/lerobot/g1d_tube_motrix_27eps` (27 episodes, 11397 frames, 12 fps, `ee_absolute_gripper`).
- Not yet closed-loop verified: MotrixRender ACT inference after 80k. Collection stores RGB only; there is no depth channel. Single-PC 3-camera 640×480 capture currently runs at ~12 fps measured (`every=17` at 200 Hz) rather than 20 fps. Do not label that batch as 20 fps.

---

## 0. Architecture and Pipeline Boundaries

MotrixRender data collection shares the upper-level orchestration and LeRobot export format with Isaac SDG, but **in-simulator capture uses a different entry point**. Troubleshoot the four paths separately:

- **Control**: `motion-generation` → ROS 2 interface (`ros2_robot_interface`) → in-process Motrix `controller_manager` (`motrix_ros2_control/MotrixSystem` + `ocs2_wbc_controller`) → simulated joints.
- **Orchestration**: `fasim-motrix auto` runs `motion-generation` locally (with `--no-reset --no-ensure-ros2-stack`) and uses ROS 2 services `/get_entity_state`, `/set_entity_state`, `/set_simulation_state`, and `/get_prim_attribute` for scene queries and resets.
- **Capture & Packing**: Motrix writes 3-camera 640×480 RGB, 32-joint states/commands, end-effector poses, and object poses directly in-process via `~/.cache/motrixsim/fasim_sdg/capture.sock`, then `fasim-motrix pack` builds `episode.npz`. **Do not** run `sdg.sh capture / motion / auto` against Motrix (those commands only talk to Isaac Sim).
- **Export & Training**: Offline `sdg.sh export` and `sdg.sh export-check` from `FaSim-Isaac` convert packed sessions into a LeRobot v3.0 dataset, and `lerobot_ros2/.venv-train` runs ACT training.

---

## 1. Clone Repositories and Checkout Branches

### 1.1 Fresh Clone

Skip `git clone` for any directory that already exists; inspect `git status --short --branch` first.

```bash
cd "$HOME"
git clone -b feature/motrix-sdg git@github.com:fiveages-sim/FaSim-Motrix.git
git clone -b feature/motrix-sdg git@github.com:fiveages-sim/FaSim-Isaac.git
git clone -b feature/motrix-sdg git@github.com:fiveages-sim/lerobot_ros2.git
git clone -b main git@github.com:fiveages-sim/open-deploy-ws.git ros2_ws
```

### 1.2 Matching Branches

On a new machine, check out `feature/motrix-sdg` across the repositories and submodules below (do **not** blindly run a broad `git submodule update --remote` to `main`):

| Repository / Directory | Branch | Purpose |
|---|---|---|
| `~/FaSim-Motrix` | `feature/motrix-sdg` | G1D scene stability, gripper/collision tuning, in-process recorder/packer, mocap rack randomization, `fasim-motrix auto`, ACT camera and joint publishers |
| `~/FaSim-Isaac` | `feature/motrix-sdg` | Launches LeRobot export worker with `python -P` to prevent `types.py` shadowing |
| `~/FaSim-Isaac/environment/fa-project-usd` | `feature/motrix-sdg` | Removes redundant gripper open on post-insert retreat in `pick_tube_full.yaml` |
| `~/lerobot_ros2` | `feature/motrix-sdg` | Motion orchestration and ACT training environments |
| `~/lerobot_ros2/submodules/robot_action_composer` | `feature/motrix-sdg` | Detects `motrix_ros2_control/MotrixSystem` and adds two-stage insert alignment/seat check |
| `~/lerobot_ros2/submodules/ros2_robot_interface` | pinned by `lerobot_ros2` | ROS 2 robot interface used by orchestration |
| `~/ros2_ws` | `main` | OCS2 WBC and `unitree_g1d_description` ROS 2 workspace |

Checkout the required submodules and pull Git LFS assets:

```bash
cd "$HOME/FaSim-Isaac"
git submodule update --init environment/fa-project-usd
git -C environment/fa-project-usd fetch origin feature/motrix-sdg
git -C environment/fa-project-usd checkout -B feature/motrix-sdg origin/feature/motrix-sdg
git -C environment/fa-project-usd lfs pull

cd "$HOME/lerobot_ros2"
git submodule update --init submodules/robot_action_composer submodules/ros2_robot_interface
git -C submodules/robot_action_composer fetch origin feature/motrix-sdg
git -C submodules/robot_action_composer checkout -B feature/motrix-sdg origin/feature/motrix-sdg
```

**Pass criteria**: All five repositories/submodules above are on `feature/motrix-sdg` (`ros2_ws` on `main`), and `room.usda` / USD assets are real files rather than LFS pointer text.

---

## 2. Environment Setup

Reference environment: Ubuntu 24.04, ROS 2 Jazzy, Python 3.12, NVIDIA GPU with CUDA.

### 2.1 ROS 2 Workspace and `FaSim-Motrix`

1. Ensure `~/ros2_ws` is built (`ocs2_wbc_controller`, `unitree_g1d_description`) and `~/FaSim-Isaac/isaac_jazzy_ws/install/local_setup.bash` exists (provides `simulation_interfaces`).
2. Sync the `FaSim-Motrix` environment:

```bash
cd "$HOME/FaSim-Motrix"
uv sync
```

### 2.2 Separate `lerobot_ros2` Virtual Environments (Important)

Because ROS 2 `cv_bridge` requires NumPy 1.x while `lerobot 0.5.1` + `pyarrow` require NumPy 2.x, keep the two environments separate:

| Environment | NumPy | Use |
|---|---|---|
| `~/lerobot_ros2/.venv` | 1.26.x | `motion-generation` orchestration only (with ROS) |
| `~/lerobot_ros2/.venv-train` | 2.0–2.2 | `sdg.sh export`, `export-check`, ACT training & inference (**do not** source ROS) |

If `.venv-train` does not exist yet on the new PC:

```bash
cd "$HOME/lerobot_ros2"
./init.sh setup-train-env
```

Verify the training environment:

```bash
"$HOME/lerobot_ros2/.venv-train/bin/python" -c "
import numpy, torch, lerobot, pyarrow
print('numpy', numpy.__version__)
print('lerobot', lerobot.__version__)
print('cuda', torch.cuda.is_available())
"
```

**Pass criteria**: `numpy` 2.x, `lerobot` 0.5.1, `cuda True`.

---

## 3. Launch Zenoh Router and MotrixRender

Run **only one** Zenoh router and **only one** MotrixRender window on the machine. A second `fasim-motrix run` publishes a second `/clock` and breaks TF. Set `export RMW_IMPLEMENTATION=rmw_zenoh_cpp` in every ROS 2 terminal.

### 3.1 Terminal 1: Zenoh Router

```bash
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
ros2 run rmw_zenoh_cpp rmw_zenohd
```

Keep this terminal running.

### 3.2 Terminal 2: MotrixRender (G1D Sinopec Room)

```bash
cd "$HOME/FaSim-Motrix"
source /opt/ros/jazzy/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
source "$HOME/FaSim-Isaac/isaac_jazzy_ws/install/local_setup.bash"
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
export FASIM_ISAAC_ROOT="$HOME/FaSim-Isaac"
uv run fasim-motrix run --robot unitree_g1d --ros2-control --ros2-mode full_body \
  --camera-resolution 640x480 \
  --usd "$FASIM_ISAAC_ROOT/environment/fa-project-usd/Sinopec/2026-10 Test Tube Picking/motion/G1D/env/room.usda"
```

Wait until the terminal prints `Ready` and `capture socket ~/.cache/motrixsim/fasim_sdg/capture.sock`. Do not start collection before both lines appear. Keep this window open for the whole batch.

**Pass criteria**: MotrixRender opens with G1D stable in front of the table, 5 cameras attached, 4 controllers active, and `Ready` printed without errors.

---

## 4. Autonomous Data Collection (`fasim-motrix auto`)

### 4.1 Run a Collection Batch

In **Terminal 3**, start multi-round collection. Use a new batch name for each run. The verified PC used `motrix_auto` (10 rounds) and `motrix_auto_b2` (20 rounds). Example:

```bash
cd "$HOME/FaSim-Motrix"
source /opt/ros/jazzy/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
source "$HOME/FaSim-Isaac/isaac_jazzy_ws/install/local_setup.bash"
source "$HOME/lerobot_ros2/.venv/bin/activate"
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
export FASIM_ISAAC_ROOT="$HOME/FaSim-Isaac"
uv run fasim-motrix auto --rounds 20 --batch motrix_auto_b2 --every 10
```

> Note: The `uv run` warning about `VIRTUAL_ENV` not matching `.venv` is harmless.

### 4.2 What Each Round Does

1. Restores the robot joints, both racks, and the test tube to the initial snapshot.
2. Randomizes both racks (`test_tube_rack_01` x/y ±3 cm; `test_tube_rack` x ±4 cm, y ±3 cm) and seats the tube on the right rack.
3. Starts in-process recording of 3 cameras (`head`, `wrist_left`, `wrist_right`, 640×480 RGB only; no depth), joints, end effectors, and object poses.
4. Runs `motion-generation --task-key pick_tube_full --no-reset --no-ensure-ros2-stack`.
5. Waits for the final camera frame to finish before stopping, evaluates the last 8 frames against the `hole_3` gate (`d_xy < 25 mm`, `dz <= -60 mm`, `tilt < 30°`), and writes `stop_reason=task_completed` or `task_failed`.
6. Packs `episode.npz` and writes `~/fasim_data/unitree_g1d/sinopec_test_tube/<batch>/auto_summary.json`.

> Note: Leaving the tube in the left rack after the final round is expected; the next `auto` run resets at the start of round 1. Failed rounds are kept on disk and labeled `task_failed` — do **not** include them in training exports.

### 4.3 Frame Rate Note

`--every 10` requests 20 fps at 200 Hz physics. Actual capture spacing depends on 3-camera 640×480 rendering speed on the host PC; the recorder writes the measured median physics-step interval into `session.json` (`every` and `target_fps`, e.g., `every=17` ≈ 11.76 fps → export with `--fps 12`). Keep a 10 fps acceptance batch such as `motrix_accept` in its own export. Do not merge it with a 12 fps `every=17` batch.

**Pass criteria**: `auto_summary.json` is written, most rounds report `task_completed`, and `pack` confirms `head_rgb (480, 640, 3)` and active left/right end-effector motion.

---

## 5. Stage Successful Runs and Export to LeRobot

Include only sessions that satisfy both:
1. `stop_reason == "task_completed"`;
2. Matching `every` across all merged sessions (`sdg.sh export` rejects mismatched timelines).

### 5.1 Create a Symlink Staging Directory

```bash
python3 - <<'PY'
import json
from collections import Counter
from pathlib import Path

base = Path.home() / "fasim_data/unitree_g1d/sinopec_test_tube"
batches = ["motrix_auto", "motrix_auto_b2"]  # Add more batches as needed
out_src = base / "motrix_12fps/export_src"
out_src.mkdir(parents=True, exist_ok=True)
for old in out_src.iterdir():
    if old.is_symlink():
        old.unlink()

candidates = []
for b in batches:
    for run in sorted((base / b / "raw").glob("run_*")):
        sj = run / "session.json"
        if not sj.is_file() or not (run / "episode.npz").is_file():
            continue
        meta = json.loads(sj.read_text(encoding="utf-8"))
        if meta.get("stop_reason") == "task_completed":
            candidates.append((b, run, int(meta.get("every") or 0)))

if not candidates:
    raise SystemExit("No task_completed sessions found")

target_every = Counter(e for _, _, e in candidates).most_common(1)[0][0]
kept = [(b, r) for b, r, e in candidates if e == target_every]
skipped = [(b, r.name, e) for b, r, e in candidates if e != target_every]

for b, r in kept:
    (out_src / f"{b}_{r.name}").symlink_to(r)

print(f"Linked {len(kept)} successful sessions into {out_src} (every={target_every}, ~{200/target_every:.2f} fps)")
if skipped:
    print("Skipped due to different every:", skipped)
PY
```

### 5.2 Offline Export and Verification

Export is completely offline and does not require Isaac or Motrix to be running. Always pass `--action-space ee_absolute_gripper` and `--lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python"`:

```bash
cd "$HOME/FaSim-Isaac/exts/fasim.replicator.sdg"
env -u PYTHONPATH ./scripts/sdg.sh export \
  "$HOME/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/export_src" \
  --out "$HOME/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/lerobot/g1d_tube_motrix_27eps" \
  --repo-id g1d_tube_motrix_27eps --robot-type unitree_g1d \
  --fps 12 --action-space ee_absolute_gripper \
  --lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python" -y
```

Use `--fps 12` only when the staged sessions measured `every=17`. If `session.json` shows a different measured rate, export at that measured fps and keep the batch separate.

Verify with `export-check`:

```bash
cd "$HOME/FaSim-Isaac/exts/fasim.replicator.sdg"
env -u PYTHONPATH ./scripts/sdg.sh export-check \
  "$HOME/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/lerobot/g1d_tube_motrix_27eps" \
  --repo-id g1d_tube_motrix_27eps --video-backend pyav \
  --lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python"
```

**Pass criteria**: `CHECKED 3 frames, bad=0`, `ACTION_STATS ... dim=16`, `QUAT_NORM ... mean=1.000000`, `GRIPPER dim=2 min=0.000 max=1.000`, and `LeRobotDataset` load success.

---

## 6. ACT Training

ACT training needs **one terminal**. Zenoh and MotrixRender are not required. Do **not** `source /opt/ros/jazzy/setup.bash` in the training terminal. Use `.venv-train`, not `.venv`. For a real policy, collect enough successful episodes (the Isaac G1D baseline used 131 episodes). Write each new run to a new `--output_dir`. Do not start a fresh train into an existing output directory.

The verified 27-episode set is `g1d_tube_motrix_27eps`. If you export a new set, change `dataset.repo_id`, `dataset.root`, and `--output_dir` together.

### 6.1 20-Step Smoke Test (Run First on a New PC)

```bash
cd "$HOME/lerobot_ros2"
env -u PYTHONPATH .venv-train/bin/python -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=g1d_tube_motrix_27eps \
  --dataset.root="$HOME/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/lerobot/g1d_tube_motrix_27eps" \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=false \
  --policy.type=act --policy.device=cuda --policy.use_amp=false \
  --policy.chunk_size=100 --policy.n_action_steps=1 \
  --policy.optimizer_lr=0.00001 --policy.optimizer_lr_backbone=0.00001 \
  --policy.optimizer_weight_decay=0.0001 --policy.push_to_hub=false \
  --batch_size=8 --num_workers=4 --steps=20 --seed=1000 \
  --save_freq=20 --log_freq=1 --eval_freq=0 --wandb.enable=false \
  --output_dir="$HOME/act_runs/g1d_tube_motrix_27eps_smoke"
```

> Do not use smoke weights for closed-loop inference.

### 6.2 Full 80k Training Run

```bash
cd "$HOME/lerobot_ros2"
env -u PYTHONPATH .venv-train/bin/python -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=g1d_tube_motrix_27eps \
  --dataset.root="$HOME/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/lerobot/g1d_tube_motrix_27eps" \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=false \
  --policy.type=act --policy.device=cuda --policy.use_amp=false \
  --policy.chunk_size=100 --policy.n_action_steps=1 \
  --policy.optimizer_lr=0.00001 --policy.optimizer_lr_backbone=0.00001 \
  --policy.optimizer_weight_decay=0.0001 --policy.push_to_hub=false \
  --batch_size=8 --num_workers=4 --steps=80000 --seed=1000 \
  --save_freq=10000 --log_freq=200 --eval_freq=0 --wandb.enable=false \
  --output_dir="$HOME/act_runs/g1d_tube_motrix_27eps_80k"
```

Verify the final checkpoint:

```bash
readlink -f "$HOME/act_runs/g1d_tube_motrix_27eps_80k/checkpoints/last"
ls "$HOME/act_runs/g1d_tube_motrix_27eps_80k/checkpoints/last/pretrained_model"
```

Keep the whole `pretrained_model` directory: `model.safetensors`, `config.json`, `train_config.json`, and the preprocessor / postprocessor files. Copying only `model.safetensors` is not enough.

To continue an interrupted run, resume from that run’s config. Do not launch a new 80k job into the same `--output_dir`:

```bash
cd "$HOME/lerobot_ros2"
env -u PYTHONPATH .venv-train/bin/python -m lerobot.scripts.lerobot_train \
  --config_path="$HOME/act_runs/g1d_tube_motrix_27eps_80k/checkpoints/last/pretrained_model/train_config.json" \
  --resume=true
```

### 6.3 Optional: Enable W&B Logging

If direct access to `api.wandb.ai` is restricted in your region, set your local proxy before logging in and training:

```bash
export HTTP_PROXY="http://127.0.0.1:<your_proxy_port>"
export HTTPS_PROXY="http://127.0.0.1:<your_proxy_port>"
"$HOME/lerobot_ros2/.venv-train/bin/wandb" login
```

Then replace `--wandb.enable=false` with `--wandb.enable=true --wandb.project=g1d_tube_motrix`.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `export` fails with `pyarrow requires NumPy 2.0 or newer, found 1.26.4` | Exporter picked `.venv` instead of `.venv-train` | Pass `--lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python"` |
| `export` rejects merge due to `every` mismatch | Runs measured different step intervals (e.g., 16 vs 17) | Use the Section 5.1 staging script to merge only matching `every` runs |
| Export worker fails importing `types` | `FaSim-Isaac` not on `feature/motrix-sdg` | Ensure `export_lerobot.py` invokes the worker with `python -P` |
| `motion-generation` not found or times out | `.venv` not activated, `RMW_IMPLEMENTATION` unset, or Zenoh router down | Source all setup scripts in Section 4.1 and confirm `rmw_zenohd` is running |
| Running `sdg.sh capture/auto` against Motrix fails | Online `sdg.sh` commands only talk to Isaac Sim | Always use `fasim-motrix auto` for Motrix; use `sdg.sh` only for offline `export` / `export-check` |
| TF jump, duplicate `/clock`, or `right_tcp` lookup failure | A second MotrixRender window or a second Zenoh router is running | Keep one `fasim-motrix run` and one `rmw_zenohd` |
| `auto` starts before the scene is ready | Terminal 2 has not printed `Ready` and the capture socket path | Wait for both lines, then start Terminal 3 |
| Training cannot import `pyarrow` or sees NumPy 1.x | Training terminal used `.venv` or sourced ROS | Use `.venv-train` and leave ROS unsourced |
| A new train refuses to write the output directory | `--output_dir` already exists | Choose a new directory, or resume with `--resume=true` |
