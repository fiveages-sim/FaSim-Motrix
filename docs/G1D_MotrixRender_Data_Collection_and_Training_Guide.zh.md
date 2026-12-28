# G1D MotrixRender 数采与训练操作手册

版本：v0.2，2026-12-28。主线：Unitree G1D 类轮式人形机器人（中石化试管抓放任务 `pick_tube_full`），在 **MotrixRender / MotrixSim** 上完成环境配置、自动化数据采集、LeRobot 导出与 ACT 训练。

本文面向在新电脑或交接机器上复现 G1D MotrixRender 数采与训练链路的开发者。所有命令默认使用 Bash，仓库位于当前用户家目录 `$HOME`（`~`）下，不含特定个人路径。路径包含空格时必须加双引号。

**当前已验证范围**：
- 已验证：G1D 在 MotrixRender 中加载与 ROS 2 运控（OCS2 WBC）、`pick_tube_full` 完整抓放与交接、Motrix 进程内三路 640×480 RGB 直采、双试管架随机化与复位、失败轮次保留与自动打标、`fasim-motrix auto` 多轮自动化采集、离线 `sdg.sh export` / `export-check`、GPU 上 ACT 20 步 smoke 训练，以及基于 27 条 / 12 fps 数据集完成的 80k 训练。
- 本机已验证训练集：`~/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/lerobot/g1d_tube_motrix_27eps`（27 条，11397 帧，12 fps，`ee_absolute_gripper`）。
- 尚未闭环：80k 训练完成后的 Motrix ACT 推理验收。采集只保存 RGB，没有深度。单机三路 640×480 实时采集目前实测约 12 fps（`every=17` @ 200 Hz），不要把该批次标成 20 fps。

---

## 0. 先确定链路与职责边界

MotrixRender 数采与 Isaac SDG 共享上层编排与导出格式，但**仿真内采集入口不同**，排查时按四条链路分开看：

- **控制**：`motion-generation` → ROS 2 接口（`ros2_robot_interface`）→ Motrix 进程内 `controller_manager`（`motrix_ros2_control/MotrixSystem` + `ocs2_wbc_controller`）→ 仿真关节。
- **编排**：`fasim-motrix auto` 在本机调用 `motion-generation`（带 `--no-reset --no-ensure-ros2-stack`），通过 ROS 2 服务 `/get_entity_state`、`/set_entity_state`、`/set_simulation_state`、`/get_prim_attribute` 完成场景查询与复位。
- **采集与打包**：Motrix 进程内通过 Unix socket（`~/.cache/motrixsim/fasim_sdg/capture.sock`）直接落盘三路 640×480 RGB、32 维关节、末端与物体位姿，并由 `fasim-motrix pack` 生成 `episode.npz`。**不要**对 Motrix 窗口运行 `sdg.sh capture / motion / auto`（那些命令只对接 Isaac Sim）。
- **导出与训练**：离线复用 `FaSim-Isaac` 的 `sdg.sh export` / `export-check` 生成 LeRobot v3.0 数据集，再用 `lerobot_ros2/.venv-train` 运行 ACT 训练。

---

## 1. 拉取仓库并切换配套分支

### 1.1 克隆仓库

若目录已存在则跳过 `git clone`，先检查 `git status --short --branch`。

```bash
cd "$HOME"
git clone -b feature/motrix-sdg git@github.com:fiveages-sim/FaSim-Motrix.git
git clone -b feature/motrix-sdg git@github.com:fiveages-sim/FaSim-Isaac.git
git clone -b feature/motrix-sdg git@github.com:fiveages-sim/lerobot_ros2.git
git clone -b main git@github.com:fiveages-sim/open-deploy-ws.git ros2_ws
```

### 1.2 配套分支表

在另一台电脑上复现时，以下仓库与子模块均切到 `feature/motrix-sdg`（不要盲目执行全仓库 `submodule update --remote` 到 `main`）：

| 仓库／目录 | 配套分支 | 说明 |
|---|---|---|
| `~/FaSim-Motrix` | `feature/motrix-sdg` | G1D 场景稳定、夹爪与碰撞调优、进程内录制/打包、双架 mocap 随机化、`fasim-motrix auto` |
| `~/FaSim-Isaac` | `feature/motrix-sdg` | 离线导出 worker 使用 `python -P`，避免 `types.py` 遮蔽标准库 |
| `~/FaSim-Isaac/environment/fa-project-usd` | `feature/motrix-sdg` | G1D `pick_tube_full.yaml` 抬手阶段去除多余张爪 |
| `~/lerobot_ros2` | `feature/motrix-sdg` | 编排与训练环境入口 |
| `~/lerobot_ros2/submodules/robot_action_composer` | `feature/motrix-sdg` | 识别 `motrix_ros2_control/MotrixSystem`，插入技能增加二次对准与到位检测 |
| `~/ros2_ws` | `main` | OCS2 WBC 与 `unitree_g1d_description` 运控工作空间 |

拉取并切换子模块分支（含 Git LFS 资产）：

```bash
cd "$HOME/FaSim-Isaac"
git -C environment/fa-project-usd fetch origin feature/motrix-sdg
git -C environment/fa-project-usd checkout -B feature/motrix-sdg origin/feature/motrix-sdg
git -C environment/fa-project-usd lfs pull

cd "$HOME/lerobot_ros2"
git -C submodules/robot_action_composer fetch origin feature/motrix-sdg
git -C submodules/robot_action_composer checkout -B feature/motrix-sdg origin/feature/motrix-sdg
```

**通过标准**：上述 5 个仓库均位于 `feature/motrix-sdg`（`ros2_ws` 在 `main`），`room.usda` 与 USD 资产非 LFS 指针文本。

---

## 2. 环境配置

参考系统：Ubuntu 24.04、ROS 2 Jazzy、Python 3.12、NVIDIA GPU（CUDA）。

### 2.1 运控工作空间与 `FaSim-Motrix`

1. 确保 `~/ros2_ws` 已编译（包含 `ocs2_wbc_controller` 与 `unitree_g1d_description`），且 `~/FaSim-Isaac/isaac_jazzy_ws/install/local_setup.bash` 可用（提供 `simulation_interfaces` 消息与服务定义）。
2. 安装 `FaSim-Motrix` 依赖：

```bash
cd "$HOME/FaSim-Motrix"
uv sync
```

### 2.2 `lerobot_ros2` 双环境（重要）

因 ROS 2 `cv_bridge`（NumPy 1.x）与 `lerobot 0.5.1` + `pyarrow`（NumPy 2.x）存在 ABI 冲突，必须分开使用两个虚拟环境：

| 环境 | NumPy | 用途 |
|---|---|---|
| `~/lerobot_ros2/.venv` | 1.26.x | 仅用于 `motion-generation` 编排（需要 ROS） |
| `~/lerobot_ros2/.venv-train` | 2.0~2.2 | 仅用于 `sdg.sh export`、`export-check`、ACT 训练与推理（**不要** source ROS） |

若新电脑尚未创建 `.venv-train`，在 `~/lerobot_ros2` 下执行：

```bash
cd "$HOME/lerobot_ros2"
./init.sh setup-train-env
```

验证训练环境：

```bash
"$HOME/lerobot_ros2/.venv-train/bin/python" -c "
import numpy, torch, lerobot, pyarrow
print('numpy', numpy.__version__)
print('lerobot', lerobot.__version__)
print('cuda', torch.cuda.is_available())
"
```

**通过标准**：`numpy` 为 2.x、`lerobot` 为 0.5.1、`cuda` 为 `True`。

---

## 3. 启动 Zenoh 路由与 MotrixRender 仿真

全机只启动**一个** Zenoh 路由和**一个** MotrixRender 窗口。第二个 `fasim-motrix run` 会再发一路 `/clock`，并破坏 TF。所有 ROS 2 终端必须统一设置 `export RMW_IMPLEMENTATION=rmw_zenoh_cpp`。

### 3.1 终端 1：启动 Zenoh 路由

```bash
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
ros2 run rmw_zenoh_cpp rmw_zenohd
```

保持该终端运行，不要关闭。

### 3.2 终端 2：启动 MotrixRender（G1D 试管场景）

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

等待终端打印 `Ready` 以及 `capture socket ~/.cache/motrixsim/fasim_sdg/capture.sock`。

**通过标准**：MotrixRender 窗口正常打开，G1D 站稳在桌前，日志显示 5 路相机挂载、4 个控制器就绪、`Ready` 输出且无崩溃。

---

## 4. 自动化数据采集（`fasim-motrix auto`）

### 4.1 启动批量采集

打开**终端 3**，运行自动化采集命令。每次采集使用新的批次名。本机已跑过 `motrix_auto`（10 轮）和 `motrix_auto_b2`（20 轮）。例如：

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

> 说明：`uv run` 提示 `VIRTUAL_ENV=... does not match .venv` 属于正常提示，不影响 `motion-generation` 查找。

### 4.2 每轮自动执行内容

1. 复位机器人关节、双试管架与试管到初始快照。
2. 按 `sinopec_test_tube.yaml` 范围随机化左右试管架位置（右架 `test_tube_rack_01` x/y ±3 cm，左架 `test_tube_rack` x ±4 cm / y ±3 cm），并将试管放回右架对应孔位。
3. 开启进程内三路相机（`head`、`wrist_left`、`wrist_right`，640×480）与状态录制。
4. 运行 `motion-generation --task-key pick_tube_full --no-reset --no-ensure-ros2-stack`。
5. 等待最后一帧相机图像落盘后停止录制，依据末 8 帧判定是否成功（目标孔 `hole_3`：`d_xy < 25 mm`、`dz <= -60 mm`、`tilt < 30°`），写入 `stop_reason=task_completed` 或 `task_failed`。
6. 自动打包 `episode.npz`，并汇总写入 `~/fasim_data/unitree_g1d/sinopec_test_tube/<batch>/auto_summary.json`。

> 说明：最后一轮结束后试管留在左架上属于正常现象；下一次启动 `auto` 时会在每轮开头自动复位。失败轮次会保留在磁盘上并标记为 `task_failed`，**不要**把失败轮次放进训练集。

### 4.3 帧率说明

`--every 10` 为 200 Hz 下的 20 fps 请求值；实际落盘间隔取决于本机三路 640×480 渲染速度，录制器会自动将实测中位物理步间隔写入 `session.json` 的 `every` 与 `target_fps`（例如 `every=17` 约 11.76 fps，导出时用 `--fps 12`）。

**通过标准**：`auto_summary.json` 生成，大部分轮次为 `task_completed`，`pack` 输出显示 `head_rgb (480, 640, 3)` 与左右末端动态移动正常。

---

## 5. 筛选成功轮次并离线导出 LeRobot 数据集

导出前只挑选同时满足以下条件的会话：
1. `stop_reason == "task_completed"`；
2. 所有待合并会话的 `every` 值一致（`sdg.sh export` 会拦截时间轴不一致的会话）。

### 5.1 建立导出目录（符号链接，不复制大文件）

以下脚本自动扫描一个或多个批次，把 `task_completed` 且 `every` 等于主流值（例如 `17`）的会话链接到统一的 `export_src` 目录：

```bash
python3 - <<'PY'
import json
from collections import Counter
from pathlib import Path

base = Path.home() / "fasim_data/unitree_g1d/sinopec_test_tube"
batches = ["motrix_auto", "motrix_auto_b2"]  # 多个批次可继续追加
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
    raise SystemExit("未找到 task_completed 会话")

target_every = Counter(e for _, _, e in candidates).most_common(1)[0][0]
kept = [(b, r) for b, r, e in candidates if e == target_every]
skipped = [(b, r.name, e) for b, r, e in candidates if e != target_every]

for b, r in kept:
    (out_src / f"{b}_{r.name}").symlink_to(r)

print(f"已链接 {len(kept)} 条成功会话到 {out_src}（every={target_every}，约 {200/target_every:.2f} fps）")
if skipped:
    print("因 every 不一致跳过的会话:", skipped)
PY
```

### 5.2 离线导出与校验

导出只需读取本地文件，不需要启动 Isaac，也不干扰 Motrix 窗口。务必指定 `--action-space ee_absolute_gripper` 与 `--lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python"`：

```bash
cd "$HOME/FaSim-Isaac/exts/fasim.replicator.sdg"
env -u PYTHONPATH ./scripts/sdg.sh export \
  "$HOME/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/export_src" \
  --out "$HOME/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/lerobot/g1d_tube_motrix_27eps" \
  --repo-id g1d_tube_motrix_27eps --robot-type unitree_g1d \
  --fps 12 --action-space ee_absolute_gripper \
  --lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python" -y
```

校验数据集是否可被官方 `LeRobotDataset` 加载：

```bash
cd "$HOME/FaSim-Isaac/exts/fasim.replicator.sdg"
env -u PYTHONPATH ./scripts/sdg.sh export-check \
  "$HOME/fasim_data/unitree_g1d/sinopec_test_tube/motrix_12fps/lerobot/g1d_tube_motrix_27eps" \
  --repo-id g1d_tube_motrix_27eps --video-backend pyav \
  --lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python"
```

**通过标准**：`export-check` 输出 `CHECKED 3 frames, bad=0`、`ACTION_STATS ... dim=16`、`QUAT_NORM ... mean=1.000000`、`GRIPPER dim=2 min=0.000 max=1.000` 以及 `数据集可被 LeRobotDataset 正常加载`。

---

## 6. ACT 训练

ACT 训练只需要**一个终端**。不需要启动 Zenoh 或 MotrixRender。训练终端**不要** `source /opt/ros/jazzy/setup.bash`，并使用 `.venv-train`，不要用 `.venv`。正式训练前先确保采集到足够多的成功轮次（Isaac 基线为 131 条；少于 30 条可用于链路验证与初步训练）。每次新训练都写到新的 `--output_dir`，不要向已有输出目录重新发起一轮新训练。

本机已验证的 27 条数据集是 `g1d_tube_motrix_27eps`。若重新导出，请同时改 `dataset.repo_id`、`dataset.root` 和 `--output_dir`。

### 6.1 20 步 Smoke 验证（新电脑首次必跑）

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

> 注意：Smoke 权重仅用于验证数据、GPU 与反向传播链路，**不能**用于闭环推理验收。

### 6.2 正式 80k 训练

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

训练完成后核对最终 checkpoint：

```bash
readlink -f "$HOME/act_runs/g1d_tube_motrix_27eps_80k/checkpoints/last"
ls "$HOME/act_runs/g1d_tube_motrix_27eps_80k/checkpoints/last/pretrained_model"
```

请保留整个 `pretrained_model` 目录：`model.safetensors`、`config.json`、`train_config.json`，以及 preprocessor / postprocessor 文件。只复制 `model.safetensors` 不够。

若训练中断，用该次运行的配置续训，不要向同一 `--output_dir` 再开一轮新的 80k：

```bash
cd "$HOME/lerobot_ros2"
env -u PYTHONPATH .venv-train/bin/python -m lerobot.scripts.lerobot_train \
  --config_path="$HOME/act_runs/g1d_tube_motrix_27eps_80k/checkpoints/last/pretrained_model/train_config.json" \
  --resume=true
```


### 6.3 可选：开启 W&B 记录

如需在 Weights & Biases 查看曲线（国内直连 `api.wandb.ai` 可能返回 403，需走本机代理）：

```bash
export HTTP_PROXY="http://127.0.0.1:<你的代理端口>"
export HTTPS_PROXY="http://127.0.0.1:<你的代理端口>"
"$HOME/lerobot_ros2/.venv-train/bin/wandb" login
```

然后将训练命令中的 `--wandb.enable=false` 改为 `--wandb.enable=true --wandb.project=g1d_tube_motrix`。

---

## 7. 常见问题速查

| 现象 | 原因 | 处理方式 |
|---|---|---|
| `export` 报错 `pyarrow requires NumPy 2.0 or newer, found 1.26.4` | 默认选到了 `.venv` 而非 `.venv-train` | 加上 `--lerobot-python "$HOME/lerobot_ros2/.venv-train/bin/python"` |
| `export` 报错 `关键参数不一致（every）` | 不同轮次实测 `every` 不同（如 16 vs 17） | 用第 5.1 节脚本只合并 `every` 相同的会话，不要混用不同帧率批次 |
| 导出 worker 报 `types` 模块导入异常 | `FaSim-Isaac` 未切到 `feature/motrix-sdg` | 确认 `export_lerobot.py` 使用 `[str(py), "-P", str(worker), ...]` |
| `motion-generation` 找不到或报错 | 终端未激活 `lerobot_ros2/.venv` 或未设 `RMW_IMPLEMENTATION=rmw_zenoh_cpp` | 按第 4.1 节补齐环境变量并确认 Zenoh 路由在运行 |
| 误对 Motrix 运行 `sdg.sh capture/auto` | `sdg.sh` 在线命令只连 Isaac Sim | Motrix 采集一律使用 `fasim-motrix auto`；`sdg.sh` 仅用于离线 `export` / `export-check` |
