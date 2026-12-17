# Complete Technical Audit of CarromAI Source Code

**Workspace:** `d:\Development\carrom-ai-agent`  
**Audit Date:** 2026-12-17  
**Investigation Method:** Strictly read-only static inspection of source code, configurations, ONNX protobuf graphs, and recorded JSON/JSONL telemetry. Zero project scripts, binaries, or Frida agents were executed, and zero existing project files were modified.

---

## 1. Executive Summary

This repository implements an end-to-end **Carrom Pool automation, physics simulation, planning, and cloud self-learning system** operating in two distinct modes (launched from `play.bat` -> `play.py`):

1. **Phone Mode (Screen + Touch over ADB/scrcpy):** Implemented in `play.py`. Captures frames from a physical Android device via Windows GDI `PrintWindow` on a `scrcpy` mirror window (with `adb exec-out screencap` fallback), detects pieces via ONNX object/keypoint detection (`models/vision_v2.onnx` by default, `vision.onnx` as fallback and for trajectory clips), plans shots via Monte-Carlo simulation + two-shot lookahead (`carrom_rl/planner.py`), and executes slider + pull-back gestures via `adb shell input motionevent` (with an optional disabled-by-default `scrcpy` control-socket injector).
2. **Emulator Mode (LDPlayer + Frida Memory Reading):** Implemented in `carrom_rl/emu_play.py`, `carrom_rl/memory_bridge.py`, and `carrom_rl/memory_agent.js`. Attaches read-only to `com.miniclip.carrom` inside a rooted LDPlayer Android 14 emulator via `frida-server`, reads exact disc positions/velocities and per-frame shot captures from `TableLogic` in heap memory, samples one ADB screenshot per turn for CIE-Lab team/queen color clustering, and calibrates slider/aim/power mappings online.

**Key Audit Verdicts on Major Claims:**
- **"9 MB vision model":** **Verified for Vision v1 (`vision.onnx`, `9,854,305` bytes / ~9.40 MiB),** an Ultralytics YOLO26n (`v8.4.235`) detector. **However, `play.py:217` now defaults to Vision v2 (`models/vision_v2.onnx`, `48,172,252` bytes / ~45.94 MiB),** a ResNet-18 FPN + IconNet CenterNet-style model.
- **"100K training samples":** **Verified only as a synthetic code default for Vision v2** (`carrom_rl/cloud_vision.py:531`, `--train 100_000` synthetic renders generated on Modal CPUs), **NOT** 100,000 real-world screenshots and **NOT** used for `vision.onnx` (whose training code and dataset are absent from the repo -> **UNKNOWN**). Local Modal shards/logs are absent, so actual Vision v2 training completion/accuracy is **UNKNOWN**.
- **"Physics engine based on the actual Carrom Pool APK":** **Partially supported by source code and telemetry, but cannot be independently verified against the binary locally.** `carrom_rl/game_physics.py` documents Ghidra function addresses (`FUN_01be2348`, `FUN_01a4c78c`, `FUN_01a4c910`, `FUN_01a4cb5c`, `FUN_01a4cbfc`, `FUN_01be3534`) and `re/carrom_dump*.js` + `data/emu_probe.json` confirm read-only memory extraction of `TableLogic` and arena configs. However, the pocket capture rule (`"hole"` + `POCKET_PULL = 60.0`) and swipe-to-power curve were **empirically fitted from data**, not read from Ghidra (`game_physics.py:17-20, 112-128`), and neither the APK, `.so`, nor Ghidra files exist locally.
- **"99.9% win rate":** **Unverified and contradicted by repo evidence.** Zero references to `99.9` or real-match win rates exist anywhere in the codebase or logs. Recorded practice-mode shots (`data/shots.jsonl`, `n = 1,083`) show **29.6% -> 56.6%** own-pot rate on phone and **78.2%** own-pot rate (**86.0%** any-piece pot rate) on emulator. A 1,645-game simulated A/B test (`data/ab_results/20261216-200846_v2_vs_v1.json`) measures **52.8% win rate** for planner strategy `v2` over `v1`.

---

## 2. Complete Architecture Diagram

```mermaid
flowchart TD
    Entry["play.bat -> play.py (Main Entry Point)"] --> ModeCheck{"device_mode == 'emulator' or --emulator?"}

    ModeCheck -- Phone Mode --> PhoneCap["AdbBridge + scrcpy Win32 GDI PrintWindow (android_bridge.py)"]
    PhoneCap --> VisionSel{"vision == 'v2' and vision_v2.onnx exists?"}
    VisionSel -- Yes --> V2["VisionV2Detector: ResNet18 FPN + IconNet (vision2.py)"]
    VisionSel -- No --> V1["VisionDetector: YOLO26n + 6D Lab HUD (vision.py)"]
    V2 --> BoardState["Board(own, opp, queen, must_cover) [180-deg Player Frame]"]
    V1 --> BoardState

    ModeCheck -- Emulator Mode --> EmuMem["GameMemory + Frida memory_agent.js (memory_bridge.py)"]
    EmuMem --> EmuCap["adb screencap + CIE-Lab HUD Color Clustering (emu_play.py)"]
    EmuCap --> BoardState

    BoardState --> Planner["ShotPlanner: Prior + ShotNet + 600 Halton + CEM + MC Noise + Lookahead (planner.py)"]
    Planner --> WorldSel{"physics_engine == 'game'?"}
    WorldSel -- Yes (Default) --> GameSim["GamePhysicsWorld: Event-Driven + Spin + Hole Rule (game_physics.py)"]
    WorldSel -- No --> OldSim["PhysicsWorld: Fixed-dt Euler (physics.py)"]

    Planner -- Phone Action --> PhoneExec["execute_shot_adb (ADB motionevent / optional ScrcpyTouch)"]
    PhoneExec --> ClipRec["ShotRecorder -> trajectory_worker (vision.onnx hardcoded) -> trajectories.jsonl"]

    Planner -- Emulator Action --> EmuExec["move_striker + pull_fit + touch_offset -> ADB swipe"]
    EmuExec --> MemCap["Frida 2ms Polling Capture -> emu_launches.jsonl -> Online refit_pull/refit_aim"]

    PhoneExec --> LogShots["data/shots.jsonl"]
    EmuExec --> LogShots

    LogShots --> Learner["Background Learner Process (learner.py)"]
    ClipRec --> Learner
    Learner --> Cloud{"cloud_backend: Daytona (default) / Modal"}
    Cloud -- physics_engine == 'old' --> Calib["calibration.py (Nelder-Mead)"]
    Learner -- Local CPU --> ExecNoise["exec_noise.py (AUC Optimization)"]
    Cloud --> SelfPlay["selfplay.py + shotnet.py Retraining"]
    Calib --> Publish["models/{physics.json, shotnet.npz, version.json}"]
    ExecNoise --> Publish
    SelfPlay --> Publish
    Publish -. mtime hot-reload .-> Planner

    subgraph Offline / Unwired Pipelines
        ModalVis["cloud_vision.py: synth.py + v2_data.py -> Modal L4 -> vision_v2.onnx"]
        RLTrain["rl_train.py + rl_env.py + rl_policy.py + rl_shots.py -> models/rl/rlnet.pt (NOT wired to live play)"]
        ABTest["ab_planner.py + match.py -> data/ab_results/*.json"]
    end
```

---

## 3. Project Structure & Technology Stack

### 3.1 Directory Structure

```text
carrom-ai-agent/
├── play.bat                          (120 B)       Windows launcher (hardcodes Python310 path)
├── play.py                           (24,498 B)    Main entry point: phone loop & emulator dispatcher
├── diagnose.py                       (17,190 B)    Read-only phone accuracy & clip diagnostic report
├── compare_physics.py                (10,713 B)    Read-only replay comparing PhysicsWorld vs GamePhysicsWorld
├── analyze_video.py                  (13,529 B)    Offline 60fps screen-recording physics fitter
├── vision.onnx                       (9,854,305 B) Vision v1: Ultralytics YOLO26n ONNX detector
├── PROJECT_GUIDE.md                  (59,310 B)    Handoff guide (written 2026-12-15; predates vision v2 & RL v2)
├── carrom_rl/
│   ├── __init__.py                   (102 B)
│   ├── config.py                     (9,250 B)     BoardConfig, RewardConfig, AndroidLayout, config loaders
│   ├── vision.py                     (23,437 B)    VisionDetector (v1), slider/HUD/obscured logic, turn wait
│   ├── vision2.py                    (12,790 B)    VisionV2Detector (ResNet18+IconNet, pocket geometry)
│   ├── v2_model.py                   (8,808 B)     VisionV2 PyTorch architecture, CenterNet focal loss, decode
│   ├── v2_data.py                    (20,863 B)    Synthetic sample generator & real frame cropper
│   ├── v2_build.py                   (4,353 B)     Builds data/vision2/ sprite pack + real layouts
│   ├── synth.py                      (10,016 B)    Sprite-based board renderer using APK/cache PNG assets
│   ├── cloud_vision.py               (24,589 B)    Modal pipeline: 100k shard gen, L4 training, ONNX export
│   ├── physics.py                    (19,252 B)    Legacy PhysicsWorld (fixed-dt Euler + Coulomb/viscous)
│   ├── game_physics.py               (28,496 B)    GamePhysicsWorld (event-driven + spin + measured hole rule)
│   ├── planner.py                    (36,851 B)    ShotPlanner (Halton + CEM + MC noise + v1/v2 lookahead)
│   ├── prior.py                      (9,490 B)     Geometric ghost-ball direct/cut & 1-cushion bank prior
│   ├── ab_planner.py                 (4,265 B)     Daytona distributed A/B test runner for planner strategies
│   ├── match.py                      (5,221 B)     Full-game sim match evaluator used by ab_planner
│   ├── shotnet.py                    (10,274 B)    DeepSets MDN policy + value net (PyTorch train / NumPy infer)
│   ├── state_encoder.py              (7,543 B)     42-D state vector, action encode/decode, 180-deg rotation, rewards
│   ├── android_bridge.py             (25,231 B)    AdbBridge, scrcpy GDI capture, closed-loop slider/shot swipes
│   ├── scrcpy_control.py             (8,141 B)     ScrcpyTouch (TCP socket INJECT_TOUCH_EVENT client)
│   ├── phone_calib.py                (10,568 B)    Auto-detect tan board & golden sliders on new phones
│   ├── trajectory.py                 (15,137 B)    ShotRecorder (scrcpy clip grabber) & extract_shot kinematics
│   ├── calibration.py                (15,043 B)    Direct trajectory fits + Nelder-Mead physics search
│   ├── exec_noise.py                 (7,176 B)     Execution noise tuner maximizing smoothed pot-prediction AUC
│   ├── video_physics.py              (12,745 B)    Video shot extraction & trajectory loss for analyze_video.py
│   ├── cloud_video.py                (5,693 B)     Modal parallel video detection & physics search
│   ├── learner.py                    (21,490 B)    Background learner process (physics, noise, ShotNet cycles)
│   ├── selfplay.py                   (6,405 B)     Expert-iteration self-play turn generator for ShotNet
│   ├── retrain_shotnet.py            (8,362 B)     One-off script to retrain ShotNet on GamePhysicsWorld
│   ├── cloud.py                      (5,534 B)     Modal cloud backend for learner/retrain_shotnet
│   ├── cloud_daytona.py              (20,917 B)    Daytona v2 sandbox cloud backend (default)
│   ├── emu_play.py                   (45,329 B)    EmuBot: LDPlayer Frida memory-based autonomous loop
│   ├── memory_bridge.py              (10,500 B)    GameMemory (Frida RPC wrapper) & emulator.json I/O
│   ├── memory_agent.js               (9,141 B)     Read-only Frida agent scanning/polling TableLogic in RAM
│   ├── rl_env.py                     (7,411 B)     CarromEnv: zero-sum full-game RL environment
│   ├── rl_policy.py                  (6,935 B)     RLNet v2: Transformer policy over 48 geometric options
│   ├── rl_shots.py                   (6,539 B)     Exact ghost-ball candidate generator (48 options) for RLNet v2
│   └── rl_train.py                   (20,240 B)    PPO self-play trainer on Daytona (not wired into live play)
├── configs/
│   ├── android_calibration.json      (219 B)       1080x2400 phone board/slider coordinates
│   ├── emulator.json                 (473 B)       Per-device emulator calibration (emulator-5554_900x1600)
│   └── phone_calibration.json        (324 B)       Auto-calibrated 720x1600 phone layout (ZD222JMCCV)
├── data/
│   ├── ab_results/20261216-200846_v2_vs_v1.json (419,776 B) 1,645-game A/B planner results
│   ├── break_shot.json               (122 B)       Saved fixed opening break action
│   ├── diagnosis.txt                 (6,030 B)     Output from diagnose.py (first 429 phone shots)
│   ├── emu_launches.jsonl            (124,237 B)   379 emulator launch measurements
│   ├── emu_probe.json                (257,993 B)   One-time LDPlayer memory + ADB probe output
│   ├── learner_state.json            (92 B)        Cycle shot counters & uploaded backend list
│   ├── learner_status.json           (404 B)       Latest learner status summary
│   ├── physics_compare.txt           (2,302 B)     compare_physics.py output (319 phone shots)
│   ├── settings.json                 (456 B)       Runtime user settings
│   ├── shots.jsonl                   (1,485,778 B) 1,083 recorded shots (720 phone, 363 emulator)
│   └── trajectories.jsonl            (472,263 B)   741 extracted phone clip kinematics
├── models/
│   ├── physics.json                  (915 B)       Calibrated BoardConfig float fields
│   ├── retrain_report.json           (587 B)       ShotNet v10 retrain report ($2.79 spent)
│   ├── selfplay_samples.json.gz      (5,028,823 B) 63,892 gzipped JSON self-play samples
│   ├── shotnet.npz                   (612,090 B)   ShotNet NumPy weights
│   ├── shotnet.pt                    (612,896 B)   ShotNet PyTorch weights
│   ├── version.json                  (550 B)       Version 10 metadata (polled for hot-reload)
│   ├── vision_v2.onnx                (48,172,252 B) Vision v2 ONNX model
│   ├── last_good/                    (9 backup files)
│   ├── last_good_oldphysics/         (3 backup files)
│   ├── rl/                           (rlnet.pt, metrics.jsonl, state.json — RLNet v2, 62 PPO iters)
│   └── rl_v1/                        (rlnet.pt, metrics.jsonl, state.json, rl_train.v1.py — RLNet v1)
├── re/
│   ├── carrom_dump.js .. carrom_dump6.js  Read-only Frida RAM/config tree discovery scripts
│   ├── emu_probe.py                  (3,518 B)     One-time ADB + Frida snapshot tool
│   └── turn_watch.py                 (2,150 B)     Read-only Frida TableLogic state monitor
├── Skins/
│   └── photo_2026-12-13_11-32-50.jpg .. 33-21.jpg (20 x 576x1280 JPEG screenshots of Equipment/Pucks UI)
└── tests/
    └── test_core.py                  (26,978 B)    20 unit tests
```

**Missing Directories/Files Referenced in Code (Not Present Locally):** `data/vision2/`, `data/game_assets/`, `data/vision_real/`, `data/emu_captures/`, `data/recordings/`, `data/failed_recordings/`, `data/learner.log`, `data/video/`, `requirements.txt`/`pyproject.toml`, and any APK/Ghidra/`libgame-CARROM*.so` binaries.

### 3.2 Technology Stack, Communication & Environment Variables

- **Languages:** Python 3.10, Windows Batch (`play.bat`), Frida JavaScript (`memory_agent.js`, `re/carrom_dump*.js`) with inline GLib/CModule C scanners.
- **Libraries & Tools:** `numpy`, `scipy` (`optimize`, `stats.qmc`), `cv2` (OpenCV), `onnxruntime`, `torch` + `torchvision`, `frida` + Android `frida-server`, `daytona` SDK v2, `modal`, Android `adb`, `scrcpy`, Windows `user32`/`gdi32`/`kernel32` (`ctypes`).
- **Inter-Module Communication:**
  - `ProcessPoolExecutor` in `planner.py`, `calibration.py`, `exec_noise.py`, `rl_train.py`, `video_physics.py`, `diagnose.py`, `compare_physics.py`.
  - `threading.Thread` + `queue.Queue` in `play.py` (`trajectory_worker`) and `trajectory.py` (`ShotRecorder`).
  - File-based IPC & hot-reload (`models/version.json` `mtime` polled by `play.py`/`emu_play.py`; `data/shots.jsonl` line-count polled by `learner.py`; `OpenProcess` parent-PID liveness check in `learner.py:103-118`).
  - External services: Daytona v2 API (`cloud_daytona.py`), Modal (`cloud.py`, `cloud_vision.py`, `cloud_video.py`), `https://download.pytorch.org/whl/cpu` inside cloud image definitions.
- **Environment Variables:** `DAYTONA_API_KEY` (`cloud_daytona.py:225`), `CARROM_GAME_TABLE` (`game_physics.py:152`, `emu_play.py:143`, `rl_env.py:42`, `rl_train.py:62`), `CARROM_ASSETS` (`synth.py:24`), `CARROM_LAYOUTS` (`v2_data.py:41`), `CARROM_REAL` (`cloud_vision.py:257`), `ADB` (`play.py:138`), `PYTHONPATH` (`cloud_daytona.py:396`).

---

## 4. Module-by-Module Explanation

| File | Primary Responsibility & Key Symbols | Status |
|---|---|---|
| `play.bat`, `play.py` | Launcher & main orchestrator: `main()`, `Models.reload()`, `decide()`, `start_scrcpy()`, `trajectory_worker()`. | Active entry point (note `play.bat` user path bug) |
| `carrom_rl/config.py` | `BoardConfig`, `RewardConfig`, `AndroidLayout`, `load/save_board_config()`, `sample_randomized_config()`. | Core config |
| `carrom_rl/vision.py` | `VisionDetector` (YOLO26n), `DetectionResult`, `read_slider_state()`, `read_hud_coin_refs()`, `wait_for_turn_ready()`. | Fallback + hardcoded in `trajectory_worker` |
| `carrom_rl/vision2.py` | `VisionV2Detector`: pocket self-calibrating CenterNet+IconNet detector, `_vote_teams()`, `_is_red()`. | Default live phone vision |
| `carrom_rl/v2_model.py` | `VisionV2` (ResNet18 FPN + `IconNet`), `build_targets()`, `focal_loss()`, `loss_fn()`, `decode()`. | Vision v2 PyTorch/ONNX model |
| `carrom_rl/synth.py`, `v2_data.py`, `v2_build.py` | Sprite renderer (`render`, `Scene`), randomized synthetic sample generator (`make_sample`), asset/layout collector. | Offline dataset pipeline (assets missing locally) |
| `carrom_rl/cloud_vision.py` | Modal `carrom-vision` app: 100k shard generation (`gen_shard`), L4 GPU training (`train_remote`), `export_onnx()`. | Offline cloud training |
| `carrom_rl/physics.py` | `PhysicsWorld`, `PieceType`, `ShotResult`, `create_flower_rack()`, `create_random_board()`. | Legacy physics (`physics_engine="old"`) |
| `carrom_rl/game_physics.py` | `GamePhysicsWorld`, `GameTable`, `TABLES`, `make_world()`, `_disc_disc()`, `_wall()`, `_friction()`. | **Default physics engine** |
| `carrom_rl/planner.py` | `ShotPlanner`, `Board`, `simulate_full()`, `snap_striker()`, `classify_shot()`, `_strategy_v2()`, `_quick_value()`. | Core planning engine |
| `carrom_rl/prior.py` | `compute_prior_and_features()`: geometric ghost-ball direct/cut & 1-cushion bank aiming. | Active candidate generator |
| `carrom_rl/shotnet.py` | `build_torch_model()` (DeepSets MDN + value), `NumpyShotNet`, `train()`. | Active in `ShotPlanner` & `learner.py` |
| `carrom_rl/state_encoder.py` | `encode_board_state()`, `encode_action()`, `decode_action()`, `rotate_point_180()`, `compute_vision_reward()`. | Core math/reward helpers |
| `carrom_rl/android_bridge.py` | `AdbBridge`, `_run_adb()`, `capture_scrcpy_window()`, `compute_shot_gestures()`, `execute_shot_adb()`. | Core Android I/O |
| `carrom_rl/scrcpy_control.py` | `ScrcpyTouch`: pushes `scrcpy-server` JAR and injects 32-byte `INJECT_TOUCH_EVENT` packets. | Optional, OFF by default |
| `carrom_rl/phone_calib.py` | `load_phone_layout()`, `detect_layout()`, `_detect_board()`, `_find_slider()`. | Active auto-calibration for new phones |
| `carrom_rl/trajectory.py` | `ShotRecorder` (scrcpy background grabber), `detect_canonical()`, `extract_shot()`, `process_recording()`. | Active in phone mode |
| `carrom_rl/calibration.py`, `exec_noise.py` | `fit_launch()`, `shot_error()`, `fit_from_start()` (Nelder-Mead); `fit_exec_noise()` (AUC tuner). | `calibration` skipped under `game` physics; `exec_noise` active |
| `carrom_rl/learner.py`, `selfplay.py`, `retrain_shotnet.py` | Background learning loop, `play_turns()` self-play, and ShotNet retraining script. | Active when `play_only=false` |
| `carrom_rl/cloud_daytona.py`, `cloud.py` | Daytona v2 sandbox backend (default) and Modal backend (`carrom-learner`). | Active cloud runners |
| `carrom_rl/emu_play.py`, `memory_bridge.py`, `memory_agent.js` | `EmuBot`, `GameMemory`, `Screen`, `read_colors()`, `move_striker()`, `refit_pull()`, `refit_aim()`, Frida JS scanner. | Active emulator mode (`--emulator`) |
| `carrom_rl/ab_planner.py`, `match.py` | Distributed full-game A/B evaluator (`play_game`, `run_match_process`) on Daytona. | Offline benchmark tool |
| `carrom_rl/rl_env.py`, `rl_policy.py`, `rl_shots.py`, `rl_train.py` | `CarromEnv`, `RLNet` v2 Transformer + 48 geometric options, `RLPolicy`, PPO trainer. | **Experimental / NOT wired into live play** |
| `analyze_video.py`, `carrom_rl/video_physics.py`, `cloud_video.py` | 60 fps recording extraction (`extract_shots`) & Modal trajectory-loss fitting (`fit_restart`). | Offline video analysis tool |
| `diagnose.py`, `compare_physics.py` | Read-only diagnostic & sim-comparison report generators. | Offline analysis scripts |
| `re/carrom_dump*.js`, `re/emu_probe.py`, `re/turn_watch.py` | Read-only Frida memory/config-tree dumpers & state watcher. | Reverse-engineering research tools |
| `tests/test_core.py` | 20 unit tests (`test_*`). | Test suite (1 broken assertion on `lookahead_kwargs`) |

---

## 5. Vision Model Investigation

Two distinct ONNX vision models exist in this project: **v1 (`vision.onnx`)** and **v2 (`models/vision_v2.onnx`)**.

### 5.1 Vision v1 (`vision.onnx` + `carrom_rl/vision.py`)

- **Architecture & Provenance:** Direct ONNX protobuf parsing shows `vision.onnx` (`9,854,305` bytes / **~9.40 MiB**) is an **Ultralytics YOLO26n** object detector (`version 8.4.235`, `producer: pytorch 2.15.0`, opset 18, `date: 2026-12-14T03:28:34.971716+00:00`, `description: "Ultralytics YOLO26n model trained on /tmp/tmp1mpl8a3t/dataset/data.yaml"`). It contains `368` nodes and `223` initializers totaling **`2,432,256` parameters** (`2,432,227` float32, `29` int64). Its training script and dataset are **NOT in this repository (`UNKNOWN`)**.
- **Input / Output (`vision.py:195-256`):**
  - Input: `images` `(1, 3, 640, 640)` float32, RGB `[0, 1]`.
  - Output: `output0` `(1, 7, 8400)` float32 (`4` xywh box coords + `3` class scores: `0: puck, 1: striker, 2: queen`). (`_parse_detections` also handles `[N, 6]` end-to-end exports, unused here.)
- **Confidence, Overlap & Skins (`vision.py:85-120, 228-256, 374-423`):**
  - Confidence = max class score, filtered at `conf_thresh = 0.30`, followed by class-agnostic `cv2.dnn.NMSBoxes(..., iou_thresh = 0.45)`. Radius approximated as `0.25 * (w_px + h_px)`.
  - Deduplicates pucks within `0.032` canonical units of the chosen striker (`vision.py:376`), and reclaims rejected striker FPs (`>= 0.032` from striker and `>= 0.028` from pucks) as pucks (`vision.py:384-393`).
  - Team skin splitting uses `_piece_lab_signature` (6-D CIE-Lab vector: mean of darkest 10% pixels + median of non-glare pixels) comparing each puck against left/right HUD coin icons (`vision.py:111-120, 406-423`).
- **Role Today:** Fallback if `vision != "v2"` or `vision_v2.onnx` missing, **and hardcoded** in `play.py:296` for `trajectory_worker` (`trajectory.py:118-137`), `analyze_video.py:62`, and `cloud_video.py:39`.

### 5.2 Vision v2 (`models/vision_v2.onnx`, `carrom_rl/vision2.py`, `carrom_rl/v2_model.py`)

- **Default Detector:** `play.py:217-219` loads `VisionV2Detector` by default when `settings.get("vision", "v2") == "v2"` and `models/vision_v2.onnx` exists.
- **Architecture (`v2_model.py:29-125`):** Custom **CenterNet-style keypoint/heatmap detector with ResNet-18 FPN + Siamese IconNet**:
  - **File Size & Parameters:** `48,172,252` bytes (**~45.94 MiB / ~48.17 MB**); `152` ONNX nodes, `81` initializers totaling **`12,037,607` float32 parameters**.
  - **Backbone & FPN:** ImageNet-1K `ResNet18` (`c1..c4` at `/4, /8, /16, /32`) -> `1x1` lateral convs (`C=96`) + nearest-neighbor 2x upsample + two `3x3 Conv-BN-ReLU` smoothers (`v2_model.py:92-97, 111-114`).
  - **Inputs (`v2_model.py:4-5, 106, 119`):** `board` `float32[1, 3, 512, 512]` (BGR `0..255`, ImageNet BGR normalized inside graph) and `icons` `float32[1, 2, 3, 48, 48]` (`icons[:,0]` = P0 left HUD icon, `icons[:,1]` = P1 right HUD icon).
  - **Outputs at Stride 4 (`128x128`, `v2_model.py:6-10, 98-124`):**
    - `heat`: `(1, 4, 128, 128)` sigmoid heatmap for `("coin", "queen", "striker", "pocket")`.
    - `off`: `(1, 2, 128, 128)` sub-cell `(dx, dy)` center offsets.
    - `team`: `(1, 1, 128, 128)` = $\sigma(t_{\text{scale}} \cdot (\langle e, ie_0 \rangle - \langle e, ie_1 \rangle))$ comparing per-pixel L2-normalized embedding `emb` ($\mathbb{R}^{32}$) with `IconNet` embeddings $ie_0, ie_1 \in \mathbb{R}^{32}$ (learned $t_{\text{scale}}$ init `8.0`).
- **Peak Decoding & Overlap (`v2_model.py:189-204`, `vision2.py:39-80, 173-209`):**
  - `decode()` extracts 3x3 local peaks (`h == cv2.dilate(h, 3x3)`), max `40` per class.
  - Thresholds: `thr=0.35`, `queen_thr=0.10`, and coins strictly gated at `COIN_THR = 0.80` (`vision2.py:31, 174`) to suppress banner text FPs (`0.59-0.74`).
  - Overlap suppression: discards queen peaks within `COIN_R * S` of a stronger coin, removes coins within `COIN_R * S` of queen, and removes coins within `1.5 * COIN_R * S` of striker (`vision2.py:187-209`).
  - Turn-start glint smoothing: `_vote_teams()` (`vision2.py:55-80`) tracks stationary coins (`0.4 * COIN_R * S`, expiry `4.0 s`) and averages `p_ours` over up to `12` frames.

### 5.3 Turn Identification, Coordinate Math, Perspective & Error Handling

- **Turn Identification (`vision.py:54-65, 123-148`, `vision2.py:158-183`):** `read_slider_state` measures HSV median saturation/value diffs and LAB column outliers across bottom/top slider bars (`layout.slider_y` / `top_slider_y`) vs background bands; reconciled with striker y (`[0.10, 0.23]` -> P0; `[0.77, 0.90]` -> P1).
- **Board Coordinates & Perspective:** **No perspective / homography correction is used** in v1 or v2. Both assume axis-aligned orthographic screens: v1 scales static `AndroidLayout` box; v2 self-calibrates `(cx, cy, S)` (`px_per_unit = span / (2 * 33.1)`) from 4 detected `"pocket"` centers (`_geom_from_pockets`, `vision2.py:111-156`), EMA-smoothed (`alpha=0.3`) with 1 re-crop inference pass if the center shifts `> 3 * S`.
- **Error Handling:** `is_board_obscured` (`vision.py:151-158`: center band `> 45%` pixels `< 45` gray), v2 banner check (`>= 2` coin peaks in `[0.35, 0.80)` -> `obscured=True`, `vision2.py:205-207`), v1 pocket/edge and flat-dot (`std(L) < 7.5`) filters, v2 glowing-queen HSV `_is_red` fallback (`vision2.py:83-92, 194-200`), v1 slider-knob striker fallback (`vision.py:366-372`, **missing in `vision2.py`**), and `wait_for_turn_ready` frame-diff settle (`<= 1.4` over `>= 0.20 s`).
- **Complete Inference Pipeline:** `grab_frame()` -> `wait_for_turn_ready()` -> (if v2: 3 glint-stabilization frames at `0.25 s`) -> `detect_frame()` -> `_split_sides()` -> `rotate_point_180()` for P1 -> `Board(own, opp, queen, must_cover)` -> `ShotPlanner.plan()`.

---

## 6. Dataset and Training Investigation

- **Claimed 100,000 Samples:** `carrom_rl/cloud_vision.py:531` defaults `--train 100_000 --val 2_000` for **Vision v2 synthetic data generation** (NOT `vision.onnx`, and NOT real-world frames).
- **Synthetic Generation (`synth.py`, `v2_data.py`, `v2_build.py`):**
  - **Assets:** Unpacked APK `-mcHD.png` (`data/game_assets/apk/assets/unpack`) and downloaded `-mcXHD.png` (`data/game_assets/raw/carrom_dump/files/Contents/Caches`, scaled `1/1.5`), copied by `v2_build.py` into `data/vision2/assets` (none present locally). `Skins/` contains 20 unrelated `576x1280` UI screenshots.
  - **Layouts (`v2_data.py:99-176`):** `45%` real layouts from `data/vision2/layouts.json` (built by `v2_build.py` from `shots.jsonl` + `emu_captures/*.json`) with 8-fold symmetry + team swap; `10%` jittered opening rack (`RACK_A`/`RACK_B`); `45%` procedural boards (uniform, clustered, or near cushions/pockets).
  - **Randomization & Augmentations (`v2_data.py:180-358`, `cloud_vision.py:74-96`):** 23 square tables (`30%` table hue/sat jitter), random puck/striker skins (`20%` white/black, `80%` skin pairs with `25%` full `[-180, 180]` deg hue rotation), random $S \in [8, 15]$, crop jitter, aiming overlays (`25%`), translucent text banners (`15%`), striker/queen glow, Gaussian blur ($\sigma \in [0.3, 1.3]$, `40%`), JPEG degradation ($Q \in [30, 95]$, `70%`), global color/gamma/noise, `48x48` HUD icons at `4x` with peeking digits (`30%`), plus **on-the-fly** 50% horizontal flip, 90-deg rotations, and 50% color jitter during `DataLoader`.
  - **Splits & Formats (`v2_data.py:38, 51-61`, `cloud_vision.py:48-165`):** Validation holds out `VAL_TABLES = ("Riyadh_Centre", "Singapore_Plaza", "Cairo_Gallery")` and ~10% of skins (`zlib.crc32(name) % 10 == 0`). Real test frames come from `data/vision_real/` (`load_real()`, saved by `emu_play.py:_save_vision_sample`, absent locally). Samples are stored as JPEG-95 boards + PNG icons in `1,000`-sample pickle shards packed into flat NumPy buffers (`Packed`).
- **Training & Modal Config (`cloud_vision.py:34-40, 267-436`):**
  - Modal CPUs: up to `50` containers x `4` CPUs (`4 GiB` RAM) for shard generation.
  - Modal GPU: **`L4`** (`8` CPUs, `32 GiB` RAM, hard `MAX_TRAIN_HOURS = 6.0`, default `--hours 3.0`), PyTorch `2.5.1` FP16 AMP, `AdamW` (`lr=4e-4` ResNet18 backbone, `1.5e-3` heads, `weight_decay=1e-4`), 500-step warmup + cosine decay (`0.02x` min), `batch=32`, `steps=40,000`, grad clip `5.0`, CenterNet focal + L1 offset + `2.0 * BCE` team loss (`v2_model.py:153-185`).
  - Evaluation metrics (`cloud_vision.py:202-248`): `precision`, `recall`, `err_units` (match radius `1.0` game unit), `team_acc`, `perfect_board`. **Actual Vision v2 training/eval results are NOT in the repo -> `UNKNOWN`.**
- **ShotNet & RLNet v2 Training:**
  - `ShotNet` (`shotnet.py`, `selfplay.py`, `retrain_shotnet.py`, `learner.py`): DeepSets (`64->64` phi, mean+max pool, `256->256` trunk, `K=8` MDN + value head) trained on Daytona (`8` vCPU/`8` GiB) or Modal (`8` CPU/`8` GiB), Adam `lr=1e-3`, `CosineAnnealingLR`, `batch=256`, `epochs=5` (`6` in `retrain_shotnet.py`), `max_samples=120,000` (`models/selfplay_samples.json.gz` = `63,892`; `models/retrain_report.json` = `51,558 + 52,068` self-play; `data/learner_status.json` = `88,966` self-play + `136` real).
  - `RLNet v2` (`rl_train.py`, `rl_policy.py`, `rl_env.py`, `rl_shots.py`): 2-layer Transformer (`D_MODEL=96`, 4 heads) trained via PPO (`16` vCPU Daytona, `gamma=0.97, lam=0.9, clip=0.2, lr=2e-4, epochs=3, minibatch=1024, steps_per_iter=16000`) for `62` iterations (`models/rl/state.json`), reaching `58.83%` pot rate vs `56.99%` geo-only vs `79.48%` planner on 240 eval boards.

---

## 7. Physics Engine Investigation

Two physics engines exist (`game_physics.engine_settings()`, defaulting to `"physics_engine": "game"`):

1. **Legacy `PhysicsWorld` (`carrom_rl/physics.py`):** Independently constructed fixed-timestep (`dt = 1/120 s`, `substeps = 2`, `collision_iterations = 3`) Euler integrator with multiplicative `viscous_damping` + constant `friction_decel`, frictionless inverse-mass impulse collisions (`0.85` position correction), box walls (`[0, 1]^2`), and center-in-`pocket_radius` capture (`models/physics.json`: `coin_mass=5.5`, `striker_mass=10.827`, `coin_radius=0.027`, `striker_radius=0.036`, `coin_restitution=0.895`, `wall_restitution=0.772`, `friction_decel=1.824`, `viscous_damping=0.45`).
2. **Current Default `GamePhysicsWorld` (`carrom_rl/game_physics.py`):**
   - **Time & Space (`43-47, 66-68`):** `GAME_SCALE = 74.0` (`[-37, +37]` game units), `SPEED_FACTOR = 0.7`, `FRAME_DT = 0.0112` game s (`0.016` real s). `PUCK` (`r=1.91, m=5.0, mu=0.13, e=0.75`), `STRIKER` (`r=2.55, m=8.2, mu=0.12, e=1.0`), `QUEEN = PUCK` (explicit assumption, line `68`).
   - **Event-Driven Sub-Frame Collisions (`364-435`):** Exact continuous-time linear disc-octagon-wall TOI (`8` beveled octagon half-planes) and quadratic disc-disc TOI (`guard <= 400`).
   - **Spin & Friction (`495-591`):** Elastic (`e=1.0`) disc-disc impulse + tangential slip-capped z-spin transfer (`SPIN_CAP=0.4, SPIN_K=2.5`); wall bounce (`e_disc * cushion_restitution`) + z-spin + orthogonal `WALL_ROLL_KICK = -0.54`; once-per-frame slide (`SLIDE_DECEL = 196.0`, `SLIP_RATE = 686.0`) transitioning to rolling (`mu * table_friction * 980`, `table_friction = 0.7`) + z-spin decay.
   - **Pocket Rule (`102-128, 441-461`):** Tables `"delhi_lounge"` (`pocket_xy=33.1, R=3.8`) and `"standard"` (`33.48, R=3.42`). Default `"hole"` rule applies inward spring pull `POCKET_PULL = 60.0 * (center - pos)` inside `logical_radius = 0.9 * R` and captures without speed gate when `dist <= R - r_disc`.
3. **Provenance Verification (APK Claim):**
   - `game_physics.py:3-15` attributes the frame loop, slide/roll friction, disc-disc, and cushion formulas to named Ghidra addresses (`FUN_01be2348`, `FUN_01a4c78c`, `FUN_01a4c910`, `FUN_01a4cb5c`, `FUN_01a4cbfc`, `FUN_01be3534`) in `libgame-CARROM*.so`, while `re/carrom_dump*.js` + `data/emu_probe.json` prove read-only Frida heap extraction of `TableLogic` and arena configs (`tableFriction=0.7, cushion=1, puckGate=139, strikerGate=88.1`).
   - **Important Caveat:** The pocket capture rule (`"hole"` + `POCKET_PULL = 60.0`) and swipe-to-power curve (`p = -0.011 + 0.954 * power`) were **experimentally measured/fitted**, NOT read from Ghidra (`game_physics.py:17-20, 112-128`). Because the APK, `.so`, and Ghidra exports are absent from this workspace, binary fidelity cannot be independently verified locally; however, replaying all `363` emulator launches from Frida yields **`339/363` (`93.4%`) exact total pot-count agreement** (`data/shots.jsonl`).

---

## 8. Shot Planner Investigation

`ShotPlanner.plan(board)` (`carrom_rl/planner.py`, `carrom_rl/prior.py`) optimizes `(baseline_pos, angle_rad, power)` in the player's canonical `[0,1]^2` y-up frame via multi-stage stochastic simulation:

1. **Candidate Generation (`planner.py:441-476, 605-635`):**
   - Global geometric prior `compute_prior_and_features` (`prior.py:23-184`): evaluates 9 coin-free baseline spots; aims at ghost-ball centers $G = T - \hat{u}_{T\to P}(r_c + r_s)$ with cleared $T\to P$ and $S\to G$ corridors (`align >= 0.28`) maximizing `2.2*align - 0.85*(dp + 0.45*ds) + 0.50*is_q - bottom_risk`; falls back to 1-cushion wall-mirrored banks (`top/left/right`) if `best_score < 0.85`, then direct fallback. Plus Gaussian perturbations ($\sigma=0.30$).
   - Opening break grid (`_is_packed_rack`): `70` high-power (`0.90/0.98`) shots into the center cluster.
   - Per-target priors (`_target_priors`, up to `8` nearest coins + queen) + perturbations.
   - `ShotNet` proposals (`net.propose`, mixture means `w >= 0.02` + `3` samples each).
   - `600` scrambled 3-D Halton wide samples (`baseline_pos in [0,1]`, `angle in [2, 178] deg`, `power in [0.1, 1.0]`).
   - All candidates snapped off coins (`snap_striker`, margin `0.006`).
2. **Screen & CEM Refine (`planner.py:638-653`):** 1 noiseless sim per candidate -> `2` rounds taking top `12` elites x `16` Gaussian perturbations ($\sigma = (0.05, 0.020, 0.06)$ then $(0.02, 0.007, 0.025)$).
3. **Robust Monte-Carlo Evaluation (`planner.py:656-663`):** Evaluates `[prior] + top 24` over `16` rollouts (`1` noiseless + `15` Gaussian `cfg.exec_noise` + optional `cfg.coin_noise`), optimizing:
   $$J = R_{\text{sim}} - 6.0 n_{\text{opp}} + \text{queen/clear rules} - 0.5\max(0, p - 0.65)^2 + \mathbb{I}[\text{cont} \land k > 0] \cdot \gamma \cdot \text{clip}(V_{\text{ShotNet}}(s'), -10, 20)$$
4. **Two-Shot Lookahead & Safety (`planner.py:666-705, 542-580`):**
   - **Strategy `"v1"` (active in `data/settings.json`):** Re-scores top `10` candidates using 1 noiseless rollout + `_quick_value` (`120` noiseless sims) of my continuation board or negated weighted opponent reply (`w * (1 + (1 - min(1, exp_pots/0.5)))`).
   - **Strategy `"v2"` (code default when `"strategy"` omitted):** Evaluates top `8` pot shots + top `6` non-fouling safety shots (from `72` screened via `_outcome_values`) across `10` noisy executions using `ShotNet.values` (or `_quick_value`).

```python
# Planner Pseudocode (planner.py:542-722)
acts = [prior, prior+noise, break_grid_if_packed, target_priors, shotnet_samples, halton_wide(600)]
acts = [snap_striker(a) for a in acts]
screen = parallel_eval_noiseless(acts)
for sigma in [(0.05, 0.020, 0.06), (0.02, 0.007, 0.025)]:
    acts += [snap_striker(perturb(acts[e], sigma)) for e in top_k(screen, 12) for _ in range(16)]
    screen += parallel_eval_noiseless(new_acts)
top = [0] + top_k_excluding_0(screen, 24)
scores = parallel_eval_mc(acts[top], rollouts=16, exec_noise=cfg.exec_noise, use_shotnet_v=True)
if strategy == "v2" and lookahead_k > 0:
    pool = top_k(top, scores, 8) + top_safety_pool(screen, k=6, by_outcome_value=True)
    return best_over_noisy_rollouts(pool, R=10)
elif lookahead_k > 0:  # v1 (active in data/settings.json)
    return argmax_{i in top_k(scores, 10)}(scores[i] + (my_quick_val if cont else -denial_w * opp_quick_val))
```

---

## 9. Android & Emulator Integration Investigation

- **ADB (`carrom_rl/android_bridge.py`):** Used across both modes for `adb devices`, `wm size`, `screencap` fallback, and touch execution (`adb shell input motionevent DOWN/MOVE.../UP` chained with `&&` + `sleep`, fallback to `input swipe`). **Physical phones do NOT require root** (`ZD222JMCCV_720x1600` verified in `configs/phone_calibration.json`).
- **scrcpy (`play.py`, `android_bridge.py`, `scrcpy_control.py`):**
  - **Video Mirroring:** Launches `scrcpy.exe --max-size 1080` and reads client-area pixels on Windows via `user32.PrintWindow` GDI (`capture_scrcpy_window`, ~15 ms vs ~800 ms ADB; Windows-only).
  - **Touch Injection (`scrcpy_control.py`):** Pushes `scrcpy-server` JAR to `/data/local/tmp/carrom-scrcpy-server.jar` and sends 32-byte `INJECT_TOUCH_EVENT` packets over `adb forward` TCP with busy-wait timing. **Disabled by default** after 16 real shots performed worse (`12.5%` pots, `25%` fouls).
- **Phone Auto-Calibration (`carrom_rl/phone_calib.py`):** Detects tan wooden board (`HSV: H in [10,32], S in [60,200], V >= 120`) and golden slider bars (`H in [6,32]`) to save per-device layout in `configs/phone_calibration.json` (fallback to `configs/android_calibration.json` for `1080x2400` or scaled layout). Closed-loop slider drag (`execute_shot_adb`) uses `1.12x` gain + 42px out-and-back touch-slop bypass for `<28 px` moves.
- **LDPlayer / Emulator (`emu_play.py`, `memory_bridge.py`, `memory_agent.js`):**
  - **Root Required:** Starts `/data/local/tmp/frida-server -D` via `su -c` (`memory_bridge.py:63`).
  - **Memory Reading:** Read-only Frida agent scans `rw-` RAM for `Disc(r=2.55, m=8.2)` and climbs `std::set` trees to `TableLogic`, polling at `2 ms` during shots (`startCapture`) and rescanning if multiple `TableLogic`s remain in RAM (`select_live_tl`).
  - **Online Calibration (`configs/emulator.json`):** Closed-loop memory slider (`11.48 px/unit`, `20 px` out-and-back for `<14 px`, `0.06` tol), linear `pull_fit` (`pull_px -> game_power`), and least-squares screen-space `touch_offset` (`refit_aim`).

---

## 10. Autonomous Execution Pipeline

### 10.1 Phone Mode (`play.py:309-441`)
1. `Models.reload()` hot-reloads `physics.json`/`shotnet.npz` if `models/version.json` `mtime` changed.
2. `wait_for_turn_ready()` grabs `scrcpy`/ADB frames until `pixel_diff <= 1.4` over `0.20 s`, not obscured, striker on baseline, slider active.
3. Under `VisionV2Detector`, grabs 3 extra frames (`0.25 s` apart) for `_vote_teams()` glint stabilization.
4. `decide()` splits `p0_pucks`/`p1_pucks`, rotates 180 deg if `player == 1`, creates `Board`, runs `planner.plan(board)` (or `data/break_shot.json` if break test active).
5. `execute_shot_adb()` aligns slider (up to 4 visual retries), starts `ShotRecorder` (640x640 JPEG in memory), executes pull-back swipe (`220 ms`, `65 ms` hold).
6. Stops `ShotRecorder` after `1.5 s`, queues clip to `trajectory_worker` (`vision.onnx` -> `extract_shot` -> `data/trajectories.jsonl`).
7. Calls `wait_for_turn_ready(max_wait_s=12.0)` for post-shot board; skips if nothing moved and turn unchanged; else computes `compute_vision_reward`, updates `must_cover`, appends to `data/shots.jsonl`.
8. Background `learner.py` runs `step_physics` (skipped if `game`), local `step_noise`, and cloud `step_shotnet` every `25`/`100` shots (skipped when `play_only=true`).

### 10.2 Emulator Mode (`emu_play.py:617-780`)
1. `select_live_tl()` -> `wait_turn()` (0.5 s memory stability, 4 s dead-table rescan) -> `calibrate_slider()` on first turn.
2. One `adb.screencap()` -> `read_colors()` (2-means Lab clustering + `a*` queen outlier + HUD icons) + saves labeled frame to `data/vision_real/`.
3. `planner.plan(board)` -> `shoot()`: `move_striker()` -> re-checks `active_side` (turn-timer guard) -> `start_capture(15000)` -> `adb.swipe` -> `wait_capture()`.
4. Solves missed-frame count `k in 0..5`, filters `launch_ok` (`best[0] < 0.25 and dang < 3 deg`), logs `data/emu_launches.jsonl`, updates `pull_fit` and `touch_offset`.
5. `gm.wait_settled()` + `wait_turn()` -> `compute_vision_reward()` + `_sim_check()` -> saves `data/emu_captures/<id>.json` and `data/shots.jsonl`.

### 10.3 Failure Conditions & Recovery Summary
- **No-motion swipe:** Ignored & retried without logging (`play.py:396-402`, `emu_play.py:669`).
- **ADB timeout:** Kills `adb` after `8.0 s` (`AdbTimeout`); retries slider once, **never retries shot swipe** (`android_bridge.py:34-43, 571-573`).
- **Turn timer expiration:** Handled in emulator (`emu_play.py:499-502`); **missing after slider adjustment in phone mode (`execute_shot_adb`)**.
- **Popups/Banners:** Handled by `is_board_obscured`, v2 `n_mid >= 2`, and emulator `>1 red` checks.
- **Bad early-bounce captures:** Excluded via `launch_ok` (`emu_play.py:690`).

---

## 11. Performance Findings

- **Real Gameplay Telemetry (`data/shots.jsonl`, `n = 1,083`):**
  - **2026-12-14 Phone (`n = 473`, v1 vision + old physics):** `29.6%` own-pot/queen-cover (`140/473`), `16.9%` fouls (`80/473`). `scrcpy` touch subset (`n = 16`): `12.5%` pots, `25.0%` fouls.
  - **2026-12-16+ Phone (`n = 235`, likely v2 vision + game physics + lookahead):** **`56.6%`** own-pot/queen-cover (`133/235`), `17.4%` fouls (`41/235`), `sim_match = 143/235` (`60.9%`), `7.2%` (`17/235`) coin-return/miscount jumps.
  - **2026-12-15 to 2026-12-16 Emulator (`n = 363`):** **`78.2%`** own-pot/queen-cover (`284/363`), **`86.0%`** any-piece pot (`312/363`), **`0.3%`** fouls (`1/363`), **`93.4%`** (`339/363`) exact total pot agreement from measured launches, **`14`** full board clears.
- **Emulator Execution Precision (`data/emu_launches.jsonl`, `372/379` `launch_ok`):** Median `|aim_err| = 0.111 deg` (mean `0.221 deg`), median `|p_meas - p_target| = 0.0099` (`pull_fit_rms = 0.0123`).
- **Phone Vision & Clips (`data/diagnosis.txt` on 429 shots; `data/trajectories.jsonl` `n = 741`):** Still-coin jitter `0.0001` median (`0.0004` p90), `22` count jumps `>= 3`, `31` coin-return errors. Clip extraction `545/741` `ok` (`73.5%`), `387` (`52.2%`) with measured striker launch.
- **Planner A/B Test (`data/ab_results/20261216-200846_v2_vs_v1.json`, `n = 1,645` games):** `v2` won `869` vs `v1` `776` (**52.8%**, 95% CI `[50.4%, 55.2%]`), pot rate `53.9%` vs `53.2%`, safety shots `38.7%` vs `0.0%`.
- **RL Benchmarks (`models/rl/state.json`, 240 eval boards):** Planner `79.48%` pots (`46.327` pts/turn) vs RLNet v2 `58.83%` (`16.95` pts/turn) vs Geo-only `56.99%` (`15.496` pts/turn) vs RLNet v1 `22.44%`.
- **Unmeasured / `UNKNOWN` Metrics:** Local ONNX inference latency (ms), RAM/CPU/GPU usage, `vision.onnx` & `vision_v2.onnx` precision/recall/mAP (`UNKNOWN` — absent from repo); planner runtime is only documented in `PROJECT_GUIDE.md:271, 836` (`0.4-1.7 s` base, `2.2-4.0 s` with lookahead, `~2 ms` per old-sim rollout).

---

## 12. Security Findings

1. **Secrets Handling (`data/settings.json`, `cloud_daytona.py:225`):** `data/settings.json` contains a plaintext `"daytona_api_key"` slot (currently empty `len=0`; no non-empty secrets found in any repo file). Storing credentials in runtime settings JSON risks accidental exposure; `DAYTONA_API_KEY` env var is preferred.
2. **Unsafe Deserialization (`pickle` & `torch.load`):**
   - `cloud_daytona.py:173, 404` and `cloud_vision.py:425, 427` deserialize cloud inputs/outputs/shards with `pickle.loads`.
   - `cloud.py:116`, `cloud_daytona.py:120`, and `cloud_vision.py:280, 289, 353, 522` call `torch.load(...)` **without `weights_only=True`** (arbitrary code execution risk on untrusted checkpoints).
3. **Subprocess & Root Execution:** `android_bridge.py:185, 205` builds concatenated shell strings for `adb shell`; `memory_bridge.py:63` runs `su -c '/data/local/tmp/frida-server -D'` (root required on emulator). No `shell=True` or `os.system` calls exist.
4. **Frida Memory Access & Anti-Cheat Risk:** `memory_agent.js` and `re/carrom_dump*.js` attach to `com.miniclip.carrom` (`re/carrom_dump*.js` compile native C scanners via `CModule`). They are strictly read-only on game state, but memory inspection violates online game ToS if used outside practice mode.
5. **Cloud Code Packaging (`cloud_daytona.py:186-191`):** Automatically uploads all `carrom_rl/*.py` files into Daytona sandboxes on every job; any hardcoded secret in `carrom_rl/` would be sent to cloud storage.

---

## 13. Verified Capabilities

- Autonomous physical-phone play via ADB + Windows `scrcpy` capture with automatic screen calibration (`phone_calib.py`), reaching `56.6%` own-pot rate in `2026-12-16+` logged shots.
- Autonomous LDPlayer play via read-only Frida memory extraction, skin-agnostic Lab color clustering, and online `pull_fit`/`touch_offset` calibration (`0.111 deg` aim median error, `0.0099` power error, `78.2%` own-pot / `86.0%` any-pot rate, `0.3%` fouls across `363` shots).
- Event-driven `GamePhysicsWorld` achieving `93.4%` (`339/363`) pot-count agreement against measured emulator launches.
- Hybrid `ShotPlanner` (priors + ShotNet + Halton + CEM + MC noise + v1/v2 lookahead) and cloud Daytona/Modal self-play + execution-noise AUC calibration pipelines.

---

## 14. Unverified Claims

- **"99.9% win rate":** Completely unsupported; zero supporting code, logs, or match records exist (and the bot only runs practice/pass-and-play matches).
- **Vision v1 (`vision.onnx`) training dataset & mAP:** External YOLO26n export; training code, dataset, and metrics are absent (`UNKNOWN`).
- **Vision v2 (`models/vision_v2.onnx`) 100k run & `evalreal` accuracy:** Shards, logs, and validation scores live on Modal Volume `carrom-vision-data` and are absent (`UNKNOWN`).
- **Exact 1:1 binary match of `GamePhysicsWorld`:** APK, `.so`, Ghidra exports, and `data/emu_captures/` are absent locally, so `FUN_*` equivalence and per-frame (`~5e-5`) error cannot be independently re-verified.

---

## 15. Known Limitations

1. **Practice-Mode & Windows Lock-In:** Fast `scrcpy` capture (`PrintWindow`) is Windows-only (`android_bridge.py:298`), `play.bat` hardcodes a single Windows user path, and emulator mode requires a rooted emulator + practice HUD layout.
2. **No Perspective / Distortion Correction:** Vision v1 and v2 assume unrotated orthographic board crops.
3. **Pure-Python Physics Speed Limit:** Pure-Python `GamePhysicsWorld` loops inside `ProcessPoolExecutor` constrain search depth under the live turn timer (`~2-4 s`).
4. **Phone Vision & Execution Noise Gap:** Phone mode suffers `17.4%` fouls, ADB timing jitter, and `7.2%` coin-return vision errors vs `0.3%` fouls on emulator.
5. **Tan-Wood Auto-Calibration Assumption:** `phone_calib.py:81` fails on custom non-tan/dark table skins.

---

## 16. Missing or Incomplete Components

- **Broken Unit Test:** `tests/test_core.py:113-114` fails on `lookahead_kwargs` because `planner.py:74` added `"strategy"`.
- **Unwired Experimental RL Stack:** `rl_env.py`, `rl_policy.py`, `rl_shots.py`, `rl_train.py` (`58.83%` eval pot rate) are never called by `play.py`, `emu_play.py`, `planner.py`, or `learner.py`.
- **Disabled Domain Randomization under `GamePhysicsWorld`:** `selfplay.py:95` randomizes `BoardConfig` parameters ignored by `GamePhysicsWorld`.
- **Phone/V2 Feature Gaps:** `play.py:296` hardcodes `vision.onnx` in `trajectory_worker`; `vision2.py` lacks slider-knob fallback for missed strikers; `execute_shot_adb` lacks post-slider turn-timer verification; `"standard"` phone table physics & striker foul hole radius remain unverified (`PROJECT_GUIDE.md:766-768`).
- **Missing Packaging & Assets:** No `requirements.txt`/`pyproject.toml`; `data/vision2/`, `data/game_assets/`, `data/vision_real/`, `data/emu_captures/` missing from repo.

---

## 17. Recommended Improvements

1. **Security & Reproducibility:** Replace `pickle` IPC (`cloud_daytona.py`, `cloud_vision.py`) with JSON + `.npz`/safetensors; add `weights_only=True` to all `torch.load` calls (`cloud.py:116`, `cloud_daytona.py:120`, `cloud_vision.py`); create `requirements.txt`; fix `play.bat` to use `py -3.10` / PATH; move `daytona_api_key` strictly to env vars.
2. **Correctness & Reliability:** Fix `tests/test_core.py:114` and add tests for `game_physics.py`, `vision2.py`, `v2_model.py`, and `phone_calib.py`; update `play.py:296` (`trajectory_worker`) to support `VisionV2Detector`; add slider-knob fallback to `vision2.py`; add turn-timer active-player re-check in `execute_shot_adb`; make `sample_randomized_config` perturb `GamePhysicsWorld` constants (`table_friction`, `POCKET_PULL`, `POWER_SCALE`) during self-play.
3. **Architecture & Performance:** Accelerate `GamePhysicsWorld._run` in C/Cython or Numba/JAX for 10–50x search throughput; replace `phone_calib.py` HSV heuristics with Vision v2's pocket heatmap detector for skin-agnostic board detection; deduplicate shared geometry constants (`GS`, `BASELINE_Y`, `COIN_R`, `STRIKER_R`, `_RACK_A/B`) into `carrom_rl/config.py`; and either integrate `RLPolicy` into `ShotPlanner` or archive unused `rl_*` modules.
