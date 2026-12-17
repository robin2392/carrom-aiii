# Windows 11 Setup & Operations Guide (`carrom-ai-agent`)

This guide explains how to configure, validate, and run the Carrom AI project on **Windows 11** using an isolated `.venv` virtual environment.

---

## 1. Prerequisites

### Required Software
- **OS:** Windows 11 (64-bit)
- **Python 3.12.x (64-bit)** — verified on **Python 3.12.10**
  - **Important:** Do **not** use Python 3.15+ (even if `py` defaults to 3.15 on your machine). `torch==2.5.1`, `onnxruntime`, `modal`, and prebuilt scientific wheels require Python `3.10–3.12`.
- **Android Platform Tools (`adb.exe`)** — available via standalone Platform Tools or bundled with `scrcpy`.
- **`scrcpy` (recommended for Phone Mode)** — e.g. `scrcpy 5.0.1` via WinGet or GitHub release on `PATH` (or extracted under `%USERPROFILE%\Downloads\scrcpy*`).
  - *Note:* `scrcpy 5.0.1` works for fast screen capture (`play.py`). The experimental `touch_backend = "scrcpy"` mode (`carrom_rl/scrcpy_control.py`) searches `%USERPROFILE%\Downloads` specifically for `scrcpy-server` v3.x and is disabled by default (standard `adb` swipes are used instead).

### Additional Prerequisites for LDPlayer Emulator Mode
- **LDPlayer** installed with **ADB debugging enabled** and **Root permission enabled**.
- **`frida-server` (ARM64/x86_64 matching emulator ABI, version `17.31.1`)** pushed to `/data/local/tmp/frida-server` on the emulator (`chmod 755`).
- Carrom Pool (`com.miniclip.carrom`) running in **Practice / Pass-and-Play** mode.

---

## 2. First-Time Setup

Run the PowerShell setup script from the project root (`D:\Development\carrom-ai-agent`):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

What `setup.ps1` does automatically:
1. Locates Python 3.12 (explicitly avoiding Python 3.15+).
2. Creates an isolated `.venv` in `D:\Development\carrom-ai-agent\.venv`.
3. Upgrades `pip` inside `.venv`.
4. Installs verified local dependencies from `requirements.txt` (CPU PyTorch wheels—no 2.5 GB CUDA download needed).
5. Verifies critical imports (`numpy`, `scipy`, `cv2`, `onnxruntime`, `torch`, `torchvision`, `frida`, and `carrom_rl` modules).
6. Checks `adb` and `scrcpy` availability on `PATH`.
7. Verifies model files (`vision.onnx`, `models\vision_v2.onnx`, `models\shotnet.npz`, `models\shotnet.pt`, `models\physics.json`) and lists any missing optional components.

By default, **cloud dependencies (`daytona`, `modal`, `onnx`) are NOT installed**.

---

## 3. Dependency Groups & Optional Installations

All local runtime packages are pinned in `requirements.txt`. Optional groups can be added via `setup.ps1` switches or `pip` inside `.venv`:

| Group | Packages | Purpose | Install Command (Optional) |
|---|---|---|---|
| **Core Phone Mode** | `numpy==2.2.6`, `scipy==1.15.3`, `opencv-python==4.10.0.84`, `onnxruntime==1.23.2` | Vision inference, physics sim, Monte-Carlo planner, ADB/scrcpy control | Included in `requirements.txt` |
| **Local PyTorch / RL** | `torch==2.5.1+cpu`, `torchvision==0.20.1+cpu` | ShotNet training, `VisionV2` model definition, `RLNet v2`, unit tests | Included in `requirements.txt` |
| **Emulator / Frida Mode** | `frida==17.31.1` | LDPlayer memory reading (`carrom_rl/memory_bridge.py`) | Included in `requirements.txt` |
| **Vision Training (ONNX export)** | `onnx==1.23.2` (+ `modal==1.3.0`) | Exporting trained `VisionV2` checkpoints & running remote Modal L4 training | `.\setup.ps1 -WithVisionTrain` |
| **Modal Cloud Training** | `modal==1.3.0` | Cloud backend for `cloud.py`, `cloud_vision.py`, `cloud_video.py` | `.\setup.ps1 -WithModal` |
| **Daytona Cloud Learning** | `daytona==2.12.0` | Default cloud backend for `learner.py`, `ab_planner.py`, `rl_train.py` | `.\setup.ps1 -WithDaytona` |
| **Test Runner** | `pytest>=8.0.0,<10.0.0` | Optional pytest runner (`tests/test_core.py` also runs directly with python) | `.\setup.ps1 -WithTests` |

To install all optional packages at once:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -AllOptional
```

To recreate `.venv` cleanly from scratch:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -ForceRecreate
```

---

## 4. Launching Phone Mode

1. Enable **USB Debugging** on your Android phone and connect via USB (`adb devices` must show `<serial> device`).
2. Open **Carrom Pool** in Practice / Pass-and-Play mode.
3. Run a safe dry-run check first (detects board & plans one shot without swiping; saves overlay to `data/last_shot.png`):

```powershell
.\play.bat --phone --check
```

4. Launch live phone play:

```powershell
.\play.bat --phone --no-learn
```

*(Note: `--no-learn` disables cloud background training; `data/settings.json` also currently sets `"play_only": true`.)*

---

## 5. How Emulator Mode Differs from Phone Mode

| Aspect | Phone Mode (`--phone`) | Emulator Mode (`--emulator`) |
|---|---|---|
| **Target** | Physical Android phone over USB | Rooted LDPlayer Android emulator |
| **Root Required** | No | Yes (`su -c '/data/local/tmp/frida-server -D'`) |
| **Board Detection** | ONNX Vision (`models/vision_v2.onnx` or `vision.onnx`) | Read-only Frida RAM inspection (`TableLogic`) + 1 ADB screenshot/turn for coin colors |
| **Screen Mirror** | `scrcpy` window capture (GDI `PrintWindow`) + `adb screencap` fallback | `adb screencap` once per turn only |
| **Calibration Config** | `configs/android_calibration.json` / `configs/phone_calibration.json` | `configs/emulator.json` (auto-learns slider scale, `pull_fit`, `touch_offset`) |

Launch emulator mode (ensure LDPlayer is running with ADB + root + `frida-server` available and a practice match open):

```powershell
.\play.bat --emulator --no-learn
```

If `data/settings.json` has `"device_mode": "emulator"`, double-clicking `play.bat` or running `.\play.bat` defaults to emulator mode; currently `data/settings.json` has `"device_mode": "phone"`.

---

## 6. Configuring Optional Cloud Services

### Daytona (`cloud_daytona.py` — Default Cloud Backend)
1. Install Daytona SDK: `.\setup.ps1 -WithDaytona`
2. Set your API key via environment variable (recommended over storing plaintext secrets in `data/settings.json`):

```powershell
$env:DAYTONA_API_KEY = "your-daytona-api-key"
```

3. Set `"play_only": false` in `data/settings.json` (or omit `--no-learn`) to enable background cycles.

### Modal (`cloud.py`, `cloud_vision.py`, `cloud_video.py`)
1. Install Modal SDK: `.\setup.ps1 -WithModal -WithVisionTrain`
2. Authenticate once using the `.venv` CLI:

```powershell
.\.venv\Scripts\python.exe -m modal token new
```

3. Set `"cloud_backend": "modal"` in `data/settings.json` if using Modal for `learner.py`.

---

## 7. Common Installation Errors & Fixes

| Error | Cause | Fix |
|---|---|---|
| `setup.ps1` picks Python 3.15 or fails on `torch`/`onnxruntime` | Default `py` launcher points to Python 3.15 | Ensure Python 3.12 (`py -3.12`) is installed; `setup.ps1` explicitly selects `-3.12`. |
| `play.bat` says `.venv\Scripts\python.exe` not found | Virtual environment not yet created | Run `powershell -ExecutionPolicy Bypass -File .\setup.ps1`. |
| `pip` tries to download 2.5 GB CUDA PyTorch | Installing `torch` from PyPI without CPU index | Always install via `requirements.txt` (includes `--extra-index-url https://download.pytorch.org/whl/cpu`). |
| `No authorized Android device found` | USB debugging off or unauthorized prompt | Accept RSA fingerprint on phone; verify with `adb devices`. |
| `could not start frida-server` | Emulator root off or `/data/local/tmp/frida-server` missing | Enable root in LDPlayer settings and push `frida-server` v17.31.1 matching emulator ABI. |
| `scrcpy: FAILED to start` / slow capture | `scrcpy` window minimized or not found | Keep the `scrcpy` window visible (not minimized) on desktop and on `PATH`. |
| `ExecutionPolicy` blocks `setup.ps1` | Windows default Restricted policy | Run with `-ExecutionPolicy Bypass` as shown in Section 2. |

---

## 8. Troubleshooting & Safe Verification Commands

Run all checks from `D:\Development\carrom-ai-agent`:

```powershell
# 1. Verify .venv Python version and installed packages
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip list

# 2. Verify critical imports without touching any device
.\.venv\Scripts\python.exe -c "import numpy, scipy, cv2, onnxruntime, torch, torchvision, frida; print('Imports OK:', numpy.__version__, scipy.__version__, cv2.__version__, onnxruntime.__version__, torch.__version__, frida.__version__)"

# 3. Verify play.bat launcher help and argument passthrough
.\play.bat --help

# 4. Verify ADB & scrcpy tools
adb version
adb devices
scrcpy --version

# 5. Read-only physics & diagnostic reports on existing recorded data
.\.venv\Scripts\python.exe diagnose.py
.\.venv\Scripts\python.exe compare_physics.py
```
