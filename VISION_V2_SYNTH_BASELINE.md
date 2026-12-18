# Vision v2 Synthetic Data Generation — Phase 1 Baseline Report

**Status:** Written prior to modifying any generator or detector source files.  
**Scope:** Inspection of `carrom_rl/v2_data.py`, `carrom_rl/vision2.py`, `carrom_rl/v2_build.py`, `carrom_rl/synth.py`, `carrom_rl/v2_model.py`, `carrom_rl/cloud_vision.py`, workspace asset directories, local datasets, and saved `1272x2772` real gameplay captures.

---

## 1. Real Game Assets & Workspace Asset Availability

From inspecting `carrom_rl/synth.py`, the synthetic renderer looks for unpacked Carrom Pool sprite PNGs (`-mcHD.png` / `-mcXHD.png`) across `ASSET_DIRS` (`CARROM_ASSETS`, `data/vision2/assets`, `data/game_assets/apk/assets/unpack`, `data/game_assets/raw/carrom_dump/files/Contents/Caches`):

- **Board tables (`tables()`):** Sprites matching `Table_<name>` for 23 `SQUARE_TABLES`.
- **Team pucks (`puck_skins()`):** Sprites matching `Puck_.+_Base`.
- **Queen (`queen_skins()`):** Sprites matching `Puck_Base_Red` / `Puck_Queen_Base` (fallback skin list returns those two string names when no files are found, without sprite PNGs).
- **Strikers (`striker_skins()`):** Sprites matching `Striker_\\d+_Base`.
- **Shared overlays:** `Puck_Shadow` and `Puck_Shines` loaded via `synth.load_sprite()`.

### Observed Local Blocker (Do Not Assume Assets Exist)

Direct workspace inspection confirmed that **no extracted Carrom Pool sprite assets or Modal synthetic shards exist in the local workspace**:

- `data/game_assets/` — **does not exist**.
- `data/vision2/` (`assets/`, `layouts.json`) — **does not exist**.
- `data/vision_real/` — **does not exist**.
- `data/emu_captures/` — **does not exist**.
- `CARROM_ASSETS` environment variable — **unset (`None`)**.
- `synth.tables()`, `synth.puck_skins()`, and `synth.striker_skins()` all return `0` assets locally; zero `.png` sprite assets were found anywhere under `D:\Development\carrom-ai-agent`.
- What *does* exist locally for ground-truth validation: `models/vision_v2.onnx`, `configs/android_calibration.json`, `configs/phone_calibration.json`, `data/shots.jsonl` (`1,141` shot records), `data/emu_probe.json`, `data/last_shot.png`, `data/phone_frames/shots/*.jpg`, and `data/runs/*/*.png`.

---

## 2. How the 100K Dataset Was Generated

`carrom_rl/cloud_vision.py` implements the Modal app `carrom-vision` using `GEN_SHARD = 1000`, `TRAIN_GPU = "L4"`, and default dataset counts `--train 100_000 --val 2_000`:

1. `carrom_rl/v2_build.py` (`build_assets()` / `build_layouts()`) stages assets into `data/vision2/assets/` and extracts board state layouts from `data/shots.jsonl` and `data/emu_captures/*.json` into `data/vision2/layouts.json`.
2. Modal mounts `data/vision2/assets`, `data/vision2/layouts.json`, and `data/vision_real` and runs `v2_data.gen_encoded()` in parallel CPU shards (`100` training shards + `2` validation shards of `1,000` samples each) persisted on Modal Volume `"carrom-vision-data"` as `train_XXXX.pkl` / `val_XXXX.pkl` (JPEG-95 `512x512` board crops, PNG `48x96` paired HUD icons, and `float32` `pieces`/`pockets` arrays).
3. `cloud_vision.py` (`ShardData`, `_augment`) applies additional training-time flips, `rot90`, and color jitter before training `VisionV2` (`carrom_rl/v2_model.py`).

None of the Modal `.pkl` shards are stored locally. Note also that `v2_build.build_layouts()` reads `data/shots.jsonl` (`1,141` local records) and `data/emu_captures/*.json` (not present locally, so only `shots.jsonl` layouts would currently populate `layouts.json`).

---

## 3. Asset Source per Component (Board, Coins, Striker, Pockets, HUD Icons)

| Component | Source in Existing Generator (`synth.py` / `v2_data.py`) | Notes |
|---|---|---|
| **Board background** | Real `Table_*` sprite (`synth.render()`) | Swapped / hue-shifted (`VAL_TABLES` holdout split). |
| **Coins & Queen** | Real `Puck_*_Base`, `Puck_Base_Red` / `Puck_Queen_Base` + `Puck_Shadow` + `Puck_Shines` | Sprites undergo hue/sat shifts and drop shadows. |
| **Striker** | Real `Striker_*_Base` + `Puck_Shadow` + radial yellow-orange glow (`draw_glow`) | Active glow rings rendered procedurally. |
| **Pockets** | **Procedural** (`synth.draw_pocket()` using `_POCKET_PROFILE`, 41 radial greyscale steps) | Not loaded from image files. |
| **HUD Icons (`icons[0]`, `icons[1]`)** | Real team coin sprite + `Puck_Shadow` + `Puck_Shines` composited by `v2_data._icon()` onto synthetic radial/solid HUD backdrop | Not cropped from real screenshots; simulated at `4x` (`192x192`) then resized to `48x48`. |

---

## 4. Current Dimensions, Crop Coordinates, and Image Transformations

- **Board crop (`v2_data.py`):**
  - Network input: `INPUT = 512`, `CROP_UNITS = 80.0` (cushions at `±37.0`, pocket centers at `±33.1`, striker baseline at `BASELINE_Y = 25.35`, `BASELINE_HALF = 19.9`).
  - Scale sampling in `make_sample()`: `S = rng.uniform(8.0, 15.0)` px/unit.
  - Camera crop jitter: `span = CROP_UNITS * rng.uniform(0.93, 1.07)`, `shift = rng.uniform(-2.5, 2.5, 2)`.
  - Overlays & transforms: `_aim_overlay` (dotted aim line, `p=0.25`), `_banner` (dark pill bar, `p=0.15`), `_background` (blurred backdrop outside board, wood/hue tint `t_hue/t_sat` with `p=0.3`), `_degrade` (Gaussian blur `p=0.4` `sigma=0.3..1.3`, JPEG `p=0.7` `q=30..95`), `_colour` (gain/brightness/gamma/sat/noise), `50%` board `rot90`.
  - **Gap observed vs real phone (`ZA223GP8SK_1272x2772`):** Real phone shots consistently yield pocket-derived scale **`S = 16.26–16.37 px/unit`**, above the `[8.0, 15.0]` training ceiling.
- **HUD icon crop & coordinates (`v2_data.py` & `vision2.py`):**
  - Model input: `ICON = 48`, `ICON_SPAN_W = 0.09` of screen width (`114 px` on `1272x2772`).
  - Crucially, `v2_model.IconNet` applies `h[:, :, 1:-1, 1:-1]` after three `stride=2` downsamples (`6x6 -> 4x4`), meaning only pixels roughly inside the central `[8..40]` band of the `48x48` crop contribute to the coin embedding.
  - Training `_icon()` renders at `4x` (`192x192`), places coin diameter `uniform(20, 34) * 4`, applies small center jitter `uniform(-4, 4) * 4` (`±4 px` in `48x48` units), and adds a single digit at `x in {-60, n-30}` with `p = 0.3`. It lacks username text strips above/inside the top border, realistic score numerals next to the coin, darker avatar-frame edges, and chat-emoji popup occlusions observed on real frames (e.g. `20261218-001554.jpg`).
  - Inference `vision2.py` hardcodes `HUD_LEFT = (118.5 / 1080, 361.5 / 2400)` and `HUD_RIGHT = (959.5 / 1080, 358.5 / 2400)`.
  - **Measured real phone mismatch (`1272x2772`):** Measured actual HUD coin centers on six real frames are **`x ≈ 139.5, y ≈ 460–463` (left)** and **`x ≈ 1131, y ≈ 459–462` (right)**. Naive `(HUD_LEFT, HUD_RIGHT) * (1272, 2772)` lands at `(139.6, 417.5)` and `(1130.1, 414.1)` — **`43–46 px` too high** (`~18 px` shift inside the `48x48` crop), clipping the coin against the bottom edge (`IconNet` `1:-1` boundary) and pulling in username text and tooltips.
  - **Measured impact on baseline `models/vision_v2.onnx` team probabilities (`p_ours`):**
    - `shot_0001_pre.png`: default crop `p_ours = [0.72, 0.224, 0.867, 0.224, 0.207, 0.241]`; centered HUD `(139.5, 461)` / `(1131, 460)` gave `[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, ...]`.
    - `20261218-001446.jpg`: default crop `p_ours = [0.753, 0.254, 0.833, 0.816, 0.238, 0.268]`; centered HUD gave `[0.995, 0.997, 0.009, 0.999, 0.002, 0.01, ...]`.

---

## 5. Coverage of Rail-Pinned Coins, Coin Glare, and Occluded HUD Icons

- **Rail-pinned and touching coins (`random_layout()`):**
  - Currently splits layouts into `45%` `real_layouts()` (`layouts.json`), `10%` jittered rack, and `45%` procedural.
  - Within procedural pieces, `30%` use cushions/pockets (`50%` cushion `off = CUSHION - PUCK_R - uniform(0.01, 1.5)` — spread up to `1.5` game units from the rail — and `50%` pocket mouths `d = uniform(2.7, 7.0)`). There is no dedicated rail-pinned configuration concentrating pieces strictly within `0.005–0.25` units of the top, left, and right cushions, nor dedicated corner/cushion cluster presets or nearly-touching pairs.
- **Diagonal coin glare (`make_sample()`):**
  - **Absent** in the current generator. Only the static radial `Puck_Shines` sprite overlay is applied (`synth.render`).
  - On `20261218-001530.jpg`, two plain black coins carry the game's animated diagonal white specular glint band across ~35% of the coin face. Baseline `VisionV2Detector` (even with centered HUD!) scored those two black coins at `p_ours = 0.237` and `0.234`, misclassifying them as opponent pieces (`p1=8, p0=1` instead of true `p1=6, p0=3`).
- **HUD emoji/text occlusion (`_icon()`):**
  - **Largely absent**: only `30%` chance of a single oversized digit at the far horizontal edge and `±4 px` center jitter. Does not synthesize chat speech-bubble emoji occlusions (seen in `20261218-001554.jpg`, which collapses team prediction to `p0=7, p1=0`), username strings peeking into the top edge, or off-center aspect-ratio vertical shifts.
