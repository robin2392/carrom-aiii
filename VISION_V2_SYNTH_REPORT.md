# Carrom AI Vision v2 — Local Synthetic Data & HUD Realism Report (Phase 4)

**Scope:** Local-only upgrades and validation of Vision v2 HUD cropping, scale variation, coin glare, board lighting/wood tint, and rail-pinned/touching layouts. Zero Modal GPU jobs were triggered, no physics/planner/execution/emulator code was altered, and no existing 100K dataset was overwritten (no local 100K dataset or APK sprite dump exists in this workspace).

---

## 1. Files Changed / Added

| File | Role | Summary of Changes |
|---|---|---|
| [`carrom_rl/vision2.py`](file:///D:/Development/carrom-ai-agent/carrom_rl/vision2.py) | Inference detector & HUD locator | Added [`resolve_hud_positions()`](file:///D:/Development/carrom-ai-agent/carrom_rl/vision2.py#L34) and `hud_mode` (`"auto"` vs `"legacy"`) on [`VisionV2Detector`](file:///D:/Development/carrom-ai-agent/carrom_rl/vision2.py#L130) to handle aspect-ratio / safe-area vertical shifts (`1272x2772` vs `1080x2400` vs `900x1600`) and record `"hud_mode"` in `last_diag`. |
| [`carrom_rl/synth.py`](file:///D:/Development/carrom-ai-agent/carrom_rl/synth.py) | Sprite & table renderer | Added optional `val: float = 1.0` and `warmth: float = 0.0` parameters to [`hue_shift()`](file:///D:/Development/carrom-ai-agent/carrom_rl/synth.py#L141) and `table_val` / `table_warmth` fields to [`Scene`](file:///D:/Development/carrom-ai-agent/carrom_rl/synth.py#L194) so table wood luminance/warmth vary independently of coins/strikers. |
| [`carrom_rl/v2_data.py`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py) | Synthetic dataset generator | Added [`SynthConfig`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L43), [`LEGACY_CONFIG`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L80), [`ENHANCED_CONFIG`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L101), [`_place_rail_pinned_layout()`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L189), [`_place_touching_cluster_layout()`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L222), [`_draw_hud_partial_occlusion()`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L432), [`_apply_coin_glare()`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L529), [`_apply_board_vignette()`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L574), and `config` args on [`random_layout()`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L246), [`_icon()`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L472), [`make_sample()`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L590), and [`gen_encoded()`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py#L735). |
| [`tests/test_v2_data.py`](file:///D:/Development/carrom-ai-agent/tests/test_v2_data.py) | Unit & pipeline test suite | Added 5 targeted unit tests covering real-frame HUD positioning, rail-pinned/touching geometry constraints, coin glare localization, `[8, 18]` scale sampling, and `VisionV2` target/forward/loss compatibility. |
| [`VISION_V2_SYNTH_BASELINE.md`](file:///D:/Development/carrom-ai-agent/VISION_V2_SYNTH_BASELINE.md) | Phase 1 inspection baseline | Documented baseline asset search, 100K Modal pipeline, HUD coordinates, and missing real assets prior to editing code. |

---

## 2. Exact Changes Made (A–D + Inference HUD Alignment)

### A. Expanded Coin Scale Range (`scale_range: (8.0, 18.0)`)
- Expanded `S` sampling in `v2_data.make_sample()` from `(8.0, 15.0)` to configurable `cfg.scale_range = (8.0, 18.0)` (`LEGACY_CONFIG` keeps `(8.0, 15.0)`).
- Directly covers our observed real-phone `ZA223GP8SK_1272x2772` scale of `16.26–16.37 px/unit` (measured via `VisionV2Detector` pocket geometry) while maintaining `crop_board` proportions (`span * S -> 512x512` via `INTER_AREA`). Records sampled `"scale"` in `smp["meta"]`.

### B. Aspect-Ratio-Aware HUD Cropping & Synthetic HUD Realism
1. **Inference HUD Locator (`vision2.resolve_hud_positions`):**
   - Replaces hardcoded `y` fractions when `hud_mode="auto"` (`VisionV2Detector` default; `hud_mode="legacy"` preserves original behavior).
   - Uses screen width fractions (`HUD_LEFT[0]`, `HUD_RIGHT[0]`), anchors a vertical band below the avatar strip and above `board_top` adjusted for compact (`H/W < 1.9`, e.g., `900x1600`) vs tall (`1080x2400`, `1272x2772`) screens, and refines against circular HUD edges (~`1.60 ms/frame` across 129 saved frames), mirroring `y` horizontally so an emoji or tooltip occluding one side borrows the clean side's vertical alignment.
2. **Synthetic HUD Crops (`v2_data._icon`):**
   - Retains real coin sprites (`load_sprite(skin)`, `Puck_Shadow`, `Puck_Shines`) when present in `ASSET_DIRS`.
   - Expands base center jitter from `4.0 px` to `6.0 px` (`48x48` scale) and adds vertical aspect-shift bias (`hud_aspect_shift_y = (-7.0, 9.0)` with prob `0.55`).
   - Adds top avatar border bar + outlined username snippet (`hud_username_prob = 0.55`), left/right outlined score numerals (`hud_score_clutter_prob = 0.65`), and partial chat speech-bubble emoji or dark UI tooltip pill occlusion (`hud_emoji_occlusion_prob = 0.25`) constrained via boundary offset so the majority of the coin face remains visible.

### C. Diagonal Coin Glare & Board / Wood-Tint Variations
- **Coin Specular Glare (`_apply_coin_glare`):** With probability `glare_prob = 0.45`, selects a fraction `glare_piece_frac = (0.15, 0.55)` of board coins (biased `75%` toward highlighting a single team's playable pieces, matching the animated turn-glint behavior seen in `20261218-001530.jpg`) and composites a feathered white diagonal sweep band (`glare_band_half_w = (0.16, 0.38) * r_px`, `glare_opacity = (0.55, 0.92)`) strictly masked to each coin's circular face `(0.95 * r_px)`.
- **Wood & Table Variations (`make_sample` + `synth.hue_shift`):** Raises board tint frequency (`wood_tint_prob: 0.30 -> 0.55`, with `65%` sampling subtle natural `[-15, 15]` hue shifts), adds `wood_val_prob = 0.60` (`0.82..1.16`), `wood_warmth_prob = 0.50` (`-0.14..0.14`), and off-center ambient lighting vignette (`board_vignette_prob = 0.35`).

### D. Rail-Pinned / Touching Layouts & `v2_build.py` Verification
- **Dedicated Rail-Pinned Mode (`_place_rail_pinned_layout`, `rail_pinned_prob = 0.20`):** Places `2–6` coins strictly within `0.006–0.22` units of the cushions (weighted `40%` top, `25%` left, `25%` right, `10%` bottom), `1–3` pocket-lip pieces (`2.68–4.9` units from pocket centers), and rail-adjacent touching neighbors using `min_gap = 0.005` inside `_free()`.
- **Dedicated Touching Clusters (`_place_touching_cluster_layout`, `touching_cluster_prob = 0.15`):** Builds compact touching chains/pairs (`2*PUCK_R + 0.006..0.12`) often anchored near cushions (`55%`).
- **`v2_build.build_layouts()` Audit (Verified Locally):**
  - Actually reads `data/shots.jsonl` (`1,170` lines -> extracted **`2,339` pre/post layouts**, `1,261` with queen, `0` queen-in-`b` duplicates, `max |coord| = 37.0`) and globs `data/emu_captures/*.json` (`0` files locally).
  - Note: `data/vision2/layouts.json` is currently **False** (not yet materialized on disk). Only `data/shots.jsonl` real gameplay captures exist locally; `emu_captures` contributed `0` layouts here.

---

## 3. Existing Real Assets vs Local Blocker

- **Present locally & used for validation:**
  - `models/vision_v2.onnx` (verified inference on `1272x2772` frames).
  - `129` real phone gameplay captures (`data/phone_frames/shots/*.jpg`, `data/runs/*/*_pre.png`, `data/last_shot.png`).
  - `data/shots.jsonl` (`1,170` shots -> `2,339` layouts extracted cleanly by `v2_build.build_layouts()`).
  - `configs/android_calibration.json` & `configs/phone_calibration.json`.
- **Missing locally (Critical Blocker for real-asset local rendering & Modal training):**
  - `data/game_assets/`, `data/vision2/assets/`, `data/vision2/layouts.json`, `data/vision_real/`, `data/emu_captures/`, and `CARROM_ASSETS` **do not exist** on disk in this workspace.
  - Because no `-mcHD.png` / `-mcXHD.png` Carrom Pool sprites exist locally, full real-sprite synthetic image generation (`500–1,000` real-asset samples via `v2_data.make_sample`) **cannot run against real game artwork locally**. End-to-end pixel/label/PyTorch validation below therefore explicitly tested geometry/HUD on **real captures/layouts** AND full pipeline pixel rendering (`600` samples) against an **ephemeral in-memory temporary sprite fixture** inside `tests/test_v2_data.py` (`tempfile.TemporaryDirectory()`).

---

## 4. New `SynthConfig` Parameters & Defaults (`ENHANCED_CONFIG` vs `LEGACY_CONFIG`)

| Parameter | `LEGACY_CONFIG` | `ENHANCED_CONFIG` | Meaning |
|---|---|---|---|
| `scale_range` | `(8.0, 15.0)` | `(8.0, 18.0)` | `px/unit` camera scale range |
| `hud_jitter_px` | `4.0` | `6.0` | HUD crop XY offset jitter (`48x48` scale) |
| `hud_aspect_shift_prob` / `y` | `0.0` / `(0, 0)` | `0.55` / `(-7.0, 9.0)` | Aspect-ratio vertical crop offset (`48x48` px) |
| `hud_username_prob` | `0.0` | `0.55` | Avatar frame bar + username edge text |
| `hud_score_clutter_prob` | `0.0` | `0.65` | Outlined score digit beside coin (`hud_edge_digit_prob=0.30` fallback in legacy) |
| `hud_emoji_occlusion_prob` | `0.0` | `0.25` | Partial chat emoji bubble / dark tooltip occlusion |
| `glare_prob` / `piece_frac` | `0.0` / `(0, 0)` | `0.45` / `(0.15, 0.55)` | Animated diagonal white coin glare sweep |
| `glare_band_half_w` / `opacity` | — | `(0.16, 0.38)` / `(0.55, 0.92)` | Sweep half-width (`* r_px`) and specular alpha |
| `wood_tint_prob` / `hue_mild_prob` | `0.30` / `0.0` | `0.55` / `0.65` | Table hue/sat tint & natural wood shift share |
| `wood_val_prob` / `range` | `0.0` / — | `0.60` / `(0.82, 1.16)` | Table luminance scaling |
| `wood_warmth_prob` / `range` | `0.0` / — | `0.50` / `(-0.14, 0.14)` | Table warm amber vs cool ash balance |
| `board_vignette_prob` | `0.0` | `0.35` | Off-center radial illumination falloff |
| `real_layout_prob` / `rack` | `0.45` / `0.10` | `0.40` / `0.10` | Real `layouts.json` & opening rack mix |
| `rail_pinned_prob` / `touching_cluster_prob` | `0.0` / `0.0` | `0.20` / `0.15` | Dedicated rail-pinned & touching cluster modes |

---

## 5. Validation Results (Observed Tool Outputs)

1. **Real-Frame HUD Locator Benchmark (`129` `1272x2772` screenshots):**
   - Runtime: **`1.60 ms/frame`** (`206.5 ms` total across 129 frames).
   - Accuracy: **`129 / 129` (`0` outliers outside `[454, 468]` px)** (`min=458.6`, `median=460.4`, `max=467.0`), fixing the legacy `~43–46 px` (`y~417`) miss.
   - `VisionV2Detector` team confidence (`p_ours`) on clean/tooltip real frames improved cleanly (e.g. `20261218-001446.jpg`: legacy `[0.804, 0.831, 0.299, 0.222, ...]` -> auto **`[0.998, 0.999, 0.011, 0.006, ...]`**; `shot_0001_pre.png`: legacy `[0.72, 0.224, ...]` -> auto **`[1.0, 0.0, ...]`**). Note: `20261218-001530.jpg` still flips the 2 white-glared black coins (`p_ours = 0.249, 0.276`) under the *existing* weights, confirming why training data must include glare sweeps.
2. **600-Sample Layout Comparison (`LEGACY_CONFIG` vs `ENHANCED_CONFIG`, zero fake sprites):**
   - `LEGACY_CONFIG` (`8,822` coins): `rail_pinned = 80` (`0.91%`), `touching_pairs = 2,339`, `near_pocket = 160` (`1.81%`).
   - `ENHANCED_CONFIG` (`8,527` coins): **`rail_pinned = 514` (`6.03%`, 6.4x increase)**, **`touching_pairs = 3,054` (+30.6%)**, **`near_pocket = 391` (`4.59%`, 2.4x increase)**.
   - All `600` (`300 + 300`) tested layouts satisfied cushion bounds (`<= CUSHION - R`), pocket clearance (`>= 2.6`), and non-overlap (`_free`).
3. **600-Sample Pixel & Model Compatibility Run (`gen_encoded` + `v2_model.build_targets` on ephemeral placeholder fixture):**
   - Generated `600` JPEG/PNG-encoded samples in `112.3s` (`187.2 ms/sample`).
   - Scales: `min = 8.01`, `median = 12.86`, `max = 17.98`; **`155 / 600` above legacy ceiling `15.0`**; **`46 / 600` inside `[16.0, 17.0]`**.
   - **Zero** broken images (`broken_images = 0`), **zero** invalid/non-finite labels (`bad_labels = 0` across `9,349` pieces), and `VisionV2(pretrained=False)` + `loss_fn()` executed cleanly on batched decoded tensors (`heat: (4,4,128,128)`, `off: (4,2,128,128)`, `team: (4,1,128,128)`).
4. **Unit Test Suites:**
   - [`tests/test_v2_data.py`](file:///D:/Development/carrom-ai-agent/tests/test_v2_data.py): **`5 / 5` passed** (`test_coin_glare_is_localized_and_bounded`, `test_hud_aspect_ratio_and_real_frames`, `test_pipeline_scales_hud_and_model_compatibility`, `test_rail_pinned_and_touching_layouts_vs_legacy`, `test_synth_hue_shift_val_and_warmth`).
   - [`tests/test_core.py`](file:///D:/Development/carrom-ai-agent/tests/test_core.py): **`23 passed, 2 pre-existing failures`** (`test_planner_lookahead_and_rotation`, `test_emu_read_colors_any_skin` — untouched planner/emulator code).
   - Syntax check: `py_compile` exited `0` on `carrom_rl/vision2.py`, `carrom_rl/v2_data.py`, `carrom_rl/synth.py`, `tests/test_v2_data.py`.

---

## 6. Open Issues, Assumptions, & Modal Readiness

1. **Missing Real APK Assets Locally (Must Resolve Before Staging):** Recover/copy the real Carrom Pool `-mcHD.png` / `-mcXHD.png` sprite directory into `data/game_assets/` (or set `CARROM_ASSETS`), then run `.venv\Scripts\python.exe -m carrom_rl.v2_build` so real sprites fill `data/vision2/assets/` and `2,339+` `shots.jsonl` states populate `data/vision2/layouts.json`.
2. **Untested `1080x2400` / `720x1600` Live Images:** Only `1272x2772` real screenshots existed on disk in this workspace; `900x1600` and `1080x2400` fallback paths in `resolve_hud_positions()` were verified on blank/synthetic layout boxes rather than raw captures from those devices.
3. **Glare vs HUD Emoji Limits:** Even with `resolve_hud_positions()` centered, a *complete* speech-bubble emoji covering 100% of one HUD coin (such as `20261218-001554.jpg`) leaves zero visual reference for that side's icon within a single frame (`p0=7, p1=0`), requiring temporal HUD voting/caching across frames if desired later in inference.
4. **Modal Readiness:** Code-level data generation ([`v2_data.py`](file:///D:/Development/carrom-ai-agent/carrom_rl/v2_data.py), [`synth.py`](file:///D:/Development/carrom-ai-agent/carrom_rl/synth.py)) is **ready** and backwards-compatible with [`cloud_vision.py`](file:///D:/Development/carrom-ai-agent/carrom_rl/cloud_vision.py) (`gen_encoded()` + `L4` training pipeline), **blocked only by staging real Carrom Pool sprite PNGs + `layouts.json` locally before mounting to Modal** (and optionally sampling ~500 real-asset images first to visually inspect actual Carrom Pool textures under glare/tints before generating 100K shards).
