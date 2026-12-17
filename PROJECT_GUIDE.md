# Carrom Pool Bot: Complete Project Guide

This document is a handoff for an AI assistant (or developer) who will work on this project.
It explains what the project does, every file, how the pieces fit, the data formats, the
current state and measured results, known problems, and the owner's working rules.
State as of 2026-12-15 evening (models v9; 457 phone shots + 98 emulator shots recorded).

> **READ THIS FIRST (current state, 2026-12-15):**
> - The bot now runs mainly on the **LDPlayer emulator** (`"device_mode": "emulator"` in
>   `data/settings.json`), reading the board **exactly from game memory** with Frida. Sections 21–25
>   describe this mode. Sections 5–17 describe the older **phone mode** (vision + scrcpy), which still works.
> - Physics is now the **game's own physics** (`carrom_rl/game_physics.py`), rebuilt from the game binary,
>   plus a **pocket rule measured from data** (section 23). In the last two emulator matches the sim
>   predicted the number of pots correctly on **31/31 shots**.
> - Execution on the emulator is essentially solved: striker placement ≤ 0.045 game units, aim ≈ 0.1°,
>   power ±0.01–0.02. Last two matches: **28/31 shots potted**.
> - **Next step = strategy** (section 25): two-shot lookahead, safety play, break shot, retrain ShotNet
>   on the exact physics. Calibration work is done.
> - The owner's normal loop: they run `play.bat`, play a practice match, then say **"check"**. Section 24
>   explains exactly what "check" means and which numbers to report.

---

## 1. What this project is

A bot that plays the mobile game **Carrom Pool**, in practice / pass-and-play mode only (playing both
sides). It runs in one of two modes:

- **Emulator mode (current, best):** LDPlayer 14 on the PC, rooted, the game's memory read with Frida.
  Exact positions, exact launch measurement, game-exact physics. See sections 21–25.
- **Phone mode (older):** a real, non-rooted Android phone over USB, screen read by a vision model. See below.

Phone mode, as originally built:

1. **Sees** the phone screen (scrcpy mirror + an ONNX object detector, `vision.onnx`).
2. **Decides** a shot by simulating hundreds of candidate shots in its own 2D physics simulator and
   picking the most reliable one (Monte-Carlo search, helped by a small neural net called ShotNet).
3. **Acts** by sending touch swipes over ADB (move the striker slider, then pull back and release).
4. **Learns from every shot.** It records the board before and after each shot plus a short
   high-rate clip of the striker moving. A background learner uses this to:
   - calibrate the simulator so it behaves like the phone,
   - learn how much real shots wobble compared to the sim ("execution noise"),
   - retrain ShotNet with self-play in the cloud (Daytona by default, Modal as an alternative).
   New models are hot-loaded into the running bot without a restart.

It is usually run in practice / pass-and-play mode with the bot playing **both sides**
(`both_sides: true`). There is a `--single-side` flag for bottom-side-only play.

**Core idea (simple analogy):** a pool player who, before every shot, imagines the shot many times
on a mental copy of the table and only takes the shot that works most often. The physics sim is the
mental table. Calibration makes the mental table match the real one. ShotNet is the "gut feeling" that
suggests good shots quickly. Execution noise is the player's honest estimate of their own shaky hands.

---

## 2. How to run

- **Run everything:** double-click `play.bat`, or run `play.py` with the right Python (see below).
  That is the ONLY script the owner runs. It starts scrcpy, vision, the planner, the shot recorder,
  the trajectory worker thread, and spawns the background learner process.
- **Python:** `C:\Users\Rojan Roy\AppData\Local\Programs\Python\Python310\python.exe` (3.10).
  Plain `python` on PATH is a different install (3.11) **without scipy**, so don't use it.
  Installed key packages: numpy 2.2.6, scipy 1.15.3, onnxruntime 1.23.2, torch 2.5.1+cu121,
  opencv, pywin32 311, daytona 2.12.0, modal 1.3.0.
- **Mode choice:** `data/settings.json` `"device_mode": "emulator"` (current) runs `carrom_rl/emu_play.py`;
  anything else runs the phone loop in play.py. `--emulator` / `--phone` override the setting.
- **play.py flags:**
  - `--emulator` / `--phone`: force the mode.
  - `--check`: (phone mode) connect, detect, plan one shot, write an overlay to `data/last_shot.png`, no swipe.
  - `--no-learn`: don't start the learner (no cloud use).
  - `--single-side`: only play the bottom side.
  - `--device SERIAL`: choose an ADB device.
- **scrcpy** is looked up in the user's Downloads folder (`scrcpy-win64-v3.3.4` / `v4.0` exist).
  If scrcpy fails, the bot falls back to slow `adb screencap` and **cannot record shot clips**.
- **Phone:** 1080x2400 portrait. Screen layout (board rectangle, slider positions) is in
  `configs/android_calibration.json` (still used for the 1080x2400 phone). A new phone is calibrated
  automatically: `carrom_rl/phone_calib.py` reads the screen size, finds the board rectangle and the
  slider bar in one screenshot, and saves the layout per device (serial + screen size) in
  `configs/phone_calibration.json`. If the board is not on screen yet it waits up to 15 s for it.
- **Tests:** `python.exe tests/test_core.py` (plain runner, pytest is not installed). 18 tests.
- **Diagnostic report:** `python.exe diagnose.py`. Read-only; prints and saves `data/diagnosis.txt`.

**Windows gotchas**
- The Windows username has a space ("Rojan Roy"). scrcpy needs the 8.3 short path of adb
  (handled by `_short_path` in play.py).
- `ProcessPoolExecutor` is used in several places. On Windows, scripts using it must be run from a
  real `.py` file with an `if __name__ == "__main__":` guard (not piped via stdin), or the worker
  processes crash with `BrokenProcessPool`.

---

## 3. Folder map

```
New Rl Way/
  play.bat                 one-click launcher (runs play.py with Python310)
  play.py                  THE entry point: phone play loop, or dispatches to emu_play.py (emulator mode)
  diagnose.py              optional read-only accuracy report (data/diagnosis.txt), phone data
  compare_physics.py       read-only: replay recorded phone shots in old vs game-exact sim (data/physics_compare.txt)
  analyze_video.py         optional: learn physics from a 60 fps phone screen recording (data/video/)
  re/                      reverse-engineering scripts (Frida memory dumps carrom_dump*.js, emu_probe.py). Read-only tools.
  vision.onnx              YOLO-style detector: classes puck(0), striker(1), queen(2)
  PROJECT_GUIDE.md         this file
  configs/
    android_calibration.json   phone screen layout (board rect, slider x range, slider y)
    emulator.json              emulator calibration, learned automatically (section 22)
  carrom_rl/               the package
    emu_play.py            EMULATOR play loop (EmuBot): memory -> planner -> ADB swipes -> record + self-calibrate
    memory_agent.js        Frida agent (read-only): finds the live TableLogic, reads discs, captures every frame of a shot
    memory_bridge.py       GameMemory (Python side of the agent), frida-server start, configs/emulator.json load/save
    game_physics.py        GamePhysicsWorld: the game's own physics + measured pocket rule (THE sim now)
    video_physics.py / cloud_video.py   support for analyze_video.py
    config.py              BoardConfig (geometry + physics + exec noise), RewardConfig, AndroidLayout, loaders
    physics.py             2D circle physics simulator (PhysicsWorld), rack / random board generators
    planner.py             ShotPlanner: Monte-Carlo shot search; simulate_full; board_distance
    prior.py               geometric aiming (ghost-ball direct/cut + 1-cushion banks), no learning
    shotnet.py             ShotNet policy+value net (torch for training, pure NumPy for inference)
    state_encoder.py       action encode/decode, 180-degree rotation, reward rules
    vision.py              VisionDetector: board crop, ONNX inference, striker/slider/turn logic, colors
    android_bridge.py      AdbBridge (swipes/taps/screencap), gesture geometry, scrcpy window capture
    scrcpy_control.py      ScrcpyTouch: touch injection via a control-only scrcpy server (OFF by default: tested worse)
    trajectory.py          ShotRecorder (high-rate clip) + extract_shot (striker/coin motion from clip)
    calibration.py         physics calibration: direct trajectory fits + parameter search + held-out check
    exec_noise.py          learns the planner's execution noise from real shots (local, ~30 s)
    selfplay.py            self-play data generation for ShotNet (expert iteration)
    learner.py             background learner loop (started by play.py), cycle steps, budget, status
    cloud_daytona.py       Daytona sandbox backend (default)
    cloud.py               Modal backend (alternative)
  data/                    everything recorded / runtime state (NOT code)
    settings.json          user settings (merged over DEFAULT_SETTINGS in learner.py). Contains a Daytona API key: never print or share it.
    shots.jsonl            one JSON line per real shot (the main dataset)
    trajectories.jsonl     one JSON line per recorded shot clip (measured striker/coin motion)
    break_shot.json        the fixed opening break used for the repeatability test
    learner.log            learner history (what was fitted/adopted, costs)
    learner_status.json    current learner state (shown in play.py status line)
    learner_state.json     counters: shots_at_last_cycle, shots_at_last_shotnet, uploaded_backends
    learner_console.log    learner stdout
    scrcpy.log             scrcpy output (for failures)
    last_shot.png          overlay of the last planned shot
    diagnosis.txt          last diagnose.py report
    emu_launches.jsonl     emulator: one line per shot launch (pull px, wanted/measured power, aim error,
                           swipe vector, measured direction, launch_ok) -> feeds the power + aim fits
    emu_captures/          emulator: one JSON per shot, every physics frame (positions of all discs)
    emu_probe*.json/png    one-time emulator probe output (screen layout discovery)
    recordings/            raw clips waiting to be processed (deleted after processing)
    failed_recordings/     last ~20 clips that failed extraction (for debugging)
  models/                  published models (hot-loaded by play.py)
    physics.json           calibrated BoardConfig float fields (incl. exec_noise_*)
    shotnet.npz            ShotNet weights for NumPy inference
    shotnet.pt             ShotNet torch state (training warm start)
    version.json           version counter + notes; play.py reloads when its mtime changes
    selfplay_samples.json.gz   old local self-play samples (uploaded once to each cloud backend)
    last_good/             backups of previous physics/shotnet (physics.before_noise.json = before exec-noise change)
  tests/
    test_core.py           18 tests (physics, planner, prior, rewards, vision load, trajectory, cloud runner, new features)
```

---

## 4. Conventions you must know

### Coordinates
- **Canonical board frame:** `[0,1] x [0,1]`, **y-up**, board width = 1.0. Pocket centers at
  `(0.055,0.055) ... (0.945,0.945)` (`pocket_inset = 0.055`).
- **Player frame:** everything the planner sees is rotated so the **shooter is at the bottom**.
  Player 0 = bottom side (as on screen). Player 1 = top side; its points are rotated 180 degrees
  (`rotate_point_180`: `(x,y) -> (1-x, 1-y)`) and its actions with `rotate_action_180`.
- **Shooting baseline:** canonical `y = 0.159`, x from `0.219` to `0.778`.
- **Screen:** pixels, y-down. `AndroidLayout.from_canonical(cx, cy)` maps canonical to screen.

### Action
- Decoded action = `(baseline_pos, angle_rad, power)`:
  - `baseline_pos` in [0,1] along the baseline (0 = left end x=0.219, 1 = right end x=0.778),
  - `angle_rad` absolute direction (pi/2 = straight up the board),
  - `power` in [0.1, 1.0].
- Normalized action (network / search space) in `[-1,1]^3` via `encode_action` / `decode_action`.
- `shots.jsonl` stores the **decoded action in the player's canonical frame** (`"action"`), plus
  `angle_bias_used` (the angle bias correction applied when the shot was executed) and `striker_x`
  (the striker x actually verified on screen, canonical, or null).
- To replay a recorded shot in the sim (as calibration does):
  `angle = action[1] - angle_bias_used + cfg.angle_bias_rad`;
  `baseline_pos = cfg.pos_from_baseline_x(striker_x)` if `striker_x` is known, else `action[0]`.

### Turn rules / rewards (RewardConfig, practice-mode rules)
- +10 per own coin pocketed, +25 queen covered, -15 striker foul (striker pocketed), -1 no pot,
  +0.5 if a coin moved closer to a pocket (no-pot shots only).
- Planner score also subtracts `opp_penalty = 6` per opponent coin pocketed, and +15 bonus logic
  for continuing the turn (see `simulate_full`).
- Queen: pocketing the queen requires covering it (potting an own coin) in the same or next shot.
  You may not pot your last coin while the queen is still on the board (the game returns it).

---

## 5. The live loop (play.py), step by step

1. **Setup:** load settings, connect ADB, read the phone model, start scrcpy, load `vision.onnx`,
   load models (`Models` class: physics.json + shotnet.npz + version.json), create
   `ShotPlanner(cfg, workers=4, net=ShotNet)`, start the trajectory worker thread, start the learner
   subprocess (`python -m carrom_rl.learner <play.py pid>`, unless `--no-learn`), and set up the
   break test state.
2. **Each iteration:**
   1. `models.reload()`: if `models/version.json` changed, reload physics + ShotNet and call
      `planner.set_models`.
   2. `wait_for_turn_ready`: wait until two frames show no motion, the striker is on a baseline and
      the slider is active. That frame and its detection are the "pre" board.
   3. `decide()`: pick the player (from the active slider / striker position), split coins into own
      and opponent by color (HUD icon colors), rotate to the player frame, build a `Board`, call
      `planner.plan(board)` and decode the action. **Break test:** if this is the opening rack and fewer
      than `break_test_games` fixed breaks are recorded, use the fixed action from
      `data/break_shot.json` (the first time, the planner's pick is saved there).
   4. Print the plan and write the overlay to `data/last_shot.png`.
   5. `execute_shot_adb`: swipe the slider to the target position, re-detect to verify the striker
      position (one corrective swipe if more than 0.05 off), start the clip recorder, then the
      pull-back swipe (`duration 220 ms, hold 65 ms`). Swipes use `adb shell input motionevent` (default) or
      `ScrcpyTouch` when `touch_backend = "scrcpy"` (section 14b; tested worse). Pull length = `min_pull + power*(drag_radius-min_pull)`
      times board width, pulled opposite to `angle - angle_bias_rad`.
   6. Stop the recorder after `TRAJ_SECONDS`, save the clip and queue it for the trajectory worker.
   7. Wait for the board to settle and detect the "post" board.
   8. Decide: scored? foul? turn switched? If nothing moved and the turn didn't switch, the swipe
      didn't fire: skip (not recorded) and re-plan.
   9. Compute the reward and the must-cover-queen state, append a record to `data/shots.jsonl`, and
      print the result. Every 10 shots print a status line (pot%, foul%, models version, learner state, spend).
3. **Background trajectory thread:** runs `process_recording` on each clip (vision on every frame,
   `extract_shot`) and appends the result to `data/trajectories.jsonl`. Frames are deleted afterwards;
   failures are moved to `data/failed_recordings/`.

---

## 6. Vision (vision.py)

- `VisionDetector.detect_frame(frame, layout)` crops the board using `android_calibration.json`,
  runs `vision.onnx` (conf 0.30, NMS IoU 0.45) and returns a `DetectionResult`: pucks, queen, striker,
  slider state, `p0_pucks`/`p1_pucks` (color split), `obscured`, `active_player`, ...
- **Filters:** pocket/edge false positives, painted baseline dots, the center-circle false striker.
- **Striker:** prefers candidates on the active baseline; the slider knob position disambiguates;
  falls back to the slider knob if YOLO misses the glowing striker; a striker-sized "puck" on the
  baseline is treated as the striker.
- **Active player:** from which slider bar (bottom/top) is bright and active (HSV/LAB analysis).
- **Colors:** `read_hud_coin_refs` reads the two player coin colors from the HUD icons at the top
  of the screen; each puck is assigned to the closer color (LAB signature).
- **Obscured:** a dark popup ("Foul", "You win") covering the board center.
- **Turn ready:** `wait_for_turn_ready` (frame-difference stability + striker on baseline + slider active).
- **Known weaknesses:** the queen in the packed opening rack is often not detected; occasional
  coin-count jumps (22 shots with jumps of 3 or more coins in the first 429), and 31 shots with more
  coins after than before (miscounts or penalty returns).

---

## 7. The planner (planner.py), the "brain"

`ShotPlanner.plan(board)` in the player's canonical frame:

1. **Candidates:**
   - geometric prior shot (`prior.py`) + random perturbations around it ("prior", "prior+noise"),
   - per-target priors aimed at up to 8 promising coins (+ perturbations) ("target#k"),
   - ShotNet proposals: samples from each mixture component ("net#k"),
   - **wide search:** `n_wide = 600` Halton samples over the whole action space (forward half-plane),
     which finds banks, combos and kisses that nothing aims at explicitly ("wide").
   - Every candidate is snapped to a legal striker spot (`snap_striker`, so it isn't placed on a coin).
2. **Screen:** one noiseless sim per candidate.
3. **Refine:** for `refine_rounds = 2`, take the top `n_elite = 12` and add `refine_per_elite = 16`
   perturbations each with shrinking sigma (cross-entropy-method style).
4. **Robust re-test:** the top `n_final = 24` (+ the plain prior shot) are simulated
   `n_rollouts = 16` times: 1 noiseless + 15 with Gaussian execution noise
   `cfg.exec_noise = (pos, angle, power)`. ShotNet's value head adds `gamma * V(next board)` when the
   turn continues. The best mean score wins; ties go to the simple prior shot.
5. Returns a `PlanResult` with the action, expected score, expected pots, foul probability,
   source label, shot type (`classify_shot`: direct / cut / combo / bank xN / multi xN / no pot / foul),
   and the top-6 alternatives (used as ShotNet training targets in self-play).

Runtime about 0.4–1.7 s per shot with 4 worker processes. Simulation is about 2 ms per shot.

Helpers: `simulate_full` (one shot + rules -> score, pots, foul, next board, turn continues),
`predict_post_board` (deterministic replay used by calibration), `board_distance` (optimal-assignment
distance between coin sets, per-coin cap 0.12).

---

## 8. Physics simulator (physics.py)

- `PhysicsWorld`: striker (index 0) + coins + queen as circles on a 1x1 board. Pure Python loops
  (fast enough: about 2 ms per shot).
- **Integration:** `dt = 1/120`, 2 substeps, 3 collision iterations per substep.
- **Shot speed:** `speed = min_shot_speed + p_eff*(max_shot_speed - min_shot_speed)`, with
  `p_eff = clip(p^power_gamma + power_mid_bias*4p(1-p), 0, 1.15)`.
- **Slowdown:** constant deceleration `friction_decel` + viscous `viscous_damping * v`; stops below `stop_speed`.
- **Walls:** reflect with `wall_restitution`.
- **Collisions:** impulse-based, restitution `coin_restitution`, **frictionless** (no throw/spin),
  with position correction.
- **Pockets:** a piece is captured when its center enters `pocket_radius` of a pocket center (no speed check).
- **Masses:** coin 5.5, striker about 10.8 (calibrated). Radii: coin 0.027, striker 0.036.
- Generators: `create_flower_rack` (opening rack), `create_random_board` (mid-game positions).

---

## 9. Geometric prior (prior.py)

Pure geometry, no learning: ghost-ball aiming for direct/cut shots and 1-cushion bank shots for every
target, choosing the best one by a heuristic (cut angle, distances, blockers). The planner uses it as
one candidate source. Interesting measured fact: the prior is the most-chosen source but has the lowest
real pot rate (34%), while wide-search shots pot 47% of the time.

---

## 10. ShotNet (shotnet.py), the "gut feeling"

- **Input:** the board as a SET of pieces (max 19: 9 own, 9 opponent, queen), each with
  `(x, y, is_own, is_opp, is_queen, dist_to_nearest_pocket)`, plus global features
  `(must_cover, n_own/9, n_opp/9, queen_on_board)`. DeepSets architecture: per-piece MLP (64), then
  mean+max pooling, then a trunk of 2x256.
- **Policy head:** a mixture of K=8 Gaussians over the normalized action, because a board usually has
  several good but very different shots. Averaging them would hit nothing.
- **Value head:** expected discounted points still to come this turn (gamma 0.9).
- **Training (expert iteration):** imitate the planner's best robust shots in self-play (weighted by
  score) plus real successful shots (weight 3). Value regression from the self-play turn returns.
  Adam, lr 1e-3, batch 256.
- **Inference:** pure NumPy (`NumpyShotNet`), so planner worker processes can use it cheaply.
- **Current reality:** ShotNet's own proposal is chosen in only about 3% of real shots, so its main
  contribution right now is the value head. Self-play pot rate v9: 52.6% (dropped from 63% because
  self-play now uses the larger, realistic execution noise; expected and fine).

---

## 11. Background learner (learner.py) + cloud

Started by play.py and stops when play.py exits (it checks the parent PID). It never needs to be run by hand.

**Cycle** (every `learn_every_shots = 25` new shots, if within budget):
1. **Physics** (`step_physics`, cloud):
   - Direct fits from clips (`calibration.fit_launch`): angle bias (median, at least 10 launches),
     friction + viscous from long free rolls (at least 15), power curve (at least 30, adopted only if
     rms < 0.12 and not at a bound).
   - Parameter search over 11 parameters (`calibration.PARAMS`) with `calib_restarts = 6` restarts
     in cloud sandboxes, on the newest `max_calib_shots = 200` usable shots (75% train / 25% held out).
   - **Adoption rule:** held-out error must drop at least 2% AND held-out pocket agreement must not
     get worse. Otherwise the current physics is kept. Backup goes to `models/last_good/`.
2. **Execution noise** (`step_noise`, local CPU, about 30 s): see section 13. If changed, it counts as
   a physics update (so ShotNet retrains).
3. **ShotNet** (`step_shotnet`, cloud): if physics/noise changed or `shotnet_every_shots = 100` new
   shots have accumulated: self-play in `selfplay_containers = 4` sandboxes for `selfplay_minutes = 2`,
   then training (`train_epochs = 5`, max 120k samples) on recent self-play + real successes. Publishes
   `shotnet.npz/.pt`.
4. Each publish bumps `models/version.json`, and play.py hot-reloads.

**Budget:** `budget_usd_per_session = 2.0` (cost estimates per cycle, about $0.03–0.10). Status lands in
`data/learner_status.json`, history in `data/learner.log`.

**Backends** (`cloud_backend` setting):
- `daytona` (default, `cloud_daytona.py`): builds the image `carrom-learner-py310-v1` once and runs
  each job in an ephemeral sandbox. The current `carrom_rl/*.py` files are **uploaded with every job**,
  so code changes take effect without rebuilding the image. Persistent volume `carrom-learner-data`
  holds self-play samples. Tier-1 limits: `daytona_max_parallel = 2`, 10 vCPU, 10 GiB.
- `modal` (`cloud.py`): the same 4 functions as Modal functions, max 40 containers.
- Both rebuild `BoardConfig` from a physics dict, ignoring unknown keys (so adding config fields is safe).

**Settings** (`data/settings.json`, merged over `DEFAULT_SETTINGS` in learner.py): `cloud_backend`,
`play_only` (record only, no learning), `both_sides`, `break_test_games` (12), `learn_every_shots`,
`shotnet_every_shots`, `budget_usd_per_session`, `selfplay_containers`, `selfplay_minutes`,
`calib_restarts`, `max_calib_shots`, `train_epochs`, `train_max_samples`, daytona limits, and the
Daytona API key.

---

## 12. Physics calibration details (calibration.py)

- `load_shots` filters usable shots: skips obscured, unsettled, fouls, "coin returned" (more coins
  after than before), and no-motion shots.
- `shot_error`: replays each shot (with small +/- perturbations to smooth the objective) and measures
  `board_distance` between the simulated and real final boards (+ queen), plus the coin first-motion
  direction error from clips. Pocket agreement = the sim pots the same number of coins as reality.
- Searched parameters: friction_decel [0.4, 2.8], viscous_damping [0, 0.45], coin_restitution,
  wall_restitution, min/max_shot_speed, power_gamma, power_mid_bias, striker_mass, pocket_radius,
  angle_bias_rad. Directly measured parameters are fixed during the search.
- **Observations:** `viscous_damping` sits at its upper bound 0.45, and the power-curve fit has never
  been trustworthy (rms about 0.31, at bound). Held-out pocket agreement hovers around 58–74%.

---

## 13. Execution noise (exec_noise.py)

**Problem it solves:** the planner judges shots with noisy rollouts. With too little noise it falls for
the **winner's curse**: among thousands of candidates it picks shots that look perfect only by luck,
then misses on the phone.

**Method:**
- Take the newest 250 real shots (excluding break tests).
- Re-simulate each one from its recorded board with its executed action at several noise levels:
  one scale factor on the shape `(pos 0.008, angle 0.012 rad, power 0.040)`, scales 0.5–4, plus the
  current noise. Use 16 rollouts with common random numbers.
- From this, get each shot's predicted probability of success (own pot, no foul) and compare with reality.
- **Pick the scale with the best smoothed AUC (ranking quality),** not Brier: more noise keeps lowering
  Brier when the sim is optimistic, but blurs the ranking.
- Adopt only if smoothed AUC improves by more than 0.005.
- Noise is stored in `BoardConfig.exec_noise_pos/angle/power` (in physics.json), so it travels to the
  live planner, cloud self-play and training.

**Current value:** x1.5 = aim 1.03 deg (0.018 rad), power 0.06, pos 0.012. The previous hardcoded value
was aim 0.57 deg and power 0.025. The 21:07 cycle re-checked it and kept it.

---

## 14. Shot clips / trajectories (trajectory.py)

- `ShotRecorder` grabs scrcpy frames in a background thread during the shot (crop board, resize to
  640x640, JPEG in memory, duplicate frames dropped). Typical rate is 20–40 fps; frame timestamps are PC
  grab times (a source of speed-measurement noise).
- `extract_shot`: seed the striker on the baseline, track it (gated by elapsed time), find the release
  frame, track coins with Hungarian matching, find each coin's first-motion onset, fit the striker's
  free-roll segment (direction via SVD through the rest spot, speed, deceleration when there are 8+
  points) and the coins' first-motion direction/speed.
- **Fix made 2026-12-14:** `detect_canonical` now relabels striker-sized "puck" detections
  (radius >= 0.031 board widths) as the striker. Before that, the glowing/moving striker was often
  labelled "puck" and about 68% of clips failed. After the fix: 79% of new clips measured (22/28), and
  16/20 old failed clips were recoverable.
- Remaining failures: player-1 clips where the striker is still on the bottom baseline (side misjudged
  or the swipe didn't fire); these are rejected correctly.

---

## 14b. Touch input: scrcpy control vs ADB (scrcpy_control.py)

- **Problem:** `adb shell input motionevent` starts a new Java process on the phone for every event
  (about 50–150 ms each, variable), so the old pull-back swipe was about 7 events with random gaps.
  This was the top suspect for the ±30% power wobble.
- **Attempt (2026-12-14):** at startup play.py calls
  `adb.enable_scrcpy_touch(1080, 2400)`. This pushes the v3.3.4 `scrcpy-server` from Downloads to
  `/data/local/tmp/carrom-scrcpy-server.jar`, starts it control-only (`video=false audio=false
  control=true tunnel_forward=true send_dummy_byte=true`, random `scid`, so it runs next to the
  mirroring scrcpy), runs `adb forward tcp:0 localabstract:scrcpy_<scid>`, and waits for the dummy byte.
- Swipes then send 32-byte INJECT_TOUCH_EVENT messages: DOWN, a MOVE every ~8 ms with PC busy-wait
  timing (measured exactly 220.00 ms per drag, gap jitter ±0.01 ms), MOVEs while holding, UP.
  Phone pixels and screen size 1080x2400 are sent with each event.
- **Failures:** if startup fails, ADB swipes are used (status printed as `touch: ...`). If a swipe fails
  midway, it switches to ADB permanently and does NOT re-send that swipe (it may have fired); the
  main loop's "shot didn't fire" check re-plans.
- Each shot record and clip has `"touch": "scrcpy" | "adb"` (missing = adb). diagnose.py sections 6
  and 7 compare the two. Setting: `touch_backend` (now `"adb"` by default).
- **RESULT (16 real shots with scrcpy):** worse. Pot rate 12% vs 29%, fouls 25% vs 14%. Measured aim
  spread 2.05 deg vs 1.14 with ADB, launch about 15% faster, and the speed spread at the same power was
  just as large. Conclusions: (1) the power wobble is NOT caused by ADB timing jitter; (2) the game reads
  fast, smooth drags differently (worse aim). The default was reverted to ADB, and scrcpy-fired shots are
  excluded from all learning (`calibration.EXCLUDED_TOUCH`, exec_noise, ShotNet real samples).
  If retried, try mimicking ADB's slow drag profile (~0.5–0.8 s total) before judging.

---

## 15. Break repeatability test

**Goal:** find out whether the phone is deterministic (same input gives the same result). The opening
rack is identical every game, so firing the same break for `break_test_games = 12` games measures the
phone's own wobble independently of clip timing noise.

**How it works:**
- `play.py: is_opening_rack` requires 18 coins within 0.14 of the center (the queen is optional,
  because it is often undetected).
- The first break's planner action is saved to `data/break_shot.json` and reused after that.
- These shots are flagged `"break_test": true` in shots.jsonl and excluded from the exec-noise fit.
- `diagnose.py` section 7 reports the striker placement spread, the measured launch direction/speed
  spread, pots per break, and final-board differences.

**Status:** 2 of 12 done. Interpretation: a tiny launch spread means a deterministic phone, so an
exact sim match is possible. A large spread means real wobble, so the planner must stay conservative.
Set `break_test_games` to 0 to disable it.

---

## 16. Data formats

**shots.jsonl** (one line per real shot, player canonical frame):
```
t, player (0/1), pre_pucks (all coins), pre_queen, pre_own, pre_opp, must_cover,
action [baseline_pos, angle_rad, power], striker_x, angle_bias_used,
post_pucks, post_queen, post_own, foul, obscured, settled,
pocketed, queen_covered, sim_match, reward, traj_id, models_version,
break_test, plan {shot, src, exp_pots, exp_score}
```
(The first ~76 records come from older code and lack some fields: plan, pocketed, ...)

**trajectories.jsonl:** `traj_id, player, action, angle_bias_used, striker_x, fps, ok, reason
(if not ok), striker {rest, dir_rad, v_first, decel, n_pts, seg_t, seg_s} or null, coins [{idx, pre,
onset_t, dir_rad, speed, n_pts}], n_frames, release_frame`.

**models/physics.json:** all float fields of BoardConfig. **models/version.json:** `version, note,
updated, physics_note, noise_note, selfplay_pot_rate, selfplay_points_per_turn`.

---

## 17. Measured state and findings (diagnosis on 2026-12-14, first 429 shots)

| Metric | Value |
|---|---|
| Real pot rate (any own pot) | about 38% (direct), 30% overall counting fouls as failures |
| Foul rate | 17% (14% in the latest small session) |
| Planner "sure shots" (expected >= 0.95 pots) | go in only about 45% |
| Expected vs real pots per shot | 0.83 vs 0.40 (overconfident) |
| Sim replay pots agreement | 69% (sim optimistic in 20%, pessimistic in 11%) |
| Sim ranking quality (AUC) | 0.69 noiseless, about 0.75 with fitted noise |
| Of shots the noiseless sim says pot | 72 of 132 missed in reality |
| Swipes that didn't fire | 7% |
| Measured launch angle spread | about 1.0 deg (planner previously assumed 0.57) |
| Speed vs commanded power correlation | 0.50 (unclear whether real wobble or measurement noise) |
| Vision jitter on still coins | tiny (about 0.0001 board units) |

**Hypotheses tested and ruled out:** pull-back gesture clipped by screen edges (0/429); pocket radius
too generous (shrinking barely helps); systematic cut-shot throw (median bias about 0–1 deg vs 1.6–3.4
deg random scatter); constant vs viscous friction model (clips too short to tell apart).

**Conclusion so far:** the sim-vs-phone mismatch is mostly **random**, not a fixable bias, plus the
winner's curse. Hence the realistic execution noise and more rollouts. Crowded/combo boards have about
twice the board error of direct shots.

---

## 18. Change history (2026-12-14)

1. Fresh-start rewrite into one entry point (play.py + background learner). The old SAC RL code and
   many scripts were deleted.
2. `diagnose.py` added (read-only report).
3. Execution noise moved into BoardConfig and is now learned automatically (`exec_noise.py`, learner
   `step_noise`). The planner and self-play use `cfg.exec_noise`. Planner rollouts went from 8 to 16.
4. Fixed-break repeatability test (`break_test_games`, `data/break_shot.json`).
5. Clip measurement fix (striker-sized puck relabelled as striker).
6. 4 new tests (noise config round-trip, AUC, rack detection, striker relabel).
7. scrcpy touch injection (`scrcpy_control.py`, `touch_backend` setting) + 2 tests (18 total). Tested on
   16 shots: worse, so reverted to ADB by default and scrcpy shots excluded from learning.

### 2026-12-15: game-exact physics (now the default)

- `carrom_rl/game_physics.py`: `GamePhysicsWorld`, the game's own physics rebuilt from the game binary
  (Ghidra + Frida): exact event loop (0.0112 s game-time frames, straight flight between exact collision
  times, friction once per frame), slide->roll friction, elastic disc hits with spin transfer, cushion
  bounce with spin, octagon walls at +-37 game units, pockets and speed gates. Units: game =
  (canonical - 0.5) * 74, game time = 0.7 * real time. Swipe power -> game power p = 0.954*power - 0.011
  (fitted from phone clips). **The pocket rule was later MEASURED on the emulator (section 23): default
  `"hole"`.** The old placeholders `"gate"` / `"radius"` are wrong; keep them only for comparison.
- The planner uses it through `make_world()` (planner `_build_world`). Settings in `data/settings.json`:
  `"physics_engine": "game"` (default) or `"old"`; `"game_table": "standard"` (small holes, most arenas)
  or `"delhi_lounge"` (big holes); `"game_pocket_rule": "hole"` (default), `"gate"` or `"radius"`.
  In emulator mode the table comes from `configs/emulator.json` via the env var `CARROM_GAME_TABLE`
  (inherited by planner worker processes). play.py prints the active one.
- With `physics_engine = game` the learner skips the old-sim calibration step (its knobs are unused);
  execution noise is still re-fitted (against the game sim). ShotNet was trained on the old sim.
- `compare_physics.py` (read-only): replays recorded shots in old vs new sims -> data/physics_compare.txt.
  First result: tie on commanded replays (board err 23.7 vs 23.5), new better on measured launches
  (20.6 vs 21.7) but worse on pot agreement there (72-77% vs 80%, n=65).
- Reverse-engineering scripts are in `re/` (Frida, read-only memory dumps).

### 2026-12-15: emulator mode (LDPlayer + game memory)

- The owner now plays on **LDPlayer** (rooted; the phone is not rooted, Frida needs root). Practice /
  training match only: reading memory against real players is cheating.
- `data/settings.json` `"device_mode": "emulator"` (or `play.py --emulator`; `--phone` forces phone mode)
  runs `carrom_rl/emu_play.py` instead of the phone loop. No scrcpy, no vision model.
- `carrom_rl/memory_agent.js` (Frida agent, read-only) + `carrom_rl/memory_bridge.py` (`GameMemory`): finds
  TableLogic, reads strikers/pucks exactly (game units), captures every physics frame of a shot. The bot
  starts frida-server (`/data/local/tmp/frida-server`) itself.
- Orientation: game +y = screen up (bottom striker at y=-25.35, parks at -57). x orientation + slider
  mapping are calibrated on the first turn (slider swipe + memory) -> `configs/emulator.json`.
- Puck colours: screenshot sampled at memory positions (no colour field found in memory). HUD: left icon =
  bottom player, right = top. Since 2026-12-15 each puck is matched to the two HUD coin-icon colours
  (Lab), so any coin skin works; see section 21.
- Power: the swipe pull -> game power mapping is learned from measured launches (`data/emu_launches.jsonl`,
  linear refit after 5 shots). Every shot's capture is saved to `data/emu_captures/`; shots.jsonl records
  have `"device": "emulator"` and an `"emu"` block (measured power/angle, game-sim pots from the real launch).
- Probe: `re/emu_probe.py` (screen + memory snapshots around one manual shot).
- **Full details, all fixes and the measured results of the evening of 2026-12-15 are in sections 21–25.**

---

## 19. Open problems and ideas (ranked by expected payoff)

**For the current emulator work, the up-to-date list is section 25 (strategy).** The list below is
the phone-mode list from 2026-12-14; items 1, 2 and 5 are largely answered on the emulator (the game is
deterministic given the input, power is repeatable to ±0.01–0.02, and crowded-board physics is exact).

1. **Finish the break test** (10 more games), then decide: if the phone is deterministic, invest in
   exact physics matching. If not, focus on robustness.
2. **Power repeatability:** the speed-vs-power correlation is only 0.5. Ruled out: ADB timing jitter
   (precisely timed scrcpy swipes wobble just as much, section 14b). Remaining suspects: the game's own
   randomness vs clip speed-measurement noise (PC grab timestamps, only 2–5 points). The ADB break
   test separates the two.
3. **Faster, vectorized simulator** (NumPy batches / Numba / JAX) to search 10–100x more shots per
   turn. Trick shots live in tiny windows.
4. **Two-shot lookahead and safety play:** plan pairs of shots, and when no good pot exists, choose the
   shot that leaves the opponent the worst board.
5. **Crowded-board physics:** collisions in clusters are the worst-predicted case.
6. **Swipes that didn't fire (7%) and vision miscounts.**
7. **ShotNet adds little to proposals** (3%). It could be trained on more real data, or the planner
   could give it more weight.
8. The rewards treat "foul" from vision heuristics; some fouls may be misdetections.

---

## 20. The owner's working rules (important)

- **One command only.** Everything must run from `play.bat`. Don't add scripts the owner has to run
  manually (diagnose.py is an optional exception).
- **Zero manual steps:** learning must happen automatically from every shot.
- **Spending is capped:** the cloud budget per session defaults to $2, with container caps. Don't
  launch big cloud jobs without a reason. Smoke-test cloud changes in a scratch copy with tiny settings
  first.
- **Physics changes must pass strict held-out checks** (enough held-out shots, error improves, pocket
  agreement not worse). Never adopt a fit on a handful of shots.
- **Explain with simple analogies.** The owner prefers plain-language explanations.
- **When the owner says "don't change code", only read and explain.** They have granted full
  permission for improvements before, but ask when in doubt.
- **Secrets:** `data/settings.json` contains a Daytona API key. Never print, commit or send it anywhere.
- The project is not a git repository. Back up files (for example into `models/last_good/`) before
  risky changes.

- **The "check" workflow:** after a match the owner says "check" (often casually, e.g. "black won, check").
  Read only the NEW records (section 24), report results in a short table, find the cause of every miss,
  fix what's fixable, and tell them to run another match. Keep it fast.
- **No long-running offline experiments.** The owner interrupted a multi-minute planner re-run and asked
  "what is going on". Prefer quick checks (< ~1 minute), say what a command does before a slow one,
  and use `timeout` on anything touching the live game.
- **Live tests on the emulator are OK when short** (e.g. a 30 s slider test with no shots fired), but say
  so first, and don't click game buttons (like "Play Again") without telling the owner; they may prefer
  to start the match themselves.
- **Always use Python310** (`C:\Users\Rojan Roy\AppData\Local\Programs\Python\Python310\python.exe`).
  The `python` on PATH has no scipy/frida, so planner/game tests fail with it.

---

## 21. Emulator mode in depth (`carrom_rl/emu_play.py`, the current main mode)

**Setup (already done on the owner's PC):** LDPlayer 14, Android 14, x86 with Houdini ARM translation,
rooted, 900x1600 portrait, ADB serial `emulator-5554`. frida-server 17.31.1 at
`/data/local/tmp/frida-server` (the bot starts it itself via `su -c ... -D`); Python `frida` 17.31.1 is
installed in Python310. The game library is ARM code running through Houdini, so **Frida cannot hook game
functions; it can only scan and read memory.** Everything is read-only.

**Run:** `play.bat` with `"device_mode": "emulator"`. The owner opens a practice match (both sides
played by the bot). Expected startup print:
```
=== Carrom bot: EMULATOR mode (memory reading, practice only) ===
  emulator: emulator-5554 / frida-server already running / memory: attached to the game (pid ...)
  physics: game-exact sim, table 'delhi_lounge' (...), pocket rule 'hole'
=== Playing on the emulator (both sides). Ctrl+C to stop. ===
```
then one line per shot, e.g. `[Shot N | bottom black] ... -> pocketed ... | power wanted X got Y,
aim err Z deg | game-sim from the real launch pots A piece(s), real B`.

**Memory layout (memory_agent.js):**
- `findTL()` scans rw memory for the double 2.55 (striker radius) with mass 8.2 at disc+0x78, climbs the
  std::set red-black tree nodes to the set's end node, and derives the TableLogic (TL) address.
- TL offsets: +0x130 table friction (0.7), +0x168 strikers set, +0x180 pucks set (disc stored inline at
  node+0x30), +0x1b0 cushion restitution (1.0), +0x1b8 puck in-pocket speed factor (139), +0x1c0 striker
  factor (88.1). Disc: +0x10/+0x18 position, +0x20 radius, +0x50/+0x58 velocity, +0x60/+0x68 rolling
  vector, +0x70 z-spin, +0x78 mass.
- **Finished matches stay in memory.** Several TLs can exist. `bestTL()` picks the live one
  (`liveScore`: striker resting on a baseline = 2, anything moving = 1), and `wait_turn` calls
  `gm.init()` to rescan after 4 s without a turn. (Bug fixed 2026-12-15: the bot used to sit idle on
  the dead table after the owner started a new match.)
- Potted pucks stay in the set: they rattle inside the hole, are animated off the board, then end at
  ±DBL_MAX. `memory_bridge.on_board()` filters them; the bot waits for all pucks to be still.
- High-rate capture: every physics frame (~16 ms) of a shot is recorded (`start_capture` / `wait_capture`).

**Coordinates:** game units, board centre (0,0), **+y = screen up**. Bottom striker y = -25.35 (parks at
-57 when it isn't its turn), top +25.35 (parks at +57). Pockets (delhi_lounge) at (±33.1, ±33.1), pocket
radius 3.8, cushions at ±37. On screen: 11.48 px per game unit, board centre at (450, 783) px.
Canonical (planner) frame = game / 74 + 0.5 (`GS = 74`). Player 1 (top) is rotated 180 degrees as in phone mode.

**Colours / sides:** no colour field was found in memory, so colours come from a screenshot sampled at the
memory positions. HUD: left coin icon = bottom player (side 0), right icon = top (side 1).
**Skin-agnostic (2026-12-15):** `read_colors` takes the median CIE-Lab colour of each HUD coin icon and
compares every puck (median Lab, disk r = 0.6 coin) with the two icons: nearer icon -> `side0`/`side1`;
farther than `max(45, 0.30 * icon distance)` from both -> `red` (queen). Works with any coin colours
(blue/yellow skin, etc.). Old `classify_color` (red/white/black) is only a fallback when the two HUD
icons are unreadable or have the same colour. In the classic skin bottom = black, top = white.

**One turn (`EmuBot.run`):**
1. `wait_turn`: striker resting on a baseline and the board unchanged for 0.5 s.
2. Colours -> `Board` (player frame) -> `planner.plan` (game-exact sim, emulator exec noise).
3. `shoot()`: `move_striker` (closed loop, section 22), re-check it's still our turn (the game has a
   **turn timer** that can pass the turn during planning), compute the pull swipe with the learned touch
   offset + power fit, start capture, swipe (220 ms, hold 65 ms).
4. Measure the launch from the capture (section 22), append to `data/emu_launches.jsonl`, refit power + aim
   (only if `launch_ok`).
5. Wait for the board to settle and the next turn; compute the reward; replay the real launch in the sim
   (`_sim_check`); save `data/emu_captures/<time>.json` and a `shots.jsonl` record (`"device": "emulator"`,
   `"emu"` block, section 24).
- After "Game Over" memory still shows a striker on a baseline, but the winner has no coins, so the bot
  prints `[Waiting] no <colour> coins left` and waits for a new match. No restart needed.
- The learner subprocess starts here too unless `play_only` is true (it is true in the owner's settings).

---

## 22. Emulator calibration (`configs/emulator.json`, all learned automatically)

| Key | Value (2026-12-15) | Meaning |
|---|---|---|
| `x_sign` | +1 | game x vs screen x (from the first-turn slider calibration) |
| `knob_k` | 14.35 | OLD slider mapping from `calibrate_slider`. Wrong by 1.25x; now only used as the "calibrated" flag |
| `slider_px_per_unit` | 11.48 | the real slider scale (measured live) |
| `pull_fit` | [-0.438, 0.00731] | game power p = a + b * pull_px, refit every shot (rms ≈ 0.013) |
| `touch_offset` | [+2.78, -0.96] px | constant screen-space swipe offset, refit every shot |
| `table` | delhi_lounge | which table physics to use |

**Per-device calibration (2026-12-16):** `configs/emulator.json` now stores one entry per device under
`"devices"`, keyed by ADB serial + portrait screen size (e.g. `emulator-5554_900x1600`). The old flat
file is treated as that key. A new phone or a new LDPlayer tab gets an empty entry: the bot calibrates
the slider on the first turn, then fits power (`pull_fit`) and aim (`touch_offset`) from its own launches
(`emu_launches.jsonl` rows now carry `"device"` and fits only use rows of the same device).

**Slider (`move_striker`), measured live 2026-12-15:**
- The striker moves exactly **1.25x** the old `knob_k` mapping, i.e. **11.48 px per game unit**, the
  board's own screen scale (the knob sits under the striker).
- **Drags under ~10 px are ignored** (Android-style touch slop); nothing is lost on longer drags.
- Positions snap to a **0.087-unit grid** (the game reads touches at 720x1280), so ±0.044 is the floor.
- Swipes with few long steps (5 x 34 px) landed short; keep each motionevent step ≤ 20 px.
- Algorithm: drag directly if the move is ≥ 14 px, otherwise go 20 px away and come back in the same
  touch; wait until x is unchanged for 3 reads; up to 4 tries, tolerance 0.06 units; prints
  `[Slider] striker +X units off target` if it can't get there. Uses `AdbBridge.drag_path` (a chain of
  `adb shell input motionevent` DOWN/MOVE/UP). Result: **≤ 0.045 units, ~0.8 s per move.**
- `BASELINE_HALF = 19.9` (the slider reaches about -19.95..+20.2; the game allows 20.25).
- Wrong turns already taken (don't repeat): a 3-try loop with 0.12 tolerance gave up 0.3–0.9 units short;
  a "learned slop" model was unstable; an out-and-back with slop compensation still ended 0.3 off,
  because the real cause was the 1.25 scale error.

**Aim (`touch_offset`, `refit_aim`):** the game launches along (S - E) - o, where S/E are the swipe start/end
and o is a constant screen-pixel offset. A plain angle bias is WRONG: its sign flips between bottom and
top players and with shot direction (an angle-bias median once made top-side shots worse, -1.5°).
Fit: least squares on the perpendicular component using `swipe_vec` and `meas_dir` from the last 40
`launch_ok` rows. Aim error went from 0.79° rms to 0.12° rms. `shoot()` subtracts o from the swipe end.

**Power:** planner power -> game power `p_target = 0.954*power - 0.011`; pull px from the inverse of
`pull_fit`. Measured launch power = (v0 - 20) / 215.

**Launch measurement:** the first captured frame can be 0–5 physics frames after the launch; the code
picks the frame count k that explains the distance run (the striker loses 2.195 units/s per frame while
sliding). `launch_ok = False` when the striker hit a coin before the first captured frame (the distance
doesn't fit a free slide, or the run direction disagrees with the velocity by > 3°). Those rows are
excluded from the fits (`[Launch] ... not used for calibration`). Before this check existed, two such
rows (emulator records 40 and 48) dragged `touch_offset` to (4.2, -7.5) and ruined aim for a match.
(Those two rows are flagged `launch_ok: false` in emu_launches.jsonl; their shots.jsonl `emu` blocks
predate the field.)

**Planner noise in emulator mode:** `emu_board_config()` sets `exec_noise = (pos 0.004, angle 0.004 rad,
power 0.02)`, about 2x the measured execution error (the phone values were 0.012 / 0.018 / 0.06).

---

## 23. Physics status (`carrom_rl/game_physics.py`)

- Collisions, walls, friction, spin, time step: rebuilt from the game's decompiled code (section 18).
  A frame-aligned replay of a real emulator launch matches the game to ~5e-5 units (striker to 1e-13).
- `FRAME_DT = 0.0112` game s (0.016 real s x 0.7). Launch speed v0 = 20 + 215 p (game units / game s).
  To replay a measured launch: `w.launch_from((x/74+0.5, y/74+0.5), (vx*0.7/74, vy*0.7/74))`;
  `w.run_frames(n, striker_spin=(wx, wy))` returns positions per frame (sim index k = real frame k+1,
  counted from the first captured frame).
- **Pocket rule `"hole"` (MEASURED 2026-12-15, default):**
  - Inside the logical radius (3.42 = 3.8 x 0.9) a spring pulls the disc toward the pocket centre:
    a = 60 x (centre - pos) per game s² (= 0.00752 units/frame² per unit of distance; fit rms 0.003 vs
    0.020 without it; `POCKET_PULL = 60`).
  - The disc **drops when it is fully inside the hole**: centre within `pocket_radius - disc_radius`
    (3.8 - 1.91 = 1.89 for pucks; 3.8 - 2.55 = 1.25 assumed for the striker).
  - **No speed gate** (a coin went in at 220 units/s). `POCKET_PULL_GATED = False`.
  - Evidence: 62 coins labelled by whether they were missing from the next shot's starting board: all 55
    pots reached ≤ 1.67 from the centre, all misses stayed ≥ 2.24.
  - Sim-vs-real pot counts on measured launches: **59/62** (old "gate" placeholder 58/62); latest match
    **16/16**. The remaining mismatches are small trajectory drift before the pocket (one reached 1.92).
  - Trap when analysing captures: potted coins do NOT vanish at the rim. They rattle inside the hole for
    a while and are then animated away (they can pass back over the board), so label pots from the next
    shot's starting board, not from the track.
- **Still unverified:** the striker-in-pocket (foul) rule (no emulator foul recorded yet); tables other
  than delhi_lounge; which table the phone's practice mode uses ("standard": pockets ±33.48, radius 3.42
  is the guess); the pull only changes velocity, not the rolling vector.

---

## 24. The "check" procedure (what to do when the owner says "check")

1. **New data only.** Emulator records are the `shots.jsonl` lines containing `"device": "emulator"`;
   `data/emu_launches.jsonl` has exactly one line per emulator record, in the same order.
   At the end of 2026-12-15 there were **98** emulator records (match boundaries: 0–19, 20–35, 36–48,
   49–66, 67–82, 83–97). Count again and take only the lines after the previous count.
2. **Print a per-shot table** (Python310, from the project folder; set START):
```python
import json, math
START = 98
recs = [json.loads(l) for l in open('data/shots.jsonl') if '"emulator"' in l][START:]
L = [json.loads(l) for l in open('data/emu_launches.jsonl')][START:]
for i, (r, l) in enumerate(zip(recs, L)):
    e, p = r['emu'], r['plan']
    print(i, r['player'], len(r['pre_own']), len(r['pre_opp']), 'Q' if r['pre_queen'] else '-',
          'C' if r['must_cover'] else '', p['shot'], p['src'], p['exp_pots'],
          '| own', r['pocketed'], 'all', e['real_pots_total'], 'sim', e['sim_pots_from_real_launch'],
          'FOUL' if r['foul'] else '', 'cov' if r['queen_covered'] else '',
          '| p %.3f/%.3f' % (e['p_target'], e['p_meas']), 'aim %+.2f' % math.degrees(l['aim_err']),
          'ok' if e.get('launch_ok', True) else 'BAD', 'strk', e.get('striker_err'))
```
3. **Healthy numbers now:** striker_err ≤ 0.06, |aim| ≤ ~0.3°, |p_target - p_meas| ≤ ~0.03,
   sim == all (real pieces potted), launch_ok true. Also glance at `configs/emulator.json` for jumps.
4. **For every miss, find which of these it is:**
   - *Execution:* one of the numbers above is off. Check `configs/emulator.json` for a fit that jumped.
   - *Sim vs real:* `sim` ≠ `all`. Frame-compare `data/emu_captures/<emu.capture>.json` with
     `GamePhysicsWorld.run_frames` from the capture's `launch` and `pre`, and find where they split.
   - *Planner choice:* low `exp_pots` (e.g. 0.375), or a counterfactual re-sim with the intended
     action (angle from `action`, power from `p_target`) also misses. That is strategy, not a bug.
5. **Things that look like bugs but aren't:** `own 0 all 1` = the queen (or an opponent coin) went in
   (`pocketed` counts own coins only); `all -1` = the queen came back after a failed cover;
   `exp_pots 0.0` on queen shots (the planner's pot count excludes the queen); "no pot" plans when a side
   has 1 coin left and the queen is still on the board (you may not pot your last coin first).
6. Report a short table (execution / sim / pots), explain each miss in one line, fix, and ask for
   another match.

**Results of the 2026-12-15 checks (for context; "Potted" = shots where any piece went in, queen included):**

| Match | Shots | Potted | Main finding -> fix |
|---|---|---|---|
| 1 | 20 | 14 | aim was a touch offset, not an angle bias; 5 of 6 misses were aim -> `touch_offset` |
| 2 | 16 | 11 | aim fixed (±0.17°); slider 0.3–0.9 units off; next run the bot sat on the dead table -> `bestTL` + rescan |
| 3 | 13 | 10 | bounce readings poisoned the fits -> `launch_ok`; slider still off -> slider scale 11.48 found live |
| 4 | 18 | 15 | slider ≤ 0.045; one sim/real pocket mismatch -> measured pocket rule |
| 5 | 16 | 14 | sim 16/16; only misses were the planner's own low-odds choices |
| 6 | 15 | 14 | sim 15/15; black cleared in 10 straight shots; only miss = a "no pot" turn (no safety play yet) |

---

## 25. Next steps: strategy (agreed with the owner, NOT built yet)

Execution and physics are good enough that the remaining misses are **shot choice**. The planner today
thinks one shot ahead: best expected score for this shot under small noise, plus ShotNet's value guess
for the next position. **ShotNet (v9) was trained on the OLD sim**, so that value guess is unreliable.

> **STATUS (built 2026-12-15): two-shot lookahead + safety play (steps 1 and 2) are in `planner.py`.**
> After the robust re-test, the top `lookahead_k` (10) shots are valued by the board they leave:
> `quick_value` (prior + perturbations + ~60 Halton wide samples, one noiseless sim each, `lookahead_samples`).
> If the noiseless sim says the turn continues: add my best next shot (`my_next_value`). If the turn passes
> (and the board is not cleared): subtract the opponent's best reply on the rotated board
> (`opp_next_value`), weighted by `opp_denial_weight` (1.0) and scaled up to 2x when the pot chance
> (`exp_pots`) is under 0.5. Settings in `data/settings.json` (defaults in `learner.py`): `lookahead` (true),
> `lookahead_k`, `lookahead_samples`, `opp_denial_weight`. Planner on/off: see `lookahead_kwargs`.
> Emulator shot records now store `plan.keeps_turn`, `plan.my_next`, `plan.opp_next`. Cost: about +1.9 s per
> shot on a full board (4.0 s vs 2.2 s, 4 workers). Self-play (`selfplay.py`) does not use it (off by default
> in `ShotPlanner`). Not yet A/B tested in real matches; the quick value is optimistic (one noiseless sim).
>
> Planned order (the owner was offered step 1 first):
1. **Two-shot lookahead:** for the top ~10 candidates, simulate the result, run a quick planner on the
   resulting board, score = this shot + best follow-up. Affordable now that the sim is exact
   (maybe 5–10 s per turn instead of ~2 s; watch the turn timer).
2. **Safety play:** when the best pot chance is under ~50%, also score shots by how bad a board they leave
   the opponent (run the planner from the opponent's side on the resulting board).
3. **Opening break:** a dedicated break search (spread + pot chance) instead of the generic planner.
4. **Queen planning:** go for the queen when a cover shot is likely to be available afterwards.
5. **Retrain ShotNet on the game-exact physics** with cloud self-play (existing `selfplay.py` + learner,
   within the spending cap; smoke-test small first).
6. **Measure with a better metric:** pot rate is already 85–90%; use "turns needed to clear the board"
   in bot-vs-bot practice matches, A/B old vs new planner.

**Phone mode transfer (if the owner asks "does it work on my phone"):** the physics and pocket rule
carry over (same game), but the phone has no memory reading (not rooted): positions come from vision
(a few px error), launches from video, and the slider scale, touch offset and power fit must be
re-measured for the phone screen. The phone's practice table is not confirmed (possibly "standard").
Expect phone accuracy to be limited by vision, not physics.
