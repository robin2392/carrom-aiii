"""Background learner. Started automatically by play.py; never run by hand.

Every `learn_every_shots` new real shots it runs one learning cycle on the
configured cloud backend ("daytona" or "modal" in data/settings.json):
  1. physics: direct trajectory measurements + a search over the rest; the new physics is
     adopted only if it predicts held-out real shots better
  2. execution noise (local, ~30 s): how much real shots differ from the sim, so the planner's
     confidence matches reality (carrom_rl/exec_noise.py)
  3. ShotNet: a short self-play burst (current physics + current network), then training
     on recent self-play + your successful real shots
New models are written atomically to models/ and play.py hot-loads them.

Spending is capped per session (data/settings.json -> budget_usd_per_session).
Status: data/learner_status.json, log: data/learner.log
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

DATA = Path("data")
MODELS = Path("models")
SHOTS = DATA / "shots.jsonl"
TRAJS = DATA / "trajectories.jsonl"
SETTINGS = Path("settings.json")  # project-root user settings (visible and easy to edit)
LEGACY_SETTINGS = DATA / "settings.json"  # old location, still read if root file is missing
CORRECTIONS = DATA / "shot_corrections.jsonl"
STATE = DATA / "learner_state.json"
STATUS = DATA / "learner_status.json"
LOG = DATA / "learner.log"
VERSION = MODELS / "version.json"

DEFAULT_SETTINGS = {
    "learn_mode": "local",           # "local" = learn on this PC from your real shots (no cloud, no cost); "cloud" = old cloud learning
    "cloud_backend": "daytona",      # "daytona" or "modal" (cloud mode only)
    "play_only": False,              # true = play & record shots only, skip all learning
    "daytona_max_parallel": 2,       # max concurrent Daytona sandboxes (Tier 1: 10 vCPU / 10 GiB total)
    "daytona_total_vcpus": 10,       # Tier 1 live compute cap
    "daytona_total_mem_gib": 10.0,   # Tier 1 live memory cap
    "shot_mode": "planner",           # "planner" = planner candidates + simulation search; "shotnet" = ShotNet seeds the shots, same search
    "both_sides": True,              # bot plays both bottom and top (practice / pass-and-play)
    "device_mode": "phone",          # "phone" (scrcpy + vision) or "emulator" (LDPlayer + game memory, practice only)
    "rotate_board": False,           # emulator: rotate game-memory board 180 deg (true/false) instead of guessing
    "touch_backend": "adb",          # "adb" = adb input swipes (best so far); "scrcpy" = scrcpy control injection (tested 2026-12-14: aim worse)
    "break_test_games": 12,          # first N opening breaks use one fixed shot (phone repeatability test)
    "learn_every_shots": 25,         # physics check per this many new real shots
    "shotnet_every_shots": 100,      # retrain ShotNet on this cadence (or immediately if physics updated)
    "online_shotnet_every": 1,       # fast local CPU ShotNet update every N new real shots (0 = off)
    "online_replay_samples": 2048,   # replay mix from local selfplay_samples.json.gz during per-shot update
    "online_epochs": 2,
    "online_lr": 5e-5,
    "budget_usd_per_session": 2.0,   # cloud spend cap per play session (estimate)
    "selfplay_containers": 4,        # 2 waves of 2 on Tier 1 (~4.5 min)
    "selfplay_minutes": 2.0,
    "calib_restarts": 6,             # 3 waves of 2 on Tier 1 (~2 min)
    "max_calib_shots": 200,          # cap physics search to newest N usable shots (~4 min max)
    "train_epochs": 5,
    "train_max_samples": 120000,
    "lookahead": True,               # strategy: score the top shots by the board they leave (my next shot / opponent's best reply)
    "lookahead_k": 10,               # how many top shots get a lookahead valuation
    "lookahead_samples": 120,        # quick noiseless sims per lookahead board
    "opp_denial_weight": 1.0,        # weight on the opponent's best reply when the turn passes
    "potnet": True,                  # tiny value net: score the board after each shot and filter weak next-shot boards
    "potnet_min_next_pots": 0.20,    # when we keep the turn, drop shots whose next board expects less than this many pots
    "potnet_weight": 0.5,            # bonus weight (in coins) for shots that leave an easy next pot
    "potnet_opp_risk": 0.40,         # drop shots that leave the opponent an easy pot (chance turn passes x expected opponent pots)
    "potnet_epochs": 12,             # local PotNet training epochs per cycle
}

# Modal CPU pricing (approximate, USD): per physical core-hour and per GiB-hour of memory
CORE_HOUR = 0.047
GIB_HOUR = 0.008


def load_settings() -> dict:
    DATA.mkdir(exist_ok=True)
    path = SETTINGS
    if not path.exists() and LEGACY_SETTINGS.exists():
        path = LEGACY_SETTINGS
    if not path.exists():
        path = SETTINGS
        path.write_text(json.dumps(DEFAULT_SETTINGS, indent=2), encoding="utf-8")
    user = json.loads(path.read_text(encoding="utf-8"))
    return {**DEFAULT_SETTINGS, **user}


def _load(path: Path, default: dict) -> dict:
    try:
        return {**default, **json.loads(path.read_text(encoding="utf-8"))}
    except Exception:
        return dict(default)


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def set_status(**kw) -> None:
    st = _load(STATUS, {})
    st.update(kw, updated=time.time())
    _write_atomic(STATUS, json.dumps(st).encode("utf-8"))


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def count_shots() -> int:
    if not SHOTS.exists():
        return 0
    with SHOTS.open("rb") as f:
        return sum(1 for line in f if line.strip())


def real_success_samples() -> list[dict]:
    """Real shots that pocketed an own coin -> extra ShotNet targets (weight 3)."""
    from carrom_rl.state_encoder import encode_action

    out = []
    if not SHOTS.exists():
        return out
    for ln in SHOTS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if "pre_own" not in r or r.get("foul") or r.get("obscured") or r.get("touch") == "scrcpy":
            continue
        n_pre = len(r["pre_own"]) + (1 if r.get("pre_queen") else 0)
        n_post = len(r.get("post_own", [])) + (1 if r.get("post_queen") else 0)
        # last-coin-before-queen pots get returned by the game: not a success
        if n_post >= n_pre or (r.get("pre_queen") and r.get("post_queen") and not r.get("post_own")):
            continue
        out.append({"own": r["pre_own"], "opp": r["pre_opp"], "queen": r.get("pre_queen"),
                    "must_cover": bool(r.get("must_cover")), "targets": [[float(x) for x in encode_action(*r["action"])]],
                    "target_w": [1.0], "value": None, "weight": 3.0})
    return out


def _runtime_board_config(settings: dict) -> tuple:
    """Load BoardConfig synced to active emulator table/speed when playing in emulator mode."""
    from carrom_rl.config import load_board_config

    cfg = load_board_config()
    extras: dict = {}
    if str(settings.get("device_mode", "phone")).lower() == "emulator":
        try:
            from carrom_rl.emu_play import emu_board_config
            from carrom_rl.game_physics import STRIKER_BASE_SPAN, STRIKER_MIN_SPEED, TABLES
            from carrom_rl.memory_bridge import load_emu_config

            ecfg = load_emu_config()
            tbl = str(ecfg.get("table") or settings.get("game_table") or "delhi_lounge")
            if tbl not in TABLES:
                tbl = "delhi_lounge"
            vmax = float(ecfg.get("striker_v_max", STRIKER_MIN_SPEED + STRIKER_BASE_SPAN))
            os.environ["CARROM_GAME_TABLE"] = tbl
            os.environ["CARROM_STRIKER_MAX_SPEED"] = f"{vmax:.3f}"
            os.environ["CARROM_POWER_OFFSET"] = "-0.011"
            os.environ["CARROM_POWER_SCALE"] = "0.954"
            cfg = emu_board_config(cfg, tbl)
            extras = {
                "CARROM_GAME_TABLE": tbl,
                "CARROM_STRIKER_MAX_SPEED": vmax,
                "CARROM_POWER_OFFSET": -0.011,
                "CARROM_POWER_SCALE": 0.954,
            }
        except Exception:
            pass
    return cfg, extras


def _shot_key(r: dict) -> str:
    a = r.get("action") or [0.0, 0.0, 0.0]
    return f"{float(r.get('t', 0.0)):.2f}|{int(r.get('player', 0))}|{float(a[1]):.4f}"


def _load_corrections() -> dict[str, list[float] | None]:
    out: dict[str, list[float] | None] = {}
    if not CORRECTIONS.exists():
        return out
    for ln in CORRECTIONS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
            out[str(rec["key"])] = rec.get("safe_action")
        except Exception:
            continue
    return out


def _append_correction(key: str, safe_action: list[float] | None, foul: bool, reward: float) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with CORRECTIONS.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "safe_action": safe_action, "foul": bool(foul), "reward": round(float(reward), 3)}) + "\n")


def _real_turn_values(rows: list[dict], gamma: float = 0.9) -> list[float]:
    """Compute backward realized turn-return value [-20, 45] per consecutive real shot sequence."""
    vals = [0.0] * len(rows)
    for i in range(len(rows) - 1, -1, -1):
        r = rows[i]
        rew = max(-25.0, min(45.0, float(r.get("reward", 0.0))))
        cont = False
        if i + 1 < len(rows) and not r.get("foul"):
            nxt = rows[i + 1]
            same_player = r.get("player") == nxt.get("player")
            dt = float(nxt.get("t", 0.0)) - float(r.get("t", 0.0))
            potted = int(r.get("pocketed", 0)) > 0 or bool(r.get("queen_covered"))
            if same_player and 0.0 <= dt <= 25.0 and potted and len(nxt.get("pre_own", [])) < len(r.get("pre_own", [])):
                cont = True
        g = rew + (gamma * vals[i + 1] if cont else 0.0)
        vals[i] = max(-20.0, min(45.0, float(g)))
    return vals


def _classify_real_shot(r: dict) -> tuple[bool, bool, bool]:
    n_pre = len(r["pre_own"]) + (1 if r.get("pre_queen") else 0)
    n_post = len(r.get("post_own", [])) + (1 if r.get("post_queen") else 0)
    last_before_queen = bool(r.get("pre_queen") and r.get("post_queen") and not r.get("post_own"))
    is_foul = bool(r.get("foul"))
    rew = float(r.get("reward", 0.0))
    is_success = (not is_foul) and (not last_before_queen) and (n_post < n_pre or bool(r.get("queen_covered")))
    is_poor = is_foul or last_before_queen or ((not is_success) and rew <= 0.0)
    return is_success, is_poor, is_foul


def real_training_samples(
    cfg=None, max_shots: int = 600, max_new_corrections: int = 6
) -> tuple[list[dict], dict[str, int]]:
    """Convert real shots (successes, misses, and fouls) into ShotNet policy + value samples.

    Successes reinforce the executed shot; fouls / weak misses train the value head on the real
    outcome, push policy density away from the failed action, and imitate a safe counterfactual
    alternative solved on that exact board (cached in data/shot_corrections.jsonl).
    """
    from carrom_rl.config import load_board_config
    from carrom_rl.planner import Board, find_counterfactual_safe_shot
    from carrom_rl.state_encoder import encode_action

    stats = {"success": 0, "foul": 0, "poor": 0, "corrected": 0}
    if not SHOTS.exists():
        return [], stats
    if cfg is None:
        cfg = load_board_config()

    rows = []
    for ln in SHOTS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if ("pre_own" not in r or "action" not in r or r.get("obscured")
                or not r.get("settled", True) or r.get("touch") == "scrcpy"):
            continue
        rows.append(r)
    if len(rows) > max_shots:
        rows = rows[-max_shots:]
    if not rows:
        return [], stats

    vals = _real_turn_values(rows)
    corrections = _load_corrections()
    solved_now = 0
    for r in reversed(rows):
        if solved_now >= max_new_corrections:
            break
        _, is_poor, is_foul = _classify_real_shot(r)
        if not is_poor:
            continue
        key = _shot_key(r)
        if key in corrections:
            continue
        b_cmd, ang_cmd, pwr_cmd = r["action"]
        if r.get("striker_x") is not None:
            b_cmd = cfg.pos_from_baseline_x(float(r["striker_x"]))
        act = [round(float(x), 5) for x in encode_action(float(b_cmd), float(ang_cmd), float(pwr_cmd))]
        bd = Board(
            own=[tuple(x) for x in r["pre_own"]],
            opp=[tuple(x) for x in r.get("pre_opp", [])],
            queen=tuple(r["pre_queen"]) if r.get("pre_queen") else None,
            must_cover=bool(r.get("must_cover")),
        )
        safe_act = find_counterfactual_safe_shot(cfg, bd, act)
        corrections[key] = safe_act
        _append_correction(key, safe_act, is_foul, float(r.get("reward", 0.0)))
        solved_now += 1

    out: list[dict] = []
    for r, val_i in zip(rows, vals):
        b_cmd, ang_cmd, pwr_cmd = r["action"]
        if r.get("striker_x") is not None:
            b_cmd = cfg.pos_from_baseline_x(float(r["striker_x"]))
        act = [round(float(x), 5) for x in encode_action(float(b_cmd), float(ang_cmd), float(pwr_cmd))]

        is_success, is_poor, is_foul = _classify_real_shot(r)
        base = {
            "own": r["pre_own"],
            "opp": r.get("pre_opp", []),
            "queen": r.get("pre_queen"),
            "must_cover": bool(r.get("must_cover")),
            "value": round(float(val_i), 3),
        }
        if is_success:
            stats["success"] += 1
            out.append({
                **base,
                "targets": [act],
                "target_w": [1.0],
                "weight": 4.5 if r.get("device") == "emulator" else 3.0,
            })
        elif is_poor:
            stats["foul" if is_foul else "poor"] += 1
            key = _shot_key(r)
            safe_act = corrections.get(key)
            if safe_act is not None:
                stats["corrected"] += 1
            out.append({
                **base,
                "targets": [safe_act] if safe_act is not None else [],
                "target_w": [1.0] if safe_act is not None else [],
                "weight": (2.5 if is_foul else 1.5) if safe_act is not None else 0.0,
                "neg_actions": [act],
                "neg_weight": 3.5 if is_foul else 1.5,
            })
    return out, stats


def bump_version(note: str, **extra) -> int:
    v = _load(VERSION, {"version": 0})
    v.update(extra, version=int(v["version"]) + 1, note=note, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    _write_atomic(VERSION, json.dumps(v, indent=2).encode("utf-8"))
    return v["version"]


class _ModalBackend:
    """Adapter around Modal functions in carrom_rl/cloud.py."""

    @contextmanager
    def session(self):
        from carrom_rl.cloud import app

        with app.run():
            yield self

    def upload_samples(self, name: str, blob: bytes) -> float:
        from carrom_rl.cloud import upload_samples

        upload_samples.remote(name, blob)
        return 0.0

    def calib_restarts(self, items: list[dict]) -> tuple[list[dict], float]:
        from carrom_rl.cloud import CALIB_CPUS, calib_restart

        args = [
            (it["records"], it["physics"], it["train_idx"], it["u_start"], it["seed"],
             it["random_samples"], it["max_evals"], it["fixed"])
            for it in items
        ]
        t0 = time.monotonic()
        results = [r for r in calib_restart.starmap(args, return_exceptions=True, wrap_returned_exceptions=False)
                   if isinstance(r, dict)]
        minutes = (time.monotonic() - t0) / 60.0
        cost = len(items) * (CALIB_CPUS * CORE_HOUR + 2 * GIB_HOUR) * minutes / 60.0
        return results, cost

    def selfplay_workers(self, items: list[dict]) -> tuple[list[dict], float]:
        from carrom_rl.cloud import SELFPLAY_CPUS, selfplay_worker

        args = [(it["seed"], it["seconds"], it["physics"], it["net_npz"], it["tag"]) for it in items]
        t0 = time.monotonic()
        parts = [r for r in selfplay_worker.starmap(args, return_exceptions=True, wrap_returned_exceptions=False)
                 if isinstance(r, dict)]
        sp_min = (time.monotonic() - t0) / 60.0
        cost = len(items) * (SELFPLAY_CPUS * CORE_HOUR + 4 * GIB_HOUR) * sp_min / 60.0
        return parts, cost

    def train_shotnet(self, physics: dict, init_state: bytes | None, real_samples: list[dict],
                      epochs: int, max_samples: int) -> tuple[dict, float]:
        from carrom_rl.cloud import TRAIN_CPUS, train_shotnet

        t0 = time.monotonic()
        res = train_shotnet.remote(physics, init_state, real_samples, epochs, max_samples)
        cost = (TRAIN_CPUS * CORE_HOUR + 8 * GIB_HOUR) * (time.monotonic() - t0) / 3600.0
        return res, cost

    def archive_selfplay(self, dest: str) -> tuple[int, float]:
        from carrom_rl.cloud import archive_selfplay

        return int(archive_selfplay.remote(dest)), 0.0


def get_backend(settings: dict):
    name = str(settings.get("cloud_backend", "daytona")).strip().lower()
    if name == "daytona":
        from carrom_rl.cloud_daytona import DaytonaBackend

        return "daytona", DaytonaBackend(settings, log_fn=log)
    if name == "modal":
        return "modal", _ModalBackend()
    raise ValueError(f"Unknown cloud_backend {name!r} (expected 'daytona' or 'modal')")


# ----------------------------------------------------------------------------- cycle steps
def should_run_shotnet(physics_updated: bool, n_shots: int, last_shotnet_shots: int, shotnet_every: int) -> bool:
    """Retrain ShotNet when physics changed or enough new real shots accumulated."""
    return bool(physics_updated) or (n_shots - last_shotnet_shots) >= max(1, int(shotnet_every))


def real_potnet_samples() -> list[dict]:
    """Real boards (shooter frame) labelled by the real shot: own coins potted and turn kept."""
    out: list[dict] = []
    if not SHOTS.exists():
        return out
    for ln in SHOTS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if "pre_own" not in r or r.get("obscured"):
            continue
        own = r.get("pre_own") or []
        if not own and not r.get("pre_queen"):
            continue
        foul = bool(r.get("foul"))
        pocketed = int(r.get("pocketed", 0) or 0)
        queen_gone = bool(r.get("pre_queen")) and r.get("post_queen") is None
        keep = 1.0 if (not foul and (pocketed > 0 or r.get("queen_covered") or queen_gone)) else 0.0
        out.append({
            "own": own, "opp": r.get("pre_opp") or [],
            "queen": r.get("pre_queen"), "must_cover": bool(r.get("must_cover")),
            "pots": float(min(4, pocketed)), "keep": keep,
        })
    return out


def step_potnet_local(settings: dict) -> tuple[str, bool]:
    """Train the tiny PotNet value net on real boards (local CPU, a few seconds)."""
    from carrom_rl import potnet

    cfg, _ = _runtime_board_config(settings)
    samples = real_potnet_samples()
    if len(samples) < 30:
        return f"PotNet skipped (only {len(samples)} real boards)", False
    val = [s for i, s in enumerate(samples) if i % 8 == 0]
    tr = [s for i, s in enumerate(samples) if i % 8 != 0]
    path = MODELS / "potnet.npz"
    old_val = potnet.eval_npz(path, val, cfg) if path.exists() else None
    npz_bytes, new_val = potnet.train_potnet(
        tr, val, cfg,
        epochs=max(1, int(settings.get("potnet_epochs", 12))),
        lr=float(settings.get("online_lr", 5e-5)) * 60.0,
        seed=int(time.time()) % 100000,
    )
    if old_val is not None and new_val > old_val + 0.01:
        msg = f"PotNet skipped (val loss {new_val:.3f} worse than saved {old_val:.3f})"
        log("  " + msg)
        return msg, False
    (MODELS / "last_good").mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy2(path, MODELS / "last_good" / path.name)
    _write_atomic(path, npz_bytes)
    v = bump_version("PotNet updated", potnet_val_loss=round(new_val, 4), potnet_boards=len(samples))
    msg = f"PotNet v{v}: val {new_val:.3f} ({len(tr)} train, {len(val)} val real boards)"
    log("  " + msg)
    return msg, True


def step_physics(settings: dict, backend) -> tuple[float, str, bool]:
    """Returns (cost estimate, summary, physics_updated)."""
    import numpy as np

    from carrom_rl import calibration as cal
    from carrom_rl.calibration import physics_dict
    from carrom_rl.config import load_board_config, save_board_config
    from carrom_rl.game_physics import using_game_engine

    if using_game_engine():
        # the game-exact sim takes its physics from the game itself; the old sim's knobs
        # (friction_decel, restitutions, power curve, ...) are not used, so don't spend cloud time fitting them
        return 0.0, "skipped: game-exact physics in use (physics_engine=game)", False

    records, skipped = cal.load_shots(SHOTS, TRAJS)
    total_usable = len(records)
    max_shots = max(4 * cal.MIN_HELDOUT, int(settings.get("max_calib_shots", 200)))
    if len(records) > max_shots:
        records = records[-max_shots:]
        log(f"  [physics] using newest {len(records)}/{total_usable} usable shots")
    base = load_board_config()
    fixed, lines = cal.fit_launch(cal.load_trajectories(TRAJS), base)
    video = cal.load_video_table()
    if video:
        # table physics from video beats the noisy clip-based friction fit; only the launch is fitted here
        fixed = {**{k: v for k, v in fixed.items() if k not in ("friction_decel", "viscous_damping")}, **video}
        lines.append("table physics fixed from video: " + ", ".join(f"{k}={v:.3g}" for k, v in video.items()))
    for ln in lines:
        log("  [physics] " + ln)
    val_idx, train_idx = cal.split_indices(len(records), 0.25, seed=0)

    if len(val_idx) < cal.MIN_HELDOUT:
        # not enough shots to judge a full fit; direct measurements passed their own data checks
        changed = {k: v for k, v in fixed.items() if abs(v - float(getattr(base, k))) > 1e-4}
        if changed:
            save_board_config(_apply(base, changed))
            bump_version("physics: direct trajectory measurements", physics_note=", ".join(changed))
            return 0.0, f"applied direct measurements ({', '.join(changed)}); full fit waits for {4 * cal.MIN_HELDOUT} usable shots (have {len(records)})", True
        return 0.0, f"waiting for data ({len(records)} usable shots, need {4 * cal.MIN_HELDOUT})", False

    start_cfg = _apply(base, fixed)
    lo, hi = cal.bounds_with_fixed(fixed)
    u0 = cal.to_unit(cal.cfg_to_vec(start_cfg), lo, hi)
    rng = np.random.default_rng(int(time.time()))
    starts = [u0] + [np.clip(u0 + rng.uniform(-0.25, 0.25, size=len(u0)), 0, 1) for _ in range(settings["calib_restarts"] - 1)]
    phys = physics_dict(start_cfg)
    items = [
        {"records": records, "physics": phys, "train_idx": train_idx, "u_start": u.tolist(),
         "seed": 1000 + i, "random_samples": 15, "max_evals": 250, "fixed": fixed}
        for i, u in enumerate(starts)
    ]
    results, cost = backend.calib_restarts(items)
    if not results:
        return cost, "all restarts failed", False
    best = min(results, key=lambda r: r["train_err"])
    new_cfg = cal.vec_to_cfg(start_cfg, np.asarray(best["v_fit"]))
    cur_err, cur_agree = cal.heldout_stats(records, base, val_idx)
    new_err, new_agree = cal.heldout_stats(records, new_cfg, val_idx)
    verdict = (f"held-out ({len(val_idx)} shots): error {cur_err:.3f} -> {new_err:.3f}, "
               f"pocket agreement {cur_agree:.0f}% -> {new_agree:.0f}%")
    set_status(sim_agree=round(cur_agree, 1))
    if new_err <= cur_err * (1 - cal.MIN_IMPROVEMENT) and new_agree >= cur_agree:
        if (MODELS / "physics.json").exists():
            shutil.copy2(MODELS / "physics.json", MODELS / "last_good" / "physics.json")
        save_board_config(new_cfg)
        set_status(sim_agree=round(new_agree, 1))
        bump_version("physics: better fit adopted", physics_note=verdict)
        return cost, "ADOPTED new physics | " + verdict, True
    return cost, "kept current physics | " + verdict, False


def step_noise(settings: dict | None = None) -> tuple[str, bool]:
    """Re-fit the planner's execution noise on recent real shots (local CPU, no cloud cost)."""
    from carrom_rl.config import load_board_config, save_board_config
    from carrom_rl.exec_noise import MIN_SHOTS, update_config_noise, usable_shots

    cfg = load_board_config()
    shots = []
    if settings and str(settings.get("device_mode", "phone")).lower() == "emulator":
        shots = usable_shots(SHOTS, device="emulator")
    if len(shots) < MIN_SHOTS:
        shots = usable_shots(SHOTS)
    new_cfg, lines = update_config_noise(cfg, shots, workers=3)
    for ln in lines:
        log("  [noise] " + ln)
    if new_cfg is None:
        return lines[-1], False
    save_board_config(new_cfg)
    bump_version("execution noise re-fitted", noise_note=lines[0])
    return lines[-1], True


def _apply(base, fixed: dict):
    from dataclasses import replace

    return replace(base, **fixed) if fixed else base


def load_local_replay(max_items: int = 12000) -> list[dict]:
    """Load local self-play replay samples once for fast per-shot incremental fine-tuning."""
    import gzip

    path = MODELS / "selfplay_samples.json.gz"
    if not path.exists():
        return []
    try:
        items = json.loads(gzip.decompress(path.read_bytes()))
        return items[-max_items:] if len(items) > max_items else items
    except Exception:
        return []


def step_physics_local(settings: dict) -> tuple[str, bool]:
    """Local physics update from direct trajectory measurements (no cloud, no cost).

    Uses the striker's measured launch direction, speed curve and slowdown. It only applies
    values when the evidence is solid, so it cannot drift from noise.
    """
    from carrom_rl.calibration import fit_launch, load_trajectories, load_video_table
    from carrom_rl.config import load_board_config, save_board_config

    base = load_board_config()
    trajs = load_trajectories(TRAJS)
    fixed, lines = fit_launch(trajs, base)
    video = load_video_table()
    if video:
        fixed = {**{k: v for k, v in fixed.items() if k not in ("friction_decel", "viscous_damping")}, **video}
        lines.append("table physics fixed from video: " + ", ".join(f"{k}={v:.3g}" for k, v in video.items()))
    for ln in lines:
        log("  [physics-local] " + ln)
    changed = {k: v for k, v in fixed.items()
               if hasattr(base, k) and abs(float(v) - float(getattr(base, k))) > 1e-4}
    if not changed:
        return "local physics: no change (" + (lines[0] if lines else "no data") + ")", False
    save_board_config(_apply(base, changed))
    bump_version("physics: local direct measurements", physics_note=", ".join(changed))
    msg = "local physics updated: " + ", ".join(f"{k}={v:.4g}" for k, v in changed.items())
    log("  " + msg)
    return msg, True


def step_shotnet_online(
    settings: dict,
    replay_pool: list[dict],
    *,
    epochs: int | None = None,
    lr: float | None = None,
    max_shots: int = 400,
    max_new_corrections: int = 6,
    replay_limit: int | None = None,
    label: str = "online ShotNet",
) -> tuple[str, bool]:
    """Fast local CPU ShotNet update on real shots (including foul/miss feedback) + local replay."""
    import io
    import numpy as np
    import torch
    from carrom_rl import shotnet

    cfg, _ = _runtime_board_config(settings)
    real, rstats = real_training_samples(cfg=cfg, max_shots=max_shots, max_new_corrections=max_new_corrections)
    if not real:
        return f"{label} skipped (no usable real shots yet)", False

    n_rep = max(0, int(settings.get("online_replay_samples", 2048)))
    if replay_limit is not None:
        n_rep = max(0, int(replay_limit))
    if replay_pool and n_rep > 0:
        if len(replay_pool) > n_rep:
            rng = np.random.default_rng(int(time.time()) % 100000)
            idx = rng.choice(len(replay_pool), size=n_rep, replace=False)
            rep_batch = [replay_pool[int(i)] for i in idx]
        else:
            rep_batch = list(replay_pool)
    else:
        rep_batch = []

    batch = rep_batch + real
    if len(batch) < 8:
        return f"{label} waiting for data ({len(batch)}/8 rows)", False

    net_path, state_path = MODELS / "shotnet.npz", MODELS / "shotnet.pt"
    init_state = torch.load(io.BytesIO(state_path.read_bytes()), map_location="cpu", weights_only=True) if state_path.exists() else None
    state_bytes, npz_bytes, metrics = shotnet.finetune_online(
        batch,
        cfg,
        init_state=init_state,
        epochs=max(1, int(epochs if epochs is not None else settings.get("online_epochs", 2))),
        lr=float(lr if lr is not None else settings.get("online_lr", 5e-5)),
        seed=int(time.time()) % 100000,
    )
    if not metrics["accepted"]:
        msg = (f"{label} rejected (val loss {metrics['pre_val_loss']:.3f} -> "
               f"{metrics['post_val_loss']:.3f})")
        log("  " + msg)
        return msg, False

    (MODELS / "last_good").mkdir(parents=True, exist_ok=True)
    for p in (net_path, state_path):
        if p.exists():
            shutil.copy2(p, MODELS / "last_good" / p.name)
    _write_atomic(state_path, state_bytes)
    _write_atomic(net_path, npz_bytes)
    v = bump_version(
        label + " update",
        online_val_loss=round(metrics["post_val_loss"], 3),
        online_real_good=rstats["success"],
        online_real_fouls=rstats["foul"],
        online_real_poor=rstats["poor"],
        online_corrected=rstats["corrected"],
    )
    msg = (f"{label} v{v}: val {metrics['pre_val_loss']:.3f}->{metrics['post_val_loss']:.3f} "
           f"({rstats['success']} good, {rstats['foul']} fouls, {rstats['poor']} weak, "
           f"{rstats['corrected']} corrected + {len(rep_batch)} replay)")
    log("  " + msg)
    return msg, True


def step_shotnet_local(settings: dict, replay_pool: list[dict]) -> tuple[str, bool]:
    """Deeper local CPU ShotNet training on real shots + local replay pool (replaces cloud self-play)."""
    return step_shotnet_online(
        settings,
        replay_pool,
        epochs=max(1, int(settings.get("train_epochs", 5))),
        lr=float(settings.get("online_lr", 5e-5)) * 2.0,
        max_shots=600,
        max_new_corrections=12,
        replay_limit=int(settings.get("train_max_samples", 120000)),
        label="local ShotNet",
    )


def step_shotnet(settings: dict, backend) -> tuple[float, str]:
    from carrom_rl.calibration import physics_dict
    from carrom_rl.selfplay import merge_stats

    cfg, extras = _runtime_board_config(settings)
    phys = {**physics_dict(cfg), **extras}
    net_path, state_path = MODELS / "shotnet.npz", MODELS / "shotnet.pt"
    net_npz = net_path.read_bytes() if net_path.exists() else None
    state = state_path.read_bytes() if state_path.exists() else None
    n_c, minutes = int(settings["selfplay_containers"]), float(settings["selfplay_minutes"])
    tag = time.strftime("%Y%m%d-%H%M%S")
    base_seed = int(time.time()) % 100000 * 1000
    items = [
        {"seed": base_seed + i, "seconds": minutes * 60, "physics": phys, "net_npz": net_npz, "tag": tag}
        for i in range(n_c)
    ]
    parts, cost = backend.selfplay_workers(items)
    if not parts:
        return cost, "self-play failed"
    st = merge_stats([p["stats"] for p in parts])
    real, _ = real_training_samples(cfg=cfg, max_shots=600, max_new_corrections=12)
    if not real:
        real = real_success_samples()
    res, train_cost = backend.train_shotnet(
        phys, state, real, int(settings["train_epochs"]), int(settings["train_max_samples"]),
    )
    cost += train_cost
    (MODELS / "last_good").mkdir(parents=True, exist_ok=True)
    for p in (net_path, state_path):
        if p.exists():
            shutil.copy2(p, MODELS / "last_good" / p.name)
    _write_atomic(state_path, res["state"])
    _write_atomic(net_path, res["npz"])
    pot = 100.0 * st["pots"] / max(1, st["shots"])
    ppt = st["points"] / max(1, st["turns"])
    v = bump_version("ShotNet retrained", selfplay_pot_rate=round(pot, 1), selfplay_points_per_turn=round(ppt, 2))
    return cost, (f"ShotNet v{v}: self-play pot rate {pot:.1f}%, points/turn {ppt:+.1f} | trained on "
                  f"{res['n_samples']} self-play + {len(real)} real shots")


def upload_existing_samples(backend_name: str, backend) -> float:
    """One-time per backend: upload locally kept self-play samples to the remote volume."""
    old = MODELS / "selfplay_samples.json.gz"
    if not old.exists():
        return 0.0
    st = _load(STATE, {"shots_at_last_cycle": 0, "uploaded_backends": []})
    done = list(st.get("uploaded_backends", []))
    if backend_name in done:
        return 0.0
    cost = backend.upload_samples("000_initial.json.gz", old.read_bytes())
    done.append(backend_name)
    st["uploaded_backends"] = done
    _write_atomic(STATE, json.dumps(st).encode("utf-8"))
    log(f"uploaded existing self-play samples to {backend_name} (kept local copy for other backends)")
    return cost


def _recent_foul_or_miss(since_idx: int) -> bool:
    if not SHOTS.exists():
        return False
    lines = [ln for ln in SHOTS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines[max(0, since_idx):]:
        try:
            r = json.loads(ln)
            queen_potted = bool(r.get("pre_queen")) and (r.get("post_queen") is None)
            if r.get("foul") or (
                int(r.get("pocketed", 0)) == 0
                and not r.get("queen_covered")
                and not queen_potted
                and float(r.get("reward", 0.0)) < 0
            ):
                return True
        except Exception:
            continue
    return False


def main() -> int:
    parent = int(sys.argv[1]) if len(sys.argv) > 1 else None
    settings = load_settings()
    (MODELS / "last_good").mkdir(parents=True, exist_ok=True)
    local_mode = str(settings.get("learn_mode", "local")).strip().lower() != "cloud"
    if local_mode:
        backend_name, backend = "local", None
        backend_label = "Local CPU"
    else:
        backend_name, backend = get_backend(settings)
        backend_label = backend_name.capitalize()
    spent = 0.0
    budget = float(settings["budget_usd_per_session"])
    set_status(state="starting", backend=backend_name, spent=0.0, budget=budget, mode="local" if local_mode else "cloud")
    log(f"learner started: {backend_label} (every {settings['learn_every_shots']} shots; "
        f"online update every {settings.get('online_shotnet_every', 1)} shot; play_only={settings.get('play_only')})")

    replay_pool = load_local_replay() if (int(settings.get("online_shotnet_every", 1)) > 0 or local_mode) else []
    est_cycle = 0.08
    from contextlib import nullcontext

    session = nullcontext() if local_mode else backend.session()
    with session:
        if not local_mode:
            try:
                spent += upload_existing_samples(backend_name, backend)
            except Exception as exc:
                log(f"initial upload failed: {exc}")
        while parent is None or pid_alive(parent):
            settings = load_settings()
            state = _load(STATE, {"shots_at_last_cycle": 0})
            n = count_shots()
            new = n - int(state["shots_at_last_cycle"])
            online_every = int(settings.get("online_shotnet_every", 1))
            last_online = int(state.get("shots_at_last_online", state.get("shots_at_last_shotnet", 0)))
            new_online = n - last_online

            if settings.get("play_only"):
                set_status(state="paused", detail="play_only=true in settings.json", spent=round(spent, 2))
            else:
                just_online = ""
                if online_every > 0 and new_online >= online_every:
                    try:
                        set_status(state="online", detail="updating ShotNet from latest shot", spent=round(spent, 2))
                        msg_o, _ = step_shotnet_online(settings, replay_pool)
                        just_online = msg_o[:90]
                        state["shots_at_last_online"] = n
                        last_noise = int(state.get("shots_at_last_noise", state["shots_at_last_cycle"]))
                        if new < settings["learn_every_shots"] and (n - last_noise) >= 10 and _recent_foul_or_miss(last_noise):
                            set_status(state="noise", detail="checking execution noise after foul/miss", spent=round(spent, 2))
                            try:
                                step_noise(settings)
                            except Exception as exc_n:
                                log(f"  [noise] immediate check failed: {exc_n}")
                            state["shots_at_last_noise"] = n
                        _write_atomic(STATE, json.dumps(state).encode("utf-8"))
                        set_status(state="idle", last_online=msg_o[:120], detail=msg_o[:120], spent=round(spent, 2))
                    except Exception as exc_o:
                        log("online update failed: " + "".join(traceback.format_exception(exc_o))[-800:])
                        state["shots_at_last_online"] = n
                        _write_atomic(STATE, json.dumps(state).encode("utf-8"))

                if new < settings["learn_every_shots"]:
                    nxt_msg = f"next cycle in {settings['learn_every_shots'] - new} shots"
                    detail_msg = f"{just_online} | {nxt_msg}" if just_online else nxt_msg
                    set_status(state="idle", detail=detail_msg[:120], spent=round(spent, 2))
                elif (not local_mode) and spent + est_cycle > budget:
                    set_status(state="budget reached", detail=f"spent ~${spent:.2f} of ${budget:.2f} this session",
                               spent=round(spent, 2))
                else:
                    try:
                        log(f"cycle start ({n} shots total, {new} new, mode={backend_name})")
                        set_status(state="physics", detail="fitting physics to your real shots")
                        if local_mode:
                            msg1, physics_updated = step_physics_local(settings)
                            c1 = 0.0
                            log("  " + msg1)
                        else:
                            c1, msg1, physics_updated = step_physics(settings, backend)
                            log("  " + msg1)
                        set_status(state="noise", detail="matching planner confidence to real shots")
                        try:
                            msg_n, noise_updated = step_noise(settings)
                        except Exception as exc:  # never let this block the cloud steps
                            msg_n, noise_updated = f"exec noise failed: {exc}", False
                            log("  " + msg_n)
                        state["shots_at_last_noise"] = n
                        physics_updated = physics_updated or noise_updated
                        last_sn = int(state.get("shots_at_last_shotnet", state["shots_at_last_cycle"]))
                        shotnet_every = int(settings.get("shotnet_every_shots", 100))
                        if should_run_shotnet(physics_updated, n, last_sn, shotnet_every):
                            if local_mode:
                                set_status(state="training", detail="local: training ShotNet on real shots",
                                           last_physics=msg1)
                                msg2, _ = step_shotnet_local(settings, replay_pool)
                                c2 = 0.0
                            else:
                                set_status(state="self-play", detail=f"ShotNet self-play + training on {backend_label}",
                                           last_physics=msg1)
                                c2, msg2 = step_shotnet(settings, backend)
                            log("  " + msg2)
                            state["shots_at_last_shotnet"] = n
                            state["shots_at_last_online"] = n
                        else:
                            rem = max(1, shotnet_every - (n - last_sn))
                            c2 = 0.0
                            msg2 = f"ShotNet skipped (physics unchanged; next in {rem} shots)"
                            log("  " + msg2)
                        msg_p = "PotNet skipped (off in settings)"
                        if bool(settings.get("potnet", True)):
                            set_status(state="training", detail="local: training PotNet value net", last_physics=msg1)
                            try:
                                msg_p, _ = step_potnet_local(settings)
                            except Exception as exc_p:
                                msg_p = f"PotNet failed: {exc_p}"
                            log("  " + msg_p)
                        spent += c1 + c2
                        est_cycle = max(0.03, c1 + c2)
                        state["shots_at_last_cycle"] = n
                        _write_atomic(STATE, json.dumps(state).encode("utf-8"))
                        done_txt = "local cycle done" if local_mode else f"cycle done (~${c1 + c2:.2f}); session ~${spent:.2f}"
                        set_status(state="idle", spent=round(spent, 2), last_physics=msg1, last_shotnet=msg2,
                                   last_potnet=msg_p[:120],
                                   detail=f"{done_txt}; next in {settings['learn_every_shots']} shots")
                        log(done_txt)
                    except Exception as exc:
                        log("cycle failed: " + "".join(traceback.format_exception(exc))[-1500:])
                        set_status(state="error", detail=str(exc)[:200])
                        time.sleep(60)
            time.sleep(2.0 if online_every > 0 else 15.0)
    log("learner stopped (play.py exited)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
