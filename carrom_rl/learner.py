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
SETTINGS = DATA / "settings.json"
STATE = DATA / "learner_state.json"
STATUS = DATA / "learner_status.json"
LOG = DATA / "learner.log"
VERSION = MODELS / "version.json"

DEFAULT_SETTINGS = {
    "cloud_backend": "daytona",      # "daytona" or "modal"
    "play_only": False,              # true = play & record shots only, skip cloud training cycles
    "daytona_max_parallel": 2,       # max concurrent Daytona sandboxes (Tier 1: 10 vCPU / 10 GiB total)
    "daytona_total_vcpus": 10,       # Tier 1 live compute cap
    "daytona_total_mem_gib": 10.0,   # Tier 1 live memory cap
    "both_sides": True,              # bot plays both bottom and top (practice / pass-and-play)
    "device_mode": "phone",          # "phone" (scrcpy + vision) or "emulator" (LDPlayer + game memory, practice only)
    "rotate_board": False,           # emulator: rotate game-memory board 180 deg (true/false) instead of guessing
    "touch_backend": "adb",          # "adb" = adb input swipes (best so far); "scrcpy" = scrcpy control injection (tested 2026-12-14: aim worse)
    "break_test_games": 12,          # first N opening breaks use one fixed shot (phone repeatability test)
    "learn_every_shots": 25,         # physics check per this many new real shots
    "shotnet_every_shots": 100,      # retrain ShotNet on this cadence (or immediately if physics updated)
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
}

# Modal CPU pricing (approximate, USD): per physical core-hour and per GiB-hour of memory
CORE_HOUR = 0.047
GIB_HOUR = 0.008


def load_settings() -> dict:
    DATA.mkdir(exist_ok=True)
    if not SETTINGS.exists():
        SETTINGS.write_text(json.dumps(DEFAULT_SETTINGS, indent=2), encoding="utf-8")
    user = json.loads(SETTINGS.read_text(encoding="utf-8"))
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


def step_noise() -> tuple[str, bool]:
    """Re-fit the planner's execution noise on recent real shots (local CPU, no cloud cost)."""
    from carrom_rl.config import load_board_config, save_board_config
    from carrom_rl.exec_noise import update_config_noise, usable_shots

    cfg = load_board_config()
    new_cfg, lines = update_config_noise(cfg, usable_shots(SHOTS), workers=3)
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


def step_shotnet(settings: dict, backend) -> tuple[float, str]:
    from carrom_rl.calibration import physics_dict
    from carrom_rl.config import load_board_config
    from carrom_rl.selfplay import merge_stats

    phys = physics_dict(load_board_config())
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


def main() -> int:
    parent = int(sys.argv[1]) if len(sys.argv) > 1 else None
    settings = load_settings()
    (MODELS / "last_good").mkdir(parents=True, exist_ok=True)
    backend_name, backend = get_backend(settings)
    backend_label = backend_name.capitalize()
    spent = 0.0
    budget = float(settings["budget_usd_per_session"])
    set_status(state="starting", backend=backend_name, spent=0.0, budget=budget)
    log(f"learner started on {backend_label} (budget ${budget:.2f}, every {settings['learn_every_shots']} shots)")

    est_cycle = 0.08
    with backend.session():
        try:
            spent += upload_existing_samples(backend_name, backend)
        except Exception as exc:
            log(f"initial upload failed: {exc}")
        while parent is None or pid_alive(parent):
            settings = load_settings()
            state = _load(STATE, {"shots_at_last_cycle": 0})
            n = count_shots()
            new = n - int(state["shots_at_last_cycle"])
            if settings.get("play_only"):
                set_status(state="paused", detail="play_only=true in settings.json", spent=round(spent, 2))
            elif new < settings["learn_every_shots"]:
                set_status(state="idle", detail=f"next cycle in {settings['learn_every_shots'] - new} shots",
                           spent=round(spent, 2))
            elif spent + est_cycle > budget:
                set_status(state="budget reached", detail=f"spent ~${spent:.2f} of ${budget:.2f} this session",
                           spent=round(spent, 2))
            else:
                try:
                    log(f"cycle start ({n} shots total, {new} new)")
                    set_status(state="physics", detail="fitting sim to your real shots")
                    c1, msg1, physics_updated = step_physics(settings, backend)
                    log("  " + msg1)
                    set_status(state="noise", detail="matching planner confidence to real shots")
                    try:
                        msg_n, noise_updated = step_noise()
                    except Exception as exc:  # never let this block the cloud steps
                        msg_n, noise_updated = f"exec noise failed: {exc}", False
                        log("  " + msg_n)
                    physics_updated = physics_updated or noise_updated
                    last_sn = int(state.get("shots_at_last_shotnet", state["shots_at_last_cycle"]))
                    shotnet_every = int(settings.get("shotnet_every_shots", 100))
                    if should_run_shotnet(physics_updated, n, last_sn, shotnet_every):
                        set_status(state="self-play", detail=f"ShotNet self-play + training on {backend_label}",
                                   last_physics=msg1)
                        c2, msg2 = step_shotnet(settings, backend)
                        log("  " + msg2)
                        state["shots_at_last_shotnet"] = n
                    else:
                        rem = max(1, shotnet_every - (n - last_sn))
                        c2 = 0.0
                        msg2 = f"ShotNet skipped (physics unchanged; next in {rem} shots)"
                        log("  " + msg2)
                    spent += c1 + c2
                    est_cycle = max(0.03, c1 + c2)
                    state["shots_at_last_cycle"] = n
                    _write_atomic(STATE, json.dumps(state).encode("utf-8"))
                    set_status(state="idle", spent=round(spent, 2), last_physics=msg1, last_shotnet=msg2,
                               detail=f"cycle done (~${c1 + c2:.2f}); next in {settings['learn_every_shots']} shots")
                    log(f"cycle done, cost ~${c1 + c2:.2f}, session ~${spent:.2f}")
                except Exception as exc:
                    log("cycle failed: " + "".join(traceback.format_exception(exc))[-1500:])
                    set_status(state="error", detail=str(exc)[:200])
                    time.sleep(60)
            time.sleep(15)
    log("learner stopped (play.py exited)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
