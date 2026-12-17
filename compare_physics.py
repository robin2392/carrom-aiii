"""Read-only: replay every recorded real shot in the OLD sim and the NEW game-exact sim and compare.

Run with the project's Python 3.10:
    "C:\\Users\\Rojan Roy\\AppData\\Local\\Programs\\Python\\Python310\\python.exe" compare_physics.py

Nothing is changed: models/physics.json, the planner and the bot are untouched. The report is printed
and saved to data/physics_compare.txt.

Metrics (lower error / higher agreement = better), all on the same shots:
  board error   mean optimal-assignment distance between simulated and real final coin positions
                (per coin capped at 0.12 board widths; same measure calibration uses, x100 for reading)
  pots agree    % of shots where the sim pots the same NUMBER of coins as the real shot
  pot/no-pot    % of shots where the sim gets "did anything go in" right
  coin dir err  for shots with a measured clip: angle between the first real and simulated coin direction
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from carrom_rl.calibration import CAP, PERTURB, load_shots
from carrom_rl.config import BoardConfig, load_board_config
from carrom_rl.game_physics import GamePhysicsWorld
from carrom_rl.physics import PhysicsWorld, PieceType
from carrom_rl.planner import board_distance

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "physics_compare.txt"

VARIANTS = {
    "OLD (models/physics.json)": ("old", {}),
    "NEW delhi_lounge, gate": ("new", {"table": "delhi_lounge", "pocket_rule": "gate"}),
    "NEW delhi_lounge, radius only": ("new", {"table": "delhi_lounge", "pocket_rule": "radius"}),
    "NEW standard (small holes), gate": ("new", {"table": "standard", "pocket_rule": "gate"}),
}


def make_world(kind: str, cfg: BoardConfig, opts: dict):
    return PhysicsWorld(cfg) if kind == "old" else GamePhysicsWorld(cfg, **opts)


def replay(kind: str, opts: dict, cfg: BoardConfig, r: dict, d_ang: float = 0.0, d_pow: float = 0.0,
           record_first_velocity: bool = False):
    pre = [tuple(p) for p in r["pre_pucks"]]
    q = tuple(r["pre_queen"]) if r.get("pre_queen") else None
    pos = [list(p) for p in pre] + ([list(q)] if q else [])
    types = [int(PieceType.PUCK)] * len(pre) + ([int(PieceType.QUEEN)] if q else [])
    w = make_world(kind, cfg, opts)
    w.reset(np.asarray(pos, dtype=np.float64).reshape(-1, 2), np.asarray(types, dtype=np.int32))
    b_pos, ang_cmd, pwr = r["action"]
    if r.get("striker_x") is not None:
        b_pos = cfg.pos_from_baseline_x(r["striker_x"])
    ang = ang_cmd - float(r.get("angle_bias_used", 0.0)) + cfg.angle_bias_rad + d_ang
    res = w.shoot(b_pos, ang, float(np.clip(pwr + d_pow, 0.1, 1.0)), record_first_velocity=record_first_velocity)
    n = len(pre)
    post = [(float(w.pos[i, 0]), float(w.pos[i, 1])) for i in range(1, 1 + n) if w.active[i]]
    post_q = (float(w.pos[1 + n, 0]), float(w.pos[1 + n, 1])) if (q and w.active[1 + n]) else None
    return post, post_q, res


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def score_shot(args):
    name, kind, opts, r = args
    cfg = load_board_config(ROOT / "models" / "physics.json")
    real = [tuple(p) for p in r["post_pucks"]]
    real_q = tuple(r["post_queen"]) if r.get("post_queen") else None
    pre_n = len(r["pre_pucks"]) + (1 if r.get("pre_queen") else 0)
    real_pk = pre_n - len(real) - (1 if real_q else 0)
    errs = []
    sim_pk = 0
    for k, (da, dp) in enumerate(PERTURB):
        sim, sim_q, _ = replay(kind, opts, cfg, r, da, dp)
        e = board_distance(sim, real, CAP)
        if (sim_q is None) != (real_q is None):
            e += CAP
        elif sim_q is not None:
            e += min(CAP, float(np.hypot(sim_q[0] - real_q[0], sim_q[1] - real_q[1])))
        errs.append(e)
        if k == 0:
            sim_pk = pre_n - len(sim) - (1 if sim_q else 0)
    dir_err = None
    coins = [c for c in (r.get("traj") or {}).get("coins", []) if c.get("n_pts", 0) >= 3][:3]
    if coins:
        _, _, res = replay(kind, opts, cfg, r, record_first_velocity=True)
        fv = res.first_velocity or {}
        ds = []
        for c in coins:
            v = fv.get(c["idx"] + 1)
            ds.append(math.pi / 3 if v is None else min(abs(_wrap(math.atan2(v[1], v[0]) - c["dir_rad"])), math.pi / 3))
        dir_err = float(np.mean(ds))
    return name, float(np.mean(errs)), int(sim_pk == real_pk), int((sim_pk > 0) == (real_pk > 0)), dir_err, pre_n


# ----------------------------------------------------------------------------- measured-launch test
# Uses the striker's ACTUAL launch (direction + speed measured from the shot clip) instead of the
# commanded swipe, so swipe wobble is removed and only the physics is compared. Each sim gets its own
# best launch speed: the speed whose striker-alone slowdown (in that sim's own friction model) best
# matches the measured distance-vs-time of the striker before it hits anything.
from scipy.optimize import least_squares  # noqa: E402

GS, KF = 74.0, 0.7


def _dist_new(v0: float, t: np.ndarray) -> np.ndarray:
    """Striker distance (canonical) after real time t in the game model; v0 in canonical/real-s."""
    v = v0 * GS / KF
    tg = KF * t
    ts = v / 686.0
    v1 = v * 5.0 / 7.0
    roll = 0.12 * 0.7 * 980.0
    d = np.where(tg < ts, v * tg - 98.0 * tg * tg,
                 v * ts - 98.0 * ts * ts + v1 * (tg - ts) - 0.5 * roll * (tg - ts) ** 2)
    return d / GS


def _dist_old(cfg: BoardConfig):
    f, c = cfg.friction_decel, max(cfg.viscous_damping, 1e-6)

    def d(v0: float, t: np.ndarray) -> np.ndarray:
        return ((v0 + f / c) * (1.0 - np.exp(-c * t))) / c - f * t / c
    return d


def fit_launch_speed(dist_fn, seg_t, seg_s) -> float | None:
    T, S = np.asarray(seg_t, float), np.asarray(seg_s, float)
    if len(T) < 3:
        return None
    r = least_squares(lambda x: dist_fn(x[0], T + x[1]) - S, [2.0, 0.02], bounds=([0.1, 0.0], [5.0, 0.15]))
    if np.sqrt(np.mean(r.fun ** 2)) > 0.01:
        return None
    return float(r.x[0])


def score_measured(args):
    name, kind, opts, r = args
    cfg = load_board_config(ROOT / "models" / "physics.json")
    st = r["traj"]["striker"]
    v0 = fit_launch_speed(_dist_new if kind == "new" else _dist_old(cfg), st["seg_t"], st["seg_s"])
    if v0 is None:
        return None
    pre = [tuple(p) for p in r["pre_pucks"]]
    q = tuple(r["pre_queen"]) if r.get("pre_queen") else None
    pos = [list(p) for p in pre] + ([list(q)] if q else [])
    types = [int(PieceType.PUCK)] * len(pre) + ([int(PieceType.QUEEN)] if q else [])
    w = make_world(kind, cfg, opts)
    w.reset(np.asarray(pos, dtype=np.float64).reshape(-1, 2), np.asarray(types, dtype=np.int32))
    sx = r["striker_x"] if r.get("striker_x") is not None else st["rest"][0]
    sy = float(w.pos[0, 1]) if kind == "new" else cfg.baseline_y
    d = st["dir_rad"]
    w.launch_from((sx, sy), (v0 * math.cos(d), v0 * math.sin(d)))
    n = len(pre)
    sim = [(float(w.pos[i, 0]), float(w.pos[i, 1])) for i in range(1, 1 + n) if w.active[i]]
    sim_q = (float(w.pos[1 + n, 0]), float(w.pos[1 + n, 1])) if (q and w.active[1 + n]) else None
    real = [tuple(p) for p in r["post_pucks"]]
    real_q = tuple(r["post_queen"]) if r.get("post_queen") else None
    e = board_distance(sim, real, CAP)
    if (sim_q is None) != (real_q is None):
        e += CAP
    elif sim_q is not None:
        e += min(CAP, float(np.hypot(sim_q[0] - real_q[0], sim_q[1] - real_q[1])))
    pre_n = n + (1 if q else 0)
    real_pk = pre_n - len(real) - (1 if real_q else 0)
    sim_pk = pre_n - len(sim) - (1 if sim_q else 0)
    return name, float(e), int(sim_pk == real_pk), int((sim_pk > 0) == (real_pk > 0)), None, pre_n, r["traj_id"]


def main() -> None:
    shots, skipped = load_shots(ROOT / "data" / "shots.jsonl", ROOT / "data" / "trajectories.jsonl")
    lines = [f"Shots replayed: {len(shots)}  (skipped: {skipped})", ""]
    jobs = [(name, kind, opts, r) for name, (kind, opts) in VARIANTS.items() for r in shots]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(score_shot, jobs, chunksize=8))
    by = {name: [x for x in results if x[0] == name] for name in VARIANTS}

    def summary(rows):
        err = 100 * np.mean([x[1] for x in rows])
        agree = 100 * np.mean([x[2] for x in rows])
        potnp = 100 * np.mean([x[3] for x in rows])
        dirs = [x[4] for x in rows if x[4] is not None]
        d = f"{math.degrees(np.mean(dirs)):5.1f} deg (n={len(dirs)})" if dirs else "   n/a"
        return err, agree, potnp, d

    header = f"{'variant':36s} {'board err':>9s} {'pots agree':>10s} {'pot/no-pot':>10s}   coin dir err"
    for label, filt in [("ALL SHOTS", lambda x: True), ("CROWDED (>= 14 coins)", lambda x: x[5] >= 14),
                        ("SPARSE (< 14 coins)", lambda x: x[5] < 14)]:
        lines.append(f"== {label} ==")
        lines.append(header)
        for name, rows in by.items():
            rows = [x for x in rows if filt(x)]
            if not rows:
                continue
            err, agree, potnp, d = summary(rows)
            lines.append(f"{name:36s} {err:9.2f} {agree:9.1f}% {potnp:9.1f}%   {d}   (n={len(rows)})")
        lines.append("")
    # measured-launch test (swipe wobble removed)
    meas = [r for r in shots if (r.get("traj") or {}).get("striker") and r["traj"]["striker"].get("seg_t")]
    jobs = [(name, kind, opts, r) for name, (kind, opts) in VARIANTS.items() for r in meas]
    with ProcessPoolExecutor(max_workers=6) as pool:
        mres = [x for x in pool.map(score_measured, jobs, chunksize=8) if x is not None]
    common = set.intersection(*[{x[6] for x in mres if x[0] == name} for name in VARIANTS])
    lines.append(f"== MEASURED LAUNCH (real striker direction + speed from the clip; n={len(common)}) ==")
    lines.append(header)
    for name in VARIANTS:
        rows = [x for x in mres if x[0] == name and x[6] in common]
        if rows:
            err, agree, potnp, _ = summary(rows)
            lines.append(f"{name:36s} {err:9.2f} {agree:9.1f}% {potnp:9.1f}%")
    lines.append("")
    names = list(VARIANTS)
    base = by[names[0]]
    for name in names[1:]:
        better = sum(1 for a, b in zip(base, by[name]) if b[1] < a[1] - 1e-9)
        worse = sum(1 for a, b in zip(base, by[name]) if b[1] > a[1] + 1e-9)
        lines.append(f"{name}: better than OLD on {better} shots, worse on {worse}")
    text = "\n".join(lines)
    print(text)
    OUT.write_text(text + "\n", encoding="utf-8")
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
