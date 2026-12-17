"""Physics calibration: make the sim behave like the phone.

Two kinds of evidence, both collected automatically by play.py:
  1. trajectories (data/trajectories.jsonl): the striker's real launch direction / speed /
     slowdown, measured from high-rate frames -> angle bias, power curve, friction are set
     DIRECTLY (only with enough clean measurements; otherwise left alone).
  2. before/after boards (data/shots.jsonl): every shot is re-simulated; the remaining
     parameters are searched so simulated final boards match real ones.

A new physics set is only adopted if it predicts HELD-OUT shots better (enough of them).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize

from carrom_rl.config import BoardConfig
from carrom_rl.planner import Board, _build_world, board_distance, predict_post_board

# (name, lower bound, upper bound) of the searched parameters
PARAMS: list[tuple[str, float, float]] = [
    ("friction_decel", 0.40, 2.80),
    ("viscous_damping", 0.00, 0.45),
    ("coin_restitution", 0.70, 0.99),
    ("wall_restitution", 0.55, 0.99),
    ("min_shot_speed", 0.10, 0.75),
    ("max_shot_speed", 1.20, 3.60),
    ("power_gamma", 0.50, 1.80),
    ("power_mid_bias", -0.30, 0.30),
    ("striker_mass", 5.00, 20.0),
    ("pocket_radius", 0.028, 0.048),
    ("angle_bias_rad", -0.06, 0.06),
]
LO0 = np.array([p[1] for p in PARAMS])
HI0 = np.array([p[2] for p in PARAMS])
CAP = 0.12            # max per-coin position error counted (board units)
DIR_CAP = math.pi / 3  # coin direction errors beyond 60 deg count as fully wrong
PERTURB = [(0.0, 0.0), (0.004, 0.01), (-0.004, -0.01)]  # smooths the objective

# Adoption rules
MIN_HELDOUT = 20          # held-out shots needed to judge a new fit
MIN_IMPROVEMENT = 0.02    # held-out error must drop by >= 2% ...
# ... and held-out pocket agreement must not get worse.

# Direct-measurement rules
MIN_TRAJ_ANGLE = 10
MIN_TRAJ_FRICTION = 15
MIN_TRAJ_POWER = 30


# ----------------------------------------------------------------------------- data
def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# Shots fired with scrcpy touch injection (tried 2026-12-14) behave differently in the game: aim
# spread ~2.0 deg vs ~1.1 with ADB, launch ~15% faster. Learning only uses ADB-fired shots.
EXCLUDED_TOUCH = {"scrcpy"}


def same_touch(r: dict) -> bool:
    return r.get("touch", "adb") not in EXCLUDED_TOUCH


def load_trajectories(path: Path) -> list[dict]:
    return [r for r in _read_jsonl(path) if r.get("ok") and same_touch(r)]


def load_shots(shots_path: Path, traj_path: Path) -> tuple[list[dict], dict[str, int]]:
    """Shots usable for calibration (each with r["traj"] if measured)."""
    skipped = {"foul": 0, "obscured": 0, "unsettled": 0, "coin_returned": 0, "no_motion": 0}
    trajs = {t["traj_id"]: t for t in load_trajectories(traj_path)}
    out: list[dict] = []
    for r in _read_jsonl(shots_path):
        n_pre = len(r["pre_pucks"]) + (1 if r.get("pre_queen") else 0)
        n_post = len(r["post_pucks"]) + (1 if r.get("post_queen") else 0)
        if not same_touch(r):
            continue
        if r.get("obscured"):
            skipped["obscured"] += 1
        elif r.get("settled") is False:
            skipped["unsettled"] += 1
        elif r.get("foul"):
            skipped["foul"] += 1
        elif n_post > n_pre or (r.get("post_queen") and not r.get("pre_queen")):
            skipped["coin_returned"] += 1
        elif n_post == n_pre and board_distance(r["pre_pucks"], r["post_pucks"], CAP) < 0.01:
            skipped["no_motion"] += 1
        else:
            if r.get("traj_id") in trajs:
                r["traj"] = trajs[r["traj_id"]]
            out.append(r)
    return out, skipped


VIDEO_PHYSICS = Path("data/video/video_physics.json")
# table physics measured from full motion in screen recordings (analyze_video.py --fit-physics);
# when present these are held FIXED and only the launch (power curve, aim) is fitted to the bot's shots
VIDEO_TABLE_KEYS = ("friction_decel", "viscous_damping", "coin_restitution", "wall_restitution",
                    "striker_mass", "pocket_radius", "stop_speed")


def load_video_table(path: Path = VIDEO_PHYSICS) -> dict[str, float]:
    if not path.exists():
        return {}
    try:
        params = json.loads(path.read_text(encoding="utf-8")).get("params", {})
    except Exception:
        return {}
    return {k: float(params[k]) for k in VIDEO_TABLE_KEYS if k in params}


# ----------------------------------------------------------------------------- param vectors
def vec_to_cfg(base: BoardConfig, v: np.ndarray) -> BoardConfig:
    return replace(base, **{name: float(x) for (name, _, _), x in zip(PARAMS, v)})


def cfg_to_vec(cfg: BoardConfig) -> np.ndarray:
    return np.array([float(getattr(cfg, name)) for name, _, _ in PARAMS])


def bounds_with_fixed(fixed: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = LO0.copy(), HI0.copy()
    for k, (name, _, _) in enumerate(PARAMS):
        if name in fixed:
            lo[k] = hi[k] = float(fixed[name])
    return lo, hi


def to_unit(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    span = hi - lo
    return np.where(span > 0, (np.clip(v, lo, hi) - lo) / np.where(span > 0, span, 1.0), 0.0)


def physics_dict(cfg: BoardConfig) -> dict[str, float]:
    """All float physics fields of a BoardConfig (what models/physics.json stores)."""
    return {f.name: float(getattr(cfg, f.name)) for f in fields(cfg) if isinstance(getattr(cfg, f.name), float)}


# ----------------------------------------------------------------------------- direct measurements
def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fit_launch(trajs: list[dict], base: BoardConfig) -> tuple[dict[str, float], list[str]]:
    """Launch params measured directly from real striker motion, only where the evidence is solid."""
    fitted: dict[str, float] = {}
    lines: list[str] = []
    st = [t for t in trajs if t.get("striker")]

    bias = [_wrap(t["striker"]["dir_rad"] - (t["action"][1] - t["angle_bias_used"])) for t in st]
    if len(bias) >= MIN_TRAJ_ANGLE:
        b = float(np.median(bias))
        mad = float(np.median(np.abs(np.array(bias) - b)))
        if abs(b) < 0.06:
            fitted["angle_bias_rad"] = b
            lines.append(f"angle bias {math.degrees(b):+.2f} deg (spread {math.degrees(mad):.2f}, n={len(bias)})")
    else:
        lines.append(f"angle bias: waiting for data ({len(bias)}/{MIN_TRAJ_ANGLE} measured launches)")

    pts = [(t["striker"]["v_first"], t["striker"]["decel"]) for t in st
           if t["striker"].get("decel") is not None and 0.2 < t["striker"]["decel"] < 6.0]
    f_est, c_est = base.friction_decel, base.viscous_damping
    if len(pts) >= MIN_TRAJ_FRICTION:
        v, a = np.array(pts).T
        A = np.stack([np.ones_like(v), v], axis=1)
        res = least_squares(lambda x: A @ x - a, [f_est, c_est], bounds=([0.2, 0.0], [4.0, 0.45]),
                            loss="soft_l1", f_scale=0.5)
        f_new, c_new = (float(x) for x in res.x)
        if 0.21 < f_new < 3.9:
            f_est, c_est = f_new, c_new
            fitted["friction_decel"], fitted["viscous_damping"] = f_est, c_est
            lines.append(f"friction {f_est:.3f} + {c_est:.3f}*v (n={len(pts)})")
    else:
        lines.append(f"friction: waiting for data ({len(pts)}/{MIN_TRAJ_FRICTION} long striker runs)")

    pv = []
    for t in st:
        ts = np.asarray(t["striker"].get("seg_t") or [], dtype=float)
        ss = np.asarray(t["striker"].get("seg_s") or [], dtype=float)
        if len(ts) < 3:
            continue
        a = f_est + c_est * max(0.0, t["striker"]["v_first"])
        A = np.stack([np.ones_like(ts), ts], axis=1)
        (d0, v1), *_ = np.linalg.lstsq(A, ss + 0.5 * a * ts * ts, rcond=None)
        if v1 > 0.05:
            pv.append((t["action"][2], math.sqrt(max(0.0, v1 * v1 + 2.0 * a * max(0.0, d0)))))
    if len(pv) >= MIN_TRAJ_POWER and np.std([p for p, _ in pv]) > 0.10:
        P, V = np.array(pv).T

        def model(x: np.ndarray) -> np.ndarray:
            vmin, vmax, g, mb = x
            return vmin + np.clip(P ** g + mb * 4.0 * P * (1.0 - P), 0.0, 1.15) * (vmax - vmin)

        lo, hi = np.array([0.05, 0.8, 0.4, -0.4]), np.array([1.2, 6.0, 2.5, 0.4])
        x0 = np.clip([base.min_shot_speed, base.max_shot_speed, base.power_gamma, base.power_mid_bias], lo, hi)
        res = least_squares(lambda x: model(x) - V, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.1)
        rms = float(np.sqrt(np.mean((model(res.x) - V) ** 2)))
        at_bound = bool(np.any(np.abs(res.x - lo) < 0.02 * (hi - lo)) or np.any(np.abs(res.x - hi) < 0.02 * (hi - lo)))
        if rms < 0.12 and not at_bound:
            for name, val in zip(("min_shot_speed", "max_shot_speed", "power_gamma", "power_mid_bias"), res.x):
                fitted[name] = float(val)
            lines.append(f"power curve {res.x[0]:.2f}..{res.x[1]:.2f} m/s-ish (rms {rms:.3f}, n={len(pv)})")
        else:
            lines.append(f"power curve: fit not trustworthy yet (rms {rms:.3f}, at_bound={at_bound}, n={len(pv)})")
    else:
        lines.append(f"power curve: waiting for data ({len(pv)}/{MIN_TRAJ_POWER} measured speeds)")
    return fitted, lines


# ----------------------------------------------------------------------------- objective
def coin_direction_error(cfg: BoardConfig, r: dict, ang: float) -> float:
    coins = [c for c in r["traj"]["coins"] if c["n_pts"] >= 3][:3]
    if not coins:
        return 0.0
    pre = [tuple(p) for p in r["pre_pucks"]]
    q = tuple(r["pre_queen"]) if r.get("pre_queen") else None
    w, _, _, _ = _build_world(cfg, Board(own=pre, opp=[], queen=q, must_cover=False))
    b_pos = cfg.pos_from_baseline_x(r["striker_x"]) if r.get("striker_x") is not None else r["action"][0]
    first_v = w.shoot(b_pos, ang, r["action"][2], record_first_velocity=True).first_velocity or {}
    errs = []
    for c in coins:
        v = first_v.get(c["idx"] + 1)
        errs.append(CAP if v is None else CAP * min(abs(_wrap(math.atan2(v[1], v[0]) - c["dir_rad"])), DIR_CAP) / DIR_CAP)
    return float(np.mean(errs))


def shot_error(cfg: BoardConfig, r: dict) -> tuple[float, int]:
    """(board mismatch for one real shot, 1 if the sim pots the same number of coins)."""
    pre = [tuple(p) for p in r["pre_pucks"]]
    pre_q = tuple(r["pre_queen"]) if r.get("pre_queen") else None
    real = [tuple(p) for p in r["post_pucks"]]
    real_q = tuple(r["post_queen"]) if r.get("post_queen") else None
    b_pos, ang_cmd, pwr = r["action"]
    ang = ang_cmd - float(r.get("angle_bias_used", 0.0)) + cfg.angle_bias_rad
    errs, agree = [], 0
    for k, (da, dp) in enumerate(PERTURB):
        sim, sim_q, _ = predict_post_board(cfg, pre, pre_q, r.get("striker_x"), b_pos, ang + da,
                                           float(np.clip(pwr + dp, 0.1, 1.0)))
        e = board_distance(sim, real, CAP)
        if (sim_q is None) != (real_q is None):
            e += CAP
        elif sim_q is not None:
            e += min(CAP, float(np.hypot(sim_q[0] - real_q[0], sim_q[1] - real_q[1])))
        errs.append(e)
        if k == 0:
            real_pk = len(pre) - len(real) + (1 if (pre_q and not real_q) else 0)
            sim_pk = len(pre) - len(sim) + (1 if (pre_q and not sim_q) else 0)
            agree = int(real_pk == sim_pk)
    err = float(np.mean(errs))
    if r.get("traj") and r["traj"].get("coins"):
        err += coin_direction_error(cfg, r, ang)
    return err, agree


_RECORDS: list[dict] = []
_BASE: BoardConfig | None = None


def init_worker(records: list[dict], base: BoardConfig) -> None:
    global _RECORDS, _BASE
    _RECORDS, _BASE = records, base


def _eval_shard(args: tuple[np.ndarray, list[int]]) -> tuple[float, int]:
    v, idxs = args
    cfg = vec_to_cfg(_BASE, v)  # type: ignore[arg-type]
    tot, agree = 0.0, 0
    for i in idxs:
        e, a = shot_error(cfg, _RECORDS[i])
        tot += e
        agree += a
    return tot, agree


class Objective:
    """Mean error over a set of shots, evaluated in a process pool (search in unit coords)."""

    def __init__(self, pool: ProcessPoolExecutor, idxs: list[int], n_workers: int, lo: np.ndarray, hi: np.ndarray):
        self.pool, self.lo, self.hi = pool, lo, hi
        self.n = max(1, len(idxs))
        self.shards = [idxs[i::n_workers] for i in range(n_workers) if idxs[i::n_workers]]
        self.calls = 0

    def stats(self, v: np.ndarray) -> tuple[float, float]:
        res = list(self.pool.map(_eval_shard, [(v, s) for s in self.shards]))
        return sum(r[0] for r in res) / self.n, sum(r[1] for r in res) / self.n

    def __call__(self, u: np.ndarray) -> float:
        self.calls += 1
        return self.stats(self.lo + np.clip(u, 0.0, 1.0) * (self.hi - self.lo))[0]


def split_indices(n: int, val_frac: float = 0.25, seed: int = 0) -> tuple[list[int], list[int]]:
    order = np.random.default_rng(seed).permutation(n).tolist()
    n_val = int(round(val_frac * n))
    return order[:n_val], order[n_val:]


def fit_from_start(objective: Objective, u_start: np.ndarray, rng: np.random.Generator,
                   random_samples: int, max_evals: int) -> tuple[np.ndarray, float]:
    """Random search around u_start, then Nelder-Mead (unit coords)."""
    d = len(u_start)
    best_u, best_f = np.clip(u_start, 0.0, 1.0), objective(u_start)
    for i in range(random_samples):
        scale = 0.25 if i < random_samples // 2 else 0.10
        u = np.clip(best_u + rng.uniform(-scale, scale, size=d), 0.0, 1.0)
        f = objective(u)
        if f < best_f:
            best_u, best_f = u, f
    simplex = [best_u] + [np.clip(best_u + 0.06 * np.eye(d)[k], 0.0, 1.0) for k in range(d)]
    res = minimize(objective, best_u, method="Nelder-Mead",
                   options={"maxfev": max_evals, "initial_simplex": np.array(simplex), "xatol": 1e-3, "fatol": 1e-5})
    return (np.clip(res.x, 0.0, 1.0), float(res.fun)) if res.fun < best_f else (best_u, float(best_f))


def heldout_stats(records: list[dict], cfg: BoardConfig, idxs: list[int]) -> tuple[float, float]:
    """(mean error, pocket agreement %) on the given shots (single process, used for the verdict)."""
    res = [shot_error(cfg, records[i]) for i in idxs]
    return float(np.mean([e for e, _ in res])), 100.0 * float(np.mean([a for _, a in res]))
