"""Fit the TABLE physics (friction, damping, bounces, collisions, masses, pockets) to full motion in a video.

For every shot in a 60 fps screen recording:
  - start state: real coin positions just before the shot + the striker's real position and launch
    velocity, measured from the first frames of its motion (no swipe/power guessing needed),
  - target: real positions of the striker and all coins every 0.1 s for up to 3 s.
The sim replays the shot from that start state. The error only looks at pieces that MOVED (in the sim or
in reality): each moved sim coin must have a real coin nearby at the same moment and vice versa (nearest
neighbour, so coin identities are not needed and detection gaps on still coins don't matter), plus the
striker's distance. Physics parameters are searched
to minimise it on 75% of the shots and judged on the other 25%.

Used by analyze_video.py --fit-physics (search runs on Modal via cloud_video.py).
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from carrom_rl.config import BoardConfig

SNAP_DT = 0.1           # compare every 0.1 s
HORIZON_S = 2.0         # up to 2 s after launch (later motion is chaotic: errors saturate)
CAP = 0.06              # per-piece error cap (board units)
SIM_DT = 1.0 / 120.0

# Table physics searched from video (name, lower, upper). Launch power mapping is NOT here: the video
# gives the real launch velocity directly.
PARAMS: list[tuple[str, float, float]] = [
    ("friction_decel", 0.0, 3.0),
    ("viscous_damping", 0.0, 3.0),
    ("coin_restitution", 0.50, 0.99),
    ("wall_restitution", 0.40, 0.99),
    ("striker_mass", 3.0, 20.0),
    ("pocket_radius", 0.028, 0.050),
    ("stop_speed", 0.002, 0.05),
]
LO = np.array([p[1] for p in PARAMS])
HI = np.array([p[2] for p in PARAMS])


def vec_to_phys(base: dict, u: np.ndarray) -> dict:
    v = LO + np.clip(u, 0.0, 1.0) * (HI - LO)
    out = dict(base)
    out.update({name: float(x) for (name, _, _), x in zip(PARAMS, v)})
    return out


def phys_to_unit(phys: dict) -> np.ndarray:
    v = np.array([float(phys[name]) for name, _, _ in PARAMS])
    return np.clip((v - LO) / (HI - LO), 0.0, 1.0)


# ----------------------------------------------------------------------------- shots from detections
def _coins(f: np.ndarray) -> np.ndarray:
    return f[(f[:, 3] == 0) | (f[:, 3] == 2)][:, :2] if len(f) else np.zeros((0, 2))


def _queen(f: np.ndarray):
    q = f[f[:, 3] == 2] if len(f) else f
    return None if not len(q) else tuple(q[int(np.argmax(q[:, 4])), :2])


def extract_shots(t: np.ndarray, frames: list[np.ndarray], striker: np.ndarray) -> list[dict]:
    """Cut the recording into shots with start state + observations (all plain lists, JSON/pickle friendly)."""
    n = len(t)

    def on_base(p) -> bool:
        return (0.10 <= p[1] <= 0.23 or 0.77 <= p[1] <= 0.90) and 0.14 <= p[0] <= 0.86

    # a launch = striker resting on a baseline for >= 0.25 s, then moving
    launches = []
    rest_run = 0
    i = 1
    while i < n - 6:
        p, q = striker[i], striker[i - 1]
        if np.isnan(p[0]) or not on_base(p):
            rest_run = 0
            i += 1
            continue
        if not np.isnan(q[0]) and math.hypot(*(p - q)) < 0.003:
            rest_run += 1
        elif np.isnan(q[0]):
            pass
        else:
            rest_run = 0
        if rest_run >= 15:
            # next detected frame (the moving striker is often blurred out for a few frames)
            j = i + 1
            while j < min(n, i + 6) and np.isnan(striker[j, 0]):
                j += 1
            if j < n and not np.isnan(striker[j, 0]):
                dist = math.hypot(*(striker[j] - striker[i]))
                if 0.006 <= dist < 0.15 * (j - i):
                    launches.append((i, j))
                    rest_run = 0
                    i = j + 30
                    continue
        i += 1

    shots = []
    for k, (i_rest, j) in enumerate(launches):
        # start board: the fullest of the last few still frames
        cand = [ii for ii in range(max(0, i_rest - 5), i_rest + 1)]
        f_best = max(cand, key=lambda ii: len(_coins(frames[ii])))
        coins0 = _coins(frames[f_best])
        q0 = _queen(frames[f_best])
        # launch velocity from the first moving frames (straight line, before any coin moves)
        idx = [j]
        for m in range(j + 1, min(n, j + 10)):
            if np.isnan(striker[m, 0]):
                continue  # blurred frame: skip, keep collecting
            if len(idx) >= 2:
                d1 = striker[idx[-1]] - striker[idx[-2]]
                d2 = striker[m] - striker[idx[-1]]
                if float(d1 @ d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-12) < 0.995:
                    break
            idx.append(m)
        if len(idx) < 3:
            continue
        tt = t[idx] - t[j]
        A = np.stack([np.ones_like(tt), tt], axis=1)
        coef, *_ = np.linalg.lstsq(A, striker[idx], rcond=None)
        p0, v0 = coef[0], coef[1]
        if not (0.05 < np.linalg.norm(v0) < 6.0):
            continue
        # a real shot goes INTO the board; sideways motion along the baseline is the player positioning the slider
        into = v0[1] if p0[1] < 0.5 else -v0[1]
        if into < 0.25 * np.linalg.norm(v0):
            continue
        # skip if the striker already overlaps a coin at the start (collision already under way)
        if len(coins0) and np.min(np.hypot(coins0[:, 0] - p0[0], coins0[:, 1] - p0[1])) < 0.036 + 0.027:
            continue
        t_end = t[j] + HORIZON_S
        if k + 1 < len(launches):
            t_end = min(t_end, t[launches[k + 1][0]] - 0.15)
        obs = []
        for s in range(1, int(HORIZON_S / SNAP_DT) + 1):
            ts = t[j] + s * SNAP_DT
            if ts > t_end:
                break
            fi = int(np.clip(np.searchsorted(t, ts), 0, n - 1))
            if fi > 0 and abs(t[fi - 1] - ts) < abs(t[fi] - ts):
                fi -= 1
            sp = striker[fi]
            obs.append({"step": int(round(s * SNAP_DT / SIM_DT)),
                        "coins": _coins(frames[fi]).round(5).tolist(),
                        "striker": None if np.isnan(sp[0]) else [round(float(sp[0]), 5), round(float(sp[1]), 5)]})
        if len(obs) < 3:
            continue
        coins_wo_q = [c for c in coins0.round(5).tolist() if q0 is None or math.hypot(c[0] - q0[0], c[1] - q0[1]) > 1e-6]
        shots.append({"t": float(t[j]), "coins": coins_wo_q, "queen": None if q0 is None else [float(q0[0]), float(q0[1])],
                      "p0": [float(p0[0]), float(p0[1])], "v0": [float(v0[0]), float(v0[1])], "obs": obs})
    return shots


# ----------------------------------------------------------------------------- loss
def _match_err(a: np.ndarray, b: np.ndarray) -> float:
    """Optimal-assignment error between two point sets, capped per piece; unmatched cost CAP."""
    if len(a) == 0 and len(b) == 0:
        return 0.0
    if len(a) == 0 or len(b) == 0:
        return CAP * max(len(a), len(b))
    from scipy.optimize import linear_sum_assignment

    D = np.minimum(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1), CAP)
    r, c = linear_sum_assignment(D)
    return float(D[r, c].sum() + CAP * abs(len(a) - len(b)))


MOVED = 0.012  # a coin farther than this from its start position counts as moved


def _nn_cost(a: np.ndarray, b: np.ndarray) -> float:
    """Sum over points in a of the (capped) distance to the nearest point in b."""
    if len(a) == 0:
        return 0.0
    if len(b) == 0:
        return CAP * len(a)
    return float(np.minimum(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1), axis=1), CAP).sum())


def shot_loss(cfg: BoardConfig, shot: dict) -> tuple[float, float]:
    """(mean error per moving piece over time, pocket-count agreement 0/1) for one video shot."""
    from carrom_rl.physics import PhysicsWorld, PieceType

    coins = [list(c) for c in shot["coins"]]
    types = [int(PieceType.PUCK)] * len(coins)
    if shot["queen"] is not None:
        coins.append(list(shot["queen"]))
        types.append(int(PieceType.QUEEN))
    w = PhysicsWorld(cfg)
    w.reset(np.asarray(coins, dtype=np.float64).reshape(-1, 2), np.asarray(types, dtype=np.int32))
    last_step = shot["obs"][-1]["step"]
    snap_every = int(round(SNAP_DT / SIM_DT))
    res = w.launch_from(shot["p0"], shot["v0"], snapshot_every=snap_every, max_steps=last_step)
    snaps = {s[0]: s for s in (res.snapshots or [])}
    final = (None, list(w.pos[:, 0]), list(w.pos[:, 1]), list(w.active))
    start = np.asarray(coins, dtype=np.float64).reshape(-1, 2)
    errs = []
    for ob in shot["obs"]:
        _, xs, ys, act = snaps.get(ob["step"], final)
        sim_all = np.array([[xs[i], ys[i]] for i in range(1, len(xs)) if act[i]]).reshape(-1, 2)
        sim_moved = np.array([[xs[i], ys[i]] for i in range(1, len(xs))
                              if act[i] and math.hypot(xs[i] - start[i - 1, 0], ys[i] - start[i - 1, 1]) > MOVED]).reshape(-1, 2)
        sim_gone = [i for i in range(1, len(xs)) if not act[i]]
        real = np.asarray(ob["coins"], dtype=np.float64).reshape(-1, 2)
        if len(real) and len(start):
            d0 = np.min(np.linalg.norm(real[:, None, :] - start[None, :, :], axis=-1), axis=1)
            real_moved = real[d0 > MOVED]
        else:
            real_moved = real
        e = _nn_cost(sim_moved, real) + _nn_cost(real_moved, sim_all) + CAP * 0.5 * len(sim_gone) * 0  # pockets via counts below
        n_pieces = len(sim_moved) + len(real_moved)
        if ob["striker"] is not None:
            e += CAP if not act[0] else min(CAP, math.hypot(xs[0] - ob["striker"][0], ys[0] - ob["striker"][1]))
            n_pieces += 1
        if n_pieces:
            errs.append(e / n_pieces)
    n0 = len(coins)
    real_end = int(np.median([len(o["coins"]) for o in shot["obs"][-3:]]))
    sim_end = sum(1 for i in range(1, len(final[3])) if final[3][i])
    return (float(np.mean(errs)) if errs else 0.0), float((n0 - real_end) == (n0 - sim_end))


def total_loss(phys: dict, shots: list[dict]) -> tuple[float, float]:
    valid = {f for f in BoardConfig.__dataclass_fields__}
    cfg = replace(BoardConfig(), **{k: float(v) for k, v in phys.items() if k in valid})
    res = [shot_loss(cfg, s) for s in shots]
    return float(np.mean([r[0] for r in res])), 100.0 * float(np.mean([r[1] for r in res]))


# ----------------------------------------------------------------------------- search (one restart)
_SHOTS: list[dict] = []


def _init(shots):
    global _SHOTS
    _SHOTS = shots


def _part_loss(args) -> list[float]:
    phys, idx = args
    valid = {f for f in BoardConfig.__dataclass_fields__}
    cfg = replace(BoardConfig(), **{k: float(v) for k, v in phys.items() if k in valid})
    return [shot_loss(cfg, _SHOTS[i])[0] for i in idx]


def fit_restart(shots: list[dict], base_phys: dict, u_start: list[float], seed: int,
                max_evals: int = 250, workers: int = 4) -> dict:
    """Random probes around u_start, then Nelder-Mead in the unit cube. Returns best params + train loss."""
    from concurrent.futures import ProcessPoolExecutor

    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    parts = [list(range(k, len(shots), workers)) for k in range(workers)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(shots,)) as pool:
        cache: dict[tuple, float] = {}

        def f(u):
            u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
            key = tuple(np.round(u, 5))
            if key not in cache:
                phys = vec_to_phys(base_phys, u)
                cache[key] = float(np.mean(sum(pool.map(_part_loss, [(phys, p) for p in parts]), [])))
            return cache[key]

        u0 = np.asarray(u_start, dtype=float)
        best_u, best = u0, f(u0)
        for _ in range(20):
            u = np.clip(u0 + rng.normal(0, 0.15, size=len(u0)), 0, 1)
            v = f(u)
            if v < best:
                best_u, best = u, v
        r = minimize(f, best_u, method="Nelder-Mead",
                     options={"maxfev": max_evals, "xatol": 1e-3, "fatol": 1e-6, "initial_simplex": None})
        u_fit = np.clip(r.x, 0, 1)
        loss = f(u_fit)
        if loss > best:
            u_fit, loss = best_u, best
    return {"u": u_fit.tolist(), "phys": vec_to_phys(base_phys, u_fit), "train_loss": loss, "evals": len(cache)}
