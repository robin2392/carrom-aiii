"""Learn the planner's execution noise from real shots, so its confidence matches reality.

The planner judges a shot by replaying it with random "shaky hands" noise. If that noise is too
small, it trusts fragile shots that look perfect in the sim but miss on the phone (overconfident);
too large, and it avoids good shots (overcautious).

Here every real shot is re-simulated from its recorded board with the executed action, at several
noise levels (one scale factor on a fixed shape, common random numbers). For each level we get a
predicted probability that the shot pots (own coin, no foul) and compare with what really happened.

The level is chosen by RANKING quality (AUC: does the sim give higher chances to the shots that really
went in?), because that is what picking the best shot needs. More noise always lowers the overall
predicted rate (Brier keeps improving when the sim is optimistic), but past a point it blurs the
difference between good and bad shots, so Brier alone would push the noise too high.
On the first 250 shots: AUC 0.69 noiseless, 0.74 at x1, 0.76 at x2, 0.73 at x4.

Runs locally on the PC (cheap: ~1 minute), from the learner every cycle and from diagnose.py.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from carrom_rl.config import BoardConfig, RewardConfig

SHAPE = np.array([0.008, 0.012, 0.040])  # (baseline_pos, angle_rad, power) at scale 1.0
SCALES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
ROLLOUTS = 16
MIN_SHOTS = 60
MAX_SHOTS = 250
MIN_GAIN = 0.005  # smoothed-AUC improvement needed to change the noise


def usable_shots(shots_path: Path, device: str | None = None) -> list[dict]:
    """Real shots with a full board + plan record (newest MAX_SHOTS), optionally filtered by device."""
    if not shots_path.exists():
        return []
    out = []
    for ln in shots_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if "pre_own" not in r or "pocketed" not in r or r.get("obscured") or not r.get("settled", True):
            continue
        if device is not None and r.get("device") != device:
            continue
        if r.get("touch", "adb") == "scrcpy":
            continue  # different touch method (see calibration.EXCLUDED_TOUCH)
        if r.get("break_test"):
            continue  # opening breaks are judged separately (repeatability test)
        out.append(r)
    return out[-MAX_SHOTS:]


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Probability that a random real success got a higher predicted chance than a random failure."""
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def real_success(r: dict) -> int:
    return int((int(r.get("pocketed", 0)) > 0 or bool(r.get("queen_covered"))) and not r.get("foul"))


def _shot_probs(args) -> list[float]:
    """P(success) of one real shot at each noise vector in `noises` (common random numbers)."""
    from carrom_rl.planner import Board, simulate_full

    phys, r, noises, seed = args
    cfg = replace(BoardConfig(), **phys)
    board = Board(own=[tuple(p) for p in r["pre_own"]], opp=[tuple(p) for p in r.get("pre_opp", [])],
                  queen=tuple(r["pre_queen"]) if r.get("pre_queen") else None, must_cover=bool(r.get("must_cover")))
    b, a_cmd, p = r["action"]
    if r.get("striker_x") is not None:
        b = cfg.pos_from_baseline_x(float(r["striker_x"]))
    a = a_cmd - float(r.get("angle_bias_used", 0.0)) + cfg.angle_bias_rad
    z = np.random.default_rng(seed).standard_normal((ROLLOUTS - 1, 3))
    z = np.vstack([np.zeros((1, 3)), z])  # first rollout noiseless, like the planner
    rc = RewardConfig()
    out = []
    for sig in noises:
        ok = 0
        for zz in z:
            d = zz * sig
            _, pk, foul, _, _ = simulate_full(cfg, board, float(np.clip(b + d[0], 0, 1)), a + d[1],
                                              float(np.clip(p + d[2], 0.1, 1.0)), rc, 6.0)
            ok += int(pk > 0 and not foul)
        out.append(ok / len(z))
    return out


def fit_exec_noise(cfg: BoardConfig, shots: list[dict], workers: int = 3) -> dict:
    """Returns {"ok", "noise": (pos, angle, power), "brier_cur", "brier_new", "pred_rate", "real_rate", "lines"}."""
    if len(shots) < MIN_SHOTS:
        return {"ok": False, "lines": [f"exec noise: waiting for data ({len(shots)}/{MIN_SHOTS} shots)"]}
    from carrom_rl.calibration import physics_dict

    phys = physics_dict(cfg)
    cur = np.array(cfg.exec_noise)
    noises = [cur] + [SHAPE * k for k in SCALES]
    jobs = [(phys, r, noises, 7919 * i + 13) for i, r in enumerate(shots)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            P = np.array(list(pool.map(_shot_probs, jobs, chunksize=8)))
    else:
        P = np.array([_shot_probs(j) for j in jobs])
    y = np.array([real_success(r) for r in shots], dtype=float)
    brier = ((P - y[:, None]) ** 2).mean(axis=0)
    aucs = np.array([auc(P[:, j], y) for j in range(P.shape[1])])
    grid = aucs[1:]
    smooth = np.array([grid[max(0, i - 1): i + 2].mean() for i in range(len(grid))])  # AUC is noisy
    k = int(np.argmax(smooth)) + 1
    best = noises[k]
    lines = [f"exec noise: {len(shots)} shots, real pot rate {100 * y.mean():.0f}%; "
             f"current {_fmt(cur)} predicts {100 * P[:, 0].mean():.0f}% (AUC {aucs[0]:.3f}, Brier {brier[0]:.3f}); "
             f"best x{SCALES[k - 1]:g} {_fmt(best)} predicts {100 * P[:, k].mean():.0f}% "
             f"(AUC {aucs[k]:.3f} smoothed {smooth[k - 1]:.3f}, Brier {brier[k]:.3f})"]
    return {"ok": True, "noise": tuple(float(x) for x in best), "scale": SCALES[k - 1],
            "auc_cur": float(aucs[0]), "auc_new": float(smooth[k - 1]),
            "brier_cur": float(brier[0]), "brier_new": float(brier[k]),
            "pred_rate_cur": float(P[:, 0].mean()), "pred_rate_new": float(P[:, k].mean()),
            "real_rate": float(y.mean()),
            "auc_by_scale": {str(sc): round(float(a), 4) for sc, a in zip(SCALES, grid)},
            "lines": lines}


def _fmt(n) -> str:
    return f"(aim {np.degrees(n[1]):.2f} deg, power {n[2]:.3f}, pos {n[0]:.3f})"


def update_config_noise(cfg: BoardConfig, shots: list[dict], workers: int = 3) -> tuple[BoardConfig | None, list[str]]:
    """Fit and return a new cfg if the fitted noise clearly predicts real shots better, else None."""
    res = fit_exec_noise(cfg, shots, workers=workers)
    lines = list(res["lines"])
    if not res["ok"]:
        return None, lines
    if res["auc_new"] > res["auc_cur"] + MIN_GAIN:
        pos, ang, pwr = res["noise"]
        lines.append("exec noise: ADOPTED (planner confidence now matches real shots better)")
        return replace(cfg, exec_noise_pos=pos, exec_noise_angle=ang, exec_noise_power=pwr), lines
    lines.append("exec noise: kept current")
    return None, lines
