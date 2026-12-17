"""Geometric aiming prior: direct/cut shots and 1-cushion banks from the board state.

Pure geometry (ghost-ball aiming), no learning. The planner uses it as one source of
candidate shots, next to ShotNet proposals and the wide search.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from carrom_rl.config import BoardConfig
from carrom_rl.state_encoder import ACTION_DIM, MAX_PUCKS, STATE_DIM, encode_action

# Perturbation scale around the prior used for local candidates (normalized action units):
#   baseline_pos +/- 0.08, angle +/- 0.08*180 = 14.4 deg, power +/- 0.25
RESIDUAL_SCALE = np.array([0.08, 0.08, 0.25], dtype=np.float32)
FEAT_DIM = STATE_DIM + 16


def compute_prior_and_features(
    obs: np.ndarray,
    cfg: BoardConfig,
    blocker_pucks: Sequence[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (base_action [3], policy_features [58]) purely from 42-D `obs`.

    Considers direct/cut shots and 1-cushion bank shots across all active pucks + Queen.
    Optional `blocker_pucks` (opponent coins in 2-color mode) are avoided during path
    and striker placement checks without altering the 42-D target state vector.
    """
    x = np.asarray(obs, dtype=np.float32).reshape(STATE_DIM)
    must_cover = x[4] > 0.5
    queen = (float(x[2]), float(x[3])) if (x[2] >= 0.0 and x[3] >= 0.0) else None
    pucks: list[tuple[float, float]] = []
    for k in range(MAX_PUCKS):
        px, py = float(x[6 + 2 * k]), float(x[7 + 2 * k])
        if px >= 0.0 and py >= 0.0:
            pucks.append((px, py))

    if must_cover or queen is None:
        targets = list(pucks)
    elif len(pucks) <= 1:
        # Carrom rule: when Queen + 1 own coin remain, pocket Queen first (never pocket last coin before Queen)
        targets = [queen]
    else:
        targets = [queen] + list(pucks)
    all_coins = list(pucks) + ([queen] if queen is not None else []) + (list(blocker_pucks) if blocker_pucks else [])
    base_y = float(cfg.baseline_y)

    if not targets:
        base_act = np.array([0.0, 0.5, 0.5], dtype=np.float32)
        feat = np.concatenate([x, base_act, np.zeros((13,), dtype=np.float32)]).astype(np.float32)
        return base_act, feat

    pockets = cfg.pocket_centers
    ghost_off = float(cfg.coin_radius + cfg.striker_radius)
    clear_coin_r_sq = (cfg.coin_radius * 1.92) ** 2
    clear_striker_r_sq = (cfg.striker_radius + cfg.coin_radius * 0.92) ** 2
    min_s_sep_sq = (cfg.striker_radius + cfg.coin_radius + 0.002) ** 2

    def seg_clear(ax: float, ay: float, bx: float, by: float, ignore: tuple[float, float], r_sq: float) -> bool:
        dx, dy = bx - ax, by - ay
        seg_sq = dx * dx + dy * dy
        if seg_sq < 1e-8:
            return True
        for cx, cy in all_coins:
            if abs(cx - ignore[0]) < 1e-4 and abs(cy - ignore[1]) < 1e-4:
                continue
            t = ((cx - ax) * dx + (cy - ay) * dy) / seg_sq
            if 0.03 < t < 0.97:
                px_i = ax + t * dx
                py_i = ay + t * dy
                if (cx - px_i) ** 2 + (cy - py_i) ** 2 < r_sq:
                    return False
        return True

    sx_grid = [float(v) for v in np.linspace(cfg.baseline_x_min, cfg.baseline_x_max, 9)
               if all((cx - float(v)) ** 2 + (cy - base_y) ** 2 >= min_s_sep_sq for cx, cy in all_coins)]
    if not sx_grid:
        sx_grid = [0.5]

    best_score = -1e9
    best_tuple: tuple[float, float, float] | None = None
    best_meta = np.zeros((13,), dtype=np.float32)

    # 1. Direct & cut shots
    for tx, ty in targets:
        is_q = 1.0 if (queen is not None and abs(tx - queen[0]) < 1e-4 and abs(ty - queen[1]) < 1e-4) else 0.0
        for k in range(4):
            pkx, pky = float(pockets[k, 0]), float(pockets[k, 1])
            dxp, dyp = pkx - tx, pky - ty
            dp = math.hypot(dxp, dyp)
            if dp < 1e-5:
                continue
            ux, uy = dxp / dp, dyp / dp
            gx, gy = tx - ux * ghost_off, ty - uy * ghost_off
            if not (0.03 <= gx <= 0.97 and 0.03 <= gy <= 0.97):
                continue
            if not seg_clear(tx, ty, pkx, pky, (tx, ty), clear_coin_r_sq):
                continue
            for sx in sx_grid:
                vsx, vsy = gx - sx, gy - base_y
                ds = math.hypot(vsx, vsy)
                if ds < 1e-5:
                    continue
                align = (vsx * ux + vsy * uy) / ds
                if align < 0.28:
                    continue
                if not seg_clear(sx, base_y, gx, gy, (tx, ty), clear_striker_r_sq):
                    continue
                # Slight safety penalty when aiming toward bottom pockets with extreme align (foul risk)
                bottom_risk = 0.25 if pky < 0.25 and align > 0.85 else 0.0
                score = 2.2 * align - 0.85 * (dp + 0.45 * ds) + (0.50 if (is_q > 0.5 and not must_cover) else 0.0) - bottom_risk
                if score > best_score:
                    best_score = score
                    ang = math.atan2(vsy, vsx)
                    pwr = float(np.clip(0.30 + 0.52 * (ds + dp) + 0.12 * (1.0 - align), 0.22, 0.95))
                    best_tuple = (cfg.pos_from_baseline_x(sx), ang, pwr)
                    best_meta = np.array(
                        [tx, ty, gx, gy, pkx, pky, dp, ds, align, math.cos(ang), math.sin(ang), is_q, 0.0],
                        dtype=np.float32,
                    )

    # 2. 1-cushion bank shots if no strong direct cut was found
    if best_score < 0.85:
        r_coin = cfg.coin_radius
        wall_mirrored_pockets: list[tuple[float, float, float, float]] = []
        for k in range(4):
            pkx, pky = float(pockets[k, 0]), float(pockets[k, 1])
            # Mirror across top wall y = 1 - r_coin, left x = r_coin, right x = 1 - r_coin
            wall_mirrored_pockets.append((pkx, 2.0 * (1.0 - r_coin) - pky, pkx, pky))
            wall_mirrored_pockets.append((2.0 * r_coin - pkx, pky, pkx, pky))
            wall_mirrored_pockets.append((2.0 * (1.0 - r_coin) - pkx, pky, pkx, pky))

        for tx, ty in targets[:6]:
            for mx, my, pkx, pky in wall_mirrored_pockets:
                dxp, dyp = mx - tx, my - ty
                dp = math.hypot(dxp, dyp)
                if dp < 1e-5:
                    continue
                ux, uy = dxp / dp, dyp / dp
                gx, gy = tx - ux * ghost_off, ty - uy * ghost_off
                if not (0.04 <= gx <= 0.96 and 0.04 <= gy <= 0.96):
                    continue
                for sx in sx_grid[::2]:
                    vsx, vsy = gx - sx, gy - base_y
                    ds = math.hypot(vsx, vsy)
                    if ds < 1e-5:
                        continue
                    align = (vsx * ux + vsy * uy) / ds
                    if align < 0.45:
                        continue
                    if not seg_clear(sx, base_y, gx, gy, (tx, ty), clear_striker_r_sq):
                        continue
                    score = 1.35 * align - 0.70 * (dp + 0.45 * ds)
                    if score > best_score:
                        best_score = score
                        ang = math.atan2(vsy, vsx)
                        pwr = float(np.clip(0.45 + 0.45 * (ds + dp), 0.35, 0.98))
                        best_tuple = (cfg.pos_from_baseline_x(sx), ang, pwr)
                        best_meta = np.array(
                            [tx, ty, gx, gy, pkx, pky, dp, ds, align, math.cos(ang), math.sin(ang), 0.0, 1.0],
                            dtype=np.float32,
                        )

    # 3. Break / fallback shot when all paths are blocked (e.g., tight initial rack)
    if best_tuple is None:
        tx, ty = targets[0]
        sx = sx_grid[len(sx_grid) // 2]
        ang = math.atan2(ty - base_y, tx - sx)
        pwr = 0.85 if len(all_coins) >= 8 else 0.58
        best_tuple = (cfg.pos_from_baseline_x(sx), ang, pwr)
        dist_t = math.hypot(tx - sx, ty - base_y)
        best_meta = np.array(
            [tx, ty, tx, ty, 0.5, 0.5, 0.5, dist_t, 0.5, math.cos(ang), math.sin(ang), 0.0, -1.0],
            dtype=np.float32,
        )

    base_act = encode_action(*best_tuple)
    feat = np.concatenate([x, base_act, best_meta], axis=0).astype(np.float32)
    return base_act, feat


def batch_prior_and_features(obs_batch: np.ndarray, cfg: BoardConfig) -> tuple[np.ndarray, np.ndarray]:
    bsz = obs_batch.shape[0]
    base_acts = np.empty((bsz, ACTION_DIM), dtype=np.float32)
    feats = np.empty((bsz, FEAT_DIM), dtype=np.float32)
    for i in range(bsz):
        base_acts[i], feats[i] = compute_prior_and_features(obs_batch[i], cfg)
    return base_acts, feats


def combine_with_residual(base_act: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """Apply residual correction in [-1, 1]^3 around base_act, wrapping angle smoothly."""
    out = np.empty((3,), dtype=np.float32)
    out[0] = float(np.clip(base_act[0] + RESIDUAL_SCALE[0] * residual[0], -0.999, 0.999))
    ang_norm = float(base_act[1] + RESIDUAL_SCALE[1] * residual[1])
    # Wrap normalized angle [-1, 1] cleanly around +/-180 deg
    out[1] = float(((ang_norm + 1.0) % 2.0) - 1.0)
    out[2] = float(np.clip(base_act[2] + RESIDUAL_SCALE[2] * residual[2], -0.999, 0.999))
    return out
