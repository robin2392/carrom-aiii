"""Structured state encoding and vision-only reward calculation."""

from __future__ import annotations

import math
from typing import Sequence
import numpy as np

from carrom_rl.config import BoardConfig, RewardConfig

MAX_PUCKS = 18
# [striker_x, striker_y, queen_x, queen_y, must_cover_queen, n_pucks_norm] + 18 * (x, y)
STATE_DIM = 6 + 2 * MAX_PUCKS  # 42 floats
ACTION_DIM = 3  # [baseline_pos, angle_norm, power]

Point = tuple[float, float]


def nearest_pocket_dist(pt: Point, pocket_centers: np.ndarray) -> float:
    px, py = float(pt[0]), float(pt[1])
    best = float("inf")
    for k in range(len(pocket_centers)):
        d = math.hypot(px - float(pocket_centers[k, 0]), py - float(pocket_centers[k, 1]))
        if d < best:
            best = d
    return best


def encode_board_state(
    cfg: BoardConfig,
    striker_pos: Point | None,
    queen_pos: Point | None,
    puck_positions: Sequence[Point],
    must_cover_queen: bool = False,
) -> np.ndarray:
    """Encode board pieces into a fixed-size normalized float32 state vector.

    Missing/pocketed pieces are padded with -1.0.
    Active pucks are deterministically sorted by distance to their nearest corner
    pocket (ascending) so the state is permutation-consistent across simulator
    and live vision detections.
    """
    vec = np.full((STATE_DIM,), -1.0, dtype=np.float32)

    if striker_pos is not None:
        vec[0] = float(np.clip(striker_pos[0], 0.0, 1.0))
        vec[1] = float(np.clip(striker_pos[1], 0.0, 1.0))

    if queen_pos is not None:
        vec[2] = float(np.clip(queen_pos[0], 0.0, 1.0))
        vec[3] = float(np.clip(queen_pos[1], 0.0, 1.0))

    vec[4] = 1.0 if must_cover_queen else 0.0
    n_pucks = min(len(puck_positions), MAX_PUCKS)
    vec[5] = float(n_pucks) / float(MAX_PUCKS)

    pockets = cfg.pocket_centers
    sorted_pucks = sorted(
        ((nearest_pocket_dist(p, pockets), float(p[0]), float(p[1])) for p in puck_positions),
        key=lambda item: (round(item[0], 6), round(item[1], 6), round(item[2], 6)),
    )[:MAX_PUCKS]

    for idx, (_, px, py) in enumerate(sorted_pucks):
        base = 6 + 2 * idx
        vec[base] = float(np.clip(px, 0.0, 1.0))
        vec[base + 1] = float(np.clip(py, 0.0, 1.0))

    return vec


def decode_action(raw_action: np.ndarray, cfg: BoardConfig | None = None) -> tuple[float, float, float]:
    """Convert normalized network output in [-1, 1]^3 -> (baseline_pos, angle_rad, power).

    - baseline_pos: [0.0, 1.0] along the shooting baseline
    - angle_rad: [-pi, +pi] (-180 deg to +180 deg)
    - power: [0.1, 1.0]
    """
    a = np.asarray(raw_action, dtype=np.float64).reshape(3)
    a = np.clip(a, -1.0, 1.0)
    baseline_pos = 0.5 * (float(a[0]) + 1.0)
    angle_rad = math.pi * float(a[1])
    power = 0.1 + 0.9 * 0.5 * (float(a[2]) + 1.0)
    return float(baseline_pos), float(angle_rad), float(power)


def encode_action(baseline_pos: float, angle_rad: float, power: float) -> np.ndarray:
    """Convert (baseline_pos, angle_rad, power) -> normalized action in [-1, 1]^3."""
    a0 = 2.0 * float(np.clip(baseline_pos, 0.0, 1.0)) - 1.0
    wrapped_ang = (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi
    a1 = wrapped_ang / math.pi
    a2 = 2.0 * ((float(np.clip(power, 0.1, 1.0)) - 0.1) / 0.9) - 1.0
    return np.clip(np.array([a0, a1, a2], dtype=np.float32), -0.999, 0.999)


def rotate_point_180(pt: Point | None) -> Point | None:
    """Rotate a canonical [0, 1]^2 point 180 degrees around the board center."""
    if pt is None:
        return None
    return (1.0 - float(pt[0]), 1.0 - float(pt[1]))


def rotate_action_180(baseline_pos: float, angle_rad: float, power: float) -> tuple[float, float, float]:
    """Rotate an action between Player 0 (bottom) and Player 1 (top) canonical coordinates."""
    rot_pos = 1.0 - float(np.clip(baseline_pos, 0.0, 1.0))
    rot_ang = ((float(angle_rad) + math.pi) + math.pi) % (2.0 * math.pi) - math.pi
    return rot_pos, rot_ang, float(power)


def _any_coin_moved_closer_to_pocket(
    pre_coins: Sequence[Point],
    post_coins: Sequence[Point],
    pocket_centers: np.ndarray,
    min_delta: float,
) -> bool:
    """Greedy nearest-neighbor match between pre and post coins to check pocket progress."""
    if not pre_coins or not post_coins:
        return False
    remaining = list(post_coins)
    for pre in pre_coins:
        if not remaining:
            break
        dists = [math.hypot(pre[0] - p[0], pre[1] - p[1]) for p in remaining]
        j = int(np.argmin(dists))
        matched = remaining.pop(j)
        if dists[j] < 0.004:
            continue
        d_pre = nearest_pocket_dist(pre, pocket_centers)
        d_post = nearest_pocket_dist(matched, pocket_centers)
        if (d_pre - d_post) >= min_delta:
            return True
    return False


def compute_vision_reward(
    cfg: BoardConfig,
    pre_pucks: Sequence[Point],
    post_pucks: Sequence[Point],
    pre_queen: Point | None,
    post_queen: Point | None,
    must_cover_before: bool,
    striker_foul: bool,
    reward_cfg: RewardConfig | None = None,
) -> tuple[float, dict[str, float | int | bool]]:
    """Calculate the vision-only reward from board state before (S_t) and after (S_{t+1}).

    Reward table:
      - Target coin count decreases: +10 per coin
      - Queen disappears & stays gone (or covered on this turn): +25
      - Striker disappears (foul): -15
      - No coin pocketed: -1
      - Coin moves closer to any corner pocket: +0.5
    """
    rc = reward_cfg or RewardConfig()
    pockets = cfg.pocket_centers

    pucks_pocketed = max(0, len(pre_pucks) - len(post_pucks))
    queen_gone = pre_queen is not None and post_queen is None
    queen_returned = pre_queen is None and post_queen is not None and must_cover_before

    queen_covered_now = False
    next_must_cover = False
    if not striker_foul:
        if must_cover_before:
            if pucks_pocketed > 0:
                queen_covered_now = True
                next_must_cover = False
            else:
                next_must_cover = False
        elif queen_gone:
            if pucks_pocketed > 0 or len(pre_pucks) == 0:
                queen_covered_now = True
                next_must_cover = False
            elif len(post_pucks) > 0:
                # Queen pocketed cleanly; needs a cover puck next turn
                next_must_cover = True
    else:
        next_must_cover = False

    reward = 0.0
    if pucks_pocketed > 0:
        reward += rc.coin_pocketed * float(pucks_pocketed)
    else:
        reward += rc.no_coin_pocketed

    if queen_covered_now:
        reward += rc.queen_covered

    if striker_foul:
        reward += rc.striker_foul

    pre_all = list(pre_pucks) + ([pre_queen] if pre_queen is not None else [])
    post_all = list(post_pucks) + ([post_queen] if post_queen is not None else [])
    moved_closer = False
    if pucks_pocketed == 0 and not queen_gone and not striker_foul:
        moved_closer = _any_coin_moved_closer_to_pocket(
            pre_all, post_all, pockets, min_delta=rc.closer_min_delta
        )
        if moved_closer:
            reward += rc.closer_to_pocket

    info: dict[str, float | int | bool] = {
        "pucks_pocketed": pucks_pocketed,
        "queen_gone": queen_gone,
        "queen_covered": queen_covered_now,
        "queen_returned": queen_returned,
        "next_must_cover": next_must_cover,
        "striker_foul": striker_foul,
        "moved_closer": moved_closer,
        "reward": float(reward),
    }
    return float(reward), info
