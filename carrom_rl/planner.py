"""Simulation-based shot planner for live play.

Before every real shot, simulate many candidate actions in the (calibrated) 2D physics
sim, each several times with small execution noise, and pick the one with the best
expected outcome. If the sim matches the phone, this gives strong play immediately
with no learning on the phone.

Candidates come from:
  - the geometric prior's shot and perturbations around it
  - ShotNet proposals (several distinct shots from the learned network)
  - per-target geometric priors (aim at each of the most promising coins) + perturbations
  - WIDE search: hundreds of shots spread over the whole action space (any striker spot,
    angle, power), so banks / combinations / kiss shots are found by simulation even though
    nothing aims for them explicitly. The best screened shots are refined (cross-entropy
    style, shrinking noise), then the top few are re-tested with noisy rollouts so fragile
    trick shots that only work with perfect execution lose to reliable ones.

Everything runs in the player's canonical frame (shooter at the bottom).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np

from carrom_rl.config import BoardConfig, RewardConfig
from carrom_rl.game_physics import make_world
from carrom_rl.physics import PhysicsWorld, PieceType
from carrom_rl.prior import combine_with_residual, compute_prior_and_features
from carrom_rl.state_encoder import (
    compute_vision_reward,
    decode_action,
    encode_action,
    encode_board_state,
    nearest_pocket_dist,
)

Point = tuple[float, float]

# Default execution noise (baseline_pos, angle_rad, power). The planner actually uses
# cfg.exec_noise, which the learner fits to real shots (carrom_rl/exec_noise.py).
EXEC_NOISE = BoardConfig().exec_noise


@dataclass
class Board:
    own: list[Point]
    opp: list[Point]
    queen: Point | None
    must_cover: bool


def rotate_board(board: Board) -> Board:
    """The same board seen from the other side (shooter at the bottom): 180-degree rotation,
    own and opponent swapped. Used to value the position for the opponent after our shot."""
    rot = lambda pts: [(1.0 - float(x), 1.0 - float(y)) for x, y in pts]  # noqa: E731
    q = None if board.queen is None else (1.0 - float(board.queen[0]), 1.0 - float(board.queen[1]))
    return Board(own=rot(board.opp), opp=rot(board.own), queen=q, must_cover=board.must_cover)


def lookahead_kwargs(settings: dict) -> dict:
    """ShotPlanner keyword arguments for the strategy lookahead, from data/settings.json."""
    if not bool(settings.get("lookahead", True)):
        return {"lookahead_k": 0}
    return {
        "lookahead_k": max(0, int(settings.get("lookahead_k", 10))),
        "lookahead_samples": max(1, int(settings.get("lookahead_samples", 120))),
        "opp_denial_weight": float(settings.get("opp_denial_weight", 1.0)),
        "strategy": str(settings.get("strategy", "v2")),
    }


@dataclass
class PlanResult:
    action: np.ndarray            # normalized [-1, 1]^3 action to execute
    expected_score: float
    expected_pocketed: float
    foul_prob: float
    prior_score: float            # expected score of the plain geometric prior shot (for comparison)
    source: str                   # "prior", "prior+noise", "target#k", "net#k", "wide", "...+refine"
    n_candidates: int
    seconds: float
    shot_type: str = ""           # e.g. "direct", "combo", "bank x2", "bank x1 + combo", "no pot"
    # best robust shots: [(action, expected score)], best first (used as ShotNet training targets)
    alternatives: list | None = None
    # strategy lookahead (all 0 / False when lookahead is off):
    my_next_value: float = 0.0    # best expected score on my next turn (turn continues)
    opp_next_value: float = 0.0   # opponent's best expected score after this shot (turn passes)
    keeps_turn: bool = False      # noiseless sim: does this shot keep the turn?
    diagnostics: dict | None = None


def _build_world(cfg: BoardConfig, board: Board) -> tuple[PhysicsWorld, list[int], list[int], int | None]:
    pos: list[list[float]] = []
    types: list[int] = []
    for p in board.own:
        pos.append([p[0], p[1]])
        types.append(int(PieceType.PUCK))
    for p in board.opp:
        pos.append([p[0], p[1]])
        types.append(int(PieceType.PUCK))
    if board.queen is not None:
        pos.append([board.queen[0], board.queen[1]])
        types.append(int(PieceType.QUEEN))
    w = make_world(cfg)   # game-exact sim unless data/settings.json says "physics_engine": "old"
    w.reset(np.asarray(pos, dtype=np.float64).reshape(-1, 2), np.asarray(types, dtype=np.int32))
    n_own, n_opp = len(board.own), len(board.opp)
    own_idx = list(range(1, 1 + n_own))
    opp_idx = list(range(1 + n_own, 1 + n_own + n_opp))
    q_idx = (1 + n_own + n_opp) if board.queen is not None else None
    return w, own_idx, opp_idx, q_idx


def simulate_outcome(
    cfg: BoardConfig,
    board: Board,
    baseline_pos: float,
    angle_rad: float,
    power: float,
    reward_cfg: RewardConfig,
    opp_penalty: float,
) -> tuple[float, int, bool]:
    """Simulate one shot; return (score, own_pocketed, striker_foul)."""
    score, pk, foul, _, _ = simulate_full(cfg, board, baseline_pos, angle_rad, power, reward_cfg, opp_penalty)
    return score, pk, foul


def simulate_full(
    cfg: BoardConfig,
    board: Board,
    baseline_pos: float,
    angle_rad: float,
    power: float,
    reward_cfg: RewardConfig,
    opp_penalty: float,
) -> tuple[float, int, bool, Board, bool]:
    """Simulate one shot; return (score, own_pocketed, foul, board_after, turn_continues)."""
    w, own_idx, opp_idx, q_idx = _build_world(cfg, board)
    res = w.shoot(baseline_pos, angle_rad, power)
    post_own = [(float(w.pos[i, 0]), float(w.pos[i, 1])) for i in own_idx if w.active[i]]
    post_q = (float(w.pos[q_idx, 0]), float(w.pos[q_idx, 1])) if (q_idx is not None and w.active[q_idx]) else None
    opp_pocketed = sum(1 for i in opp_idx if not w.active[i])
    foul = bool(res.striker_pocketed)
    score, info = compute_vision_reward(
        cfg,
        pre_pucks=board.own,
        post_pucks=post_own,
        pre_queen=board.queen,
        post_queen=post_q,
        must_cover_before=board.must_cover,
        striker_foul=foul,
        reward_cfg=reward_cfg,
    )
    score -= opp_penalty * opp_pocketed
    n_potted = len(board.own) - len(post_own)
    post_opp = [(float(w.pos[i, 0]), float(w.pos[i, 1])) for i in opp_idx if w.active[i]]

    # Carrom rule: you may not pot your LAST coin while the queen is still on the board ->
    # the coin comes back to the centre and the turn ends (worth nothing).
    if not foul and board.own and not post_own and post_q is not None:
        score = reward_cfg.no_coin_pocketed - opp_penalty * opp_pocketed
        after = Board(own=[(0.5, 0.5)], opp=post_opp, queen=post_q, must_cover=False)
        return float(score), 0, False, after, False

    # Queen: credit the pot right away (the +25 only arrives on the cover shot, which a
    # one-shot search can't see), and take it back if the cover then fails.
    if bool(info["next_must_cover"]):
        score += reward_cfg.coin_pocketed
    if board.must_cover and not bool(info["queen_covered"]):
        score -= reward_cfg.coin_pocketed

    cleared = not post_own and post_q is None
    if cleared and not foul:
        score += 15.0
    # Sinking opponent's final coin while own pieces remain hands the opponent the match.
    if opp_pocketed > 0 and board.opp and opp_pocketed >= len(board.opp) and (post_own or post_q is not None):
        score -= 25.0
    after = Board(own=post_own, opp=post_opp, queen=post_q, must_cover=bool(info["next_must_cover"]))
    cont = (not foul) and (not cleared) and (int(info["pucks_pocketed"]) > 0 or bool(info["queen_gone"]))
    return float(score), n_potted, foul, after, cont


N_COINS_PER_SIDE = 9
CENTRE: Point = (0.5, 0.5)


def _free_spot_near_centre(board: Board, cfg: BoardConfig) -> Point:
    """Where the game puts a returned coin/queen: the centre, or the nearest free spot."""
    pts = list(board.own) + list(board.opp) + ([board.queen] if board.queen is not None else [])
    need = 2 * cfg.coin_radius + 1e-3
    for r in np.linspace(0.0, 0.15, 31):
        n = max(1, int(12 * r / 0.02))
        for k in range(n):
            a = 2 * math.pi * k / n
            c = (0.5 + r * math.cos(a), 0.5 + r * math.sin(a))
            if all((c[0] - x) ** 2 + (c[1] - y) ** 2 >= need * need for x, y in pts):
                return c
    return CENTRE


def end_turn(cfg: BoardConfig, after: Board, foul: bool) -> Board:
    """End-of-turn rules on the shooter's board (still the shooter's view): an uncovered queen
    goes back to the centre; a foul returns one of the shooter's pocketed coins to the centre."""
    b = Board(own=list(after.own), opp=list(after.opp), queen=after.queen, must_cover=after.must_cover)
    if b.must_cover:
        b = Board(own=b.own, opp=b.opp, queen=_free_spot_near_centre(b, cfg), must_cover=False)
    if foul and len(b.own) < N_COINS_PER_SIDE:
        b = Board(own=b.own + [_free_spot_near_centre(b, cfg)], opp=b.opp, queen=b.queen, must_cover=False)
    return b


def _power_penalty(power: float, prefer_accurate: bool = False) -> float:
    """Tie-breaker favoring crisp (>= 0.68) shots, and [0.68, 0.84] accuracy when no blockers need splitting."""
    p = float(power)
    low = 0.25 * max(0.0, 0.68 - p) ** 2
    return low + (0.35 * max(0.0, p - 0.84) ** 2 if prefer_accurate else 0.0)


def _segment_clear(
    all_coins: Sequence[Point], ax: float, ay: float, bx: float, by: float, tx: float, ty: float, r2: float
) -> bool:
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    if seg2 < 1e-8:
        return True
    for cx, cy in all_coins:
        if abs(cx - tx) < 1e-4 and abs(cy - ty) < 1e-4:
            continue
        t = ((cx - ax) * dx + (cy - ay) * dy) / seg2
        if 0.03 < t < 0.97:
            px_i, py_i = ax + t * dx, ay + t * dy
            if (cx - px_i) ** 2 + (cy - py_i) ** 2 < r2:
                return False
    return True


def _board_openness(cfg: BoardConfig, board: Board) -> tuple[int, int, float]:
    """Fast geometric estimate of next-turn table openness: (open_targets, clustered_targets, score)."""
    if board.must_cover or board.queen is None:
        targets = list(board.own)
    elif len(board.own) <= 1:
        targets = [board.queen]
    else:
        targets = list(board.own) + [board.queen]
    if not targets:
        return 0, 0, 0.0
    all_coins = list(board.own) + list(board.opp) + ([board.queen] if board.queen is not None else [])
    pockets = cfg.pocket_centers
    base_y = float(cfg.baseline_y)
    ghost_off = float(cfg.coin_radius + cfg.striker_radius)
    clear_coin_r2 = (cfg.coin_radius * 1.92) ** 2
    clear_stk_r2 = (cfg.striker_radius + cfg.coin_radius * 0.92) ** 2
    min_sep2 = (cfg.striker_radius + cfg.coin_radius + 0.002) ** 2
    cluster_r2 = (cfg.coin_radius * 2.45) ** 2
    sx_grid = [float(v) for v in np.linspace(cfg.baseline_x_min, cfg.baseline_x_max, 5)
               if all((cx - float(v)) ** 2 + (cy - base_y) ** 2 >= min_sep2 for cx, cy in all_coins)]
    if not sx_grid:
        sx_grid = [0.5]

    n_open = 0
    n_clustered = 0
    for tx, ty in targets:
        is_open = False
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
            if not _segment_clear(all_coins, tx, ty, pkx, pky, tx, ty, clear_coin_r2):
                continue
            for sx in sx_grid:
                vsx, vsy = gx - sx, gy - base_y
                ds = math.hypot(vsx, vsy)
                if ds < 1e-5 or (vsx * ux + vsy * uy) / ds < 0.25:
                    continue
                if _segment_clear(all_coins, sx, base_y, gx, gy, tx, ty, clear_stk_r2):
                    is_open = True
                    break
            if is_open:
                break
        if is_open:
            n_open += 1
        crowded = any(1e-8 < (cx - tx) ** 2 + (cy - ty) ** 2 < cluster_r2 for cx, cy in all_coins)
        if crowded and not is_open:
            n_clustered += 1
    return n_open, n_clustered, 0.85 * n_open - 0.30 * n_clustered


def _hi_power_cut_probes(cfg: BoardConfig, board: Board, max_targets: int = 4) -> list[np.ndarray]:
    """Generate full-power direct/cut shots across baseline positions so rebounds explore breaking clusters."""
    if len(board.own) < 2:
        return []
    targets = list(board.own) if (board.must_cover or board.queen is None) else ([board.queen] + list(board.own))
    all_coins = list(board.own) + list(board.opp) + ([board.queen] if board.queen is not None else [])
    pockets = cfg.pocket_centers
    base_y = float(cfg.baseline_y)
    ghost_off = float(cfg.coin_radius + cfg.striker_radius)
    clear_coin_r2 = (cfg.coin_radius * 1.92) ** 2
    clear_stk_r2 = (cfg.striker_radius + cfg.coin_radius * 0.92) ** 2
    min_sep2 = (cfg.striker_radius + cfg.coin_radius + 0.002) ** 2
    targets_sorted = sorted(targets, key=lambda p: nearest_pocket_dist(p, pockets))[:max_targets]

    probes: list[np.ndarray] = []
    for tx, ty in targets_sorted:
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
            if not _segment_clear(all_coins, tx, ty, pkx, pky, tx, ty, clear_coin_r2):
                continue
            for bpos in (0.12, 0.26, 0.38, 0.50, 0.62, 0.75, 0.88):
                sx = cfg.baseline_x_from_pos(bpos)
                if any((cx - sx) ** 2 + (cy - base_y) ** 2 < min_sep2 for cx, cy in all_coins):
                    continue
                vsx, vsy = gx - sx, gy - base_y
                ds = math.hypot(vsx, vsy)
                if ds < 1e-5 or (vsx * ux + vsy * uy) / ds < 0.32:
                    continue
                if _segment_clear(all_coins, sx, base_y, gx, gy, tx, ty, clear_stk_r2):
                    probes.append(encode_action(bpos, math.atan2(vsy, vsx), 0.975))
    return probes


def _halton_wide_samples(n: int, allow_backward: bool, rng: np.random.Generator) -> list[np.ndarray]:
    """Low-discrepancy samples over the action space (normalized [-1, 1]^3)."""
    from scipy.stats import qmc

    u = qmc.Halton(d=3, scramble=True, seed=rng).random(n)
    pos = 2.0 * u[:, 0] - 1.0
    ang = (2.0 * u[:, 1] - 1.0) if allow_backward else ((2.0 + 176.0 * u[:, 1]) / 180.0)
    pwr = 2.0 * u[:, 2] - 1.0
    return [np.array([a, b, c], dtype=np.float32) for a, b, c in zip(pos, ang, pwr)]


def _after_chunk(payload: tuple) -> list[tuple]:
    """Simulate (action, noise) pairs; return (score, own_potted, foul, turn_continues, board_after)."""
    cfg, board, items, reward_cfg, opp_penalty = payload[:5]
    prefer_acc = bool(payload[5]) if len(payload) > 5 else False
    coin_sigma = float(getattr(cfg, "coin_noise", 0.0))
    jitter_rng = np.random.default_rng(1337) if coin_sigma > 0.0 else None
    jitter_cache: dict[tuple[float, float, float], Board] = {}
    out = []
    for act, (nb, na, npw) in items:
        if jitter_rng is not None and (nb != 0.0 or na != 0.0 or npw != 0.0):
            nkey = (float(nb), float(na), float(npw))
            bd_use = jitter_cache.get(nkey)
            if bd_use is None:
                bd_use = _jitter_board(board, coin_sigma, jitter_rng)
                jitter_cache[nkey] = bd_use
        else:
            bd_use = board
        b, a, p = decode_action(act, cfg)
        s, k, f, after, cont = simulate_full(
            cfg, bd_use, float(np.clip(b + nb, 0.0, 1.0)), a + na,
            float(np.clip(p + npw, 0.1, 1.0)), reward_cfg, opp_penalty,
        )
        out.append((s - _power_penalty(p, prefer_accurate=prefer_acc), k, f, cont,
                    (after.own, after.opp, after.queen, after.must_cover)))
    return out


def _quick_value_worker(payload: tuple) -> list[float]:
    """Evaluate lookahead next-shot values for a batch of boards using physics rollouts."""
    cfg, boards, reward_cfg, opp_penalty, k_samples, seed_base = payload
    out: list[float] = []
    for bd in boards:
        if not bd.own and bd.queen is None:
            out.append(0.0)
            continue
        # Reset RNG per board (common random numbers) so identical/similar boards compare fairly.
        rng = np.random.default_rng(seed_base)
        obs = encode_board_state(cfg, None, bd.queen, bd.own, bd.must_cover)
        base_act, _ = compute_prior_and_features(obs, cfg, blocker_pucks=list(bd.opp) or None)
        acts = [np.asarray(base_act, dtype=np.float32)] + _target_priors(cfg, bd, max_targets=4)
        n_wide = k_samples // 2
        n_prior = max(0, k_samples - 1 - n_wide)
        for _ in range(n_prior):
            d = np.clip(rng.normal(0.0, 0.30, size=3), -0.999, 0.999).astype(np.float32)
            acts.append(combine_with_residual(base_act, d))
        if n_wide > 0:
            acts.extend(_halton_wide_samples(n_wide, allow_backward=False, rng=rng))
        acts = [snap_striker(cfg, bd, a) for a in acts]
        res = _eval_chunk((cfg, bd, acts, [(0.0, 0.0, 0.0)], reward_cfg, opp_penalty))
        _, _, open_bonus = _board_openness(cfg, bd)
        if k_samples <= 16 or not (cfg.exec_noise_pos or cfg.exec_noise_angle or cfg.exec_noise_power):
            out.append(float(max(r[0] for r in res)) + open_bonus)
            continue
        top_idx = sorted(range(len(res)), key=lambda idx: res[idx][0], reverse=True)[:2]
        v_noises = [(0.0, 0.0, 0.0)] + [
            tuple(float(rng.normal(0.0, s)) for s in cfg.exec_noise) for _ in range(2)
        ]
        v_res = _eval_chunk((cfg, bd, [acts[idx] for idx in top_idx], v_noises, reward_cfg, opp_penalty))
        out.append(float(max(r[0] for r in v_res)) + open_bonus)
    return out


_NET_CACHE: dict = {}


def _worker_net(net_payload, cfg: BoardConfig):
    """Build (once per process) the NumPy ShotNet from shipped weights."""
    if net_payload is None:
        return None
    key, weights = net_payload
    if key not in _NET_CACHE:
        from carrom_rl.shotnet import NumpyShotNet

        _NET_CACHE.clear()
        _NET_CACHE[key] = NumpyShotNet(weights, cfg)
    return _NET_CACHE[key]


def _jitter_board(board: Board, sigma: float, rng: np.random.Generator) -> Board:
    if sigma <= 0.0:
        return board
    j = lambda pts: [(float(np.clip(x + rng.normal(0.0, sigma), 0.03, 0.97)),
                      float(np.clip(y + rng.normal(0.0, sigma), 0.03, 0.97))) for x, y in pts]  # noqa: E731
    q = None
    if board.queen is not None:
        q = (float(np.clip(board.queen[0] + rng.normal(0.0, sigma), 0.03, 0.97)),
             float(np.clip(board.queen[1] + rng.normal(0.0, sigma), 0.03, 0.97)))
    return Board(own=j(board.own), opp=j(board.opp), queen=q, must_cover=board.must_cover)


def _eval_chunk(payload: tuple) -> list[tuple[float, float, float]]:
    cfg, board, actions, noises, reward_cfg, opp_penalty = payload[:6]
    net_payload, gamma = (payload[6], payload[7]) if len(payload) > 7 else (None, 0.0)
    prefer_acc = bool(payload[8]) if len(payload) > 8 else False
    net = _worker_net(net_payload, cfg)
    coin_sigma = float(getattr(cfg, "coin_noise", 0.0))
    jitter_rng = np.random.default_rng(1337) if coin_sigma > 0.0 else None
    jittered_boards = None
    if jitter_rng is not None:
        jittered_boards = [
            board if (nb == 0.0 and na == 0.0 and npw == 0.0) else _jitter_board(board, coin_sigma, jitter_rng)
            for nb, na, npw in noises
        ]
    out: list[tuple[float, float, float]] = []
    for act in actions:
        b, a, p = decode_action(act, cfg)
        scores, pockets, fouls, nexts = [], [], [], []
        for r_idx, (nb, na, npw) in enumerate(noises):
            bd_use = jittered_boards[r_idx] if jittered_boards is not None else board
            s, k, f, after, cont = simulate_full(
                cfg,
                bd_use,
                float(np.clip(b + nb, 0.0, 1.0)),
                a + na,
                float(np.clip(p + npw, 0.1, 1.0)),
                reward_cfg,
                opp_penalty,
            )
            scores.append(s - _power_penalty(p, prefer_accurate=prefer_acc))
            pockets.append(k)
            fouls.append(1.0 if f else 0.0)
            # Only reward continuation when an own coin was pocketed (prevents chasing uncovered-queen fouls)
            if net is not None and cont and k > 0:
                nexts.append((len(scores) - 1, (after.own, after.opp, after.queen, after.must_cover)))
        if nexts:  # value of the position we leave for our own next shot
            vals = net.values([bd for _, bd in nexts])
            for (k_idx, _), v in zip(nexts, vals):
                scores[k_idx] += gamma * float(np.clip(v, -10.0, 20.0))
        out.append((float(np.mean(scores)), float(np.mean(pockets)), float(np.mean(fouls))))
    return out


def snap_striker(cfg: BoardConfig, board: Board, act: np.ndarray, margin: float = 0.011) -> np.ndarray:
    """Move the striker spot off any coin it would overlap (plus a safety margin).

    The sim silently slides an overlapping striker to the nearest free spot, but the real game
    refuses or relocates it, so the executed shot would differ from the simulated one.
    """
    coins = list(board.own) + list(board.opp) + ([board.queen] if board.queen is not None else [])
    need = cfg.striker_radius + cfg.coin_radius + margin
    y = cfg.baseline_y
    x0 = cfg.baseline_x_from_pos(float(decode_action(act, cfg)[0]))
    free = lambda x: all((cx - x) ** 2 + (cy - y) ** 2 >= need * need for cx, cy in coins)  # noqa: E731
    if free(x0):
        return act
    for k in range(1, 120):
        for x in (x0 - 0.003 * k, x0 + 0.003 * k):
            if cfg.baseline_x_min <= x <= cfg.baseline_x_max and free(x):
                out = np.array(act, dtype=np.float32)
                out[0] = float(np.clip(2.0 * cfg.pos_from_baseline_x(x) - 1.0, -0.999, 0.999))
                return out
    return act


def classify_shot(cfg: BoardConfig, board: Board, act: np.ndarray) -> str:
    """Describe what the noiseless sim says a shot does (for logging / curiosity)."""
    w, own_idx, _, q_idx = _build_world(cfg, board)
    res = w.shoot(*decode_action(act, cfg))
    targets = set(own_idx) | ({q_idx} if q_idx is not None else set())
    potted = [i for i in res.pocketed_indices if i in targets]
    if res.striker_pocketed:
        return "foul"
    if not potted:
        return "no pot"
    parts = []
    if res.striker_cushions > 0:
        parts.append(f"bank x{res.striker_cushions}")
    if res.first_contact_coin is not None and res.first_contact_coin not in potted:
        parts.append("combo")
    elif len(potted) > 1:
        parts.append(f"multi x{len(potted)}")
    return " + ".join(parts) if parts else "direct"


def _target_priors(cfg: BoardConfig, board: Board, max_targets: int) -> list[np.ndarray]:
    """Geometric prior aimed at each individual target coin (best cut/bank per coin)."""
    if board.must_cover or board.queen is None:
        targets = list(board.own)
        queen_ok = False
    elif len(board.own) <= 1:
        targets, queen_ok = [], True
    else:
        targets, queen_ok = list(board.own), True
    pockets = cfg.pocket_centers
    targets.sort(key=lambda p: nearest_pocket_dist(p, pockets))
    anchors: list[np.ndarray] = []
    if queen_ok and board.queen is not None:
        obs = encode_board_state(cfg, striker_pos=None, queen_pos=board.queen, puck_positions=[], must_cover_queen=False)
        anchors.append(compute_prior_and_features(obs, cfg, blocker_pucks=list(board.own) + list(board.opp))[0])
    for t in targets[:max_targets]:
        others = [p for p in board.own if p is not t] + list(board.opp)
        if board.queen is not None:
            others.append(board.queen)
        obs = encode_board_state(cfg, striker_pos=None, queen_pos=None, puck_positions=[t], must_cover_queen=False)
        anchors.append(compute_prior_and_features(obs, cfg, blocker_pucks=others)[0])
    return anchors


def _warmup_worker(_: int = 0) -> bool:
    return True


class ShotPlanner:
    """Pick the best shot by Monte-Carlo simulation of candidate actions."""

    def __init__(
        self,
        cfg: BoardConfig,
        n_candidates: int = 128,
        n_rollouts: int = 16,
        workers: int = 4,
        max_targets: int = 8,
        opp_penalty: float = 6.0,
        reward_cfg: RewardConfig | None = None,
        seed: int | None = None,
        n_wide: int = 600,
        refine_rounds: int = 2,
        n_elite: int = 12,
        refine_per_elite: int = 16,
        n_final: int = 24,
        allow_backward: bool = False,
        net=None,
        potnet=None,
        potnet_weight: float = 0.5,
        potnet_min_next_pots: float = 0.2,
        potnet_opp_risk: float = 0.4,
        gamma: float = 0.9,
        net_samples_per_comp: int = 3,
        lookahead_k: int = 0,
        lookahead_samples: int = 120,
        opp_denial_weight: float = 1.0,
        strategy: str = "v2",
        strategy_pot_pool: int = 8,
        strategy_safety_pool: int = 6,
        strategy_safety_screen: int = 72,
        strategy_rollouts: int = 10,
    ) -> None:
        # strategy "v2": every candidate (best pot shots + best safety shots) is judged over
        # noisy executions: points now + (turn continues ? my next-turn value : -opponent's
        # turn value), with board values from ShotNet's value head. "v1" = old lookahead.
        self.strategy = str(strategy)
        self.strategy_pot_pool = int(strategy_pot_pool)
        self.strategy_safety_pool = int(strategy_safety_pool)
        self.strategy_safety_screen = int(strategy_safety_screen)
        self.strategy_rollouts = int(strategy_rollouts)
        self.cfg = cfg
        self.net = net  # NumpyShotNet or None
        self.potnet = potnet  # NumpyPotNet or None (tiny next-board value net)
        self.potnet_weight = float(potnet_weight)
        self.potnet_min_next_pots = float(potnet_min_next_pots)
        self.potnet_opp_risk = float(potnet_opp_risk)
        self.gamma = float(gamma)
        self.net_samples_per_comp = int(net_samples_per_comp)
        self._net_payload = (str(id(net)) + str(np.random.random()), net.w) if net is not None else None
        self.n_wide = int(n_wide)
        self.refine_rounds = int(refine_rounds)
        self.n_elite = int(n_elite)
        self.refine_per_elite = int(refine_per_elite)
        self.n_final = int(n_final)
        self.allow_backward = bool(allow_backward)
        self.n_candidates = int(n_candidates)
        self.n_rollouts = max(1, int(n_rollouts))
        self.max_targets = int(max_targets)
        self.opp_penalty = float(opp_penalty)
        self.lookahead_k = max(0, int(lookahead_k))          # 0 = lookahead off
        self.lookahead_samples = max(1, int(lookahead_samples))
        self.opp_denial_weight = float(opp_denial_weight)
        self.reward_cfg = reward_cfg or RewardConfig()
        self.rng = np.random.default_rng(seed)
        self.workers = max(1, int(workers))
        self._pool: ProcessPoolExecutor | None = ProcessPoolExecutor(self.workers) if self.workers > 1 else None

    def set_models(self, cfg: BoardConfig, net, potnet=None) -> None:
        """Hot-swap physics, ShotNet and PotNet (used when the background learner publishes new models)."""
        self.cfg = cfg
        self.net = net
        self.potnet = potnet
        self._net_payload = (f"net-{time.time()}", net.w) if net is not None else None

    def warmup(self) -> None:
        """Pre-spawn pool workers asynchronously so Turn 1 planning avoids cold-start latency."""
        if self._pool is not None:
            for _ in range(self.workers):
                self._pool.submit(_warmup_worker, 0)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    @staticmethod
    def _is_packed_rack(board: Board) -> bool:
        pts = list(board.own) + list(board.opp) + ([board.queen] if board.queen is not None else [])
        if len(pts) < 12:
            return False
        return sum(1 for x, y in pts if (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.17 * 0.17) >= 10

    def _needs_split(self, board: Board) -> bool:
        """True only when packed racks or clustered/blocked own coins benefit from high-power rebound splits."""
        if self._is_packed_rack(board):
            return True
        if len(board.own) < 2:
            return False
        n_open, n_cl, _ = _board_openness(self.cfg, board)
        n_tgt = len(board.own) if (board.must_cover or board.queen is None) else (len(board.own) + 1)
        return n_cl > 0 or n_open < n_tgt

    def _candidates(self, base_act: np.ndarray, board: Board, needs_split: bool = True) -> tuple[list[np.ndarray], list[str]]:
        acts: list[np.ndarray] = [np.asarray(base_act, dtype=np.float32)]
        srcs: list[str] = ["prior"]

        if self._is_packed_rack(board):
            # Seed high-power break shots across the center rack so opening breaks try to pot
            for b_pos in (0.20, 0.35, 0.42, 0.50, 0.58, 0.65, 0.80):
                sx = self.cfg.baseline_x_from_pos(b_pos)
                for tx in (0.42, 0.46, 0.50, 0.54, 0.58):
                    ang = math.atan2(0.50 - self.cfg.baseline_y, tx - sx)
                    for pwr in (0.91, 0.985):
                        acts.append(encode_action(b_pos, ang, pwr))
                        srcs.append("break")

        anchors = _target_priors(self.cfg, board, self.max_targets)
        n_left = max(0, self.n_candidates - len(acts) - len(anchors))
        n_prior = n_left // 2 if anchors else n_left
        n_per_anchor = (n_left - n_prior) // max(1, len(anchors)) if anchors else 0

        for _ in range(n_prior):
            d = np.clip(self.rng.normal(0.0, 0.30, size=3), -0.999, 0.999).astype(np.float32)
            acts.append(combine_with_residual(base_act, d))
            srcs.append("prior+noise")
        for k, anc in enumerate(anchors):
            acts.append(anc.astype(np.float32))
            srcs.append(f"target#{k}")
            if needs_split and len(board.own) >= 2:
                b_a, ang_a, p_a = decode_action(anc, self.cfg)
                if p_a < 0.94:
                    acts.append(encode_action(b_a, ang_a, 0.975))
                    srcs.append(f"target#{k}+hi")
            for _ in range(n_per_anchor):
                d = np.clip(self.rng.normal(0.0, 0.30, size=3), -0.999, 0.999).astype(np.float32)
                acts.append(combine_with_residual(anc, d))
                srcs.append(f"target#{k}+noise")
        if self.net is not None:
            for a, src in self.net.propose(board.own, board.opp, board.queen, board.must_cover,
                                           self.net_samples_per_comp, self.rng):
                acts.append(a)
                srcs.append(src)
        if needs_split and not self._is_packed_rack(board):
            for hp in _hi_power_cut_probes(self.cfg, board, max_targets=4):
                acts.append(hp)
                srcs.append("cut+hi")
        return acts, srcs

    def _evaluate(
        self, board: Board, acts: list[np.ndarray], noises: list[tuple], use_value: bool = False,
        prefer_accurate: bool = False,
    ) -> list[tuple[float, float, float]]:
        if not acts:
            return []
        extra = ((self._net_payload if use_value else None, self.gamma if use_value else 0.0, prefer_accurate)
                 if (use_value or prefer_accurate) else ())
        if self._pool is None:
            return _eval_chunk((self.cfg, board, acts, noises, self.reward_cfg, self.opp_penalty, *extra))
        n_w = min(self.workers, len(acts))
        chunks = [acts[i::n_w] for i in range(n_w)]
        futs = [
            self._pool.submit(_eval_chunk, (self.cfg, board, ch, noises, self.reward_cfg, self.opp_penalty, *extra))
            for ch in chunks
        ]
        results: list[tuple[float, float, float]] = [None] * len(acts)  # type: ignore[list-item]
        for i, f in enumerate(futs):
            for j, r in enumerate(f.result()):
                results[i + j * n_w] = r
        return results

    def _afters(self, board: Board, items: list[tuple], prefer_accurate: bool = False) -> list[tuple]:
        if not items:
            return []
        extra = (prefer_accurate,) if prefer_accurate else ()
        if self._pool is None:
            return _after_chunk((self.cfg, board, items, self.reward_cfg, self.opp_penalty, *extra))
        n_w = min(self.workers, len(items))
        chunks = [items[i::n_w] for i in range(n_w)]
        futs = [self._pool.submit(_after_chunk, (self.cfg, board, ch, self.reward_cfg, self.opp_penalty, *extra))
                for ch in chunks]
        res: list = [None] * len(items)
        for i, f in enumerate(futs):
            for j, r in enumerate(f.result()):
                res[i + j * n_w] = r
        return res

    def _quick_values_batch(self, boards: list[Board], n_samples: int | None = None) -> list[float]:
        """Compute physics-simulated lookahead board values in parallel across workers."""
        if not boards:
            return []
        k = self.lookahead_samples if n_samples is None else max(8, int(n_samples))
        seed_base = int(self.rng.integers(0, 2**31 - 1))
        if self._pool is None or len(boards) == 1:
            return _quick_value_worker((self.cfg, boards, self.reward_cfg, self.opp_penalty, k, seed_base))
        n_w = min(self.workers, len(boards))
        chunks = [boards[i::n_w] for i in range(n_w)]
        futs = [
            self._pool.submit(_quick_value_worker, (self.cfg, ch, self.reward_cfg, self.opp_penalty, k, seed_base + i))
            for i, ch in enumerate(chunks)
        ]
        res: list[float] = [0.0] * len(boards)
        for i, f in enumerate(futs):
            for j, v in enumerate(f.result()):
                res[i + j * n_w] = float(v)
        return res

    def _board_values(self, boards: list[Board], n_samples: int | None = None) -> list[float]:
        """Expected points for the side to shoot on each board using real physics lookahead."""
        return self._quick_values_batch(boards, n_samples=n_samples)

    def _outcome_values(self, outcomes: list[tuple], n_samples: int | None = None) -> list[float]:
        """Per simulated outcome: points + (continue ? gamma * my value : -w * opponent's value)."""
        my_b, my_i, op_b, op_i = [], [], [], []
        for i, (s, k, f, cont, a) in enumerate(outcomes):
            after = Board(*a)
            if not after.own and after.queen is None:
                continue  # board cleared: game over
            if cont:
                my_b.append(after)
                my_i.append(i)
            else:
                op_b.append(rotate_board(end_turn(self.cfg, after, bool(f))))
                op_i.append(i)
        vals_all = self._board_values(my_b + op_b, n_samples=n_samples)
        tot = [float(o[0]) for o in outcomes]
        for i, v in zip(my_i, vals_all[: len(my_b)]):
            tot[i] += self.gamma * v
        for i, v in zip(op_i, vals_all[len(my_b) :]):
            tot[i] -= self.opp_denial_weight * v
        return tot

    def _strategy_v2(self, board: Board, acts: list[np.ndarray], screen: list[float],
                     top: list[int], scores: np.ndarray,
                     robust: list[tuple[float, float, float]] | None = None,
                     cached_outs: dict[int, list[tuple]] | None = None,
                     needs_split: bool = True) -> tuple[int, dict]:
        """Pick the shot with best expected points + physics-simulated future board value."""
        is_break = self._is_packed_rack(board)
        hard = (lambda i: float(decode_action(acts[i], self.cfg)[2]) >= 0.8) if is_break else (lambda i: True)  # noqa: E731
        order_top = [int(i) for i in np.argsort(scores)[::-1] if hard(top[int(i)])]
        pot_pool: list[int] = []
        seen_look: set[tuple[int, int, bool]] = set()
        for idx_o in order_top:
            act_i = top[idx_o]
            b_o, a_o, p_o = decode_action(acts[act_i], self.cfg)
            key = (int(round(b_o * 6)), int(round(a_o * 8)), p_o >= 0.94)
            if key not in seen_look:
                seen_look.add(key)
                pot_pool.append(act_i)
                if len(pot_pool) >= self.strategy_pot_pool:
                    break
        for idx_o in order_top:
            if len(pot_pool) >= self.strategy_pot_pool:
                break
            if top[idx_o] not in pot_pool:
                pot_pool.append(top[idx_o])
        if not pot_pool:
            pot_pool = [top[int(np.argmax(scores))]]
        # Always let top safe full-power cuts reach lookahead when clusters/blockers need splitting.
        best_r = float(scores[order_top[0]]) if order_top else float(np.max(scores))
        hi_pool = [
            top[i] for i in order_top
            if top[i] not in pot_pool
            and float(decode_action(acts[top[i]], self.cfg)[2]) >= 0.94
            and float(scores[i]) >= best_r - 2.5
        ][:4] if needs_split else []
        pool = list(pot_pool) + hi_pool

        # Screen safety / defensive break shots only on break racks or when no strong pot exists.
        best_pot_exp = max((float(robust[i][1]) for i in order_top[: len(pot_pool)]), default=0.0) if robust else 0.0
        if is_break or best_pot_exp < 0.75:
            sc = np.asarray(screen)
            ok = [int(i) for i in np.argsort(sc)[::-1]
                  if sc[i] > self.reward_cfg.striker_foul / 2 and int(i) not in pool and hard(int(i))]
            n_safe_check = min(16, max(4, self.strategy_safety_screen // 3))
            if len(ok) > n_safe_check:
                head = ok[: n_safe_check // 2]
                rest = ok[n_safe_check // 2 :]
                pick = self.rng.choice(len(rest), n_safe_check - len(head), replace=False)
                ok = head + [rest[int(j)] for j in pick]
            if ok:
                sv = self._outcome_values(self._afters(board, [(acts[i], (0.0, 0.0, 0.0)) for i in ok]), n_samples=24)
                for j in np.argsort(sv)[::-1][: min(4, self.strategy_safety_pool)]:
                    pool.append(ok[int(j)])
        pool = list(dict.fromkeys(pool))

        # Reuse Stage 3's 16-rollout after-states for pot_pool; roll noises only for extra safeties.
        need_sim = [i for i in pool if not cached_outs or i not in cached_outs]
        extra_map: dict[int, list[tuple]] = {}
        if need_sim:
            det = (0.0, 0.0, 0.0)
            R = max(1, self.strategy_rollouts)
            noises = [det] + [tuple(float(self.rng.normal(0.0, s)) for s in self.cfg.exec_noise) for _ in range(R - 1)]
            outs = self._afters(board, [(acts[i], n) for i in need_sim for n in noises])
            for k, i in enumerate(need_sim):
                extra_map[i] = outs[k * R : (k + 1) * R]

        rep_boards: list[Board] = []
        cand_specs: list[tuple[int, list, float, float, int | None, int | None, float]] = []
        for i in pool:
            o = cached_outs[i] if (cached_outs and i in cached_outs) else extra_map[i]
            pts = float(np.mean([x[0] for x in o]))
            p_cont = float(np.mean([x[3] for x in o]))
            my_idx: int | None = None
            op_idx: int | None = None
            cont_opens: list[float] = []
            det_open: float | None = None
            for x in o:
                after = Board(*x[4])
                if x[3] and (after.own or after.queen is not None):
                    op_val = _board_openness(self.cfg, after)[2]
                    cont_opens.append(op_val)
                    if my_idx is None:
                        my_idx = len(rep_boards)
                        rep_boards.append(after)
                        det_open = op_val
                elif not x[3] and op_idx is None and (after.own or after.opp or after.queen is not None):
                    op_idx = len(rep_boards)
                    rep_boards.append(rotate_board(end_turn(self.cfg, after, bool(x[2]))))
            open_drift = (float(np.mean(cont_opens)) - det_open) if (cont_opens and det_open is not None) else 0.0
            cand_specs.append((i, o, pts, p_cont, my_idx, op_idx, open_drift))

        lk_samples = min(64, self.lookahead_samples)
        rep_vals = self._quick_values_batch(rep_boards, n_samples=lk_samples)
        if self.net is not None and rep_boards:
            try:
                nv = np.clip(
                    self.net.values([(b.own, b.opp, b.queen, b.must_cover) for b in rep_boards]),
                    -15.0, 30.0,
                )
                rep_vals = [0.85 * float(rv) + 0.15 * float(nvi) for rv, nvi in zip(rep_vals, nv)]
            except Exception:
                pass
        # PotNet: tiny value net on the board each shot leaves. It says if the next shot can
        # pot our coins easily. Weak next boards (when we keep the turn) are filtered out.
        pn_pots: np.ndarray | None = None
        pn_keep: np.ndarray | None = None
        if self.potnet is not None and rep_boards:
            try:
                pp, pk = self.potnet.predict([(b.own, b.opp, b.queen, b.must_cover) for b in rep_boards])
                pn_pots = np.asarray(pp, dtype=np.float64)
                pn_keep = np.asarray(pk, dtype=np.float64)
            except Exception:
                pn_pots = pn_keep = None
        coin_w = float(self.reward_cfg.coin_pocketed)
        scored: list[tuple[bool, float, int, dict]] = []
        for i, o, pts, p_cont, my_idx, op_idx, open_drift in cand_specs:
            v_my = (rep_vals[my_idx] + 0.5 * open_drift) if my_idx is not None else 0.0
            v_opp = rep_vals[op_idx] if op_idx is not None else 0.0
            v = pts + self.gamma * p_cont * v_my - self.opp_denial_weight * (1.0 - p_cont) * v_opp
            next_pots: float | None = None
            next_keep = 0.0
            opp_next_pots: float | None = None
            opp_risk = 0.0
            if pn_pots is not None:
                if my_idx is not None:
                    next_pots = float(pn_pots[my_idx])
                    next_keep = float(pn_keep[my_idx])
                    v += self.potnet_weight * coin_w * self.gamma * p_cont * next_pots
                if op_idx is not None:
                    opp_next_pots = float(pn_pots[op_idx])
                    opp_risk = (1.0 - p_cont) * opp_next_pots
                    v -= coin_w * self.opp_denial_weight * (self.potnet_weight + 0.35) * opp_risk
            weak = bool(
                pn_pots is not None and my_idx is not None and p_cont >= 0.5 and pts > 0.5
                and next_pots is not None and next_pots < self.potnet_min_next_pots
            )
            # Handover check: if the turn passes and the board we give the opponent is easy
            # (PotNet expects many opponent pots), drop this shot when a safer shot exists.
            bad_opp = bool(
                pn_pots is not None and op_idx is not None and opp_risk >= self.potnet_opp_risk
            )
            skip = weak or bad_opp
            scored.append((skip, v, i, {
                "value": v,
                "points": pts,
                "pots": float(np.mean([x[1] for x in o])),
                "fouls": float(np.mean([x[2] for x in o])),
                "keeps_turn": p_cont,
                "my_next_value": v_my,
                "opp_next_value": v_opp,
                "next_pots": next_pots,
                "next_keep": next_keep,
                "opp_next_pots": opp_next_pots,
                "weak_next": weak,
                "bad_opp": bad_opp,
                "safety": i not in pot_pool,
            }))
        strong = [c for c in scored if not c[0]]
        pick_from = strong if strong else scored
        _, _, best, info = max(pick_from, key=lambda c: c[1])
        return best, info

    def _quick_value(self, board: Board) -> float:
        """Lookahead board value: quick noiseless search from `board`'s shooter side."""
        return self._quick_values_batch([board], n_samples=self.lookahead_samples)[0]

    def _wide_samples(self, n: int) -> list[np.ndarray]:
        """Low-discrepancy samples over the whole action space (normalized [-1, 1]^3)."""
        return _halton_wide_samples(n, self.allow_backward, self.rng)

    def _perturb(self, act: np.ndarray, sigma: tuple[float, float, float]) -> np.ndarray:
        out = act + self.rng.normal(0.0, 1.0, size=3) * np.asarray(sigma)
        out[0] = np.clip(out[0], -0.999, 0.999)
        out[1] = ((out[1] + 1.0) % 2.0) - 1.0
        out[2] = np.clip(out[2], -0.999, 0.999)
        return out.astype(np.float32)

    def plan_net(self, board: Board) -> PlanResult:
        """ShotNet seeds the shot; the same physics pipeline as plan() picks the final shot.

        ShotNet proposes its shots (mixture components and samples). Those become the seed
        candidates, then the planner's normal pipeline runs: noiseless screening, refinement
        around the best seeds, power probes, noisy rollouts and strategy lookahead.
        Falls back to the normal planner when no ShotNet is loaded or it proposes nothing.
        """
        t0 = time.monotonic()
        if self.net is None:
            return self.plan(board)
        proposals = self.net.propose(board.own, board.opp, board.queen, board.must_cover,
                                    self.net_samples_per_comp, self.rng)
        acts: list[np.ndarray] = []
        srcs: list[str] = []
        seen: set[tuple[float, float, float]] = set()
        for a, src in proposals:
            a = snap_striker(self.cfg, board, a)
            key = (round(float(a[0]), 3), round(float(a[1]), 3), round(float(a[2]), 3))
            if key in seen:
                continue
            seen.add(key)
            acts.append(np.asarray(a, dtype=np.float32))
            srcs.append(src)
        if not acts:
            return self.plan(board)
        needs_split = self._needs_split(board)
        prefer_acc = not needs_split
        res = self._search(board, acts, srcs, needs_split=needs_split, prefer_acc=prefer_acc,
                           tie_idx=0, t0=t0)
        if res.diagnostics is not None:
            res.diagnostics["strategy"] = f"shotnet+{res.diagnostics.get('strategy', self.strategy)}"
        return res

    def plan(self, board: Board) -> PlanResult:
        """Full simulation search: prior + target + wide candidates, then physics screening,
        refinement, noisy rollouts and lookahead."""
        t0 = time.monotonic()
        needs_split = self._needs_split(board)
        prefer_acc = not needs_split
        obs = encode_board_state(self.cfg, None, board.queen, board.own, board.must_cover)
        base_act, _ = compute_prior_and_features(obs, self.cfg, blocker_pucks=list(board.opp) or None)
        acts, srcs = self._candidates(base_act, board, needs_split=needs_split)
        if self.n_wide > 0:
            wide = self._wide_samples(self.n_wide)
            acts += wide
            srcs += ["wide"] * len(wide)
        return self._search(board, acts, srcs, needs_split=needs_split, prefer_acc=prefer_acc,
                            tie_idx=0, t0=t0)

    def _search(self, board: Board, acts: list[np.ndarray], srcs: list[str], needs_split: bool,
                prefer_acc: bool, tie_idx: int | None, t0: float) -> PlanResult:
        """Shared physics pipeline used by plan() and plan_net(): screen -> refine -> probes ->
        noisy rollouts -> strategy lookahead. `acts`/`srcs` are the seed candidates."""
        # simulate exactly the striker spot the real game will use
        acts = [snap_striker(self.cfg, board, a) for a in acts]

        # 1. screen everything with one noiseless sim
        det = [(0.0, 0.0, 0.0)]
        screen = [r[0] for r in self._evaluate(board, acts, det, prefer_accurate=prefer_acc)]
        packed_break = self._is_packed_rack(board)

        def _ranked_screen(limit: int, exclude: int | None = None) -> list[int]:
            order = [int(i) for i in np.argsort(screen)[::-1] if i != exclude]
            if packed_break:
                hard = [i for i in order if float(decode_action(acts[i], self.cfg)[2]) >= 0.80]
                if hard:
                    order = hard
            return order[:limit]

        # 2. refine around the best screened shots with shrinking noise
        sigmas = [(0.05, 0.020, 0.06), (0.02, 0.007, 0.025), (0.008, 0.003, 0.01)][: self.refine_rounds]
        for sig in sigmas:
            elites = _ranked_screen(self.n_elite)
            new, new_src = [], []
            for e in elites:
                base_src = srcs[e].split("+")[0]
                for _ in range(self.refine_per_elite):
                    new.append(snap_striker(self.cfg, board, self._perturb(acts[e], sig)))
                    new_src.append(base_src + "+refine")
            acts += new
            srcs += new_src
            screen += [r[0] for r in self._evaluate(board, new, det, prefer_accurate=prefer_acc)]

        # 2b. Probe high-power rebound splits when blockers exist; otherwise tune accurate crisp cuts.
        boost_acts, boost_srcs = [], []
        seen_lines: set[tuple[int, int]] = set()
        for e in _ranked_screen(min(10, self.n_elite)):
            b_e, a_e, p_e = decode_action(acts[e], self.cfg)
            line_key = (int(round(b_e * 25)), int(round(a_e * 30)))
            if line_key in seen_lines:
                continue
            seen_lines.add(line_key)
            base_src = srcs[e].split("+")[0]
            if needs_split:
                probes = [0.975] if p_e < 0.94 else []
                if p_e < 0.82:
                    probes.append(min(0.90, float(p_e) + 0.16))
            else:
                probes = [min(0.84, float(p_e) + 0.14)] if p_e < 0.74 else []
            for pb in probes:
                boost_acts.append(snap_striker(self.cfg, board, encode_action(b_e, a_e, pb)))
                boost_srcs.append(base_src + ("+hi" if pb >= 0.94 else "+boost"))
        if boost_acts:
            acts += boost_acts
            srcs += boost_srcs
            screen += [r[0] for r in self._evaluate(board, boost_acts, det, prefer_accurate=prefer_acc)]

        # 3. robust re-test of diverse top shots (reserve hi-power slots only when splitting blockers)
        ranked_s = _ranked_screen(len(screen), exclude=0)
        best_s = float(screen[ranked_s[0]]) if ranked_s else 0.0
        base_top: list[int] = []
        seen_top: set[tuple[int, int, bool]] = set()
        for i in ranked_s:
            b_i, a_i, p_i = decode_action(acts[i], self.cfg)
            key = (int(round(b_i * 6)), int(round(a_i * 8)), p_i >= 0.94)
            if key not in seen_top:
                seen_top.add(key)
                base_top.append(i)
                if len(base_top) >= self.n_final:
                    break
        for i in ranked_s:
            if len(base_top) >= self.n_final:
                break
            if i not in base_top:
                base_top.append(i)
        hi_s = [
            i for i in ranked_s
            if i not in base_top
            and float(decode_action(acts[i], self.cfg)[2]) >= 0.94
            and float(screen[i]) >= best_s - 2.5
        ][: min(6, max(2, self.n_final // 4))] if needs_split else []
        top = [0] + base_top[: max(1, self.n_final - len(hi_s))] + hi_s
        noises = det + [
            tuple(float(self.rng.normal(0.0, s)) for s in self.cfg.exec_noise) for _ in range(self.n_rollouts - 1)
        ]
        cached_outs: dict[int, list[tuple]] | None = None
        if self.lookahead_k > 0 and self.strategy == "v2":
            R3 = len(noises)
            all_outs = self._afters(board, [(acts[i], n) for i in top for n in noises], prefer_accurate=prefer_acc)
            cached_outs = {}
            robust = []
            for k_idx, act_i in enumerate(top):
                o = all_outs[k_idx * R3 : (k_idx + 1) * R3]
                cached_outs[act_i] = o
                robust.append((
                    float(np.mean([x[0] for x in o])),
                    float(np.mean([x[1] for x in o])),
                    float(np.mean([1.0 if x[2] else 0.0 for x in o])),
                ))
        else:
            robust = self._evaluate(board, [acts[i] for i in top], noises, use_value=False, prefer_accurate=prefer_acc)
        scores = np.array([r[0] for r in robust])
        if tie_idx is not None:
            scores[tie_idx] += 1e-3  # tie -> prefer the simplest seed shot
        if packed_break:
            hard_top = [idx for idx, act_idx in enumerate(top) if float(decode_action(acts[act_idx], self.cfg)[2]) >= 0.80]
            elig = hard_top if hard_top else list(range(len(top)))
        else:
            elig = list(range(len(top)))
        b = max(elig, key=lambda idx: float(scores[idx]))
        my_next, opp_next, keeps_turn = 0.0, 0.0, False

        # 4. strategy lookahead: value the board each top shot leaves behind.
        #    If the turn continues, the value is my best next shot. If the turn passes,
        #    it is the opponent's best shot (subtracted: a shot that leaves the opponent
        #    nothing is worth more). Unlikely pots count the opponent term more.
        def _build_diag(
            chosen_act_idx: int,
            look_totals: dict[int, float] | None = None,
            look_details: dict[int, tuple[float, float, bool]] | None = None,
            v2_info: dict | None = None,
        ) -> dict:
            stage_counts: dict[str, int] = {}
            for s_lbl in srcs:
                stage_counts[s_lbl] = stage_counts.get(s_lbl, 0) + 1
            order_all = list(np.argsort(scores)[::-1])
            top_set = set(top)
            ranked = []
            for i in order_all:
                idx_act = top[int(i)]
                v_m, v_o, k_t = (look_details[int(i)] if (look_details and int(i) in look_details) else (0.0, 0.0, False))
                l_tot = float(look_totals[int(i)]) if (look_totals and int(i) in look_totals) else None
                ranked.append({
                    "action": np.asarray(acts[idx_act], dtype=np.float32),
                    "source": srcs[idx_act],
                    "screen_score": float(screen[idx_act]),
                    "expected_score": float(robust[int(i)][0]),
                    "expected_pocketed": float(robust[int(i)][1]),
                    "foul_prob": float(robust[int(i)][2]),
                    "my_next_value": float(v_m),
                    "opp_next_value": float(v_o),
                    "keeps_turn": bool(k_t),
                    "lookahead_total": l_tot,
                    "selected": int(idx_act) == int(chosen_act_idx),
                })
            if v2_info is not None and not any(r["selected"] for r in ranked):
                ranked.append({
                    "action": np.asarray(acts[chosen_act_idx], dtype=np.float32),
                    "source": srcs[chosen_act_idx] + ("+safety" if v2_info.get("safety") else ""),
                    "screen_score": float(screen[chosen_act_idx]),
                    "expected_score": float(v2_info["points"]),
                    "expected_pocketed": float(v2_info["pots"]),
                    "foul_prob": float(v2_info["fouls"]),
                    "my_next_value": float(v2_info.get("my_next_value", v2_info["value"])),
                    "opp_next_value": float(v2_info.get("opp_next_value", 0.0)),
                    "next_pots": v2_info.get("next_pots"),
                    "opp_next_pots": v2_info.get("opp_next_pots"),
                    "keeps_turn": bool(v2_info["keeps_turn"] >= 0.5),
                    "lookahead_total": float(v2_info["value"]),
                    "selected": True,
                })
            if v2_info is not None:
                for r in ranked:
                    if r["selected"]:
                        r["next_pots"] = v2_info.get("next_pots")
                        r["opp_next_pots"] = v2_info.get("opp_next_pots")
                        r["bad_opp"] = bool(v2_info.get("bad_opp", False))
            screen_other = []
            for idx_s in np.argsort(screen)[::-1]:
                if int(idx_s) in top_set:
                    continue
                screen_other.append({
                    "action": np.asarray(acts[int(idx_s)], dtype=np.float32),
                    "source": srcs[int(idx_s)],
                    "screen_score": float(screen[int(idx_s)]),
                })
                if len(screen_other) >= 15:
                    break
            return {
                "strategy": self.strategy,  # caller may prefix with shotnet
                "stage_counts": stage_counts,
                "n_screen_evaluated": len(screen),
                "n_robust_evaluated": len(top),
                "n_lookahead_evaluated": len(look_totals) if look_totals is not None else (len(top) if v2_info else 0),
                "ranked_candidates": ranked,
                "screen_top_other": screen_other,
            }

        if self.lookahead_k > 0 and self.strategy == "v2":
            i_best, info = self._strategy_v2(board, acts, screen, top, scores, robust=robust, cached_outs=cached_outs)
            best_act = np.asarray(acts[i_best], dtype=np.float32)
            order = np.argsort(scores)[::-1][:6]
            alternatives = [(np.asarray(acts[top[i]], dtype=np.float32), float(robust[i][0])) for i in order]
            return PlanResult(
                action=best_act, expected_score=info["points"], expected_pocketed=info["pots"],
                foul_prob=info["fouls"], prior_score=float(robust[0][0]),
                source=srcs[i_best] + ("+safety" if info["safety"] else ""), n_candidates=len(acts),
                seconds=time.monotonic() - t0, shot_type=classify_shot(self.cfg, board, best_act),
                alternatives=alternatives, my_next_value=float(info.get("my_next_value", 0.0)),
                opp_next_value=float(info.get("opp_next_value", 0.0)),
                keeps_turn=info["keeps_turn"] >= 0.5,
                diagnostics=_build_diag(i_best, v2_info=info),
            )
        totals: dict[int, float] | None = None
        details: dict[int, tuple[float, float, bool]] | None = None
        if self.lookahead_k > 0:
            totals = {}
            details = {}
            look_pool = sorted(elig, key=lambda i: float(scores[i]), reverse=True)[: self.lookahead_k]
            for idx in look_pool:
                b_pos, ang, pwr = decode_action(acts[top[idx]], self.cfg)
                _, _, foul, after, cont = simulate_full(
                    self.cfg, board, float(b_pos), float(ang), float(pwr), self.reward_cfg, self.opp_penalty
                )
                cleared = not after.own and after.queen is None
                v_my, v_opp, denial = 0.0, 0.0, 0.0
                if cont:
                    v_my = self._quick_value(after)
                elif not cleared and not packed_break:    # on a break rack, never prefer "no pot" over opening the rack
                    exp_pots = max(0.0, float(robust[idx][1]))
                    w = self.opp_denial_weight * (1.0 + (1.0 - min(1.0, exp_pots / 0.5)))
                    v_opp = self._quick_value(rotate_board(after))
                    denial = w * v_opp
                totals[idx] = float(scores[idx]) + v_my - denial
                details[idx] = (v_my, v_opp, bool(cont))
            b = max(totals, key=lambda i: totals[i])
            my_next, opp_next, keeps_turn = details[b]
        order = np.argsort(scores)[::-1][:6]
        alternatives = [(np.asarray(acts[top[i]], dtype=np.float32), float(robust[i][0])) for i in order]
        best_act = np.asarray(acts[top[b]], dtype=np.float32)
        return PlanResult(
            action=best_act,
            expected_score=float(robust[b][0]),
            expected_pocketed=float(robust[b][1]),
            foul_prob=float(robust[b][2]),
            prior_score=float(robust[0][0]),
            source=srcs[top[b]],
            n_candidates=len(acts),
            seconds=time.monotonic() - t0,
            shot_type=classify_shot(self.cfg, board, best_act),
            alternatives=alternatives,
            my_next_value=float(my_next),
            opp_next_value=float(opp_next),
            keeps_turn=bool(keeps_turn),
            diagnostics=_build_diag(top[b], look_totals=totals, look_details=details),
        )


def predict_post_board(
    cfg: BoardConfig,
    pucks: Sequence[Point],
    queen: Point | None,
    striker_x: float | None,
    baseline_pos: float,
    angle_rad: float,
    power: float,
) -> tuple[list[Point], Point | None, bool]:
    """Deterministic sim of one shot on an all-coins board. Returns (post_pucks, post_queen, striker_foul).

    If `striker_x` (canonical) is given, the striker is placed there instead of at `baseline_pos`.
    """
    board = Board(own=list(pucks), opp=[], queen=queen, must_cover=False)
    w, own_idx, _, q_idx = _build_world(cfg, board)
    b = cfg.pos_from_baseline_x(striker_x) if striker_x is not None else baseline_pos
    res = w.shoot(b, angle_rad, power)
    post = [(float(w.pos[i, 0]), float(w.pos[i, 1])) for i in own_idx if w.active[i]]
    post_q = (float(w.pos[q_idx, 0]), float(w.pos[q_idx, 1])) if (q_idx is not None and w.active[q_idx]) else None
    return post, post_q, bool(res.striker_pocketed)


def find_counterfactual_safe_shot(
    cfg: BoardConfig,
    board: Board,
    bad_action: Sequence[float],
    opp_penalty: float = 8.0,
    reward_cfg: RewardConfig | None = None,
) -> list[float] | None:
    """Search for a safe non-foul alternative action away from `bad_action` on a failed/foul real board."""
    from dataclasses import replace

    if not board.own and board.queen is None:
        return None
    bad = np.asarray(bad_action, dtype=np.float32).reshape(3)
    b_bad, ang_bad, p_bad = decode_action(bad, cfg)
    rc = reward_cfg or RewardConfig()
    strict_rc = replace(rc, striker_foul=min(float(rc.striker_foul), -25.0))
    strict_cfg = replace(
        cfg,
        exec_noise_pos=max(0.006, 1.5 * float(cfg.exec_noise_pos)),
        exec_noise_angle=max(0.008, 1.5 * float(cfg.exec_noise_angle)),
        exec_noise_power=max(0.025, 1.5 * float(cfg.exec_noise_power)),
    )
    pl = ShotPlanner(
        strict_cfg, n_candidates=24, n_wide=48, refine_rounds=1, n_elite=6,
        refine_per_elite=6, n_final=6, n_rollouts=6, workers=1,
        opp_penalty=opp_penalty, reward_cfg=strict_rc, lookahead_k=0, seed=7,
    )
    try:
        obs = encode_board_state(strict_cfg, None, board.queen, board.own, board.must_cover)
        base_act, _ = compute_prior_and_features(obs, strict_cfg, blocker_pucks=list(board.opp) or None)
        acts, _ = pl._candidates(base_act, board, needs_split=pl._needs_split(board))
        acts.extend(pl._wide_samples(48))
        acts = [snap_striker(strict_cfg, board, a) for a in acts]
        filtered = []
        for a in acts:
            b, ang, p = decode_action(a, strict_cfg)
            da = abs(((ang - ang_bad + math.pi) % (2 * math.pi)) - math.pi)
            if abs(b - b_bad) < 0.06 and da < 0.10 and abs(p - p_bad) < 0.15:
                continue
            filtered.append(a)
        if not filtered:
            return None
        noises = [(0.0, 0.0, 0.0)] + [
            tuple(float(pl.rng.normal(0.0, s)) for s in strict_cfg.exec_noise) for _ in range(7)
        ]
        res = pl._evaluate(board, filtered, noises, use_value=False, prefer_accurate=True)
        best_i = max(range(len(filtered)), key=lambda i: float(res[i][0]) - 20.0 * float(res[i][2]))
        sc, _, foul_p = res[best_i]
        if foul_p <= 0.05 and sc > 0.0:
            return [round(float(v), 5) for v in filtered[best_i]]
        return None
    finally:
        pl.close()


def reaim_from_striker(
    cfg: BoardConfig,
    board: Board,
    actual_b_pos: float,
    orig_act: Sequence[float] | None = None,
    opp_penalty: float = 6.0,
    reward_cfg: RewardConfig | None = None,
) -> tuple[np.ndarray, float, float, float] | None:
    """Fast (<0.1s) fallback when the game's slider stops slightly off target: re-aim from `actual_b_pos`."""
    if not board.own and board.queen is None:
        return None
    rc = reward_cfg or RewardConfig()
    b_pos = float(np.clip(actual_b_pos, 0.0, 1.0))
    sx = float(cfg.baseline_x_from_pos(b_pos))
    base_y = float(cfg.baseline_y)
    ghost_off = float(cfg.coin_radius + cfg.striker_radius)
    pockets = cfg.pocket_centers

    cands: list[np.ndarray] = []
    if orig_act is not None:
        _, ang0, pwr0 = decode_action(np.asarray(orig_act, dtype=np.float32), cfg)
        for da in (0.0, -0.03, 0.03, -0.07, 0.07, -0.13, 0.13, -0.22, 0.22):
            for pw in (float(pwr0), 0.975):
                cands.append(encode_action(b_pos, float(ang0) + da, pw))

    targets = list(board.own) if (board.must_cover or board.queen is None) else ([board.queen] + list(board.own))
    for tx, ty in targets:
        for k in range(4):
            pkx, pky = float(pockets[k, 0]), float(pockets[k, 1])
            dxp, dyp = pkx - tx, pky - ty
            dp = math.hypot(dxp, dyp)
            if dp < 1e-5:
                continue
            gx, gy = tx - (dxp / dp) * ghost_off, ty - (dyp / dp) * ghost_off
            vsx, vsy = gx - sx, gy - base_y
            ds = math.hypot(vsx, vsy)
            if ds < 1e-5 or vsy <= 0.0 or (vsx * dxp + vsy * dyp) / (ds * dp) < 0.15:
                continue
            ang_g = math.atan2(vsy, vsx)
            for da in (0.0, -0.03, 0.03):
                for pw in (0.72, 0.88, 0.975):
                    cands.append(encode_action(b_pos, ang_g + da, pw))

    for ang_s in np.linspace(0.18, math.pi - 0.18, 16):
        for pw in (0.72, 0.975):
            cands.append(encode_action(b_pos, float(ang_s), pw))

    det = _eval_chunk((cfg, board, cands, [(0.0, 0.0, 0.0)], rc, opp_penalty, None, 0.0, False))
    top_idx = sorted(range(len(cands)), key=lambda i: float(det[i][0]) - 20.0 * float(det[i][2]), reverse=True)[:6]
    rng = np.random.default_rng(11)
    noises = [(0.0, 0.0, 0.0)] + [tuple(float(rng.normal(0.0, s)) for s in cfg.exec_noise) for _ in range(4)]
    top_acts = [cands[i] for i in top_idx]
    robust = _eval_chunk((cfg, board, top_acts, noises, rc, opp_penalty, None, 0.0, False))
    best_i = max(range(len(top_acts)), key=lambda i: float(robust[i][0]) - 20.0 * float(robust[i][2]))
    sc, pots, foul_p = robust[best_i]
    return top_acts[best_i], float(sc), float(pots), float(foul_p)


def board_distance(a: Sequence[Point], b: Sequence[Point], cap: float = 0.12) -> float:
    """Optimal-assignment position error between two coin sets; unmatched coins cost `cap`."""
    if not a and not b:
        return 0.0
    if not a or not b:
        return cap * max(len(a), len(b))
    from scipy.optimize import linear_sum_assignment

    A = np.asarray(a, dtype=np.float64)
    B = np.asarray(b, dtype=np.float64)
    D = np.minimum(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1), cap)
    r, c = linear_sum_assignment(D)
    return float(D[r, c].sum() + cap * abs(len(a) - len(b)))
