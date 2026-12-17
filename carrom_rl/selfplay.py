"""Self-play data generation for ShotNet (expert iteration).

The planner (optionally helped by the current ShotNet) plays turns on random boards in the
sim. Shots are executed with randomized physics + execution noise, so the turn goes on only
when a shot really works. Every decision becomes a training sample:
  targets : the planner's best robust shots (several, weighted by score) -> policy head
  value   : points actually collected from this board until the turn ended -> value head
"""

from __future__ import annotations

import time

import numpy as np

from carrom_rl.config import BoardConfig, RewardConfig, sample_randomized_config
from carrom_rl.physics import create_flower_rack, create_random_board
from carrom_rl.planner import Board, ShotPlanner, simulate_full
from carrom_rl.state_encoder import decode_action

Point = tuple[float, float]


def random_board(cfg: BoardConfig, rng: np.random.Generator) -> Board:
    """Opening racks and a wide variety of mid-game positions (two colors + optional queen)."""
    r = rng.random()
    if r < 0.15:
        pos, types = create_flower_rack(cfg, n_pucks=18, include_queen=True, rng=rng)
        coins = [tuple(p) for p, t in zip(pos, types) if t == 1]
        rng.shuffle(coins)
        queen = next((tuple(p) for p, t in zip(pos, types) if t == 2), None)
        return Board(own=coins[:9], opp=coins[9:], queen=queen, must_cover=False)
    n_own = int(rng.integers(1, 10))
    n_opp = int(rng.integers(0, 10))
    has_q = rng.random() < 0.55
    pos, types = create_random_board(cfg, n_pucks=n_own + n_opp, include_queen=has_q, rng=rng)
    coins = [tuple(p) for p, t in zip(pos, types) if t == 1]
    queen = next((tuple(p) for p, t in zip(pos, types) if t == 2), None)
    must_cover = queen is None and rng.random() < 0.10
    return Board(own=coins[:n_own], opp=coins[n_own:], queen=queen, must_cover=must_cover)


def _as_json_board(b: Board) -> dict:
    rnd = lambda pts: [[round(float(x), 5), round(float(y), 5)] for x, y in pts]  # noqa: E731
    return {
        "own": rnd(b.own),
        "opp": rnd(b.opp),
        "queen": None if b.queen is None else [round(float(b.queen[0]), 5), round(float(b.queen[1]), 5)],
        "must_cover": bool(b.must_cover),
    }


def play_turns(
    cfg: BoardConfig,
    planner: ShotPlanner,
    rng: np.random.Generator,
    seconds: float,
    max_shots_per_turn: int = 8,
    gamma: float = 0.9,
    target_margin: float = 2.0,
    physics_noise: float = 0.08,
) -> tuple[list[dict], dict]:
    """Play random turns until `seconds` run out. Returns (samples, stats)."""
    reward_cfg = RewardConfig()
    samples: list[dict] = []
    stats = {"turns": 0, "shots": 0, "pots": 0, "fouls": 0, "points": 0.0, "shot_types": {}}
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        board = random_board(cfg, rng)
        if not board.own and board.queen is None:
            continue
        stats["turns"] += 1
        turn: list[dict] = []
        rewards: list[float] = []
        for _ in range(max_shots_per_turn):
            if not board.own and board.queen is None:
                break
            plan = planner.plan(board)
            best = plan.alternatives[0][1] if plan.alternatives else plan.expected_score
            alts = [(a, sc) for a, sc in (plan.alternatives or []) if sc >= best - target_margin][:4]
            if not alts:
                alts = [(plan.action, plan.expected_score)]
            sc = np.array([x[1] for x in alts])
            w = np.exp((sc - sc.max()) / 1.0)
            turn.append({
                **_as_json_board(board),
                "targets": [[round(float(v), 5) for v in a] for a, _ in alts],
                "target_w": [round(float(x), 4) for x in w / w.sum()],
                "shot_type": plan.shot_type,
            })
            st = stats["shot_types"]
            st[plan.shot_type] = st.get(plan.shot_type, 0) + 1

            # execute "for real": perturbed physics + execution noise
            real_cfg = sample_randomized_config(cfg, rng, scale=physics_noise)
            b, a, p = decode_action(plan.action, cfg)
            score, pk, foul, after, cont = simulate_full(
                real_cfg, board,
                float(np.clip(b + rng.normal(0, cfg.exec_noise_pos), 0, 1)),
                a + rng.normal(0, cfg.exec_noise_angle),
                float(np.clip(p + rng.normal(0, cfg.exec_noise_power), 0.1, 1.0)),
                reward_cfg, planner.opp_penalty,
            )
            rewards.append(score)
            stats["points"] += float(score)
            stats["shots"] += 1
            stats["pots"] += int(pk > 0)
            stats["fouls"] += int(foul)
            if not cont:
                break
            board = after
        # value target: discounted points from each board until the turn ended
        g = 0.0
        for k in range(len(turn) - 1, -1, -1):
            g = rewards[k] + gamma * g
            turn[k]["value"] = round(float(g), 4)
        samples.extend(turn)
    return samples, stats


# Lighter search than live play: self-play needs many decent examples more than a few perfect ones.
SELFPLAY_PLANNER_KW = dict(
    n_candidates=48, n_wide=300, refine_rounds=1, n_elite=12, refine_per_elite=12, n_final=12, n_rollouts=5,
)


def run_selfplay_process(
    cfg: BoardConfig, seed: int, seconds: float, net_weights: dict | None, planner_kw: dict | None = None
) -> tuple[list[dict], dict]:
    """Entry point for one self-play process (single core, no inner pool)."""
    net = None
    if net_weights is not None:
        from carrom_rl.shotnet import NumpyShotNet

        net = NumpyShotNet(net_weights, cfg)
    kw = {**SELFPLAY_PLANNER_KW, **(planner_kw or {})}
    planner = ShotPlanner(cfg, workers=1, seed=seed, net=net, **kw)
    return play_turns(cfg, planner, np.random.default_rng(seed), seconds)


def merge_stats(parts: list[dict]) -> dict:
    out = {"turns": 0, "shots": 0, "pots": 0, "fouls": 0, "points": 0.0, "shot_types": {}}
    for st in parts:
        for k in ("turns", "shots", "pots", "fouls", "points"):
            out[k] += st.get(k, 0)
        for t, n in st["shot_types"].items():
            out["shot_types"][t] = out["shot_types"].get(t, 0) + n
    return out
