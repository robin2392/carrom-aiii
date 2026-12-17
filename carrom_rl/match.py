"""Full-game A/B matches between two planner versions in the game-exact sim.

Each pair of games starts from the real opening rack; the two planners swap who breaks, so the
comparison is fair. Shots are executed with the phone's fitted execution noise (cfg.exec_noise).
Rules: own coins first to clear wins; queen must be covered (uncovered queen returns to the
centre); you may not pot your last coin before the queen; a striker foul returns one of your
pocketed coins to the centre and ends the turn.

Used by: python -m carrom_rl.ab_planner (runs many processes on Daytona/Modal).
"""

from __future__ import annotations

import time

import numpy as np

from carrom_rl.config import BoardConfig
from carrom_rl.planner import Board, ShotPlanner, end_turn, rotate_board, simulate_full
from carrom_rl.state_encoder import decode_action

GAME_SCALE = 74.0
# exact practice rack (game units), queen at the centre -- from the emulator probe
_RACK_A = [[2.548, -3.11], [6.514, -2.458], [1.419, 3.761], [-1.129, 6.871], [5.386, 4.413], [1.129, -6.871],
           [-3.967, -0.652], [-6.514, 2.458], [-5.386, -4.413]]
_RACK_B = [[5.095, -6.219], [-2.548, 3.11], [-5.095, 6.219], [3.967, 0.652], [7.934, 1.303], [2.838, 7.522],
           [-1.419, -3.761], [-2.838, -7.522], [-7.934, -1.303]]

# lighter search than live play (same for both sides, so the comparison stays fair)
MATCH_PLANNER_KW = dict(n_candidates=96, n_wide=400, refine_rounds=1, n_elite=12, refine_per_elite=12,
                        n_final=16, n_rollouts=10, lookahead_k=10, lookahead_samples=60,
                        strategy_safety_screen=48)


def opening_rack(rng: np.random.Generator) -> Board:
    c = lambda p: (float(p[0]) / GAME_SCALE + 0.5, float(p[1]) / GAME_SCALE + 0.5)  # noqa: E731
    a, b = [c(p) for p in _RACK_A], [c(p) for p in _RACK_B]
    if rng.random() < 0.5:
        a, b = b, a
    return Board(own=a, opp=b, queen=(0.5, 0.5), must_cover=False)


def play_game(cfg: BoardConfig, planners: tuple, rng: np.random.Generator, max_shots: int = 160) -> dict:
    """planners[0] breaks. Returns winner (0/1/-1 draw) and per-side stats."""
    view = opening_rack(rng)
    shooter = 0
    st = [{"shots": 0, "pots": 0, "fouls": 0, "safety": 0, "points": 0.0, "turns": 0} for _ in range(2)]
    st[0]["turns"] = 1
    winner = -1
    shots = 0
    while shots < max_shots:
        plan = planners[shooter].plan(view)
        b, a, p = decode_action(plan.action, cfg)
        nb, na, npw = (float(rng.normal(0.0, s)) for s in cfg.exec_noise)
        sc, k, foul, after, cont = simulate_full(cfg, view, float(np.clip(b + nb, 0, 1)), a + na,
                                                 float(np.clip(p + npw, 0.1, 1.0)), planners[shooter].reward_cfg,
                                                 planners[shooter].opp_penalty)
        shots += 1
        s = st[shooter]
        s["shots"] += 1
        s["pots"] += int(k > 0)
        s["fouls"] += int(foul)
        s["safety"] += int("safety" in plan.source)
        s["points"] += float(sc)
        if not after.own and after.queen is None:          # shooter cleared their coins
            winner = shooter
            break
        if not after.opp and after.queen is None:           # shooter cleared the opponent's coins for them
            winner = 1 - shooter
            break
        if cont:
            view = after
            continue
        view = rotate_board(end_turn(cfg, after, bool(foul)))
        shooter = 1 - shooter
        st[shooter]["turns"] += 1
    if winner < 0:  # shot limit: fewer coins left wins
        mine = len(view.own) + (1 if view.queen is not None else 0)
        theirs = len(view.opp)
        if mine != theirs:
            winner = shooter if mine < theirs else 1 - shooter
    return {"winner": winner, "shots": shots, "stats": st}


def run_match_process(cfg: BoardConfig, seed: int, seconds: float, net_weights: dict | None,
                      variants: dict, planner_kw: dict | None = None) -> list[dict]:
    """Play game pairs (each variant breaks once per pair) until `seconds` run out.

    variants: {"A": {planner kwargs}, "B": {...}} -> results tagged with which variant won.
    """
    net = None
    if net_weights is not None:
        from carrom_rl.shotnet import NumpyShotNet

        net = NumpyShotNet(net_weights, cfg)
    kw = dict(MATCH_PLANNER_KW, **(planner_kw or {}))
    names = list(variants)
    pl = {n: ShotPlanner(cfg, workers=1, net=net, seed=seed * 7 + i, **dict(kw, **variants[n]))
          for i, n in enumerate(names)}
    out: list[dict] = []
    t_end = time.monotonic() + seconds
    g = 0
    while time.monotonic() < t_end:
        game_seed = seed * 100_000 + g // 2
        first = names[g % 2]
        second = names[1 - g % 2]
        res = play_game(cfg, (pl[first], pl[second]), np.random.default_rng(game_seed))
        order = [first, second]
        out.append({
            "seed": game_seed, "breaker": first,
            "winner": order[res["winner"]] if res["winner"] >= 0 else None,
            "shots": res["shots"],
            "stats": {order[i]: res["stats"][i] for i in range(2)},
        })
        g += 1
    for p in pl.values():
        p.close()
    return out
