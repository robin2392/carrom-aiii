"""Shot options for RLNet: exact ghost-ball geometry, no simulation.

The game's disc collisions have no "throw" (perfectly elastic along the centre line), so aiming the
striker at the ghost-ball point sends the coin straight at the pocket. Instead of making the network
output an angle to 0.1 deg precision, we give it a short list of geometrically exact options and it
chooses one (plus power and a tiny aim correction). Think of the geometry as the network's ruler.

Options per board (max N_OPT, padded with a mask):
  kind 0 "direct": striker -> ghost point of a target coin -> pocket, best striker spot on the baseline
  kind 1 "bank"  : the same, but the striker first bounces off the left / right cushion
  kind 2 "free"  : fixed spread of shots (safety, break, nudges), always available
Each option = (baseline_pos, angle_rad) + a feature vector the network sees.
"""

from __future__ import annotations

import math

import numpy as np

from carrom_rl.config import BoardConfig

N_OPT = 48
OPT_FEATS = 16
N_STRIKER_SPOTS = 13
MAX_CUT_COS = math.cos(math.radians(78.0))

# free shots: (baseline_pos, angle_deg)
_FREE = [(0.5, 90.0), (0.15, 90.0), (0.85, 90.0), (0.3, 70.0), (0.7, 110.0), (0.5, 60.0), (0.5, 120.0),
         (0.1, 45.0), (0.9, 135.0), (0.3, 100.0), (0.7, 80.0), (0.5, 98.0)]


def _seg_dist(a: np.ndarray, b: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Distance from pts [..., N, 2] to segments a->b ([..., 2]) -> [..., N]."""
    ab = b - a
    ap = pts - a[..., None, :]
    t = np.clip((ap * ab[..., None, :]).sum(-1) / np.maximum((ab * ab).sum(-1)[..., None], 1e-12), 0.0, 1.0)
    proj = a[..., None, :] + t[..., None] * ab[..., None, :]
    return np.linalg.norm(pts - proj, axis=-1)


def shot_options(cfg: BoardConfig, own, opp, queen, must_cover: bool):
    """-> (base_pos [N_OPT], angle [N_OPT], feats [N_OPT, OPT_FEATS], mask [N_OPT]) float32."""
    rc, rs = cfg.coin_radius, cfg.striker_radius
    pockets = np.asarray(cfg.pocket_centers, dtype=np.float64)                      # [4, 2]
    own_l, opp_l = [tuple(p) for p in own], [tuple(p) for p in opp]
    allp = own_l + opp_l + ([tuple(queen)] if queen is not None else [])
    pieces = np.asarray(allp, dtype=np.float64).reshape(-1, 2)
    # targets: own coins (+ queen when allowed); the last own coin can't go before the queen
    tgt, ttype = [], []
    for k, p in enumerate(own_l):
        if not (queen is not None and len(own_l) == 1 and not must_cover):
            tgt.append(k); ttype.append(0)
    if queen is not None and not must_cover:
        tgt.append(len(allp) - 1); ttype.append(1)

    y_b = cfg.baseline_y
    xs = np.linspace(cfg.baseline_x_min, cfg.baseline_x_max, N_STRIKER_SPOTS)
    spots = np.stack([xs, np.full_like(xs, y_b)], -1)                                  # [S, 2]
    # striker spots not overlapping any piece
    if len(pieces):
        spot_ok = (np.linalg.norm(spots[:, None] - pieces[None], axis=-1) >= rs + rc + 0.004).all(1)
    else:
        spot_ok = np.ones(len(spots), bool)

    cands = []   # (score, pos, ang, feats)
    for t_i, tt in zip(tgt, ttype):
        T = pieces[t_i]
        others = np.delete(pieces, t_i, axis=0)
        for p_i, P in enumerate(pockets):
            tp = P - T
            L_tp = float(np.linalg.norm(tp))
            if L_tp < 1e-6:
                continue
            u = tp / L_tp
            G = T - u * (rc + rs)
            coin_clear = True
            if len(others):
                coin_clear = bool((_seg_dist(T, P, others) >= 2 * rc + 0.002).all())
            for kind in (0, 1, 2):     # 0 direct, 1 bank off left cushion, 2 bank off right cushion
                if kind == 0:
                    aim = np.repeat(G[None], len(spots), 0)
                elif kind == 1:
                    aim = np.repeat(np.array([[2 * rs - G[0], G[1]]]), len(spots), 0)
                else:
                    aim = np.repeat(np.array([[2 * (1 - rs) - G[0], G[1]]]), len(spots), 0)
                v = aim - spots
                L = np.linalg.norm(v, axis=-1)
                vu = v / np.maximum(L[:, None], 1e-9)
                # final approach direction into the ghost point
                if kind == 0:
                    d_in = vu
                else:
                    d_in = vu * np.array([-1.0, 1.0])
                cut = (d_in * u).sum(-1)
                ok = spot_ok & (v[:, 1] > 0.02) & (cut > MAX_CUT_COS)
                if kind != 0:
                    ok &= G[1] > y_b + 0.02
                if not ok.any():
                    continue
                if len(others):
                    if kind == 0:
                        path = (_seg_dist(spots, np.repeat(G[None], len(spots), 0), others) >= rs + rc + 0.002).all(-1)
                    else:
                        wall_x = rs if kind == 1 else 1 - rs
                        tw = (wall_x - spots[:, 0]) / np.where(np.abs(v[:, 0]) > 1e-9, v[:, 0], 1e-9)
                        hit = spots + np.clip(tw, 0, 1)[:, None] * v
                        path = ((_seg_dist(spots, hit, others) >= rs + rc + 0.002).all(-1)
                                & (_seg_dist(hit, np.repeat(G[None], len(spots), 0), others) >= rs + rc + 0.002).all(-1))
                    ok &= path
                if not ok.any():
                    continue
                score = np.where(ok, cut - 0.6 * L - 0.4 * L_tp - 0.25 * (kind != 0), -9.0)
                s = int(np.argmax(score))
                pos = float((xs[s] - cfg.baseline_x_min) / (cfg.baseline_x_max - cfg.baseline_x_min))
                ang = float(math.atan2(v[s, 1], v[s, 0]))
                f = [1.0 if kind == 0 else 0.0, 1.0 if kind else 0.0, float(tt == 1), 1.0, float(coin_clear),
                     float(cut[s]), float(L[s]), L_tp, float(T[0]), float(T[1]), float(P[0]), float(P[1]),
                     pos, ang / math.pi, 0.0, float(p_i) / 3.0]
                cands.append((float(score[s]) + (0.5 if coin_clear else 0.0), pos, ang, f))
    cands.sort(key=lambda c: -c[0])
    cands = cands[: N_OPT - len(_FREE)]
    for bp, deg in _FREE:
        a = math.radians(deg)
        cands.append((0.0, bp, a, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, bp, a / math.pi, 1.0, 0.0]))
    n = len(cands)
    base = np.zeros(N_OPT, np.float32); ang = np.zeros(N_OPT, np.float32)
    feats = np.zeros((N_OPT, OPT_FEATS), np.float32); mask = np.zeros(N_OPT, np.float32)
    for k, (_, bp, a, f) in enumerate(cands):
        base[k], ang[k], feats[k], mask[k] = bp, a, f, 1.0
    return base, ang, feats, mask
