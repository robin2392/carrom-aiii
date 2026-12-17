"""RL environment: whole Carrom Pool practice games in the game-exact simulator.

Both sides are played by the same policy (self-play). The state handed to the policy is always the
board seen from the shooter (shooter at the bottom), exactly like the planner's view, so one network
plays both colours.

Reward per shot = the planner's scoring rules (simulate_full): +10 per own coin, queen + cover,
-15 striker foul, -6 per opponent coin potted, -1 no pot, +15 for clearing. The training code treats
the game as ZERO-SUM: points the opponent scores after we hand over the turn count against us, so the
network has a reason to leave bad positions for the opponent (safety play), not just to pot now.

Noise (all optional, see EnvConfig):
  - execution noise on every shot (what the emulator really does when it swipes),
  - observation noise: jittered / missing / phantom coins in what the policy SEES (the physics always
    uses the true board). Off by default because emulator mode reads exact positions from memory;
    turn it on to train a brain for phone mode, where positions come from vision.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import os

import numpy as np

from carrom_rl.config import BoardConfig, RewardConfig, load_board_config
from carrom_rl.planner import Board, end_turn, rotate_board, simulate_full, snap_striker
from carrom_rl.physics import PieceType, create_flower_rack
from carrom_rl.selfplay import random_board
from carrom_rl.state_encoder import decode_action

GS = 74.0             # game units per board width
BASELINE_Y = 25.35    # game units (same constants as emu_play.py)
BASELINE_HALF = 19.9
COIN_R, STRIKER_R = 1.91, 2.55


def rl_board_config(table: str = "delhi_lounge", base: BoardConfig | None = None) -> BoardConfig:
    """The emulator's exact geometry (keep in sync with emu_play.emu_board_config, which needs cv2)."""
    from carrom_rl import game_physics

    os.environ["CARROM_GAME_TABLE"] = table          # make_world() + spawned workers use this table
    game_physics._ENGINE = None                      # drop a cached engine choice
    t = game_physics.TABLES[table]
    cfg = base or load_board_config()
    return replace(cfg,
                   coin_radius=COIN_R / GS, striker_radius=STRIKER_R / GS,
                   pocket_inset=0.5 - t.pocket_xy / GS, pocket_radius=t.logical_radius / GS,
                   baseline_x_min=0.5 - BASELINE_HALF / GS, baseline_x_max=0.5 + BASELINE_HALF / GS,
                   baseline_y=0.5 - BASELINE_Y / GS, angle_bias_rad=0.0,
                   exec_noise_pos=0.004, exec_noise_angle=0.004, exec_noise_power=0.02)


@dataclass
class EnvConfig:
    table: str = "delhi_lounge"
    p_opening: float = 0.3          # share of games that start from the opening rack (else mid-game)
    max_shots: int = 120            # game length cap (then the value head bootstraps)
    opp_penalty: float = 6.0
    exec_scale: float = 1.0         # x the emulator execution noise (pos 0.004, angle 0.004 rad, power 0.02)
    obs_jitter: float = 0.0         # position noise (board widths) in what the policy sees
    obs_drop: float = 0.0           # chance each coin is missing from the observation
    obs_phantom: float = 0.0        # chance of one extra fake coin in the observation


class CarromEnv:
    """One self-play game at a time. step() returns the shooter's reward and whether the turn passed."""

    def __init__(self, ecfg: EnvConfig | None = None, cfg: BoardConfig | None = None, seed: int = 0) -> None:
        self.ecfg = ecfg or EnvConfig()
        self.cfg = cfg or rl_board_config(self.ecfg.table)
        self.rc = RewardConfig()
        self.rng = np.random.default_rng(seed)
        self.board: Board | None = None
        self.shots = 0

    # ------------------------------------------------------------------ game setup
    def reset(self) -> Board:
        self.shots = 0
        if self.rng.random() < self.ecfg.p_opening:
            pos, types = create_flower_rack(self.cfg, n_pucks=18, include_queen=True, rng=self.rng)
            coins = [tuple(map(float, p)) for p, t in zip(pos, types) if t == int(PieceType.PUCK)]
            self.rng.shuffle(coins)
            queen = next((tuple(map(float, p)) for p, t in zip(pos, types) if t == int(PieceType.QUEEN)), None)
            self.board = Board(own=coins[:9], opp=coins[9:], queen=queen, must_cover=False)
        else:
            b = random_board(self.cfg, self.rng)
            while not b.own and b.queen is None:
                b = random_board(self.cfg, self.rng)
            self.board = b
        return self.board

    # ------------------------------------------------------------------ what the policy sees
    def observe(self, board: Board | None = None) -> Board:
        b = board or self.board
        e = self.ecfg
        if e.obs_jitter <= 0 and e.obs_drop <= 0 and e.obs_phantom <= 0:
            return b
        r = self.rng

        def noisy(pts):
            out = []
            for x, y in pts:
                if r.random() < e.obs_drop:
                    continue
                out.append((float(np.clip(x + r.normal(0, e.obs_jitter), 0.03, 0.97)),
                            float(np.clip(y + r.normal(0, e.obs_jitter), 0.03, 0.97))))
            return out

        own, opp = noisy(b.own), noisy(b.opp)
        if r.random() < e.obs_phantom:
            fake = (float(r.uniform(0.1, 0.9)), float(r.uniform(0.1, 0.9)))
            (own if r.random() < 0.5 else opp).append(fake)
        q = b.queen
        if q is not None and e.obs_jitter > 0:
            q = (float(q[0] + r.normal(0, e.obs_jitter)), float(q[1] + r.normal(0, e.obs_jitter)))
        return Board(own=own, opp=opp, queen=q, must_cover=b.must_cover)

    # ------------------------------------------------------------------ one shot
    def step(self, action: np.ndarray) -> tuple[float, bool, bool, bool, dict]:
        """Play one shot for the current shooter.

        Returns (reward, turn_passed, game_over, truncated, info). After a passed turn the board is
        rotated to the new shooter's view.
        """
        cfg, b0 = self.cfg, self.board
        act = snap_striker(cfg, b0, np.clip(np.asarray(action, dtype=np.float32), -0.999, 0.999))
        bp, ang, pw = decode_action(act, cfg)
        s = self.ecfg.exec_scale
        r = self.rng
        score, pk, foul, after, cont = simulate_full(
            cfg, b0,
            float(np.clip(bp + r.normal(0, cfg.exec_noise_pos * s), 0, 1)),
            ang + r.normal(0, cfg.exec_noise_angle * s),
            float(np.clip(pw + r.normal(0, cfg.exec_noise_power * s), 0.1, 1.0)),
            self.rc, self.ecfg.opp_penalty,
        )
        self.shots += 1
        cleared_me = not after.own and after.queen is None and not foul
        cleared_opp = not after.opp and after.queen is None
        game_over = cleared_me or cleared_opp
        info = {"potted": int(pk), "foul": bool(foul), "cleared": bool(cleared_me)}
        if game_over:
            self.board = after
            return float(score), True, True, False, info
        if cont:
            self.board = after
            passed = False
        else:
            self.board = rotate_board(end_turn(cfg, after, foul))
            passed = True
        truncated = self.shots >= self.ecfg.max_shots
        return float(score), passed, False, truncated, info
