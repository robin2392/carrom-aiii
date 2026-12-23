"""Game-exact Carrom Pool physics, rebuilt from the game's own code (2026-12-15).

Everything here was read from the game (libgame-CARROM ... .so, Ghidra + Frida), not fitted:
  - step loop      FUN_01be2348: each frame advances dt = 0.016 s * physicsSpeedFactor 0.7 = 0.0112 s
                   of game time. Inside a frame, discs fly in straight lines from one exact collision
                   time to the next (event loop); friction is applied ONCE per frame afterwards.
  - friction       FUN_01a4c78c: slide (fixed 196 units/s^2, until the disc rolls) then roll
                   (mu * tableFriction * 980). Discs keep a rolling-spin vector w and a z-spin.
  - disc vs disc   FUN_01a4c910 + FUN_01a4cb5c: perfectly elastic along the centre line (no throw);
                   the spin transfer only changes the z-spin.
  - disc vs wall   FUN_01a4cbfc: normal * disc restitution * cushion restitution, tangential/spin
                   friction, and a kick to the rolling-spin vector (so the disc slides again).
  - launch         v = 20 + 215 * p (game units / game second), no spin.
  - config         discs (mass, radius, friction, restitution), table friction 0.7, cushion 1.0,
                   octagon walls at +-37, pockets, pocket radius / logical radius, speed gates.

NOT read from the game yet (placeholders, marked below):
  - the exact pocket capture rule (we know the numbers: logical radius 3.42, speed gates 139/88.1,
    and that there is a 0.8 pull toward the centre, but not how they combine),
  - the swipe -> game power mapping (fitted from recorded striker motion: p ~ 0.954 * power - 0.011).

Units: the game works in "game units" with the board centre at (0, 0) and the cushions at +-37.
The bot works in canonical board coordinates [0, 1]^2 (y-up) and real seconds. The board is 74 game
units wide, so  game = (canonical - 0.5) * 74, and game time = 0.7 * real time.

The class `GamePhysicsWorld` has the same interface as physics.PhysicsWorld (reset / shoot /
launch_from / pos / vel / active), so it can be dropped into the comparison tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np

from carrom_rl.config import BoardConfig
from carrom_rl.physics import PieceType, ShotResult

# ----------------------------------------------------------------------------- units
GAME_SCALE = 74.0          # game units per canonical board width (cushion to cushion)
SPEED_FACTOR = 0.7         # physicsSpeedFactor: game seconds per real second
FRAME_REAL = 0.016         # real seconds per physics frame
FRAME_DT = FRAME_REAL * SPEED_FACTOR   # 0.0112 game seconds per frame
GRAVITY = 980.0

# friction constants hard-coded in FUN_01a4c78c / FUN_01a4cbfc / FUN_01a4cb5c
SLIDE_DECEL = 196.0                    # 0.2 * 980
SLIP_RATE = 686.0                      # slip shrinks at 196 * 3.5 per game second
SPIN_K = 2.5                           # inertia factor
SPIN_CAP = 0.4                         # tangential impulse cap, fraction of |normal velocity|
WALL_ROLL_KICK = -0.54                 # kick to the rolling-spin vector on a cushion hit


@dataclass(frozen=True)
class DiscSpec:
    radius: float
    mass: float
    friction: float        # rolling friction coefficient (disc +0x80)
    restitution: float     # cushion restitution of the disc (disc +0x90)
    spin_friction: float   # z-spin friction (disc +0x88)


PUCK = DiscSpec(radius=1.91, mass=5.0, friction=0.13, restitution=0.75, spin_friction=1.0)
STRIKER = DiscSpec(radius=2.55, mass=8.2, friction=0.12, restitution=1.0, spin_friction=1.0)
QUEEN = PUCK  # the game's queen config was not dumped separately; assumed identical to a puck


def _square_shape() -> list[tuple[float, float]]:
    return [(-34.9, -37.0), (-37.0, -34.9), (-37.0, 34.9), (-34.9, 37.0),
            (34.9, 37.0), (37.0, 34.9), (37.0, -34.9), (34.9, -37.0)]


@dataclass(frozen=True)
class GameTable:
    """One arena: geometry (table config) + physics (arena config). Values read from the game."""

    name: str
    pocket_xy: float                    # pockets at (+-pocket_xy, +-pocket_xy)
    pocket_radius: float                # arena pocketRadius
    logical_radius_factor: float = 0.9  # arena pocketLogicalRadiusFactor
    table_friction: float = 0.7         # arena friction  (TableLogic +0x130)
    cushion_restitution: float = 1.0    # arena restitution (TableLogic +0x1b0)
    puck_pocket_speed: float = 139.0    # arena puckInPocketSpeedFactor (TableLogic +0x1b8)
    striker_pocket_speed: float = 88.1  # arena ballInPocketSpeedFactor (TableLogic +0x1c0)
    baseline_y: float = 25.35           # table baselineOffset
    baseline_half_width: float = 20.25  # table baselineWidth / 2
    shape: tuple = field(default_factory=lambda: tuple(_square_shape()))

    @property
    def logical_radius(self) -> float:
        return self.pocket_radius * self.logical_radius_factor

    @property
    def pockets(self) -> list[tuple[float, float]]:
        a = self.pocket_xy
        return [(-a, -a), (a, -a), (-a, a), (a, a)]


TABLES: dict[str, GameTable] = {
    # Delhi Lounge (id 2), Paris Stage (id 1), Worn Board (id 1001): square_1 "SquareBigHoles"
    "delhi_lounge": GameTable("delhi_lounge", pocket_xy=33.1, pocket_radius=3.8,
                              puck_pocket_speed=139.0, striker_pocket_speed=88.1),
    # most other arenas (London Park, Dubai Skybar, Mumbai, Singapore, ...): square_2 "SquareSmallHoles"
    "standard": GameTable("standard", pocket_xy=33.48, pocket_radius=3.42,
                          puck_pocket_speed=139.0, striker_pocket_speed=85.5),
    # House of Champions (id 42): low friction (0.35), square_1 corners, small pockets (3.42)
    "house_of_champions": GameTable("house_of_champions", pocket_xy=33.1, pocket_radius=3.42,
                                    table_friction=0.35, puck_pocket_speed=139.0, striker_pocket_speed=85.5),
}
DEFAULT_TABLE = "delhi_lounge"


def table_for_memory(striker_gate: float | None, table_friction: float | None = None) -> str | None:
    """Infer TABLES key from TableLogic fields in memory (None if unrecognized)."""
    if table_friction is not None and math.isfinite(table_friction) and abs(float(table_friction) - 0.35) < 0.05:
        return "house_of_champions"
    if striker_gate is None or not math.isfinite(striker_gate):
        return None
    if abs(float(striker_gate) - 88.1) < 0.6:
        return "delhi_lounge"
    if abs(float(striker_gate) - 85.5) < 0.6:
        return "standard"
    return None

# swipe power -> game power p (fitted 2026-12-20 on 134 live phone shots across 6 runs with
# models/physics.json min_pull=0.055 / drag_radius=0.221; matches clipped trajectory fits too)
POWER_OFFSET = -0.045
POWER_SCALE = 0.970
STRIKER_MIN_SPEED = 20.0
STRIKER_BASE_SPAN = 215.0
FULL_POWER_THRESHOLD = 0.95

# pocket rule:
#   "hole":   (MEASURED, default) a disc falls once it is entirely inside the pocket circle: centre within
#             pocket_radius - disc_radius (delhi_lounge: 3.8 - 1.91 = 1.89 for pucks). No speed check.
#             Fitted 2026-12-15 on 62 labelled emulator coins: all 55 pots reached <= 1.67, all misses
#             stayed >= 2.24 (one went in at 220 units/s). Inside the hole the game lets it rattle and
#             then animates it away; for us it is simply gone.
#   "gate" / "radius": old placeholders (logical radius 3.42, with / without the speed gate) - wrong.
DEFAULT_POCKET_RULE = "hole"
# Inside the logical radius (3.42) the game pulls discs toward the pocket centre like a spring:
# a = POCKET_PULL * (centre - pos) in game units / game s^2. Measured from 94 clean emulator frames
# (0.00752 units/frame^2 per unit of distance = 60 /s^2; fit rms 0.003 vs 0.020 without the pull).
POCKET_PULL = 60.0
POCKET_PULL_GATED = False


# ----------------------------------------------------------------------------- engine selection
# settings.json keys (all optional):
#   "physics_engine":   "game" (this file) or "old" (physics.PhysicsWorld, the fitted sim)
#   "game_table":       one of TABLES (which arena the bot plays in)
#   "game_pocket_rule": "hole" (measured, default), "gate" or "radius" (old placeholders)
SETTINGS_PATH = Path(__file__).resolve().parents[1] / "settings.json"
LEGACY_SETTINGS_PATH = Path(__file__).resolve().parents[1] / "data" / "settings.json"
ENGINE_DEFAULTS = {"physics_engine": "game", "game_table": "standard", "game_pocket_rule": "hole"}
_ENGINE: dict | None = None


def engine_settings() -> dict:
    """Engine choice from settings.json (CARROM_GAME_TABLE env var checked dynamically)."""
    global _ENGINE
    if _ENGINE is None:
        s = dict(ENGINE_DEFAULTS)
        for p in (SETTINGS_PATH, LEGACY_SETTINGS_PATH):
            try:
                user = json.loads(p.read_text(encoding="utf-8"))
                s.update({k: user[k] for k in ENGINE_DEFAULTS if k in user})
                break
            except Exception:
                continue
        if s["game_table"] not in TABLES:
            s["game_table"] = ENGINE_DEFAULTS["game_table"]
        if s["game_pocket_rule"] not in ("hole", "gate", "radius"):
            s["game_pocket_rule"] = ENGINE_DEFAULTS["game_pocket_rule"]
        _ENGINE = s
    s = dict(_ENGINE)
    import os
    env_table = os.environ.get("CARROM_GAME_TABLE")   # set by emulator mode (inherited by planner workers)
    if env_table in TABLES:
        s["game_table"] = env_table
    return s


def using_game_engine() -> bool:
    return str(engine_settings()["physics_engine"]).lower() == "game"


def _env_float(name: str, default: float) -> float:
    import os
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        v = float(raw)
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def make_world(cfg: BoardConfig):
    """The physics world the planner should use (game-exact by default)."""
    if using_game_engine():
        s = engine_settings()
        max_spd = _env_float("CARROM_STRIKER_MAX_SPEED", STRIKER_MIN_SPEED + STRIKER_BASE_SPAN)
        p_off = _env_float("CARROM_POWER_OFFSET", POWER_OFFSET)
        p_scl = _env_float("CARROM_POWER_SCALE", POWER_SCALE)
        return GamePhysicsWorld(
            cfg,
            table=s["game_table"],
            pocket_rule=s["game_pocket_rule"],
            power_offset=p_off,
            power_scale=p_scl,
            max_speed=max_spd,
        )
    from carrom_rl.physics import PhysicsWorld
    return PhysicsWorld(cfg)


def engine_label() -> str:
    s = engine_settings()
    if not using_game_engine():
        return "old fitted sim (physics_engine=old)"
    t = TABLES[s["game_table"]]
    return (f"game-exact sim, table '{t.name}' (pockets +-{t.pocket_xy}, radius {t.pocket_radius}, "
            f"capture {t.logical_radius:.2f}), pocket rule '{s['game_pocket_rule']}'")


def to_game(cx: float, cy: float) -> tuple[float, float]:
    return (cx - 0.5) * GAME_SCALE, (cy - 0.5) * GAME_SCALE


def to_canon(gx: float, gy: float) -> tuple[float, float]:
    return gx / GAME_SCALE + 0.5, gy / GAME_SCALE + 0.5


V_GAME_PER_CANON = GAME_SCALE / SPEED_FACTOR   # canonical/real-s -> game units/game-s


class GamePhysicsWorld:
    """Drop-in replacement for physics.PhysicsWorld using the game's own physics.

    Index 0 is the striker; 1..N-1 are coins. Public pos/vel are canonical (vel in canonical units
    per REAL second), internal state is in game units / game seconds.
    """

    def __init__(self, cfg: BoardConfig | None = None, table: str | GameTable = DEFAULT_TABLE,
                 pocket_rule: str = DEFAULT_POCKET_RULE, power_offset: float | None = None,
                 power_scale: float | None = None, max_frames: int = 2000,
                 max_speed: float | None = None,
                 full_power_threshold: float = FULL_POWER_THRESHOLD) -> None:
        self.cfg = cfg or BoardConfig()
        self.table = TABLES[table] if isinstance(table, str) else table
        self.pocket_rule = pocket_rule
        self.power_offset = float(_env_float("CARROM_POWER_OFFSET", POWER_OFFSET) if power_offset is None else power_offset)
        self.power_scale = float(_env_float("CARROM_POWER_SCALE", POWER_SCALE) if power_scale is None else power_scale)
        base_max = STRIKER_MIN_SPEED + STRIKER_BASE_SPAN
        ms = _env_float("CARROM_STRIKER_MAX_SPEED", base_max) if max_speed is None else float(max_speed)
        self.max_speed = max(40.0, ms)
        self.full_power_threshold = float(full_power_threshold)
        self.max_frames = int(max_frames)
        self.pocket_centers = np.array([to_canon(*p) for p in self.table.pockets])
        # cushion half-planes: outward unit normal (nx, ny) and offset c, inside means n.p < c
        pts = list(self.table.shape)
        self._edges: list[tuple[float, float, float]] = []
        for k in range(len(pts)):
            (x0, y0), (x1, y1) = pts[k], pts[(k + 1) % len(pts)]
            ex, ey = x1 - x0, y1 - y0
            ln = math.hypot(ex, ey)
            nx, ny = ey / ln, -ex / ln
            if nx * (-x0) + ny * (-y0) > 0:       # make it point away from the centre
                nx, ny = -nx, -ny
            self._edges.append((nx, ny, nx * x0 + ny * y0))
        self.pos = np.zeros((0, 2), dtype=np.float64)
        self.vel = np.zeros((0, 2), dtype=np.float64)
        self.radius = np.zeros((0,), dtype=np.float64)
        self.mass = np.zeros((0,), dtype=np.float64)
        self.piece_types = np.zeros((0,), dtype=np.int32)
        self.active = np.zeros((0,), dtype=bool)

    # ------------------------------------------------------------------ setup (same API as PhysicsWorld)
    def reset(self, coin_positions: np.ndarray, coin_types: np.ndarray) -> None:
        n = 1 + len(coin_positions)
        self.pos = np.zeros((n, 2), dtype=np.float64)
        self.vel = np.zeros((n, 2), dtype=np.float64)
        self.piece_types = np.empty((n,), dtype=np.int32)
        self.active = np.ones((n,), dtype=bool)
        self.pos[0] = [0.5, 0.5 - self.table.baseline_y / GAME_SCALE]
        self.piece_types[0] = int(PieceType.STRIKER)
        self.active[0] = False
        if n > 1:
            self.pos[1:] = coin_positions
            self.piece_types[1:] = coin_types
        specs = [self._spec(i) for i in range(n)]
        self.radius = np.array([s.radius / GAME_SCALE for s in specs])
        self.mass = np.array([s.mass for s in specs])

    def _spec(self, i: int) -> DiscSpec:
        t = int(self.piece_types[i])
        return STRIKER if t == int(PieceType.STRIKER) else (QUEEN if t == int(PieceType.QUEEN) else PUCK)

    @property
    def num_pieces(self) -> int:
        return len(self.pos)

    def place_striker(self, baseline_pos: float) -> tuple[float, float, bool]:
        x = self.cfg.baseline_x_from_pos(baseline_pos)
        y = 0.5 - self.table.baseline_y / GAME_SCALE
        self.pos[0] = [x, y]
        self.vel[0] = 0.0
        self.active[0] = True
        return x, y, True

    def launch_speed(self, power: float) -> float:
        """Swipe power [0, 1] -> launch speed in game units / game second."""
        pwr = float(power)
        base_max = STRIKER_MIN_SPEED + STRIKER_BASE_SPAN
        if self.max_speed > base_max + 3.0 and pwr >= self.full_power_threshold:
            return float(self.max_speed)
        p = min(1.0, max(0.0, self.power_offset + self.power_scale * pwr))
        if self.max_speed < base_max - 3.0:
            return min(float(self.max_speed), STRIKER_MIN_SPEED + STRIKER_BASE_SPAN * p)
        return STRIKER_MIN_SPEED + STRIKER_BASE_SPAN * p

    def shoot(self, baseline_pos: float, angle_rad: float, power: float,
              record_first_velocity: bool = False) -> ShotResult:
        self.place_striker(baseline_pos)
        v = self.launch_speed(power) / V_GAME_PER_CANON
        self.vel[0] = [v * math.cos(angle_rad), v * math.sin(angle_rad)]
        return self._run(record_first_velocity=record_first_velocity)

    def launch_from(self, striker_xy, striker_v, snapshot_every: int = 0, max_steps: int | None = None) -> ShotResult:
        """Start from a measured striker position + velocity (canonical, per real second).

        snapshot_every / max_steps are in units of cfg.dt (as in PhysicsWorld); snapshots are taken
        at the first physics frame at or after each requested time.
        """
        self.pos[0] = [float(striker_xy[0]), float(striker_xy[1])]
        self.vel[0] = [float(striker_v[0]), float(striker_v[1])]
        self.active[0] = True
        return self._run(snapshot_every=snapshot_every, max_steps=max_steps)

    def run_frames(self, n_frames: int, striker_spin=(0.0, 0.0)) -> list[list[tuple[float, float, bool]]]:
        """Debug/analysis: simulate n physics frames from the current pos/vel (striker rolling spin in game
        units, e.g. measured from memory) and return [(x, y, active) per piece] in GAME units after each frame."""
        out: list = []
        self._init_spin = striker_spin
        self._frame_log = out
        self.max_frames, keep = n_frames, self.max_frames
        try:
            self._run()
        finally:
            self.max_frames = keep
            self._frame_log = None
            self._init_spin = (0.0, 0.0)
        return out

    # ------------------------------------------------------------------ the simulation
    def _run(self, record_first_velocity: bool = False, snapshot_every: int = 0,
             max_steps: int | None = None) -> ShotResult:
        tb = self.table
        n = self.num_pieces
        specs = [self._spec(i) for i in range(n)]
        R = [s.radius for s in specs]
        M = [s.mass for s in specs]
        MU = [s.friction * tb.table_friction * GRAVITY for s in specs]     # rolling decel
        E = [s.restitution for s in specs]
        SPIN_DEC = [s.spin_friction / SPIN_K * GRAVITY * FRAME_DT * 0.5 for s in specs]
        GATE = [tb.striker_pocket_speed if i == 0 else tb.puck_pocket_speed for i in range(n)]
        act = self.active.tolist()
        px = [(float(self.pos[i, 0]) - 0.5) * GAME_SCALE for i in range(n)]
        py = [(float(self.pos[i, 1]) - 0.5) * GAME_SCALE for i in range(n)]
        vx = [float(self.vel[i, 0]) * V_GAME_PER_CANON for i in range(n)]
        vy = [float(self.vel[i, 1]) * V_GAME_PER_CANON for i in range(n)]
        wx = [0.0] * n          # rolling-spin vector (disc +0x60 / +0x68); everything starts unspun
        wy = [0.0] * n
        wz = [0.0] * n          # z-spin (disc +0x70)
        init_spin = getattr(self, "_init_spin", None)
        if init_spin and n:
            wx[0], wy[0] = float(init_spin[0]), float(init_spin[1])
        frame_log = getattr(self, "_frame_log", None)
        event_log = getattr(self, "_event_log", None)
        edges = self._edges
        pockets = tb.pockets
        use_gate = self.pocket_rule == "gate"
        hole = self.pocket_rule == "hole"
        pull_r2 = tb.logical_radius ** 2
        if hole:
            CAP_R2 = [max(0.0, tb.pocket_radius - R[i]) ** 2 for i in range(n)]
        else:
            CAP_R2 = [tb.logical_radius ** 2] * n

        # put pieces that vision placed slightly outside the cushions back inside
        for i in range(n):
            if not act[i]:
                continue
            for nx, ny, c in edges:
                d = nx * px[i] + ny * py[i] - (c - R[i])
                if d > 0:
                    px[i] -= d * nx
                    py[i] -= d * ny

        first_contact: int | None = None
        first_vel: dict[int, tuple[float, float]] = {}
        striker_cushions = 0
        pocketed: list[int] = []
        striker_pocketed = False
        snaps: list | None = [] if snapshot_every else None
        snap_dt = snapshot_every * self.cfg.dt if snapshot_every else 0.0
        next_snap = snap_dt
        max_frames = self.max_frames
        if max_steps is not None:
            max_frames = min(max_frames, int(math.ceil(max_steps * self.cfg.dt / FRAME_REAL)) + 1)

        frames = 0
        for frames in range(1, max_frames + 1):
            moving = [i for i in range(n) if act[i] and (vx[i] != 0.0 or vy[i] != 0.0)]
            if not moving:
                frames -= 1
                break
            # ---------------- event loop: straight flight between exact collision times
            rem = FRAME_DT
            guard = 0
            while rem > 1e-11:
                guard += 1
                movset = [i for i in range(n) if act[i] and (vx[i] != 0.0 or vy[i] != 0.0)]
                best_t = rem
                ev = None
                # disc vs cushion
                for i in movset:
                    ri = R[i]
                    for k, (nx, ny, c) in enumerate(edges):
                        vn = nx * vx[i] + ny * vy[i]
                        if vn <= 0.0:
                            continue
                        gap = (c - ri) - (nx * px[i] + ny * py[i])
                        t = gap / vn if gap > 0.0 else 0.0
                        if t < best_t:
                            best_t, ev = t, (2, i, k)
                # disc vs disc (at least one moving)
                movflag = [False] * n
                for i in movset:
                    movflag[i] = True
                for i in movset:
                    pxi, pyi, vxi, vyi, ri = px[i], py[i], vx[i], vy[i], R[i]
                    for j in range(n):
                        if j == i or not act[j] or (movflag[j] and j < i):
                            continue
                        dx, dy = pxi - px[j], pyi - py[j]
                        dvx, dvy = vxi - vx[j], vyi - vy[j]
                        b = dx * dvx + dy * dvy
                        if b >= 0.0:
                            continue                       # separating
                        rr = ri + R[j]
                        cc = dx * dx + dy * dy - rr * rr
                        if cc <= 0.0:
                            t = 0.0                        # already touching and approaching
                        else:
                            a = dvx * dvx + dvy * dvy
                            disc = b * b - a * cc
                            if disc < 0.0:
                                continue
                            t = (-b - math.sqrt(disc)) / a
                            if t < 0.0:
                                t = 0.0
                        if t < best_t:
                            best_t, ev = t, (1, i, j)
                if guard > 400:          # safety: never loop forever on degenerate contacts
                    best_t, ev = rem, None
                # advance everything to the event
                if best_t > 0.0:
                    for i in movset:
                        px[i] += vx[i] * best_t
                        py[i] += vy[i] * best_t
                rem -= best_t
                if ev is None:
                    break
                if ev[0] == 2:
                    i = ev[1]
                    nx, ny, _ = edges[ev[2]]
                    self._wall(i, nx, ny, vx, vy, wx, wy, wz, R[i], E[i], tb.cushion_restitution)
                    if event_log is not None:
                        event_log.append({
                            "type": "cushion",
                            "frame": int(frames),
                            "t_s": round(float(frames * FRAME_REAL - rem), 4),
                            "a_idx": int(i),
                            "edge_normal": [round(float(nx), 4), round(float(ny), 4)],
                            "pos": [round(px[i] / GAME_SCALE + 0.5, 5), round(py[i] / GAME_SCALE + 0.5, 5)],
                            "v_after": [round(vx[i] / V_GAME_PER_CANON, 4), round(vy[i] / V_GAME_PER_CANON, 4)],
                        })
                    if i == 0 and first_contact is None:
                        striker_cushions += 1
                else:
                    a_i, b_i = ev[1], ev[2]
                    if first_contact is None and (a_i == 0 or b_i == 0):
                        first_contact = b_i if a_i == 0 else a_i
                    self._disc_disc(a_i, b_i, px, py, vx, vy, wz, R, M)
                    if event_log is not None:
                        event_log.append({
                            "type": "disc_disc",
                            "frame": int(frames),
                            "t_s": round(float(frames * FRAME_REAL - rem), 4),
                            "a_idx": int(a_i),
                            "b_idx": int(b_i),
                            "pos_a": [round(px[a_i] / GAME_SCALE + 0.5, 5), round(py[a_i] / GAME_SCALE + 0.5, 5)],
                            "pos_b": [round(px[b_i] / GAME_SCALE + 0.5, 5), round(py[b_i] / GAME_SCALE + 0.5, 5)],
                            "v_a_after": [round(vx[a_i] / V_GAME_PER_CANON, 4), round(vy[a_i] / V_GAME_PER_CANON, 4)],
                            "v_b_after": [round(vx[b_i] / V_GAME_PER_CANON, 4), round(vy[b_i] / V_GAME_PER_CANON, 4)],
                        })
                    if record_first_velocity:
                        for k2 in (a_i, b_i):
                            if k2 != 0 and k2 not in first_vel:
                                first_vel[k2] = (vx[k2] / V_GAME_PER_CANON, vy[k2] / V_GAME_PER_CANON)

            # ---------------- friction, once per frame with the full dt (FUN_01be3534 -> FUN_01a4c78c)
            for i in range(n):
                if act[i] and (vx[i] != 0.0 or vy[i] != 0.0 or wx[i] != 0.0 or wy[i] != 0.0 or wz[i] != 0.0):
                    self._friction(i, FRAME_DT, vx, vy, wx, wy, wz, R[i], MU[i], SPIN_DEC[i])

            # ---------------- pockets ("hole": measured rule, see DEFAULT_POCKET_RULE)
            for i in range(n):
                if not act[i]:
                    continue
                for qx, qy in pockets:
                    dx, dy = px[i] - qx, py[i] - qy
                    d2 = dx * dx + dy * dy
                    if hole and CAP_R2[i] < d2 <= pull_r2 and (
                            not POCKET_PULL_GATED or vx[i] * vx[i] + vy[i] * vy[i] <= GATE[i] * GATE[i]):
                        vx[i] -= POCKET_PULL * dx * FRAME_DT     # spring toward the pocket centre
                        vy[i] -= POCKET_PULL * dy * FRAME_DT
                    if d2 <= CAP_R2[i]:
                        if use_gate and vx[i] * vx[i] + vy[i] * vy[i] > GATE[i] * GATE[i]:
                            continue
                        if event_log is not None:
                            event_log.append({
                                "type": "pocket",
                                "frame": int(frames),
                                "t_s": round(float(frames * FRAME_REAL), 4),
                                "a_idx": int(i),
                                "pocket": [round(qx / GAME_SCALE + 0.5, 5), round(qy / GAME_SCALE + 0.5, 5)],
                                "pos": [round(px[i] / GAME_SCALE + 0.5, 5), round(py[i] / GAME_SCALE + 0.5, 5)],
                                "speed": round(math.hypot(vx[i], vy[i]) / V_GAME_PER_CANON, 4),
                            })
                        act[i] = False
                        vx[i] = vy[i] = wx[i] = wy[i] = wz[i] = 0.0
                        if i == 0:
                            striker_pocketed = True
                        else:
                            pocketed.append(i)
                        break

            if frame_log is not None:
                frame_log.append([(px[i], py[i], act[i]) for i in range(n)])

            if snaps is not None:
                t_real = frames * FRAME_REAL
                while next_snap <= t_real + 1e-12:
                    step = int(round(next_snap / self.cfg.dt))
                    cx = [px[i] / GAME_SCALE + 0.5 for i in range(n)]
                    cy = [py[i] / GAME_SCALE + 0.5 for i in range(n)]
                    snaps.append((step, cx, cy, list(act)))
                    next_snap += snap_dt

        # write back (canonical)
        for i in range(n):
            self.pos[i, 0] = px[i] / GAME_SCALE + 0.5
            self.pos[i, 1] = py[i] / GAME_SCALE + 0.5
            self.vel[i, 0] = vx[i] / V_GAME_PER_CANON
            self.vel[i, 1] = vy[i] / V_GAME_PER_CANON
        self.active[:] = act
        steps = int(round(frames * FRAME_REAL / self.cfg.dt))
        return ShotResult(
            pocketed_indices=pocketed,
            striker_pocketed=striker_pocketed,
            steps=steps,
            first_contact_coin=first_contact,
            first_velocity=first_vel if record_first_velocity else None,
            striker_cushions=striker_cushions,
            snapshots=snaps,
        )

    # ------------------------------------------------------------------ game functions, ported 1:1
    @staticmethod
    def _spin_transfer(theta: float, i: int, vx, vy, wz, r: float) -> None:
        """FUN_01a4cb5c: friction at a disc-disc contact. Changes ONLY the z-spin."""
        c, s = math.cos(theta), math.sin(theta)
        slip = (-(s * vy[i]) + vx[i] * c) - r * wz[i]
        cap = abs(c * vy[i] + vx[i] * s) * SPIN_CAP
        f = abs(slip) / SPIN_K
        sign = 1.0 if slip > 0.0 else -1.0
        if f <= cap:
            cap = f
        wz[i] = wz[i] + (cap * sign * SPIN_K) / r

    def _disc_disc(self, a: int, b: int, px, py, vx, vy, wz, R, M) -> None:
        """FUN_01a4c910: push apart, spin transfer, elastic exchange along the centre line."""
        dx, dy = px[a] - px[b], py[a] - py[b]
        d = math.sqrt(dx * dx + dy * dy)
        if d < 1e-12:
            dx, dy, d = 1e-6, 0.0, 1e-6
        inv_a, inv_b = 1.0 / M[a], 1.0 / M[b]
        k = ((R[a] + R[b]) - d) / d
        wa, wb = inv_a / (inv_a + inv_b), inv_b / (inv_a + inv_b)
        sx, sy = dx * k, dy * k
        phi = math.atan2(dy, dx)
        self._spin_transfer(-math.pi / 2 - phi, a, vx, vy, wz, R[a])
        self._spin_transfer(math.pi / 2 - phi, b, vx, vy, wz, R[b])
        px[a] += sx * wa
        py[a] += sy * wa
        px[b] -= sx * wb      # (Ghidra shows A's new y here: treated as a decompiler artifact)
        py[b] -= sy * wb
        sa = math.hypot(vx[a], vy[a])
        sb = math.hypot(vx[b], vy[b])
        aa = math.atan2(vy[a], vx[a])
        ab = math.atan2(vy[b], vx[b])
        ca, sa_ = math.cos(aa - phi), math.sin(aa - phi)
        cb, sb_ = math.cos(ab - phi), math.sin(ab - phi)
        ma, mb = M[a], M[b]
        na = (sb * cb * (mb + mb) + sa * ca * (ma - mb)) / (ma + mb)
        nb = (sb * cb * (mb - ma) + sa * ca * (ma + ma)) / (ma + mb)
        cphi, sphi = math.cos(phi), math.sin(phi)
        cpe, spe = math.cos(phi + math.pi / 2), math.sin(phi + math.pi / 2)
        vx[a] = sa * sa_ * cpe + na * cphi
        vy[a] = sa * sa_ * spe + na * sphi
        vx[b] = sb * sb_ * cpe + nb * cphi
        vy[b] = sb * sb_ * spe + nb * sphi

    @staticmethod
    def _wall(i: int, nx: float, ny: float, vx, vy, wx, wy, wz, r: float, e_disc: float, cushion: float) -> None:
        """FUN_01a4cbfc with the wall normal (sin th, cos th) = outward normal (nx, ny)."""
        s, c = nx, ny
        t = -(s * vy[i]) + vx[i] * c          # tangential
        nv = c * vy[i] + vx[i] * s            # normal (towards the wall)
        slip = t - r * wz[i]
        sign = 1.0 if slip > 0.0 else -1.0
        f = abs(slip) / SPIN_K
        lim = abs(nv) * SPIN_CAP
        if f <= lim:
            lim = f
        n2 = -(nv * e_disc) * cushion
        t2 = t + -(sign * lim) / SPIN_K
        wn = c * wy[i] + wx[i] * s
        wt = -(s * wy[i]) + wx[i] * c + (nv * WALL_ROLL_KICK) / r
        wx[i] = s * wn + wt * c
        wy[i] = c * wn - wt * s
        vx[i] = s * n2 + t2 * c
        vy[i] = c * n2 - t2 * s
        wz[i] = wz[i] - (-(sign * lim) * SPIN_K) / r

    @staticmethod
    def _friction(i: int, dt: float, vx, vy, wx, wy, wz, r: float, mu_roll: float, spin_dec: float) -> None:
        """FUN_01a4c78c: slide (196) until rolling, then roll (mu * tableFriction * 980); z-spin decay."""
        x, y, ax, ay = vx[i], vy[i], wx[i], wy[i]
        uy = ax * r - y
        ux = -(ay * r) - x
        us = math.sqrt(uy * uy + ux * ux)
        ts = us / SLIP_RATE
        if ts > 1e-11:
            tau = dt if dt < ts else ts
            k = (tau * SLIDE_DECEL) / us
            duy, dux = uy * k, ux * k
            x += dux
            y += duy
            ax -= (duy * SPIN_K) / r
            ay += (dux * SPIN_K) / r
        if ts < dt:
            sp = math.sqrt(y * y + x * x)
            f = ((dt - ts) * mu_roll * -1.0) / sp + 1.0 if sp > 0.0 else 0.0
            if f <= 0.0:
                f = 0.0
            y *= f
            x *= f
            ax = y / r
            ay = -x / r
        vx[i], vy[i], wx[i], wy[i] = x, y, ax, ay
        z = wz[i]
        if z > 0.0:
            wz[i] = max(0.0, z - spin_dec)
        else:
            wz[i] = min(z + spin_dec, 0.0)
