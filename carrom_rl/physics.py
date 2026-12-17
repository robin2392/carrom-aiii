"""Fast 2D rigid-body circle collision physics engine for Carrom Pool."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
import numpy as np

from carrom_rl.config import BoardConfig


class PieceType(IntEnum):
    STRIKER = 0
    PUCK = 1
    QUEEN = 2


@dataclass
class ShotResult:
    """Outcome of one simulated Carrom shot until all pieces come to rest."""

    pocketed_indices: list[int]
    striker_pocketed: bool
    steps: int
    first_contact_coin: int | None = None
    # piece index -> (vx, vy) right after it first started moving (only when recorded)
    first_velocity: dict[int, tuple[float, float]] | None = None
    striker_cushions: int = 0  # cushion bounces by the striker before it first touched a coin
    # (step, x[list], y[list], active[list]) every `snapshot_every` steps (only when requested)
    snapshots: list | None = None


def create_flower_rack(
    cfg: BoardConfig,
    n_pucks: int = 12,
    include_queen: bool = True,
    center: tuple[float, float] = (0.5, 0.5),
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a standard Carrom Pool flower/hex rack centered at `center`."""
    cx, cy = center
    d = 2.0 * cfg.coin_radius + 2e-4
    positions: list[list[float]] = []
    types: list[int] = []

    if include_queen:
        positions.append([cx, cy])
        types.append(int(PieceType.QUEEN))

    # Hex-ring expansion around center
    ring = 1
    placed_pucks = 0
    while placed_pucks < n_pucks:
        # 6 vertices + edge intermediates on hex ring `ring`
        ring_pts: list[tuple[float, float]] = []
        for side in range(6):
            a0 = math.radians(side * 60.0)
            a1 = math.radians((side + 1) * 60.0)
            v0 = (cx + ring * d * math.cos(a0), cy + ring * d * math.sin(a0))
            v1 = (cx + ring * d * math.cos(a1), cy + ring * d * math.sin(a1))
            for step in range(ring):
                t = step / ring
                ring_pts.append((v0[0] + t * (v1[0] - v0[0]), v0[1] + t * (v1[1] - v0[1])))
        for px, py in ring_pts:
            if placed_pucks >= n_pucks:
                break
            positions.append([px, py])
            types.append(int(PieceType.PUCK))
            placed_pucks += 1
        ring += 1

    pos = np.asarray(positions, dtype=np.float64)
    if rng is not None and len(pos) > 0:
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        c, s = math.cos(ang), math.sin(ang)
        pos = np.array([cx, cy]) + (pos - np.array([cx, cy])) @ np.array([[c, -s], [s, c]]).T
    return pos, np.asarray(types, dtype=np.int32)


def create_random_board(
    cfg: BoardConfig,
    n_pucks: int,
    include_queen: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a valid non-overlapping mid-game board with `n_pucks` pucks and optional Queen."""
    total = n_pucks + (1 if include_queen else 0)
    min_d = 2.0 * cfg.coin_radius + 0.002
    min_d_sq = min_d * min_d
    lo = cfg.pocket_inset + cfg.coin_radius + 0.015
    hi = cfg.board_size - lo

    placed: list[list[float]] = []
    attempts = 0
    while len(placed) < total and attempts < 800:
        attempts += 1
        if rng.random() < 0.35 and placed:
            anchor = placed[int(rng.integers(0, len(placed)))]
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(min_d, 3.2 * cfg.coin_radius))
            px = float(np.clip(anchor[0] + dist * math.cos(ang), lo, hi))
            py = float(np.clip(anchor[1] + dist * math.sin(ang), lo, hi))
        else:
            px = float(rng.uniform(lo, hi))
            py = float(rng.uniform(lo, hi))
        if any((px - ox) ** 2 + (py - oy) ** 2 < min_d_sq for ox, oy in placed):
            continue
        placed.append([px, py])

    types: list[int] = []
    if include_queen and len(placed) >= 1:
        types.append(int(PieceType.QUEEN))
    while len(types) < len(placed):
        types.append(int(PieceType.PUCK))
    return np.asarray(placed, dtype=np.float64), np.asarray(types, dtype=np.int32)


class PhysicsWorld:
    """2D rigid-body circle collision simulator with Coulomb friction and corner pockets.

    Index 0 is always the striker; indices 1..N-1 are coins (pucks and optional Queen).
    """

    def __init__(self, cfg: BoardConfig | None = None) -> None:
        self.cfg = cfg or BoardConfig()
        self.pocket_centers = self.cfg.pocket_centers
        self.pos = np.zeros((0, 2), dtype=np.float64)
        self.vel = np.zeros((0, 2), dtype=np.float64)
        self.radius = np.zeros((0,), dtype=np.float64)
        self.mass = np.zeros((0,), dtype=np.float64)
        self.inv_mass = np.zeros((0,), dtype=np.float64)
        self.piece_types = np.zeros((0,), dtype=np.int32)
        self.active = np.zeros((0,), dtype=bool)

    def reset(self, coin_positions: np.ndarray, coin_types: np.ndarray) -> None:
        """Reset board with striker at index 0 and coins at indices 1..N."""
        self.pocket_centers = self.cfg.pocket_centers
        num_coins = len(coin_positions)
        total = 1 + num_coins

        self.pos = np.zeros((total, 2), dtype=np.float64)
        self.vel = np.zeros((total, 2), dtype=np.float64)
        self.radius = np.empty((total,), dtype=np.float64)
        self.mass = np.empty((total,), dtype=np.float64)
        self.piece_types = np.empty((total,), dtype=np.int32)
        self.active = np.ones((total,), dtype=bool)

        self.pos[0] = [0.5, self.cfg.baseline_y]
        self.radius[0] = self.cfg.striker_radius
        self.mass[0] = self.cfg.striker_mass
        self.piece_types[0] = int(PieceType.STRIKER)
        self.active[0] = False

        if num_coins > 0:
            self.pos[1:] = coin_positions
            self.radius[1:] = self.cfg.coin_radius
            self.mass[1:] = self.cfg.coin_mass
            self.piece_types[1:] = coin_types

        self.inv_mass = 1.0 / self.mass

    @property
    def num_pieces(self) -> int:
        return len(self.pos)

    def is_striker_position_valid(self, x: float, y: float) -> bool:
        min_sep = self.cfg.striker_radius + self.cfg.coin_radius + 1e-4
        min_sep_sq = min_sep * min_sep
        for i in range(1, self.num_pieces):
            if not self.active[i]:
                continue
            dx = self.pos[i, 0] - x
            dy = self.pos[i, 1] - y
            if dx * dx + dy * dy < min_sep_sq:
                return False
        return True

    def find_nearest_valid_striker_x(self, desired_x: float) -> tuple[float, bool]:
        y = self.cfg.baseline_y
        x0 = float(np.clip(desired_x, self.cfg.baseline_x_min, self.cfg.baseline_x_max))
        if self.is_striker_position_valid(x0, y):
            return x0, True
        step = 0.005
        max_span = self.cfg.baseline_x_max - self.cfg.baseline_x_min
        steps = int(math.ceil(max_span / step))
        for k in range(1, steps + 1):
            for sign in (-1.0, 1.0):
                cand = x0 + sign * k * step
                if self.cfg.baseline_x_min <= cand <= self.cfg.baseline_x_max:
                    if self.is_striker_position_valid(cand, y):
                        return cand, False
        return x0, False

    def place_striker(self, baseline_pos: float) -> tuple[float, float, bool]:
        """Place striker from normalized baseline_pos in [0, 1]."""
        desired_x = self.cfg.baseline_x_from_pos(baseline_pos)
        x, exact = self.find_nearest_valid_striker_x(desired_x)
        y = self.cfg.baseline_y
        self.pos[0, 0] = x
        self.pos[0, 1] = y
        self.vel[0] = 0.0
        self.active[0] = True
        return x, y, exact

    def return_coin_to_center(self, coin_idx: int) -> None:
        """Return a pocketed coin (index >= 1) to the center circle without overlap."""
        if coin_idx <= 0 or coin_idx >= self.num_pieces:
            return
        r_min = 2.0 * self.cfg.coin_radius + 5e-4
        r_min_sq = r_min * r_min
        cx, cy = 0.5, 0.5

        def is_free(px: float, py: float) -> bool:
            if not (self.cfg.coin_radius <= px <= self.cfg.board_size - self.cfg.coin_radius):
                return False
            if not (self.cfg.coin_radius <= py <= self.cfg.board_size - self.cfg.coin_radius):
                return False
            for j in range(1, self.num_pieces):
                if j == coin_idx or not self.active[j]:
                    continue
                dx = self.pos[j, 0] - px
                dy = self.pos[j, 1] - py
                if dx * dx + dy * dy < r_min_sq:
                    return False
            return True

        if is_free(cx, cy):
            self.pos[coin_idx] = [cx, cy]
            self.vel[coin_idx] = 0.0
            self.active[coin_idx] = True
            return

        radial_step = self.cfg.coin_radius * 0.5
        for ring in range(1, 30):
            rad = ring * radial_step
            samples = max(12, ring * 8)
            for s in range(samples):
                ang = (2.0 * math.pi * s) / samples
                px = cx + rad * math.cos(ang)
                py = cy + rad * math.sin(ang)
                if is_free(px, py):
                    self.pos[coin_idx] = [px, py]
                    self.vel[coin_idx] = 0.0
                    self.active[coin_idx] = True
                    return

    def shoot(
        self, baseline_pos: float, angle_rad: float, power: float, record_first_velocity: bool = False
    ) -> ShotResult:
        """Place striker on baseline, impart velocity for (angle_rad, power), and step until rest."""
        self.place_striker(baseline_pos)
        cfg = self.cfg
        p = float(np.clip(power, 0.0, 1.0))
        p_eff = float(
            np.clip(
                p ** cfg.power_gamma + cfg.power_mid_bias * 4.0 * p * (1.0 - p),
                0.0,
                1.15,
            )
        )
        speed = cfg.min_shot_speed + p_eff * (cfg.max_shot_speed - cfg.min_shot_speed)
        self.vel[0, 0] = speed * math.cos(angle_rad)
        self.vel[0, 1] = speed * math.sin(angle_rad)
        return self._simulate_until_rest(record_first_velocity)

    def launch_from(self, striker_xy, striker_v, snapshot_every: int = 0, max_steps: int | None = None) -> ShotResult:
        """Start from an arbitrary striker position + velocity (e.g. measured from video) and simulate.

        snapshot_every: record all positions every N steps of dt (dt = 1/120 s by default).
        """
        self.pos[0] = [float(striker_xy[0]), float(striker_xy[1])]
        self.vel[0] = [float(striker_v[0]), float(striker_v[1])]
        self.active[0] = True
        return self._simulate_until_rest(snapshot_every=snapshot_every, max_steps=max_steps)

    def _simulate_until_rest(self, record_first_velocity: bool = False, snapshot_every: int = 0,
                             max_steps: int | None = None) -> ShotResult:
        cfg = self.cfg
        n = self.num_pieces
        px = self.pos[:, 0].tolist()
        py = self.pos[:, 1].tolist()
        vx = self.vel[:, 0].tolist()
        vy = self.vel[:, 1].tolist()
        act = self.active.tolist()
        rad = self.radius.tolist()
        inv_m = self.inv_mass.tolist()
        pockets = [(float(p[0]), float(p[1])) for p in self.pocket_centers]

        sub_dt = cfg.dt / cfg.substeps
        pocket_r_sq = cfg.pocket_radius * cfg.pocket_radius
        b_size = cfg.board_size
        e_wall = cfg.wall_restitution
        e_coin = cfg.coin_restitution
        drag = max(0.0, 1.0 - cfg.viscous_damping * sub_dt)
        decel = cfg.friction_decel * sub_dt
        stop_sq = cfg.stop_speed * cfg.stop_speed
        stop_speed = cfg.stop_speed
        substeps = cfg.substeps
        coll_iters = cfg.collision_iterations

        active_ids = [i for i in range(n) if act[i]]
        first_vel: dict[int, tuple[float, float]] = {}
        striker_cushions = 0
        pocketed: list[int] = []
        striker_pocketed = False
        first_contact_coin: int | None = None
        steps = 0

        snaps: list | None = [] if snapshot_every else None
        for step_idx in range(1, (max_steps or cfg.max_sim_steps) + 1):
            steps = step_idx
            stopped = False
            for _ in range(substeps):
                moving = [i for i in active_ids if vx[i] != 0.0 or vy[i] != 0.0]
                if not moving:
                    stopped = True
                    break

                pocketed_any = False
                for i in moving:
                    nxp = px[i] + vx[i] * sub_dt
                    nyp = py[i] + vy[i] * sub_dt
                    px[i] = nxp
                    py[i] = nyp

                    captured = False
                    for pcx, pcy in pockets:
                        dx = nxp - pcx
                        dy = nyp - pcy
                        if dx * dx + dy * dy <= pocket_r_sq:
                            act[i] = False
                            vx[i] = 0.0
                            vy[i] = 0.0
                            if i == 0:
                                striker_pocketed = True
                            else:
                                pocketed.append(i)
                            captured = True
                            pocketed_any = True
                            break
                    if captured:
                        continue

                    r = rad[i]
                    if i == 0 and first_contact_coin is None and (
                        nxp < r or nxp > b_size - r or nyp < r or nyp > b_size - r
                    ):
                        striker_cushions += 1
                    if nxp < r:
                        px[i] = r
                        if vx[i] < 0.0:
                            vx[i] = -vx[i] * e_wall
                    elif nxp > b_size - r:
                        px[i] = b_size - r
                        if vx[i] > 0.0:
                            vx[i] = -vx[i] * e_wall

                    if nyp < r:
                        py[i] = r
                        if vy[i] < 0.0:
                            vy[i] = -vy[i] * e_wall
                    elif nyp > b_size - r:
                        py[i] = b_size - r
                        if vy[i] > 0.0:
                            vy[i] = -vy[i] * e_wall

                if pocketed_any:
                    active_ids = [i for i in active_ids if act[i]]

                m = len(active_ids)
                if m > 1:
                    for _ in range(coll_iters):
                        any_hit = False
                        for a_idx in range(m - 1):
                            i = active_ids[a_idx]
                            pxi, pyi, ri = px[i], py[i], rad[i]
                            vxi, vyi = vx[i], vy[i]
                            for b_idx in range(a_idx + 1, m):
                                j = active_ids[b_idx]
                                if vxi == 0.0 and vyi == 0.0 and vx[j] == 0.0 and vy[j] == 0.0:
                                    continue
                                cdx = px[j] - pxi
                                cdy = py[j] - pyi
                                min_d = ri + rad[j]
                                if abs(cdx) >= min_d or abs(cdy) >= min_d:
                                    continue
                                cdist_sq = cdx * cdx + cdy * cdy
                                if cdist_sq >= min_d * min_d:
                                    continue
                                any_hit = True
                                if first_contact_coin is None and i == 0:
                                    first_contact_coin = j
                                if cdist_sq > 1e-16:
                                    dist = math.sqrt(cdist_sq)
                                    nx, ny = cdx / dist, cdy / dist
                                else:
                                    dist, nx, ny = 0.0, 1.0, 0.0

                                inv_mi = inv_m[i]
                                inv_mj = inv_m[j]
                                inv_sum = inv_mi + inv_mj
                                overlap = min_d - dist
                                corr = (0.85 * overlap) / inv_sum
                                pxi -= corr * inv_mi * nx
                                pyi -= corr * inv_mi * ny
                                px[j] += corr * inv_mj * nx
                                py[j] += corr * inv_mj * ny

                                rvx = vx[j] - vxi
                                rvy = vy[j] - vyi
                                vn = rvx * nx + rvy * ny
                                if vn < 0.0:
                                    imp = -(1.0 + e_coin) * vn / inv_sum
                                    vxi -= imp * inv_mi * nx
                                    vyi -= imp * inv_mi * ny
                                    vx[j] += imp * inv_mj * nx
                                    vy[j] += imp * inv_mj * ny
                            px[i], py[i], vx[i], vy[i] = pxi, pyi, vxi, vyi
                        if not any_hit:
                            break

                if record_first_velocity:
                    for i in active_ids:
                        if i != 0 and i not in first_vel and (vx[i] != 0.0 or vy[i] != 0.0):
                            first_vel[i] = (vx[i], vy[i])

                for i in active_ids:
                    vx_i = vx[i] * drag
                    vy_i = vy[i] * drag
                    sp_sq = vx_i * vx_i + vy_i * vy_i
                    if sp_sq <= stop_sq:
                        vx[i] = 0.0
                        vy[i] = 0.0
                    else:
                        sp = math.sqrt(sp_sq)
                        new_sp = sp - decel
                        if new_sp <= stop_speed:
                            vx[i] = 0.0
                            vy[i] = 0.0
                        else:
                            sc = new_sp / sp
                            vx[i] = vx_i * sc
                            vy[i] = vy_i * sc

            if snaps is not None and step_idx % snapshot_every == 0:
                snaps.append((step_idx, list(px), list(py), list(act)))
            if stopped:
                break

        self.pos[:, 0] = px
        self.pos[:, 1] = py
        self.vel[:, 0] = vx
        self.vel[:, 1] = vy
        self.active[:] = act
        return ShotResult(
            pocketed_indices=pocketed,
            striker_pocketed=striker_pocketed,
            steps=steps,
            first_contact_coin=first_contact_coin,
            first_velocity=first_vel if record_first_velocity else None,
            striker_cushions=striker_cushions,
            snapshots=snaps,
        )
