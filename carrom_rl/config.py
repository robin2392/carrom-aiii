"""Configuration dataclasses and loaders for Carrom Pool RL."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any
import numpy as np


@dataclass(frozen=True)
class BoardConfig:
    """Normalized [0, 1] x [0, 1] Carrom Pool board geometry and physics."""

    board_size: float = 1.0

    # Proportioned to Carrom Pool mobile (normalized to board width = 1.0)
    coin_radius: float = 0.027
    striker_radius: float = 0.036
    coin_mass: float = 5.5
    striker_mass: float = 10.204585

    # Corner pockets
    pocket_radius: float = 0.035676
    pocket_inset: float = 0.055

    # Bottom shooting baseline (normalized)
    baseline_x_min: float = 0.219
    baseline_x_max: float = 0.778
    baseline_y: float = 0.159

    # Physics integrator & restitution/friction
    dt: float = 1.0 / 120.0
    substeps: int = 2
    collision_iterations: int = 3
    coin_restitution: float = 0.936223
    wall_restitution: float = 0.960201
    friction_decel: float = 1.192592
    viscous_damping: float = 0.047600
    stop_speed: float = 0.008
    min_shot_speed: float = 0.344854
    max_shot_speed: float = 2.160149
    power_gamma: float = 0.947307
    power_mid_bias: float = -0.054207
    max_sim_steps: int = 1000

    # Mobile gesture settings (used for phone bridge & swipe calibration)
    drag_radius: float = 0.24
    min_pull: float = 0.085
    angle_bias_rad: float = 0.013404
    touch_offset_x: float = 0.0
    touch_offset_y: float = 0.0

    # Execution uncertainty (1 sigma) used by the planner's robustness rollouts and self-play:
    # everything that makes the phone differ from the sim (swipe wobble + unmodelled physics).
    # Learned automatically from real shots by carrom_rl/exec_noise.py (learner, every cycle).
    exec_noise_pos: float = 0.008      # baseline position, action units [0, 1]
    exec_noise_angle: float = 0.012    # radians
    exec_noise_power: float = 0.040    # power, action units [0, 1]
    coin_noise: float = 0.0            # per-coin vision position noise (canonical 1-sigma, >0 for phone)

    @property
    def exec_noise(self) -> tuple[float, float, float]:
        return (float(self.exec_noise_pos), float(self.exec_noise_angle), float(self.exec_noise_power))

    @property
    def pocket_centers(self) -> np.ndarray:
        """Return (4, 2) array of corner pocket coordinates in canonical y-up space."""
        o = self.pocket_inset
        s = self.board_size - o
        return np.array(
            [
                [o, o],  # bottom-left
                [s, o],  # bottom-right
                [o, s],  # top-left
                [s, s],  # top-right
            ],
            dtype=np.float64,
        )

    def baseline_x_from_pos(self, baseline_pos: float) -> float:
        """Map action baseline_pos in [0, 1] to canonical x in [baseline_x_min, baseline_x_max]."""
        p = float(np.clip(baseline_pos, 0.0, 1.0))
        return self.baseline_x_min + p * (self.baseline_x_max - self.baseline_x_min)

    def pos_from_baseline_x(self, striker_x: float) -> float:
        """Map canonical striker_x back to baseline_pos in [0, 1]."""
        span = max(1e-9, self.baseline_x_max - self.baseline_x_min)
        return float(np.clip((striker_x - self.baseline_x_min) / span, 0.0, 1.0))


@dataclass(frozen=True)
class RewardConfig:
    """Vision-only reward weights matching Practice mode rules."""

    coin_pocketed: float = 10.0
    queen_covered: float = 25.0
    striker_foul: float = -15.0
    no_coin_pocketed: float = -1.0
    closer_to_pocket: float = 0.5
    closer_min_delta: float = 0.005


@dataclass
class AndroidLayout:
    """Screen-pixel layout for Carrom Pool mobile board and striker slider."""

    screen_w: int = 1080
    screen_h: int = 2400
    board_left: int = 31
    board_top: int = 709
    board_width: int = 1013
    board_height: int = 1017
    slider_x_min: int = 238
    slider_x_max: int = 842
    slider_y: int = 2155
    top_slider_y: int = 342

    def to_canonical(self, px: float, py: float) -> tuple[float, float]:
        """Convert screen pixels (y-down) to canonical board [0, 1]^2 (y-up)."""
        nx = (px - self.board_left) / max(1e-9, float(self.board_width))
        ny = 1.0 - (py - self.board_top) / max(1e-9, float(self.board_height))
        return float(np.clip(nx, 0.0, 1.0)), float(np.clip(ny, 0.0, 1.0))

    def from_canonical(self, cx: float, cy: float) -> tuple[float, float]:
        """Convert canonical board [0, 1]^2 (y-up) to screen pixels (y-down)."""
        px = self.board_left + cx * self.board_width
        py = self.board_top + (1.0 - cy) * self.board_height
        return float(px), float(py)

    def slider_x_for_pos(self, baseline_pos: float) -> float:
        """Map baseline_pos in [0, 1] to slider knob pixel X (with 3% track end padding)."""
        p = float(np.clip(baseline_pos, 0.0, 1.0))
        pad = 0.03 * (self.slider_x_max - self.slider_x_min)
        s_min = self.slider_x_min + pad
        s_max = self.slider_x_max - pad
        return float(s_min + p * (s_max - s_min))

    def pos_from_slider_x(self, knob_x: float) -> float:
        """Inverse of slider_x_for_pos: map slider knob pixel X to [0, 1]."""
        pad = 0.03 * (self.slider_x_max - self.slider_x_min)
        s_min = self.slider_x_min + pad
        s_max = self.slider_x_max - pad
        return float(np.clip((knob_x - s_min) / max(1e-6, s_max - s_min), 0.0, 1.0))

    def to_dict(self) -> dict[str, int]:
        return {
            "screen_w": int(self.screen_w),
            "screen_h": int(self.screen_h),
            "board_left": int(self.board_left),
            "board_top": int(self.board_top),
            "board_width": int(self.board_width),
            "board_height": int(self.board_height),
            "slider_x_min": int(self.slider_x_min),
            "slider_x_max": int(self.slider_x_max),
            "slider_y": int(self.slider_y),
            "top_slider_y": int(self.top_slider_y),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AndroidLayout":
        fields = {k: int(data[k]) for k in cls.__dataclass_fields__ if k in data}
        if "top_slider_y" not in fields and "screen_h" in fields:
            fields["top_slider_y"] = int(round(0.1425 * fields["screen_h"]))
        return cls(**fields)


PHYSICS_PATH = Path("models/physics.json")


def save_board_config(cfg: BoardConfig, path: str | Path = PHYSICS_PATH) -> None:
    """Write all float physics fields atomically (readers never see a half-written file)."""
    from dataclasses import fields

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {f.name: float(getattr(cfg, f.name)) for f in fields(cfg) if isinstance(getattr(cfg, f.name), float)}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(p)


def load_board_config(path: str | Path | None = None) -> BoardConfig:
    """Load BoardConfig overridden with calibrated phone physics JSON if present."""
    cfg = BoardConfig()
    if path is None:
        default_path = PHYSICS_PATH
        if default_path.exists():
            path = default_path
        else:
            return cfg
    p = Path(path)
    if not p.exists():
        return cfg
    data = json.loads(p.read_text(encoding="utf-8"))
    if "params" in data and isinstance(data["params"], dict):
        data = data["params"]
    valid_fields = set(BoardConfig.__dataclass_fields__.keys())
    overrides = {k: float(v) for k, v in data.items() if k in valid_fields and isinstance(v, (int, float))}
    return replace(cfg, **overrides)


def load_android_layout(path: str | Path | None = None) -> AndroidLayout:
    """Load AndroidLayout from JSON or return defaults."""
    p = Path(path) if path is not None else Path("configs/android_calibration.json")
    if not p.exists():
        return AndroidLayout()
    return AndroidLayout.from_dict(json.loads(p.read_text(encoding="utf-8")))


def sample_randomized_config(base: BoardConfig, rng: np.random.Generator, scale: float = 0.12) -> BoardConfig:
    """Domain-randomize physics parameters around `base` for Sim-to-Real robustness."""
    def jitter(val: float, lo: float, hi: float) -> float:
        factor = 1.0 + float(rng.uniform(-scale, scale))
        return float(np.clip(val * factor, lo, hi))

    return replace(
        base,
        friction_decel=jitter(base.friction_decel, 0.55, 1.85),
        viscous_damping=jitter(base.viscous_damping, 0.01, 0.40),
        coin_restitution=jitter(base.coin_restitution, 0.78, 0.98),
        wall_restitution=jitter(base.wall_restitution, 0.75, 0.98),
        min_shot_speed=jitter(base.min_shot_speed, 0.22, 0.55),
        max_shot_speed=jitter(base.max_shot_speed, 1.65, 3.10),
        power_gamma=jitter(base.power_gamma, 0.75, 1.35),
        striker_mass=jitter(base.striker_mass, 7.5, 16.0),
        pocket_radius=jitter(base.pocket_radius, 0.032, 0.044),
    )
