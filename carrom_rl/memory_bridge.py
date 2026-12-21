"""Read the live game state from memory (emulator only: LDPlayer is rooted and runs frida-server).

READ-ONLY. Use it in practice mode only: reading game memory in matches against real people is cheating
and can get the account banned.

    gm = GameMemory()            # attaches to the running Carrom Pool on the emulator
    s = gm.state()               # exact positions / velocities of all discs (game units)
    gm.start_capture(); ...; c = gm.wait_capture()   # every physics frame of one shot + the real launch

Game units: board centre (0, 0), cushions at +-37, 74 units per board width, game time = 0.7 * real time.
`to_canon` converts to the bot's canonical [0, 1]^2 board coordinates (y-up, bottom player at y ~ 0.16);
`x_sign` / `y_sign` (+1 or -1) say whether the game's +x / +y point right / up on screen. They are found
once by calibration (carrom_rl/emu_calib.py) and stored in configs/emulator.json.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

AGENT_PATH = Path(__file__).with_name("memory_agent.js")
EMU_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "emulator.json"
GAME_SCALE = 74.0
PACKAGE = "com.miniclip.carrom"


def emulator_serial(adb_path: str | None = None) -> str | None:
    """ADB serial of the running emulator (emulator-5554 / 127.0.0.1:5555 ...), or None."""
    import shutil
    import subprocess

    exe = adb_path or shutil.which("adb") or "adb"
    try:
        out = subprocess.run([exe, "devices"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    serials = [ln.split()[0] for ln in out.splitlines()[1:] if ln.strip().endswith("device")]
    for s in serials:
        if s.startswith("emulator-") or s.startswith("127.0.0.1:") or s.startswith("localhost:"):
            return s
    return None


def _is_finite_num(v: object) -> bool:
    import math

    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def on_board(x: object, y: object) -> bool:
    """True for a puck that is on the board (potted pucks end up at +-DBL_MAX)."""
    return _is_finite_num(x) and _is_finite_num(y) and abs(float(x)) < 37.0 and abs(float(y)) < 37.0


def ensure_frida_server(serial: str, adb_path: str | None = None) -> str:
    """Start frida-server (as root) inside the emulator if it isn't running. Returns a status line."""
    import shutil
    import subprocess

    exe = adb_path or shutil.which("adb") or "adb"
    base = [exe, "-s", serial, "shell"]
    ps = subprocess.run(base + ["ps -A | grep frida-server"], capture_output=True, text=True, timeout=10).stdout
    if "frida-server" in ps:
        return "frida-server already running"
    subprocess.run(base + ["su -c '/data/local/tmp/frida-server -D'"], capture_output=True, text=True, timeout=20)
    time.sleep(2.0)
    ps = subprocess.run(base + ["ps -A | grep frida-server"], capture_output=True, text=True, timeout=10).stdout
    if "frida-server" not in ps:
        raise RuntimeError("could not start frida-server (expected at /data/local/tmp/frida-server, needs root)")
    return "frida-server started"


# Calibration is stored per device (serial + screen size) so a new phone or a new emulator tab
# starts fresh and calibrates itself instead of reusing another device's numbers.
LEGACY_DEVICE = "emulator-5554_900x1600"   # the single global config written before per-device storage


def emu_device_key(serial: str, w: int, h: int) -> str:
    """Stable key for one device: ADB serial + portrait screen size."""
    return f"{str(serial).replace(':', '_')}_{int(w)}x{int(h)}"


def _read_emu_file() -> dict:
    try:
        return json.loads(EMU_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_emu_config(device: str | None = None) -> dict:
    """Calibration of one device. device=None: the only/first known device (or the old flat file)."""
    raw = _read_emu_file()
    if "devices" in raw:
        devs = raw["devices"]
        if device is not None:
            return dict(devs.get(device, {}))
        return dict(next(iter(devs.values()), {}))
    if device in (None, LEGACY_DEVICE) or raw.get("device") == device:
        return raw
    return {}


def save_emu_config(cfg: dict, device: str | None = None) -> None:
    raw = _read_emu_file()
    if "devices" in raw:
        devs = raw["devices"]
    elif raw:
        devs = {raw.get("device", LEGACY_DEVICE): raw}
    else:
        devs = {}
    devs[device or cfg.get("device", LEGACY_DEVICE)] = cfg
    EMU_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    EMU_CONFIG.write_text(json.dumps({"devices": devs}, indent=2), encoding="utf-8")


@dataclass
class Disc:
    id: str
    x: float          # game units
    y: float
    vx: float         # game units / game second
    vy: float
    r: float
    m: float

    @property
    def moving(self) -> bool:
        return self.vx != 0.0 or self.vy != 0.0


class GameMemory:
    def __init__(self, device_id: str | None = None, timeout_s: float = 10.0) -> None:
        import frida

        self.device = frida.get_device(device_id, timeout=timeout_s) if device_id else frida.get_usb_device(timeout=timeout_s)
        agent_src = AGENT_PATH.read_text(encoding="utf-8")
        pid = None
        last_err: Exception | None = None
        for attempt in range(3):
            pid = self._find_pid()
            if pid is None:
                raise RuntimeError("Carrom Pool is not running on the emulator (start the game first).")
            session = None
            try:
                session = self.device.attach(pid)
                script = session.create_script(agent_src)
                script.load()
                self.session = session
                self.script = script
                self.api = script.exports_sync
                break
            except frida.TransportError as exc:
                last_err = exc
                if session is not None:
                    try:
                        session.detach()
                    except Exception:
                        pass
                if attempt < 2:
                    time.sleep(0.5)
        else:
            raise last_err if last_err is not None else RuntimeError("Failed to attach Frida to Carrom Pool.")
        self.pid = pid
        cfg = load_emu_config()
        self.x_sign = -1.0 if float(cfg.get("x_sign", 1.0)) < 0 else 1.0
        self.y_sign = -1.0 if float(cfg.get("y_sign", 1.0)) < 0 else 1.0
        # Some matches show the board rotated 180 deg (memory's +y side drawn at the screen bottom).
        # flip=True rotates every position / velocity / capture by 180 deg so that callers always see
        # "screen bottom = y < 0". Set from data/settings.json ("rotate_board": true/false).
        self.flip = False

    def _find_pid(self) -> int | None:
        try:
            for app in self.device.enumerate_applications():
                if app.identifier == PACKAGE and app.pid:
                    return int(app.pid)
        except Exception:
            pass
        for p in self.device.enumerate_processes():
            if p.name in (PACKAGE, "Carrom Disc Pool", "Carrom Pool"):
                return int(p.pid)
        return None

    def close(self) -> None:
        try:
            self.api.stop_capture()
            self.script.unload()
            self.session.detach()
        except Exception:
            pass

    # ------------------------------------------------------------------ reading
    def init(self) -> dict:
        return self.api.init()

    def raw_state(self) -> dict:
        return self.api.state()

    def _parse_state(self, s: dict) -> dict | None:
        if not s or not s.get("ok"):
            return None
        f = -1.0 if self.flip else 1.0
        def conv(d: dict) -> Disc:
            vx = float(d["vx"]) if _is_finite_num(d.get("vx")) else 0.0
            vy = float(d["vy"]) if _is_finite_num(d.get("vy")) else 0.0
            r = float(d["r"]) if _is_finite_num(d.get("r")) else 0.0
            m = float(d["m"]) if _is_finite_num(d.get("m")) else 1.0
            return Disc(d["id"], f * float(d["x"]), f * float(d["y"]), f * vx, f * vy, r, m)
        # Note: mid-write or torn reads can return NaN -> JSON null -> None for x/y.
        s["strikers"] = [
            conv(d) for d in s.get("strikers", [])
            if _is_finite_num(d.get("x")) and _is_finite_num(d.get("y"))
        ]
        # a potted puck stays in the game's set: it animates away and then sits at +-DBL_MAX
        s["pucks"] = [conv(d) for d in s.get("pucks", []) if on_board(d.get("x"), d.get("y"))]
        return s

    def state(self) -> dict | None:
        """{'strikers': [Disc], 'pucks': [Disc], 'tableFriction', 'cushion', ...} or None if no match is running."""
        return self._parse_state(self.api.state())

    def candidates(self) -> list[dict]:
        """All plausible TableLogic states currently in memory."""
        return [st for raw in self.api.candidates() if (st := self._parse_state(raw)) is not None]

    def use_tl(self, addr: str) -> bool:
        """Point the agent at a specific TableLogic address."""
        return bool(self.api.use_tl(addr))

    def dump(self) -> dict:
        return self.api.dump()

    def is_settled(self, s: dict | None = None) -> bool:
        s = s or self.state()
        return s is not None and not any(d.moving for d in s["strikers"] + s["pucks"])

    def wait_settled(self, timeout_s: float = 15.0, quiet_s: float = 0.25) -> dict | None:
        """Wait until nothing moves for `quiet_s`; returns that state (None on timeout / no match)."""
        t_end = time.time() + timeout_s
        quiet_since = None
        while time.time() < t_end:
            s = self.state()
            if s is not None and self.is_settled(s):
                quiet_since = quiet_since or time.time()
                if time.time() - quiet_since >= quiet_s:
                    return s
            else:
                quiet_since = None
            time.sleep(0.03)
        return None

    # ------------------------------------------------------------------ one shot at high rate
    def start_capture(self, max_ms: int = 8000) -> None:
        self.api.start_capture(max_ms)

    def wait_capture(self, timeout_s: float = 10.0, start_timeout_s: float | None = None) -> dict | None:
        t_start = time.time()
        t_end = t_start + timeout_s
        c = None
        while time.time() < t_end:
            c = self.api.get_capture()
            if c and c.get("done"):
                return self._flip_capture(c)
            if start_timeout_s is not None and not (c and c.get("started")) and (time.time() - t_start) >= start_timeout_s:
                break
            time.sleep(0.05)
        self.api.stop_capture()
        return self._flip_capture(c)

    def _flip_capture(self, c: dict | None) -> dict | None:
        if not c or not self.flip:
            return c
        L = c.get("launch")
        if L:
            c["launch"] = {**L, **{k: -L[k] for k in ("x", "y", "vx", "vy", "wx", "wy") if k in L}}
        neg = lambda rows: [[r[0]] + [-v for v in r[1:]] for r in rows]  # noqa: E731
        c["frames"] = [{**fr, "s": neg(fr["s"]), "p": neg(fr["p"])} for fr in c.get("frames", [])]
        return c

    # ------------------------------------------------------------------ coordinates
    def to_canon(self, x: float, y: float) -> tuple[float, float]:
        return self.x_sign * x / GAME_SCALE + 0.5, self.y_sign * y / GAME_SCALE + 0.5

    def vel_to_canon(self, vx: float, vy: float) -> tuple[float, float]:
        """game units / game s -> canonical / real s."""
        k = 0.7 / GAME_SCALE
        return self.x_sign * vx * k, self.y_sign * vy * k
