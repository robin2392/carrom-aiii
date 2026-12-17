"""Fire touches through scrcpy's control channel instead of `adb shell input`.

Why: `adb shell input motionevent ...` starts a new Java process on the phone for EVERY event
(~50-150 ms each, varying), so a pull-back swipe is a jerky sequence of ~7 events with random
gaps. If the game looks at drag/release timing at all, that adds random power to every shot.

Here we start our own scrcpy server on the phone (video and audio off, control only), connect
to its control socket over `adb forward`, and inject touch events directly: DOWN, smooth MOVEs
every few milliseconds timed on the PC, hold, UP. Same pixels as before (phone pixels), but the
timing is identical every shot and there is no per-event process start.

It runs next to the normal scrcpy mirror window (separate server instance, different scid) and
uses the scrcpy-server file from the scrcpy download (v3.x protocol). If anything fails, the
caller falls back to ADB swipes.

Protocol (scrcpy 3.x), inject touch event = 32 bytes big-endian:
  type u8 (2) | action u8 (0 down, 1 up, 2 move) | pointer_id i64 | x i32 | y i32 |
  screen_w u16 | screen_h u16 | pressure u16 (0xffff = 1.0) | action_button i32 | buttons i32
"""

from __future__ import annotations

from pathlib import Path
import random
import re
import socket
import struct
import subprocess
import time

TYPE_INJECT_TOUCH = 2
ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2
POINTER_ID = 7  # any non-negative id = a finger
REMOTE_JAR = "/data/local/tmp/carrom-scrcpy-server.jar"
MOVE_INTERVAL_S = 0.008


def find_scrcpy_server(preferred_major: int = 3) -> tuple[str, str] | None:
    """(path to scrcpy-server, version string) from the Downloads scrcpy folders, v3.x preferred."""
    downloads = Path.home() / "Downloads"
    found: list[tuple[tuple[int, ...], str, str]] = []
    for p in downloads.glob("scrcpy*/**/scrcpy-server"):
        m = re.search(r"v(\d+(?:\.\d+)+)", str(p))
        if m:
            ver = m.group(1)
            found.append((tuple(int(x) for x in ver.split(".")), str(p), ver))
    pref = sorted([f for f in found if f[0][0] == preferred_major], reverse=True)
    if pref:
        return pref[0][1], pref[0][2]
    return None


def pack_touch(action: int, x: int, y: int, w: int, h: int, pressure: float = 1.0) -> bytes:
    p = int(round(max(0.0, min(1.0, pressure)) * 0xFFFF))
    return struct.pack(">BBqiiHHHii", TYPE_INJECT_TOUCH, action, POINTER_ID, int(x), int(y), int(w), int(h), p, 0, 0)


def _precise_sleep_until(t_target: float) -> None:
    """Windows time.sleep() can overshoot by ~15 ms, so sleep coarsely and spin the last stretch."""
    rem = t_target - time.perf_counter()
    if rem > 0.025:
        time.sleep(rem - 0.020)
    while time.perf_counter() < t_target:
        pass


class ScrcpyTouch:
    """Control-only scrcpy server + socket. Use start(), swipe(), close()."""

    def __init__(self, adb_path: str, serial: str, screen_w: int, screen_h: int,
                 server: tuple[str, str] | None = None) -> None:
        self.adb_path = adb_path
        self.serial = serial
        self.w, self.h = int(screen_w), int(screen_h)
        self.server = server or find_scrcpy_server()
        self.scid = random.randint(1, 0x7FFFFFFF)
        self.port: int | None = None
        self.sock: socket.socket | None = None
        self.proc: subprocess.Popen | None = None
        self.ok = False

    def _adb(self, *args: str, timeout: float = 10.0) -> subprocess.CompletedProcess:
        return subprocess.run([self.adb_path, "-s", self.serial, *args], capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)

    def start(self, timeout_s: float = 8.0) -> None:
        if self.server is None:
            raise RuntimeError("scrcpy-server (v3.x) not found in Downloads")
        jar, version = self.server
        r = self._adb("push", jar, REMOTE_JAR, timeout=30.0)
        if r.returncode != 0:
            raise RuntimeError(f"push scrcpy-server failed: {r.stderr.strip()[:200]}")
        sock_name = f"scrcpy_{self.scid:08x}"
        cmd = (f"CLASSPATH={REMOTE_JAR} app_process / com.genymobile.scrcpy.Server {version} "
               f"scid={self.scid:08x} log_level=warn video=false audio=false control=true "
               f"tunnel_forward=true send_device_meta=false send_dummy_byte=true "
               f"clipboard_autosync=false cleanup=false power_on=false")
        self.proc = subprocess.Popen([self.adb_path, "-s", self.serial, "shell", cmd],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        r = self._adb("forward", "tcp:0", f"localabstract:{sock_name}")
        if r.returncode != 0 or not r.stdout.strip().isdigit():
            raise RuntimeError(f"adb forward failed: {(r.stderr or r.stdout).strip()[:200]}")
        self.port = int(r.stdout.strip())

        deadline = time.monotonic() + timeout_s
        last_err = "no connection"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                out = (self.proc.stdout.read() if self.proc.stdout else b"").decode("utf-8", "replace")
                raise RuntimeError(f"scrcpy server exited: {out.strip()[-300:]}")
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1.0)
            try:
                s.connect(("127.0.0.1", self.port))
                b = s.recv(1)  # dummy byte = server accepted the connection
                if b == b"\x00":
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.settimeout(2.0)
                    self.sock = s
                    self.ok = True
                    return
                last_err = "connection closed before the server was ready"
            except OSError as exc:
                last_err = str(exc)
            s.close()
            time.sleep(0.15)
        raise RuntimeError(f"could not connect to scrcpy control socket: {last_err}")

    def _send(self, data: bytes) -> None:
        assert self.sock is not None
        self.sock.sendall(data)

    def swipe(self, x1: float, y1: float, x2: float, y2: float, duration_ms: int = 220, hold_ms: int = 65) -> None:
        """DOWN at (x1,y1), straight smooth drag to (x2,y2) over duration, hold, UP. Raises on failure."""
        if not self.ok or self.sock is None:
            raise RuntimeError("scrcpy touch not connected")
        try:
            ix1, iy1 = int(round(x1)), int(round(y1))
            ix2, iy2 = int(round(x2)), int(round(y2))
            t0 = time.perf_counter()
            self._send(pack_touch(ACTION_DOWN, ix1, iy1, self.w, self.h))
            dur = max(0.0, duration_ms / 1000.0)
            n = max(1, int(round(dur / MOVE_INTERVAL_S)))
            for k in range(1, n + 1):
                _precise_sleep_until(t0 + k * dur / n)
                t = k / n
                self._send(pack_touch(ACTION_MOVE, round(x1 + (x2 - x1) * t), round(y1 + (y2 - y1) * t), self.w, self.h))
            t_end = t0 + dur
            # keep the finger still at the release point (a few MOVEs so the game sees zero velocity)
            hold = max(0.0, hold_ms / 1000.0)
            m = max(1, int(hold / 0.016))
            for k in range(1, m + 1):
                _precise_sleep_until(t_end + k * hold / m)
                self._send(pack_touch(ACTION_MOVE, ix2, iy2, self.w, self.h))
            self._send(pack_touch(ACTION_UP, ix2, iy2, self.w, self.h, pressure=0.0))
        except OSError as exc:
            self.ok = False
            raise RuntimeError(f"scrcpy touch failed: {exc}") from exc

    def close(self) -> None:
        self.ok = False
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if self.port is not None:
            try:
                self._adb("forward", "--remove", f"tcp:{self.port}", timeout=5.0)
            except Exception:
                pass
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
