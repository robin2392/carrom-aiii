"""Android control bridge: ADB/scrcpy touch execution + optional localhost socket server."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from typing import Callable, Sequence

import cv2
import numpy as np

from carrom_rl.config import AndroidLayout, BoardConfig
from carrom_rl.vision import DetectionResult, VisionDetector



ADB_CAP_TIMEOUT_S = 8.0
ADB_INPUT_TIMEOUT_S = 8.0


def _run_adb(cmd: list[str], timeout: float, check: bool = False, input_data: bytes | None = None) -> subprocess.CompletedProcess:
    """subprocess.run for adb with a hard timeout so a stalled adb server can't freeze the loop.

    Raises AdbTimeout on timeout (caller decides whether retrying is safe).
    """
    # Not subprocess.run(timeout=...): on Windows it calls communicate() again after kill(), which
    # blocks forever if a respawned adb server inherited our pipes. Kill and walk away instead.
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        out, err = proc.communicate(input=input_data, timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        raise AdbTimeout(f"adb command timed out after {timeout:.0f}s: {' '.join(cmd[-4:])[:120]}") from None
    res = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    if check:
        res.check_returncode()
    return res


class AdbTimeout(RuntimeError):
    pass


class AdbBridge:
    """Thin ADB client for screen capture and two-step Carrom Pool shot swipes."""

    def __init__(self, serial: str | None = None, adb_path: str | None = None) -> None:
        self.adb_path = adb_path or self._find_adb()
        self.serial = serial or self._detect_device()
        self._capture_mode = "raw"
        self._supports_motionevent: bool | None = None
        self._evdev: dict | None = None
        self._evdev_checked = False
        self._evdev_tid = 100
        self.touch = None  # optional ScrcpyTouch: precise-timing swipes via scrcpy control (see enable_scrcpy_touch)
        self.last_touch_backend = "adb"
        self._tmp_cap = Path(tempfile.gettempdir()) / f"carrom_rl_cap_{self.serial or 'default'}.png"

    @staticmethod
    def _find_adb() -> str:
        found = shutil.which("adb")
        if found:
            return found
        fallback = Path.home() / "AppData/Local/Android/Sdk/platform-tools/adb.exe"
        if fallback.exists():
            return str(fallback)
        raise RuntimeError("Could not find 'adb'. Add Android platform-tools to PATH or pass --adb.")

    def _base_cmd(self) -> list[str]:
        return [self.adb_path, "-s", self.serial] if self.serial else [self.adb_path]

    def _detect_device(self) -> str:
        res = subprocess.run([self.adb_path, "devices"], capture_output=True, text=True, check=True)
        devices: list[str] = []
        for line in res.stdout.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        if not devices:
            raise RuntimeError("No authorized Android device found via 'adb devices'.")
        return devices[0]

    @staticmethod
    def _decode_raw(raw: bytes) -> np.ndarray | None:
        if len(raw) < 16:
            return None
        w, h = struct.unpack_from("<II", raw, 0)
        if w <= 0 or h <= 0 or w > 4096 or h > 4096:
            return None
        expected = w * h * 4
        hdr = len(raw) - expected
        if hdr not in (12, 16):
            return None
        rgba = np.frombuffer(raw, dtype=np.uint8, offset=hdr, count=expected).reshape((h, w, 4))
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    @staticmethod
    def _decode_png(raw: bytes) -> np.ndarray | None:
        sig = b"\x89PNG\r\n\x1a\n"
        start = raw.find(sig)
        if start == -1:
            return None
        iend = raw.find(b"IEND", start)
        if iend == -1 or len(raw) < iend + 8:
            return None
        arr = np.frombuffer(raw[start : iend + 8], dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def screencap(self) -> np.ndarray:
        if self._capture_mode == "raw":
            proc = _run_adb(self._base_cmd() + ["exec-out", "screencap"], ADB_CAP_TIMEOUT_S)
            if proc.returncode == 0:
                frame = self._decode_raw(proc.stdout)
                if frame is not None:
                    return frame
            self._capture_mode = "png"

        if self._capture_mode == "png":
            proc = _run_adb(self._base_cmd() + ["exec-out", "screencap", "-p"], ADB_CAP_TIMEOUT_S)
            if proc.returncode == 0:
                frame = self._decode_png(proc.stdout)
                if frame is not None:
                    return frame
            self._capture_mode = "pull"

        remote_path = "/data/local/tmp/_carrom_rl_cap.png"
        _run_adb(self._base_cmd() + ["shell", "screencap", "-p", remote_path], ADB_CAP_TIMEOUT_S, check=True)
        _run_adb(self._base_cmd() + ["pull", remote_path, str(self._tmp_cap)], ADB_CAP_TIMEOUT_S, check=True)
        frame = cv2.imread(str(self._tmp_cap), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Failed to capture Android screen via adb.")
        return frame

    def enable_scrcpy_touch(self, screen_w: int, screen_h: int) -> str:
        """Try to route swipes through scrcpy's control channel. Returns a status line."""
        from carrom_rl.scrcpy_control import ScrcpyTouch

        t = ScrcpyTouch(self.adb_path, self.serial, screen_w, screen_h)
        try:
            t.start()
        except Exception as exc:
            t.close()
            return f"ADB swipes (scrcpy touch unavailable: {exc})"
        self.touch = t
        return f"scrcpy control (precise timing, server v{t.server[1]})"

    def close_touch(self) -> None:
        if self.touch is not None:
            self.touch.close()
            self.touch = None

    def _motionevent_available(self) -> bool:
        if self._supports_motionevent is not None:
            return self._supports_motionevent
        try:
            res = _run_adb(self._base_cmd() + ["shell", "getprop", "ro.build.version.sdk"], ADB_INPUT_TIMEOUT_S)
            sdk_txt = res.stdout.decode("utf-8", errors="replace").strip()
            self._supports_motionevent = int(sdk_txt) >= 29 if sdk_txt.isdigit() else True
        except Exception:
            self._supports_motionevent = True
        return self._supports_motionevent

    @staticmethod
    def _motionevent_ok(res: subprocess.CompletedProcess) -> bool:
        if res.returncode != 0:
            return False
        msg = (res.stdout + b"\n" + res.stderr).decode("utf-8", errors="replace").lower()
        return "unknown command" not in msg and "error:" not in msg and "invalid" not in msg

    @staticmethod
    def _parse_evdev_touch(dumpsys: str) -> dict | None:
        """Find the active direct-touch /dev/input/eventX device and raw axis calibration from `dumpsys input`."""
        id_to_path: dict[str, str] = {}
        cur_id: str | None = None
        in_hub = False
        for raw_ln in dumpsys.splitlines():
            if "Event Hub State:" in raw_ln:
                in_hub = True
                continue
            if in_hub and "Input Reader State:" in raw_ln:
                in_hub = False
                break
            if not in_hub:
                continue
            m_id = re.match(r"^\s*(-?\d+):\s+\S", raw_ln)
            if m_id:
                cur_id = m_id.group(1)
                continue
            m_path = re.search(r"^\s*Path:\s*(/dev/input/event\d+)", raw_ln)
            if m_path and cur_id is not None:
                id_to_path[cur_id] = m_path.group(1)

        def _check_block(dev_id: str | None, lines: list[str] | None) -> dict | None:
            if not dev_id or not lines or dev_id not in id_to_path:
                return None
            blk = "\n".join(lines)
            if "Touch Input Mapper (mode - direct)" not in blk:
                return None
            mx = re.search(r"\bX:\s*min=(-?\d+),\s*max=(-?\d+)", blk)
            my = re.search(r"\bY:\s*min=(-?\d+),\s*max=(-?\d+)", blk)
            mv = re.search(r"Viewport:[^\n]*\borientation=(\d+)\b[^\n]*\bdeviceSize=\[(\d+),\s*(\d+)\]", blk)
            if not (mx and my and mv):
                return None
            return {
                "path": id_to_path[dev_id],
                "raw_x_min": int(mx.group(1)),
                "raw_x_max": int(mx.group(2)),
                "raw_y_min": int(my.group(1)),
                "raw_y_max": int(my.group(2)),
                "orientation": int(mv.group(1)),
                "dev_w": int(mv.group(2)),
                "dev_h": int(mv.group(3)),
            }

        cur_dev: str | None = None
        touch_lines: list[str] | None = None
        for raw_ln in dumpsys.splitlines():
            m_dev = re.match(r"^\s*Device\s+(-?\d+):\s", raw_ln)
            if m_dev:
                parsed = _check_block(cur_dev, touch_lines)
                if parsed is not None:
                    return parsed
                cur_dev = m_dev.group(1)
                touch_lines = None
                continue
            if "Input Dispatcher State:" in raw_ln:
                break
            if re.search(r"\bTouch Input Mapper\b", raw_ln):
                parsed = _check_block(cur_dev, touch_lines)
                if parsed is not None:
                    return parsed
                touch_lines = [raw_ln]
            elif touch_lines is not None:
                touch_lines.append(raw_ln)

        return _check_block(cur_dev, touch_lines)

    @staticmethod
    def _map_to_evdev(px: float, py: float, ev: dict) -> tuple[int, int]:
        """Map display pixel (px, py) in [0..dev_w) x [0..dev_h) to raw /dev/input/eventX integers."""
        w = max(1, ev["dev_w"] - 1)
        h = max(1, ev["dev_h"] - 1)
        nx = max(0.0, min(1.0, float(px) / w))
        ny = max(0.0, min(1.0, float(py) / h))
        ori = int(ev.get("orientation", 0)) & 3
        if ori == 0:
            ux, uy = nx, ny
        elif ori == 1:
            ux, uy = 1.0 - ny, nx
        elif ori == 2:
            ux, uy = 1.0 - nx, 1.0 - ny
        else:  # orientation 3 (270 deg CCW on LDPlayer 9): raw_x ~ py, raw_y ~ (dev_w - 1) - px
            ux, uy = ny, 1.0 - nx
        rx = int(round(ev["raw_x_min"] + ux * (ev["raw_x_max"] - ev["raw_x_min"])))
        ry = int(round(ev["raw_y_min"] + uy * (ev["raw_y_max"] - ev["raw_y_min"])))
        rx = max(ev["raw_x_min"], min(ev["raw_x_max"], rx))
        ry = max(ev["raw_y_min"], min(ev["raw_y_max"], ry))
        return rx, ry

    def _evdev_probe(self) -> dict | None:
        if self._evdev_checked:
            return self._evdev
        self._evdev_checked = True
        try:
            d_res = _run_adb(self._base_cmd() + ["shell", "dumpsys", "input"], ADB_INPUT_TIMEOUT_S)
            if d_res.returncode != 0:
                return None
            ev = self._parse_evdev_touch(d_res.stdout.decode("utf-8", errors="replace"))
            if ev is None:
                return None
            u_res = _run_adb(self._base_cmd() + ["shell", "uname", "-m"], ADB_INPUT_TIMEOUT_S)
            arch = u_res.stdout.decode("utf-8", errors="replace").strip()
            is_64 = "64" in arch
            ev["fmt"] = "<qqHHi" if is_64 else "<IIHHi"
            path = ev["path"]
            w_direct = _run_adb(self._base_cmd() + ["shell", f"test -w {path}"], ADB_INPUT_TIMEOUT_S)
            if w_direct.returncode == 0:
                ev["use_su"] = False
            else:
                w_su = _run_adb(self._base_cmd() + ["shell", "su", "0", "test", "-w", path], ADB_INPUT_TIMEOUT_S)
                if w_su.returncode != 0:
                    return None
                ev["use_su"] = True
            self._evdev = ev
        except Exception:
            self._evdev = None
        return self._evdev

    def _evdev_drag_path(
        self, pts: Sequence[tuple[float, float]], step_s: float, hold_ms: int, start_hold_s: float = 0.0
    ) -> None:
        ev = self._evdev or self._evdev_probe()
        if ev is None or not pts:
            raise RuntimeError("evdev touch device unavailable")
        fmt = ev["fmt"]
        self._evdev_tid = (self._evdev_tid % 65000) + 1
        tid = self._evdev_tid

        def pack(events: list[tuple[int, int, int]]) -> str:
            raw = b"".join(struct.pack(fmt, 0, 0, t, c, v) for t, c, v in events)
            return "".join(f"\\x{b:02x}" for b in raw)

        lines = [f"exec 3>{ev['path']}"]
        for idx, (px, py) in enumerate(pts):
            rx, ry = self._map_to_evdev(px, py, ev)
            evs = [(3, 47, 0), (3, 57, tid), (3, 53, rx), (3, 54, ry), (3, 58, 1)]
            if idx == 0:
                evs += [(1, 330, 1), (1, 325, 1)]
            evs.append((0, 0, 0))
            lines.append(f"printf '{pack(evs)}' >&3")
            if idx < len(pts) - 1:
                dt = max(step_s, start_hold_s) if idx == 0 else step_s
                if dt > 0:
                    lines.append(f"sleep {dt:.3f}")
        if hold_ms > 0:
            lines.append(f"sleep {hold_ms / 1000.0:.3f}")
        up_evs = [(3, 57, -1), (1, 330, 0), (1, 325, 0), (0, 0, 0)]
        lines.append(f"printf '{pack(up_evs)}' >&3")
        lines.append("exec 3>&-")
        script = ("\n".join(lines) + "\n").encode("ascii")
        shell_cmd = ["su", "0", "sh"] if ev["use_su"] else ["sh"]
        timeout = max(ADB_INPUT_TIMEOUT_S, len(pts) * step_s + start_hold_s + hold_ms / 1000.0 + 4.0)
        _run_adb(self._base_cmd() + ["shell"] + shell_cmd, timeout, check=True, input_data=script)

    @staticmethod
    def _linear_drag_points(x1: float, y1: float, x2: float, y2: float, duration_ms: int) -> tuple[list[tuple[float, float]], float]:
        dist = math.hypot(x2 - x1, y2 - y1)
        steps = max(5, min(14, max(int(duration_ms // 30), int(math.ceil(dist / 20.0)))))
        pts = [(x1 + (x2 - x1) * (k / steps), y1 + (y2 - y1) * (k / steps)) for k in range(steps + 1)]
        step_s = max(0.010, (duration_ms / 1000.0) / steps)
        return pts, step_s

    def swipe(self, x1: float, y1: float, x2: float, y2: float, duration_ms: int = 320, hold_ms: int = 90) -> None:
        if self.touch is not None and self.touch.ok:
            try:
                self.touch.swipe(x1, y1, x2, y2, duration_ms=duration_ms, hold_ms=hold_ms)
                self.last_touch_backend = "scrcpy"
                return
            except RuntimeError as exc:
                # don't re-send this swipe: part of it may already have reached the phone
                print(f"  [Touch] {exc} -> switching to ADB swipes", flush=True)
                self.close_touch()
                raise AdbTimeout(str(exc)) from exc
        self.last_touch_backend = "adb"
        ix1, iy1 = int(round(x1)), int(round(y1))
        ix2, iy2 = int(round(x2)), int(round(y2))
        if hold_ms > 0 and self._motionevent_available():
            steps = max(5, min(10, int(duration_ms // 45)))
            step_s = max(0.012, (duration_ms / 1000.0 - 0.03 * steps) / steps)
            parts = [f"input motionevent DOWN {ix1} {iy1}"]
            for k in range(1, steps + 1):
                t = k / steps
                px = int(round(x1 + (x2 - x1) * t))
                py = int(round(y1 + (y2 - y1) * t))
                parts.append(f"sleep {step_s:.3f}")
                parts.append(f"input motionevent MOVE {px} {py}")
            parts.append(f"sleep {hold_ms / 1000.0:.3f}")
            parts.append(f"input motionevent UP {ix2} {iy2}")
            res = _run_adb(self._base_cmd() + ["shell", " && ".join(parts)], ADB_INPUT_TIMEOUT_S)
            if self._motionevent_ok(res):
                return
            self._supports_motionevent = False

        if hold_ms > 0 and self._evdev_probe() is not None:
            pts, step_s = self._linear_drag_points(x1, y1, x2, y2, duration_ms)
            self._evdev_drag_path(pts, step_s=step_s, hold_ms=hold_ms, start_hold_s=0.045)
            return

        _run_adb(
            self._base_cmd() + ["shell", "input", "swipe", str(ix1), str(iy1), str(ix2), str(iy2), str(max(50, duration_ms))],
            ADB_INPUT_TIMEOUT_S,
            check=True,
        )

    def drag_path(self, pts: list[tuple[float, float]], step_s: float = 0.02, hold_ms: int = 60) -> None:
        """One touch: DOWN at pts[0], MOVE through the rest, hold, UP at the last point."""
        if not pts:
            return
        ip = [(int(round(x)), int(round(y))) for x, y in pts]
        if self._motionevent_available():
            parts = [f"input motionevent DOWN {ip[0][0]} {ip[0][1]}"]
            for x, y in ip[1:]:
                parts.append(f"sleep {step_s:.3f}")
                parts.append(f"input motionevent MOVE {x} {y}")
            parts.append(f"sleep {hold_ms / 1000.0:.3f}")
            parts.append(f"input motionevent UP {ip[-1][0]} {ip[-1][1]}")
            res = _run_adb(self._base_cmd() + ["shell", " && ".join(parts)], ADB_INPUT_TIMEOUT_S)
            if self._motionevent_ok(res):
                return
            self._supports_motionevent = False

        if self._evdev_probe() is not None:
            self._evdev_drag_path(pts, step_s=step_s, hold_ms=hold_ms, start_hold_s=0.045)
            return

        # Fallback for unrooted Android <= 9: split direction reversals into monotonic input swipes.
        if len(ip) >= 2:
            segs: list[tuple[tuple[int, int], tuple[int, int], int]] = []
            start = ip[0]
            prev = ip[0]
            prev_vec: tuple[int, int] | None = None
            n_pts = 1
            for cur in ip[1:]:
                vx, vy = cur[0] - prev[0], cur[1] - prev[1]
                if (vx != 0 or vy != 0) and prev_vec is not None and (vx * prev_vec[0] + vy * prev_vec[1]) < 0:
                    segs.append((start, prev, max(80, int(round(n_pts * step_s * 1000)))))
                    start = prev
                    n_pts = 0
                if vx != 0 or vy != 0:
                    prev_vec = (vx, vy)
                prev = cur
                n_pts += 1
            segs.append((start, ip[-1], max(80, int(round(n_pts * step_s * 1000 + hold_ms)))))
            for p0, p1, dur in segs:
                if p0 != p1:
                    _run_adb(
                        self._base_cmd() + ["shell", "input", "swipe", str(p0[0]), str(p0[1]), str(p1[0]), str(p1[1]), str(dur)],
                        ADB_INPUT_TIMEOUT_S,
                        check=True,
                    )

    def tap(self, x: float, y: float) -> None:
        _run_adb(
            self._base_cmd() + ["shell", "input", "tap", str(int(round(x))), str(int(round(y)))],
            ADB_INPUT_TIMEOUT_S,
            check=True,
        )


def compute_shot_gestures(
    layout: AndroidLayout,
    cfg: BoardConfig,
    baseline_pos: float,
    angle_rad: float,
    power: float,
    det: DetectionResult | None = None,
    player: int = 0,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Compute the two-step touch gestures in screen pixels for player 0 (bottom) or 1 (top).

    Returns:
      slider_swipe: (x1, y1, x2, y2) to position the striker along the bottom slider
      shot_swipe: (sx, sy, dx, dy) to pull back from striker center and release
    """
    target_slider_x = layout.slider_x_for_pos(baseline_pos)
    default_slider_y = float(layout.slider_y if player == 0 else layout.top_slider_y)
    if det is not None and det.active_player == player and det.slider_knob_y is not None:
        slider_y = float(det.slider_knob_y)
        start_slider_x = (
            float(det.slider_knob_x)
            if det.slider_knob_x is not None
            else 0.5 * (layout.slider_x_min + layout.slider_x_max)
        )
    else:
        slider_y = default_slider_y
        start_slider_x = 0.5 * (layout.slider_x_min + layout.slider_x_max)

    sx_norm = cfg.baseline_x_from_pos(baseline_pos)
    sy_norm = cfg.baseline_y if player == 0 else (1.0 - cfg.baseline_y)
    sx, sy = layout.from_canonical(sx_norm, sy_norm)
    if det is not None and det.active_player == player and det.striker is not None:
        _, sy = layout.from_canonical(det.striker[0], det.striker[1])

    min_pull_px = cfg.min_pull * layout.board_width
    max_pull_px = max(min_pull_px + 10.0, cfg.drag_radius * layout.board_width)
    pull_px = min_pull_px + float(np.clip(power, 0.0, 1.0)) * (max_pull_px - min_pull_px)

    # Pull back opposite the desired shot direction in screen coordinates (y-down)
    eff_angle = angle_rad - cfg.angle_bias_rad
    pull_dx = -math.cos(eff_angle) * pull_px
    pull_dy = math.sin(eff_angle) * pull_px

    margin = 10.0
    scale = 1.0
    if pull_dx < 0.0 and sx + pull_dx < margin:
        scale = min(scale, max(0.0, (sx - margin) / (-pull_dx)))
    elif pull_dx > 0.0 and sx + pull_dx > layout.screen_w - margin:
        scale = min(scale, max(0.0, (layout.screen_w - margin - sx) / pull_dx))
    if pull_dy < 0.0 and sy + pull_dy < margin:
        scale = min(scale, max(0.0, (sy - margin) / (-pull_dy)))
    elif pull_dy > 0.0 and sy + pull_dy > layout.screen_h - margin:
        scale = min(scale, max(0.0, (layout.screen_h - margin - sy) / pull_dy))

    dx = sx + pull_dx * scale - cfg.touch_offset_x
    dy = sy + pull_dy * scale - cfg.touch_offset_y
    return (start_slider_x, slider_y, target_slider_x, slider_y), (sx, sy, dx, dy)


def find_scrcpy_exe(explicit_path: str | None = None) -> str | None:
    """Locate scrcpy.exe in PATH or Downloads if installed."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return str(p)
    found = shutil.which("scrcpy")
    if found:
        return found
    downloads = Path.home() / "Downloads"
    if downloads.exists():
        for match in sorted(downloads.glob("scrcpy*/**/scrcpy.exe")):
            return str(match)
        for match in sorted(downloads.glob("scrcpy*/scrcpy.exe")):
            return str(match)
    return None


_SCRCPY_LOCK = threading.Lock()
_WIN32_CAP_API = None


def _get_win32_cap_api():
    """Initialize and cache Win32 ctypes handles once for low-overhead thread-safe scrcpy capture."""
    global _WIN32_CAP_API
    if _WIN32_CAP_API is not None:
        return _WIN32_CAP_API
    import ctypes
    from ctypes import wintypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
        ]

    _WIN32_CAP_API = (ctypes, wintypes, user32, gdi32, EnumProc, BITMAPINFOHEADER)
    return _WIN32_CAP_API


def capture_scrcpy_window(
    target_w: int,
    target_h: int,
    extra_titles: Sequence[str] = (),
) -> np.ndarray | None:
    """Capture a visible scrcpy window on Windows (~15 ms/frame instead of ~800 ms ADB screencap)."""
    if os.name != "nt":
        return None
    ctypes, wintypes, user32, gdi32, EnumProc, BITMAPINFOHEADER = _get_win32_cap_api()

    with _SCRCPY_LOCK:
        found_hwnd: list[int] = []
        exact_titles = {"carromscrcpy", "scrcpy", *(t.strip().lower() for t in extra_titles if t and t.strip())}

        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip().lower()
            cls_buf = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cls_buf, 128)
            cls_name = cls_buf.value.lower()
            if ("sdl" in cls_name and any(t in title for t in exact_titles)) or title in exact_titles:
                found_hwnd.append(hwnd)
                return False
            return True

        user32.EnumWindows(EnumProc(_cb), 0)
        if not found_hwnd:
            return None
        hwnd = found_hwnd[0]
        crect, wrect = wintypes.RECT(), wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(crect)) or not user32.GetWindowRect(hwnd, ctypes.byref(wrect)):
            return None
        cw, ch = crect.right - crect.left, crect.bottom - crect.top
        ww, wh = wrect.right - wrect.left, wrect.bottom - wrect.top
        if cw < 100 or ch < 100 or ww < cw or wh < ch:
            return None
        pt = wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        off_x, off_y = max(0, pt.x - wrect.left), max(0, pt.y - wrect.top)

        hdc_src = user32.GetDC(0)
        hdc_mem = gdi32.CreateCompatibleDC(hdc_src)
        hbmp = gdi32.CreateCompatibleBitmap(hdc_src, ww, wh)
        old_obj = gdi32.SelectObject(hdc_mem, hbmp)

        bgr: np.ndarray | None = None
        if user32.PrintWindow(hwnd, hdc_mem, 2):
            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth, bmi.biHeight = ww, -wh
            bmi.biPlanes, bmi.biBitCount, bmi.biCompression = 1, 32, 0
            buf = np.empty((wh, ww, 4), dtype=np.uint8)
            gdi32.GetDIBits(hdc_mem, hbmp, 0, wh, buf.ctypes.data_as(ctypes.c_void_p), ctypes.byref(bmi), 0)
            crop = buf[off_y : off_y + ch, off_x : off_x + cw, :3]
            if crop.size > 0 and float(crop.mean()) >= 2.0:
                bgr = crop.copy()

        gdi32.SelectObject(hdc_mem, old_obj)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_src)

    if bgr is None or bgr.size == 0:
        return None
    if (bgr.shape[1], bgr.shape[0]) != (target_w, target_h):
        bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return bgr


def _wait_striker_settled(
    detector: VisionDetector,
    cap_fn: Callable[[], np.ndarray],
    layout: AndroidLayout,
    player: int,
    fast: bool,
    max_polls: int = 10,
):
    """Wait until the striker stops sliding after a slider drag and return DetectionResult."""
    time.sleep(0.05 if fast else 0.25)
    t0 = time.time()
    det = detector.detect_frame(cap_fn(), layout)
    if (time.time() - t0) >= 0.15:
        return det
    prev_x = float(det.striker[0]) if (det.active_player == player and det.striker is not None) else None
    for _ in range(max_polls):
        time.sleep(0.03)
        det = detector.detect_frame(cap_fn(), layout)
        if det.active_player != player or det.striker is None:
            continue
        cur_x = float(det.striker[0])
        if prev_x is not None and abs(cur_x - prev_x) < 0.0025:
            return det
        prev_x = cur_x
    return det


def execute_shot_adb(
    adb: AdbBridge,
    layout: AndroidLayout,
    cfg: BoardConfig,
    baseline_pos: float,
    angle_rad: float,
    power: float,
    det: DetectionResult | None = None,
    player: int = 0,
    detector: VisionDetector | None = None,
    grab_frame: Callable[[], np.ndarray] | None = None,
    verify_slider: bool = True,
    on_before_shot: Callable[[], None] | None = None,
    exec_log: dict | None = None,
) -> tuple[float, float] | None:
    """Execute the two-step Carrom Pool shot via ADB with closed-loop slider positioning.

    Returns the striker's detected canonical (screen-frame) position at release if it was
    verified, else None.
    """
    actual_striker: tuple[float, float] | None = None
    slider_swipe, shot_swipe = compute_shot_gestures(
        layout, cfg, baseline_pos, angle_rad, power, det=det, player=player
    )
    sx, sy, dx, dy = shot_swipe
    target_x = cfg.baseline_x_from_pos(baseline_pos)
    if exec_log is not None:
        exec_log.update({
            "verify_slider": bool(verify_slider and detector is not None),
            "player": int(player),
            "target_baseline_pos": float(baseline_pos),
            "target_baseline_x": float(target_x),
            "nominal_slider_swipe": [float(v) for v in slider_swipe],
            "nominal_shot_swipe": [float(sx), float(sy), float(dx), float(dy)],
            "touch_params": {
                "drag_radius": float(cfg.drag_radius),
                "min_pull": float(cfg.min_pull),
                "angle_bias_rad": float(cfg.angle_bias_rad),
                "touch_offset_x": float(cfg.touch_offset_x),
                "touch_offset_y": float(cfg.touch_offset_y),
            },
            "slider_attempts": [],
            "actual_striker_before_shot": None,
            "actual_striker_screen_px": None,
            "actual_shot_swipe": None,
        })

    if verify_slider and detector is not None:
        cap_fn = grab_frame if grab_frame is not None else adb.screencap
        fast = grab_frame is not None
        cur_det = det if (det is not None and det.active_player == player and det.striker is not None) else None
        if cur_det is None:
            t0 = time.time()
            cur_det = detector.detect_frame(cap_fn(), layout)
            fast = fast and (time.time() - t0) < 0.15

        slider_span = max(1.0, float(layout.slider_x_max - layout.slider_x_min))
        canon_span = max(1e-6, float(cfg.baseline_x_max - cfg.baseline_x_min))
        px_per_canon = slider_span / canon_span
        default_y = float(layout.slider_y if player == 0 else layout.top_slider_y)
        stuck, prev_x = 0, None

        for attempt in range(4):
            if cur_det is None or cur_det.active_player != player or cur_det.striker is None:
                break
            cur_x = float(cur_det.striker[0])
            err_x = target_x - cur_x
            # After moving, swipe target is re-centered on actual_striker anyway; skip tiny <8px nudges
            tol_x = 0.004 if attempt == 0 else 0.0065
            if abs(err_x) <= tol_x:
                break
            if prev_x is not None and abs(cur_x - prev_x) < 0.004:
                stuck += 1
                if stuck >= 2:
                    break
            else:
                stuck = 0
            prev_x = cur_x

            est_kx = layout.slider_x_for_pos(cfg.pos_from_baseline_x(cur_x))
            if cur_det.slider_knob_x is not None and abs(float(cur_det.slider_knob_x) - est_kx) < 60.0:
                cur_kx = float(cur_det.slider_knob_x)
            else:
                cur_kx = est_kx
            cur_ky = float(cur_det.slider_knob_y) if cur_det.slider_knob_y is not None else default_y

            # 1.12x gain compensates single-swipe drag undershoot measured on phone (~0.886 slope)
            tgt_x = float(np.clip(cur_kx + err_x * px_per_canon * 1.12,
                                  max(20.0, layout.slider_x_min - 40.0),
                                  min(layout.screen_w - 20.0, layout.slider_x_max + 40.0)))
            d_px = tgt_x - cur_kx
            if abs(d_px) < 2.0:
                break
            if attempt == 0:
                print(f"  [Exec] slider {cur_kx:.0f}->{tgt_x:.0f}px", flush=True)
            # Small drags (<28 px) get eaten by touch slop -> go 42 px away and back in one touch;
            # keep steps <= 20 px and hold 130 ms so long/short drags don't land short.
            if abs(d_px) < 28.0:
                away = float(np.clip(cur_kx - math.copysign(42.0, d_px), 20.0, layout.screen_w - 20.0))
                legs = [away, tgt_x]
            else:
                legs = [tgt_x]
            pts, pos_x = [(cur_kx, cur_ky)], cur_kx
            for leg in legs:
                n = max(3, int(math.ceil(abs(leg - pos_x) / 20.0)))
                pts += [(pos_x + (leg - pos_x) * (i / n), cur_ky) for i in range(1, n + 1)]
                pos_x = leg
            attempt_rec = {
                "attempt": int(attempt),
                "cur_x_canon": float(cur_x),
                "err_x_canon": float(err_x),
                "cur_kx": float(cur_kx),
                "cur_ky": float(cur_ky),
                "tgt_x": float(tgt_x),
                "method": "drag_path",
                "pts": [[float(px), float(py)] for px, py in pts],
                "step_s": 0.015,
                "hold_ms": 130,
                "timeout": False,
            }
            try:
                adb.drag_path(pts, step_s=0.015, hold_ms=130)
            except AdbTimeout as exc:
                print(f"  [Exec] {exc} -> retrying slider once", flush=True)
                try:
                    adb.drag_path(pts, step_s=0.015, hold_ms=130)
                except AdbTimeout as exc2:
                    attempt_rec["timeout"] = True
                    if exec_log is not None:
                        exec_log["slider_attempts"].append(attempt_rec)
                    print(f"  [Exec] {exc2} -> skipping this shot (check USB/adb)", flush=True)
                    return None
            except Exception:
                attempt_rec["method"] = "swipe_fallback"
                attempt_rec["duration_ms"] = 150
                attempt_rec["hold_ms"] = 50
                adb.swipe(cur_kx, cur_ky, tgt_x, cur_ky, duration_ms=150, hold_ms=50)
            cur_det = _wait_striker_settled(detector, cap_fn, layout, player, fast)
            attempt_rec["settled_striker"] = (
                None if (cur_det is None or cur_det.striker is None) else [float(cur_det.striker[0]), float(cur_det.striker[1])]
            )
            if exec_log is not None:
                exec_log["slider_attempts"].append(attempt_rec)

        if cur_det is not None and cur_det.active_player == player and cur_det.striker is not None:
            actual_striker = (float(cur_det.striker[0]), float(cur_det.striker[1]))
            if hasattr(detector, "to_screen"):  # vision v2: its own pocket-derived frame
                actual_sx, actual_sy = detector.to_screen(*cur_det.striker, layout)
            else:
                actual_sx, actual_sy = layout.from_canonical(*cur_det.striker)
            if exec_log is not None:
                exec_log["actual_striker_before_shot"] = [float(actual_striker[0]), float(actual_striker[1])]
                exec_log["actual_striker_screen_px"] = [float(actual_sx), float(actual_sy)]
            vx, vy = dx - sx, dy - sy
            margin = 5.0
            sc = 1.0
            if vx < 0.0 and actual_sx + vx < margin:
                sc = min(sc, max(0.0, (actual_sx - margin) / (-vx)))
            elif vx > 0.0 and actual_sx + vx > layout.screen_w - margin:
                sc = min(sc, max(0.0, (layout.screen_w - margin - actual_sx) / vx))
            if vy < 0.0 and actual_sy + vy < margin:
                sc = min(sc, max(0.0, (actual_sy - margin) / (-vy)))
            elif vy > 0.0 and actual_sy + vy > layout.screen_h - margin:
                sc = min(sc, max(0.0, (layout.screen_h - margin - actual_sy) / vy))
            dx = actual_sx + vx * sc
            dy = actual_sy + vy * sc
            sx, sy = actual_sx, actual_sy
    else:
        x1, y1, x2, y2 = slider_swipe
        if abs(x2 - x1) > 4.0:
            print(f"  [Exec] slider {x1:.0f}->{x2:.0f}px", flush=True)
            attempt_rec = {
                "attempt": 0,
                "method": "open_loop_swipe",
                "pts": [[float(x1), float(y1)], [float(x2), float(y2)]],
                "duration_ms": 135,
                "hold_ms": 35,
                "timeout": False,
            }
            try:
                adb.swipe(x1, y1, x2, y2, duration_ms=135, hold_ms=35)
            except AdbTimeout as exc:
                print(f"  [Exec] {exc} -> retrying slider once", flush=True)
                try:
                    adb.swipe(x1, y1, x2, y2, duration_ms=135, hold_ms=35)
                except AdbTimeout as exc2:
                    attempt_rec["timeout"] = True
                    if exec_log is not None:
                        exec_log["slider_attempts"].append(attempt_rec)
                    print(f"  [Exec] {exc2} -> skipping this shot (check USB/adb)", flush=True)
                    return None
            if exec_log is not None:
                exec_log["slider_attempts"].append(attempt_rec)
            time.sleep(0.22)

    print(f"  [Exec] shot swipe ({sx:.0f},{sy:.0f})->({dx:.0f},{dy:.0f})", flush=True)
    if exec_log is not None:
        exec_log["actual_shot_swipe"] = {
            "sx": float(sx),
            "sy": float(sy),
            "dx": float(dx),
            "dy": float(dy),
            "drag_dx_px": float(dx - sx),
            "drag_dy_px": float(dy - sy),
            "drag_dist_px": float(math.hypot(dx - sx, dy - sy)),
            "duration_ms": 220,
            "hold_ms": 65,
            "backend": adb.last_touch_backend,
            "timeout": False,
        }
    if on_before_shot is not None:
        on_before_shot()  # e.g. start high-rate frame recording for trajectory calibration
    try:
        adb.swipe(sx, sy, dx, dy, duration_ms=220, hold_ms=65)
    except AdbTimeout as exc:
        if exec_log is not None and exec_log.get("actual_shot_swipe") is not None:
            exec_log["actual_shot_swipe"]["timeout"] = True
        # Not retried: the swipe may already have fired; the main loop detects a skipped shot and re-plans.
        print(f"  [Exec] {exc} (shot not retried)", flush=True)
    return actual_striker
