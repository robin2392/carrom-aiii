"""One-time probe on the emulator (LDPlayer). READ-ONLY.

Run during a PRACTICE match, when it's your turn and nothing moves:
    "C:\\Users\\Rojan Roy\\AppData\\Local\\Programs\\Python\\Python310\\python.exe" re\\emu_probe.py

It saves (no need to copy anything, Claude reads these files):
  data/emu_probe_A.png / data/emu_probe_B.png   screenshots before / after one shot
  data/emu_probe.json                           emulator info, memory snapshots A and B, the shot capture
Then it asks you to take ONE shot by hand in LDPlayer and waits for it.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from carrom_rl.android_bridge import AdbBridge  # noqa: E402
from carrom_rl.memory_bridge import GameMemory, emulator_serial  # noqa: E402

DATA = ROOT / "data"


def adb_info(adb: AdbBridge) -> dict:
    import subprocess

    def sh(*args: str) -> str:
        return subprocess.run(adb._base_cmd() + ["shell", *args], capture_output=True, text=True, timeout=10).stdout.strip()

    return {"serial": adb.serial, "android": sh("getprop", "ro.build.version.release"),
            "abi": sh("getprop", "ro.product.cpu.abilist"), "model": sh("getprop", "ro.product.model"),
            "wm_size": sh("wm", "size"), "wm_density": sh("wm", "density")}


def summary(s: dict | None) -> str:
    if s is None:
        return "no match state"
    st = ", ".join(f"({d.x:.2f},{d.y:.2f})" for d in s["strikers"])
    return (f"{len(s['pucks'])} pucks, strikers at {st}; tableFriction {s['tableFriction']}, cushion {s['cushion']}, "
            f"gates {s['puckGate']}/{s['strikerGate']}")


def main() -> None:
    DATA.mkdir(exist_ok=True)
    out: dict = {"t": time.time()}
    print("1) ADB ...")
    serial = emulator_serial()
    if serial is None:
        raise SystemExit("No emulator found in 'adb devices'. Start LDPlayer (and enable ADB in its settings).")
    adb = AdbBridge(serial=serial)
    out["adb"] = adb_info(adb)
    print("   ", out["adb"])
    cv2.imwrite(str(DATA / "emu_probe_A.png"), adb.screencap())

    print("2) Attaching to the game with Frida ...")
    gm = GameMemory(device_id=serial)
    print("   ", gm.init())
    s = gm.state()
    print("   ", summary(s))
    out["state_A"] = gm.raw_state()
    out["dump_A"] = gm.dump()

    print("\n3) Now take ONE shot by hand in LDPlayer (any shot). Waiting up to 3 minutes ...")
    gm.start_capture(max_ms=180000)
    cap = None
    t_end = time.time() + 185
    while time.time() < t_end:
        cap = gm.api.get_capture()
        if cap and cap.get("done"):
            break
        time.sleep(0.2)
    gm.api.stop_capture()
    out["capture"] = cap
    if cap and cap.get("started"):
        print(f"   shot seen: {len(cap['frames'])} frames, launch {cap.get('launch')}")
    else:
        print("   no shot seen (timed out)")
    time.sleep(1.5)  # let the turn switch / UI settle
    cv2.imwrite(str(DATA / "emu_probe_B.png"), adb.screencap())
    out["state_B"] = gm.raw_state()
    out["dump_B"] = gm.dump()
    print("   after:", summary(gm.state()))
    gm.close()

    (DATA / "emu_probe.json").write_text(json.dumps(out), encoding="utf-8")
    print("\nDone. Saved data/emu_probe.json + data/emu_probe_A.png / _B.png. Tell Claude it's done.")


if __name__ == "__main__":
    main()
