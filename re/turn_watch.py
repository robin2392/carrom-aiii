"""Watch what the emulator bot sees about whose turn it is (read-only, no swipes).

Run:  python re\\turn_watch.py      (Ctrl+C to stop; log also goes to data/turn_watch.log)
Prints a line whenever the strikers / chosen table / detected side change.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carrom_rl.emu_play import EmuBot  # noqa: E402
from carrom_rl.memory_bridge import GameMemory, emulator_serial  # noqa: E402

LOG = Path(__file__).resolve().parents[1] / "data" / "turn_watch.log"


def main() -> None:
    gm = GameMemory(device_id=emulator_serial())
    out = LOG.open("w", encoding="utf-8")
    last, t0, last_cands = None, time.time(), 0.0
    try:
        while True:
            lines = []
            if time.time() - last_cands > 2.0:
                last_cands = time.time()
                for c in gm.candidates():
                    st = " ".join(f"({d.x:+.2f},{d.y:+.2f}{' mv' if d.moving else ''})" for d in c["strikers"])
                    lines.append(f"   cand {c['tl']} score={c.get('score')} pucks={len(c['pucks'])} strikers {st}")
            s = gm.state()
            if s is None:
                key = "none"
                head = "state: None (no table)"
            else:
                side, _ = EmuBot.active_side(s)
                st = " ".join(f"({d.x:+.2f},{d.y:+.2f}{' mv' if d.moving else ''})" for d in s["strikers"])
                key = (s["tl"], side, tuple((round(d.x, 1), round(d.y, 1), d.moving) for d in s["strikers"]), len(s["pucks"]))
                head = f"TL {s['tl']} side={side} settled={gm.is_settled(s)} pucks={len(s['pucks'])} strikers {st}"
            if key != last:
                last = key
                msg = f"[{time.time() - t0:7.1f}s] {head}"
                for ln in [msg] + lines:
                    print(ln, flush=True)
                    out.write(ln + "\n")
                out.flush()
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        out.close()
        gm.close()


if __name__ == "__main__":
    main()
