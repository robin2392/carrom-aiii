"""Build the vision-v2 training inputs: a compact sprite pack + a library of real board layouts.

    python -m carrom_rl.v2_build

Outputs (data/vision2/):
  assets/     only the sprites the synthetic renderer needs (tables, coin/striker skins, overlays)
  layouts.json  real board states in game units: [{"a": [[x,y],..], "b": [...], "q": [x,y]|null, "s": [x,y]|null}]
                ("a"/"b" = the two teams; which one is "ours" is decided at sample time)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import shutil

from carrom_rl import synth

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "vision2"
GAME_SCALE = 74.0          # game units per canonical board width
BASELINE_Y = 25.35


def _canon_to_game(p):
    return [round((p[0] - 0.5) * GAME_SCALE, 3), round((p[1] - 0.5) * GAME_SCALE, 3)]


def build_assets() -> int:
    dst = OUT / "assets"
    dst.mkdir(parents=True, exist_ok=True)
    names = (["Puck_Shadow", "Puck_Shines"] + [f"Table_{t}" for t in synth.tables()]
             + synth.puck_skins() + synth.queen_skins() + synth.striker_skins())
    n = 0
    for name in dict.fromkeys(names):
        p = synth._find(name)
        if p is None or p.parent.resolve() == dst.resolve():
            continue
        shutil.copy2(p, dst / p.name)
        n += 1
    return n


def build_layouts() -> list[dict]:
    out: list[dict] = []
    # 1) shot records (phone + emulator): pre and post boards, own/opp already split
    shots = ROOT / "data" / "shots.jsonl"
    if shots.exists():
        for line in shots.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            own, opp = r.get("pre_own") or [], r.get("pre_opp") or []
            if own or opp:
                sx = r.get("striker_x")
                s = None
                if isinstance(sx, (int, float)):
                    s = [round((sx - 0.5) * 2 * 19.9, 3), -BASELINE_Y]
                out.append({"a": [_canon_to_game(p) for p in own], "b": [_canon_to_game(p) for p in opp],
                            "q": _canon_to_game(r["pre_queen"]) if r.get("pre_queen") else None, "s": s})
            post = r.get("post_pucks") or []
            post_own = r.get("post_own") or []
            if post:
                own_set = {tuple(p) for p in post_own}
                out.append({"a": [_canon_to_game(p) for p in post if tuple(p) in own_set],
                            "b": [_canon_to_game(p) for p in post if tuple(p) not in own_set],
                            "q": _canon_to_game(r["post_queen"]) if r.get("post_queen") else None, "s": None})
    # 2) emulator captures: exact positions every 16 ms, including mid-shot states (team split from "pre")
    for f in sorted(glob.glob(str(ROOT / "data" / "emu_captures" / "*.json"))):
        try:
            c = json.loads(Path(f).read_text())
        except Exception:
            continue
        team = {pid: v[2] for pid, v in (c.get("pre") or {}).items() if isinstance(v, list) and len(v) >= 3}
        frames = c.get("frames") or []
        for fr in frames[:: max(1, len(frames) // 6)]:
            a, b, q = [], [], None
            for pid, x, y in fr.get("p", []):
                if abs(x) > 40 or abs(y) > 40:
                    continue
                t = team.get(pid)
                if t == "red":
                    q = [x, y]
                elif t == "side1":
                    b.append([x, y])
                else:
                    a.append([x, y])
            s = fr.get("s", [[None]])[0]
            s = [s[0], s[1]] if s and s[0] is not None and abs(s[0]) < 40 and abs(s[1]) < 40 else None
            out.append({"a": a, "b": b, "q": q, "s": s})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n = build_assets()
    lay = build_layouts()
    (OUT / "layouts.json").write_text(json.dumps(lay))
    size = sum(p.stat().st_size for p in (OUT / "assets").iterdir()) / 1e6
    print(f"assets: {n} sprites ({size:.1f} MB) -> {OUT / 'assets'}")
    print(f"layouts: {len(lay)} real board states -> {OUT / 'layouts.json'}")


if __name__ == "__main__":
    main()
