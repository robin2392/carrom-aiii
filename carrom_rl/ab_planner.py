"""A/B test two planner strategies with full games on Daytona (default) -- no phone needed.

    python -m carrom_rl.ab_planner                       # new strategy (v2) vs old (v1)
    python -m carrom_rl.ab_planner --minutes 20 --workers 40
    python -m carrom_rl.ab_planner --dry

Prints win rate of A vs B with a 95% interval, plus pot/foul/safety stats per side.
Results are saved to data/ab_results/<time>.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT = ROOT / "data" / "ab_results"

VARIANTS = {"v2": {"strategy": "v2"}, "v1": {"strategy": "v1"}}


def summarize(games: list[dict], a: str, b: str) -> str:
    n = len(games)
    wa = sum(1 for g in games if g["winner"] == a)
    wb = sum(1 for g in games if g["winner"] == b)
    dr = n - wa - wb
    p = (wa + 0.5 * dr) / max(1, n)
    se = math.sqrt(max(1e-9, p * (1 - p) / max(1, n)))
    lines = [f"{n} games: {a} won {wa}, {b} won {wb}, draws {dr}",
             f"{a} score rate {100 * p:.1f}%  (95% interval {100 * (p - 1.96 * se):.1f}% .. {100 * (p + 1.96 * se):.1f}%)"]
    for v in (a, b):
        sh = sum(g["stats"][v]["shots"] for g in games)
        po = sum(g["stats"][v]["pots"] for g in games)
        fo = sum(g["stats"][v]["fouls"] for g in games)
        sa = sum(g["stats"][v]["safety"] for g in games)
        tu = sum(g["stats"][v]["turns"] for g in games)
        lines.append(f"  {v}: {sh} shots, pot rate {100 * po / max(1, sh):.1f}%, fouls {100 * fo / max(1, sh):.1f}%, "
                     f"safety shots {100 * sa / max(1, sh):.1f}%, shots/turn {sh / max(1, tu):.2f}")
    for v in (a, b):
        gb = [g for g in games if g["breaker"] == v]
        w = sum(1 for g in gb if g["winner"] == v)
        lines.append(f"  when {v} breaks: {v} wins {w}/{len(gb)}")
    avg = sum(g["shots"] for g in games) / max(1, n)
    lines.append(f"  average game length {avg:.0f} shots")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="v2")
    ap.add_argument("--b", default="v1")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)

    from carrom_rl import cloud_daytona as cd
    from carrom_rl.calibration import physics_dict
    from carrom_rl.config import load_board_config
    from carrom_rl.learner import get_backend, load_settings

    usd = a.workers * (cd.SELFPLAY_VCPUS * cd.VCPU_HOUR_USD + cd.SELFPLAY_MEM_GIB * cd.GIB_HOUR_USD) * (a.minutes + 8) / 60
    print(f"A/B: {a.a} vs {a.b} | {a.workers} Daytona sandboxes x {cd.SELFPLAY_VCPUS} processes x {a.minutes} min "
          f"(+ up to ~5 min to finish running games) | est. cost ~${usd:.2f}")
    if a.dry:
        return 0
    settings = dict(load_settings())
    settings["cloud_backend"] = "daytona"
    settings["daytona_max_parallel"] = a.workers
    settings["daytona_total_vcpus"] = a.workers * cd.SELFPLAY_VCPUS
    settings["daytona_total_mem_gib"] = a.workers * cd.SELFPLAY_MEM_GIB
    phys = physics_dict(load_board_config())
    net = (MODELS / "shotnet.npz").read_bytes() if (MODELS / "shotnet.npz").exists() else None
    seed0 = int(time.time()) % 100000
    items = [{"seed": seed0 * 1000 + i, "seconds": a.minutes * 60, "physics": phys, "net_npz": net,
              "variants": {a.a: VARIANTS[a.a], a.b: VARIANTS[a.b]}} for i in range(a.workers)]
    _, backend = get_backend(settings)
    t0 = time.time()
    with backend.session():
        parts, cost = backend.match_workers(items)
    games = [g for p in parts for g in p["games"]]
    print(f"\n{len(parts)}/{a.workers} sandboxes finished in {(time.time() - t0) / 60:.1f} min, cost ~${cost:.2f}\n")
    text = summarize(games, a.a, a.b)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / (time.strftime("%Y%m%d-%H%M%S") + f"_{a.a}_vs_{a.b}.json")
    out.write_text(json.dumps({"a": a.a, "b": a.b, "cost": cost, "summary": text, "games": games}))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
