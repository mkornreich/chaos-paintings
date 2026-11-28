#!/usr/bin/env python3
"""Compare paintings across a grid of brush-model settings.

    python3 compare.py a.jpg b.jpg                # default grid: 5 steps x 4 contrast floors x 3 kappas
    python3 compare.py a.jpg b.jpg --fast         # quicker, noisier tests at each setting

Writes grid.json, grid.csv and grid.png to chaos_out/compare/ (or --out).
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per worker process; the grid runs in parallel instead

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brushchaos import devaney, grid  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="painting images (two or more to compare)")
    ap.add_argument("--factors", type=float, nargs="+", default=list(grid.DEFAULT_FACTORS),
                    help="brush steps, as multiples of each painting's estimated stroke scale")
    ap.add_argument("--floors", type=float, nargs="+", default=list(grid.DEFAULT_FLOORS), help="contrast floors")
    ap.add_argument("--kappas", type=float, nargs="+", default=list(grid.DEFAULT_KAPPAS), help="turn strengths")
    ap.add_argument("--work-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--fast", action="store_true", help="quicker, noisier tests at each setting")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("chaos_out") / "compare")
    args = ap.parse_args(argv)
    if any(not 0 < k < 2 for k in args.kappas):
        ap.error("kappas must lie between 0 and 2")

    cfg = devaney.Config.fast(seed=args.seed) if args.fast else devaney.Config(seed=args.seed)
    n = len(args.images) * len(args.factors) * len(args.floors) * len(args.kappas)
    print(f"{n} runs on {args.workers} worker(s)", file=sys.stderr)
    t0 = time.time()

    def progress(done, total, rec):
        print(f"\r  {done}/{total} done ({time.time() - t0:.0f}s)", end="", file=sys.stderr, flush=True)

    records = grid.run_grid(args.images, args.factors, args.floors, args.kappas, cfg,
                            workers=args.workers, work_size=args.work_size, progress=progress)
    print(file=sys.stderr)
    summary = grid.summarize(records)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "grid.json").write_text(json.dumps(
        {"config": devaney._jsonable(vars(args) | {"out": str(args.out), "images": args.images}),
         "records": devaney._jsonable(records), "summary": devaney._jsonable(summary)}, indent=1))
    with open(args.out / "grid.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    grid.grid_figure(records, summary, args.images, args.out / "grid.png", args.work_size)

    print(grid.format_summary(summary))
    print(f"\n{len(records)} runs in {time.time() - t0:.0f}s. Wrote {args.out}/grid.json, grid.csv, grid.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
