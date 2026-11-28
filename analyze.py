#!/usr/bin/env python3
"""Test a painting's brushstroke dynamics against Devaney's three conditions for chaos.

    python3 analyze.py painting.jpg            # writes chaos_out/painting/{report.json, overview.png}
    python3 analyze.py painting.jpg --sweep    # also re-run with the step halved and doubled
    python3 analyze.py --known henon           # run the same tests on a textbook map
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brushchaos import devaney, painting, plots, systems  # noqa: E402

KNOWN = {
    "logistic4": lambda: systems.Logistic(4.0),
    "logistic3.83": lambda: systems.Logistic(3.83),
    "henon": systems.Henon,
    "cat": systems.CatMap,
    "rotation": systems.TorusRotation,
    "twist": systems.TwistMap,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="painting image (any format Pillow reads)")
    ap.add_argument("--known", choices=sorted(KNOWN), help="analyse a textbook map instead of a painting")
    ap.add_argument("--out", type=Path, help="output folder (default: chaos_out/<name>)")
    ap.add_argument("--work-size", type=int, default=256, help="shrink the image so its longer side is this many px")
    ap.add_argument("--step", type=float, help="brush step L in working px (default: estimated from the image)")
    ap.add_argument("--kappa", type=float, default=1.0, help="how strongly each step re-aims the brush, in (0, 2)")
    ap.add_argument("--sigma", type=float, default=1.0, help="structure tensor gradient scale (px)")
    ap.add_argument("--rho", type=float, default=3.0, help="structure tensor smoothing scale (px)")
    ap.add_argument("--contrast-floor", type=float, default=0.01,
                    help="gradient energy, as a fraction of the image mean, below which strokes barely steer "
                         "the brush (default 0.01; verdicts can change with it, see README)")
    ap.add_argument("--sweep", action="store_true", help="also run with the step x0.5 and x2")
    ap.add_argument("--fast", action="store_true", help="smaller, quicker experiments")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    if bool(args.image) == bool(args.known):
        ap.error("give an image path or --known NAME (one of them)")
    if not 0 < args.kappa < 2:
        ap.error("--kappa must be between 0 and 2 (above 2 the turning rule itself becomes unstable)")

    cfg = devaney.Config.fast(seed=args.seed) if args.fast else devaney.Config(seed=args.seed)

    if args.known:
        system = KNOWN[args.known]()
        out = args.out or Path("chaos_out") / args.known
        result = devaney.analyse(system, cfg, quiet=args.quiet)
        _write(out, result, system)
        print(devaney.format_summary(result.report))
        print(f"\nReport: {out / 'report.json'}")
        return 0

    img = painting.load_image(args.image, args.work_size)
    name = Path(args.image).name
    out = args.out or Path("chaos_out") / Path(args.image).stem

    def build(step):
        return painting.BrushStrokeSystem(img, sigma=args.sigma, rho=args.rho, step=step,
                                          kappa=args.kappa, eps_rel=args.contrast_floor, name=name)

    system = build(args.step)
    result = devaney.analyse(system, cfg, quiet=args.quiet)
    if not args.quiet:
        print("[plot] finite-time Lyapunov map and overview figure", file=sys.stderr)
    _write(out, result, system, ftle=painting.ftle_map(system))
    print(devaney.format_summary(result.report))

    if args.sweep:
        rows = [(1.0, system.step_len, result.report)]
        for factor in (0.5, 2.0):
            s = build(system.step_len * factor)
            if not args.quiet:
                print(f"[sweep] step x{factor:g} = {s.step_len:.2f} px", file=sys.stderr)
            rows.append((factor, s.step_len, devaney.analyse(s, cfg, quiet=True).report))
        print("\nStep sweep (same painting, brush step scaled):")
        print(f"  {'step':>12}  {'attractors':>10}  {'chaotic share of starts':>24}  largest attractor (basin, λ/step, chaotic)")
        for factor, L, rep in sorted(rows):
            top = next((a for a in rep["attractors"] if a.get("analysed")), None)
            state = {True: "yes", False: "no", None: "unclear"}[top["chaotic"]] if top else ""
            top_txt = f"{top['basin']:.0%}, {top['lyapunov']['mean']:+.3f}, {state}" if top else "-"
            print(f"  x{factor:<4g}{L:>6.2f} px  {rep.get('attractors_found', 0):>10}  "
                  f"{rep.get('chaotic_basin_share', 0):>24.0%}  {top_txt}")
        (out / "sweep.json").write_text(json.dumps(
            [{"factor": f, "step_px": L, "report": r} for f, L, r in rows], indent=1))

    print(f"\nReport: {out / 'report.json'}\nFigure: {out / 'overview.png'}")
    return 0


def _write(out: Path, result, system, ftle=None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(result.report, indent=1))
    if ftle is not None:
        plots.overview_figure(system, result, ftle, out / "overview.png")


if __name__ == "__main__":
    sys.exit(main())
