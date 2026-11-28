#!/usr/bin/env python3
"""Generate art from the brush map of a painting or of a synthetic field.

    python3 generate.py painting.jpg                         # the attractor, drawn as light
    python3 generate.py painting.jpg --style repaint         # the painting, repainted by its brush map
    python3 generate.py painting.jpg --style bloom           # sensitive dependence: bundles fanning out
    python3 generate.py --field marble --seed 7              # no painting needed
    python3 generate.py --field vortices --step 4 8 16 24    # one image per setting, plus a contact sheet

Each image gets a JSON sidecar with its settings and the measured Lyapunov
exponent of its brush map. --certify also runs the three-condition chaos test
(the fast configuration of analyze.py) and records its verdict.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from brushchaos import art, devaney, painting  # noqa: E402

DEFAULT_PALETTE = {"attractor": "ember", "repaint": "starry", "bloom": "aurora"}


def _background(name: str | None, style: str) -> str:
    if name is None:
        return art.PAPER if style == "repaint" else art.DARK
    return {"dark": art.DARK, "paper": art.PAPER, "black": "#000000", "white": "#ffffff"}.get(name, name)


def _lyapunov_note(lam: dict) -> str:
    med = lam["median"]
    if med <= 0.01:
        return (f"lambda = {med:+.3f} per step: about zero, so this brush map is regular here, not chaotic. "
                "Try a longer --step or a larger --kappa.")
    return (f"lambda = {med:+.3f} per step: nearby brushes double their separation every "
            f"{np.log(2) / med:.1f} steps ({lam['chaotic_share']:.0%} of sampled orbits chaotic)")


def _certify(system, seed: int) -> dict:
    rep = devaney.analyse(system, devaney.Config.fast(seed=seed), quiet=True).report
    top = next((a for a in rep["attractors"] if a.get("analysed")), None)
    if top is None:
        return {"chaotic": None, "note": "no attractor could be analysed"}
    return {"chaotic": top["chaotic"], "type": top["type"], "basin": top["basin"],
            "sensitive": top["sensitivity"]["verdict"], "transitive": top["transitivity"]["verdict"],
            "dense_periodic_points": top["periodic_points"]["verdict"],
            "attractors_found": rep["attractors_found"]}


def _caption(rec: dict) -> str:
    lam = rec["lyapunov"]["median"]
    word = "regular" if lam <= 0.01 else "chaotic"
    if rec.get("certified") is not None:
        word = {True: "chaotic (certified)", False: "not chaotic (certified)",
                None: "unclear"}[rec["certified"]["chaotic"]]
    return f"kappa {rec['kappa']:g}   L {rec['step_px']:.1f} px   lambda {lam:+.3f}   {word}"


def contact_sheet(records: list, path: Path, thumb: int = 640) -> None:
    """The images in a captioned grid: one row per step and one column per kappa when both vary,
    otherwise in order, in a roughly square grid."""
    kappas = sorted({r["kappa"] for r in records})
    steps = sorted({r["step_key"] for r in records}, key=lambda s: (s is None, s or 0))
    if len(kappas) > 1 and len(steps) > 1:
        ncol = len(kappas)
        order = [next(r for r in records if r["kappa"] == k and r["step_key"] == s)
                 for s, k in itertools.product(steps, kappas)]
    else:
        ncol = int(np.ceil(np.sqrt(len(records))))
        order = records
    nrow = int(np.ceil(len(order) / ncol))
    w0, h0 = Image.open(order[0]["image"]).size
    tw, th = thumb, round(thumb * h0 / w0)
    try:
        font = ImageFont.load_default(size=max(12, thumb // 34))
    except TypeError:  # Pillow without FreeType support
        font = ImageFont.load_default()
    pad, cap = thumb // 32, thumb // 14
    sheet = Image.new("RGB", (pad + ncol * (tw + pad), pad + nrow * (th + cap + pad)), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, rec in enumerate(order):
        x, y = pad + (i % ncol) * (tw + pad), pad + (i // ncol) * (th + cap + pad)
        with Image.open(rec["image"]) as im:
            sheet.paste(im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        draw.text((x, y + th + cap // 4), _caption(rec), fill=(225, 222, 214), font=font)
    sheet.save(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("image", nargs="?", type=Path, help="painting whose brushstrokes drive the brush map")
    src.add_argument("--field", choices=art.FIELDS, help="use a synthetic stroke field instead of a painting")
    ap.add_argument("--style", choices=art.STYLES, default="attractor")
    ap.add_argument("--kappa", type=float, nargs="+", default=[1.0], help="turn strength(s), between 0 and 2")
    ap.add_argument("--step", type=float, nargs="+", default=[None],
                    help="brush step(s) L in working pixels (default: estimated stroke scale)")
    ap.add_argument("--contrast-floor", type=float, default=0.01)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=3.0)
    ap.add_argument("--work-size", type=int, default=256, help="longer side of the field, in pixels")
    ap.add_argument("--canvas", default="256x192", help="synthetic field size WxH (with --field)")
    ap.add_argument("--size", type=int, default=1600, help="longer side of the output image, in pixels")
    ap.add_argument("--palette", choices=sorted(art.PALETTES),
                    help="colour palette (default: ember / starry / aurora by style)")
    ap.add_argument("--colour", choices=("heading", "source", "age"), default="heading",
                    help="attractor style: colour by stroke direction, the source's colours, or time")
    ap.add_argument("--background", help="dark, paper, black, white or a #hex colour")
    ap.add_argument("--brushes", type=int, help="attractor: number of brushes (default 1500)")
    ap.add_argument("--steps", type=int, help="steps per brush (default: 600 / 5 / from lambda by style)")
    ap.add_argument("--pickup", type=float, default=0.6, help="repaint: share of fresh paint per step")
    ap.add_argument("--underpaint", type=float, default=0.0, help="repaint: opacity of a blurred base layer")
    ap.add_argument("--seeds", type=int, default=5, help="bloom: number of bundles")
    ap.add_argument("--bundle", type=int, default=128, help="bloom: brushes per bundle")
    ap.add_argument("--exposure", type=float, help="attractor/bloom brightness (default 0.6 / 1.0)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--certify", action="store_true", help="also run the three-condition chaos test")
    ap.add_argument("--out", type=Path, default=Path("chaos_out") / "art")
    ap.add_argument("--name", help="file name stem (default: from the source and style)")
    args = ap.parse_args(argv)
    if any(not 0 < k < 2 for k in args.kappa):
        ap.error("--kappa values must lie between 0 and 2")

    pal = args.palette or DEFAULT_PALETTE[args.style]
    bg = _background(args.background, args.style)
    if args.field:
        W, H = (int(x) for x in args.canvas.lower().split("x"))
        f = art.synthetic_field(args.field, W, H, args.seed)
        field_img, source_rgb, source = f, art.banded_colours(f, art.palette(pal)), f"field:{args.field}"
        stem = f"{args.field}{args.seed}"
    else:
        field_img = painting.load_image(args.image, args.work_size)
        source_rgb = painting.load_image(args.image, args.size)  # colours sampled at output resolution
        source, stem = str(args.image), args.image.stem
    stem = args.name or f"{stem}_{args.style}"
    args.out.mkdir(parents=True, exist_ok=True)

    records = []
    settings = list(itertools.product(args.step, args.kappa))
    for step, kappa in settings:
        t0 = time.time()
        system = painting.BrushStrokeSystem(field_img, args.sigma, args.rho, step, kappa, args.contrast_floor,
                                            name=source)
        lam = art.measure_lyapunov(system, np.random.default_rng(args.seed + 1))
        print(f"kappa {kappa:g}, L {system.step_len:.2f} px: {_lyapunov_note(lam)}", file=sys.stderr)
        rng = np.random.default_rng(args.seed)
        if args.style == "attractor":
            kw = {k: v for k, v in (("brushes", args.brushes), ("steps", args.steps), ("exposure", args.exposure))
                  if v is not None}
            img, info = art.render_attractor(system, rng, args.size, colour=args.colour, pal=pal,
                                             source_rgb=source_rgb, background=bg, **kw)
        elif args.style == "repaint":
            img, info = art.render_repaint(system, rng, source_rgb, args.size, steps=args.steps or 5,
                                           pickup=args.pickup, background=bg, underpaint=args.underpaint)
        else:
            kw = {"exposure": args.exposure} if args.exposure is not None else {}
            img, info = art.render_bloom(system, rng, args.size, seeds=args.seeds, bundle=args.bundle,
                                         steps=args.steps, lam=lam["median"], pal=pal, background=bg, **kw)
            if info["median_steps_to_open"] is not None:
                print(f"  {info['bundles_opened']}/{info['seeds']} bundles opened, after a median of "
                      f"{info['median_steps_to_open']:.0f} steps", file=sys.stderr)
            else:
                print("  no bundle opened: nearby brushes stayed together", file=sys.stderr)

        suffix = "" if len(settings) == 1 else f"_k{kappa:g}_L{system.step_len:.1f}"
        path = args.out / f"{stem}{suffix}.png"
        Image.fromarray(art.to_uint8(img)).save(path)
        rec = {"image": str(path), "source": source, "style": args.style, "seed": args.seed, "palette": pal,
               "background": bg, "kappa": kappa, "step_px": system.step_len, "step_key": step,
               "brush_map": system.describe(), "lyapunov": lam, "lyapunov_note": _lyapunov_note(lam),
               "render": info, "size_px": list(img.shape[1::-1])}
        if args.certify:
            print("  running the three-condition test ...", file=sys.stderr)
            rec["certified"] = _certify(system, args.seed)
            print(f"  chaotic: {rec['certified']['chaotic']}", file=sys.stderr)
        rec["seconds"] = round(time.time() - t0, 1)
        path.with_suffix(".json").write_text(json.dumps(devaney._jsonable(rec), indent=1))
        records.append(rec)
        print(f"  wrote {path} ({rec['seconds']}s)", file=sys.stderr)

    if len(records) > 1:
        sheet = args.out / f"{stem}_sheet.png"
        contact_sheet(records, sheet)
        print(f"wrote {sheet}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
