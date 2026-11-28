"""Compare paintings across a grid of model settings.

A single run's verdict can land in a periodic window or a trap (see the
README), so paintings are compared over many settings of the brush model:
step (as a multiple of each painting's own estimated stroke scale), contrast
floor and turn strength kappa. Every painting is run at every setting, so the
comparison is paired setting by setting.
"""
from __future__ import annotations

import itertools
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import devaney, painting

DEFAULT_FACTORS = (0.5, 0.75, 1.0, 1.5, 2.0)
DEFAULT_FLOORS = (0.01, 0.03, 0.1, 0.3)
DEFAULT_KAPPAS = (0.5, 1.0, 1.5)
CATEGORIES = ("chaotic", "unclear", "not chaotic", "stable cycle")
CATEGORY_COLORS = {"chaotic": "#d62728", "unclear": "#ff9f1c", "not chaotic": "#1f77b4", "stable cycle": "#2ca02c"}


def base_step(path, work_size: int = 256) -> float:
    """The painting's estimated stroke scale at the default contrast floor (the step axis is relative to it)."""
    return painting.BrushStrokeSystem(painting.load_image(path, work_size)).step_len


def _category(top: dict) -> str:
    if top["chaotic"] is True:
        return "chaotic"
    if top["chaotic"] is None:
        return "unclear"
    return "stable cycle" if top["type"].startswith("stable cycle") else "not chaotic"


def _run_one(job: dict) -> dict:
    img = painting.load_image(job["path"], job["work_size"])
    s = painting.BrushStrokeSystem(img, step=job["base_step"] * job["factor"], kappa=job["kappa"],
                                   eps_rel=job["floor"])
    t0 = time.time()
    rep = devaney.analyse(s, devaney.Config(**job["config"]), quiet=True).report
    top = next(a for a in rep["attractors"] if a.get("analysed"))
    return {
        "painting": job["name"], "factor": job["factor"], "step_px": s.step_len,
        "contrast_floor": job["floor"], "kappa": job["kappa"],
        "attractors": rep["attractors_found"], "top_basin": top["basin"], "top_type": top["type"],
        "lyapunov": top["lyapunov"]["mean"], "lyapunov_spread": top["lyapunov"]["std"],
        "sensitive": top["sensitivity"].get("fraction_separated"),
        "transitive": top["transitivity"].get("fraction_reached"),
        "periodic_cover": top["periodic_points"].get("cell_coverage"),
        "chaotic": top["chaotic"], "chaotic_basin_share": rep["chaotic_basin_share"],
        "category": _category(top), "seconds": round(time.time() - t0, 1),
    }


def run_grid(paths, factors=DEFAULT_FACTORS, floors=DEFAULT_FLOORS, kappas=DEFAULT_KAPPAS,
             config: devaney.Config | None = None, workers: int = 1, work_size: int = 256, progress=None) -> list:
    """Run every painting at every setting. Returns one record per (painting, setting)."""
    config = config or devaney.Config()
    jobs = []
    for path in paths:
        L0 = base_step(path, work_size)
        for i, (factor, floor, kappa) in enumerate(itertools.product(factors, floors, kappas)):
            cfg = asdict(config)
            cfg["seed"] = config.seed + i  # same seed for the same setting on every painting (paired design)
            jobs.append({"path": str(path), "name": Path(path).name, "work_size": work_size, "base_step": L0,
                         "factor": factor, "floor": floor, "kappa": kappa, "config": cfg})
    records = []
    if workers <= 1:
        for j, job in enumerate(jobs):
            records.append(_run_one(job))
            if progress:
                progress(j + 1, len(jobs), records[-1])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_one, job) for job in jobs]
            for done, fut in enumerate(as_completed(futures), 1):
                records.append(fut.result())
                if progress:
                    progress(done, len(jobs), records[-1])
    key = {(Path(p).name): k for k, p in enumerate(paths)}
    records.sort(key=lambda r: (key[r["painting"]], r["kappa"], r["contrast_floor"], r["factor"]))
    return records


def summarize(records: list) -> dict:
    """Category shares and Lyapunov statistics per painting, plus paired comparisons between paintings."""
    names = list(dict.fromkeys(r["painting"] for r in records))
    per = {}
    for name in names:
        rs = [r for r in records if r["painting"] == name]
        lam = np.array([r["lyapunov"] for r in rs], dtype=float)
        per[name] = {
            "settings": len(rs),
            "share": {c: sum(r["category"] == c for r in rs) / len(rs) for c in CATEGORIES},
            "lyapunov_median": float(np.nanmedian(lam)),
            "lyapunov_iqr": [float(np.nanquantile(lam, 0.25)), float(np.nanquantile(lam, 0.75))],
            "share_by_kappa": {str(k): sum(r["category"] == "chaotic" for r in rs if r["kappa"] == k)
                               / max(1, sum(r["kappa"] == k for r in rs))
                               for k in sorted({r["kappa"] for r in rs})},
        }
    pairs = []
    for a, b in itertools.combinations(names, 2):
        A = {(r["factor"], r["contrast_floor"], r["kappa"]): r for r in records if r["painting"] == a}
        B = {(r["factor"], r["contrast_floor"], r["kappa"]): r for r in records if r["painting"] == b}
        common = sorted(set(A) & set(B))
        dl = np.array([A[k]["lyapunov"] - B[k]["lyapunov"] for k in common], dtype=float)
        cross = {}
        for k in common:
            cell = f"{A[k]['category']} / {B[k]['category']}"
            cross[cell] = cross.get(cell, 0) + 1
        pairs.append({
            "a": a, "b": b, "settings": len(common),
            "same_category": sum(A[k]["category"] == B[k]["category"] for k in common) / max(1, len(common)),
            "lyapunov_diff_median": float(np.nanmedian(dl)) if len(dl) else None,
            "a_higher_lyapunov": int(np.sum(dl > 0)), "b_higher_lyapunov": int(np.sum(dl < 0)),
            "category_pairs": dict(sorted(cross.items(), key=lambda kv: -kv[1])),
        })
    return {"paintings": per, "comparisons": pairs}


def format_summary(summary: dict) -> str:
    lines = ["Share of settings in each category (largest attractor), and λ per step across settings:", ""]
    head = f"  {'painting':<38} " + " ".join(f"{c:>12}" for c in CATEGORIES) + f"  {'λ median [IQR]':>24}"
    lines += [head, "  " + "-" * (len(head) - 2)]
    for name, p in summary["paintings"].items():
        lo, hi = p["lyapunov_iqr"]
        lines.append(f"  {name:<38} " + " ".join(f"{p['share'][c]:>12.0%}" for c in CATEGORIES)
                     + f"  {p['lyapunov_median']:>+8.3f} [{lo:+.3f}, {hi:+.3f}]")
    for c in summary["comparisons"]:
        lines += ["", f"Paired comparison over {c['settings']} settings: {c['a']}  vs  {c['b']}",
                  f"  same category in {c['same_category']:.0%} of settings",
                  f"  λ higher for {c['a']} in {c['a_higher_lyapunov']}, for {c['b']} in {c['b_higher_lyapunov']}; "
                  f"median difference {c['lyapunov_diff_median']:+.3f} per step",
                  "  category pairs (" + c["a"] + " / " + c["b"] + "):"]
        lines += [f"    {n:>3}  {cell}" for cell, n in c["category_pairs"].items()]
    return "\n".join(lines)


def grid_figure(records: list, summary: dict, paths: list, path_out, work_size: int = 256, dpi: int = 110) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    names = list(summary["paintings"])
    factors = sorted({r["factor"] for r in records})
    floors = sorted({r["contrast_floor"] for r in records})
    kappas = sorted({r["kappa"] for r in records})
    cat_index = {c: i for i, c in enumerate(CATEGORIES)}
    cmap = matplotlib.colors.ListedColormap([CATEGORY_COLORS[c] for c in CATEGORIES])

    ncols = 1 + len(kappas)
    fig = plt.figure(figsize=(3.6 * ncols, 3.0 * len(names) + 3.6))
    gs = fig.add_gridspec(len(names) + 1, ncols, height_ratios=[1] * len(names) + [1.15])
    for row, (name, src) in enumerate(zip(names, paths)):
        ax = fig.add_subplot(gs[row, 0])
        ax.imshow(painting.load_image(src, work_size))
        ax.set_axis_off()
        ax.set_title(name, fontsize=9)
        rs = {(r["factor"], r["contrast_floor"], r["kappa"]): r for r in records if r["painting"] == name}
        for col, kappa in enumerate(kappas):
            ax = fig.add_subplot(gs[row, col + 1])
            grid = np.full((len(floors), len(factors)), np.nan)
            for i, fl in enumerate(floors):
                for j, fa in enumerate(factors):
                    r = rs.get((fa, fl, kappa))
                    if r is None:
                        continue
                    grid[i, j] = cat_index[r["category"]]
                    ax.text(j, i, f"{r['lyapunov']:+.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if r["category"] in ("chaotic", "not chaotic") else "black")
            ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=len(CATEGORIES) - 0.5, aspect="auto")
            ax.set_xticks(range(len(factors)), [f"×{f:g}" for f in factors], fontsize=8)
            ax.set_yticks(range(len(floors)), [f"{f:g}" for f in floors], fontsize=8)
            if row == len(names) - 1:
                ax.set_xlabel("brush step (× own stroke scale)", fontsize=8)
            if col == 0:
                ax.set_ylabel("contrast floor", fontsize=8)
            ax.set_title(f"κ = {kappa:g}", fontsize=9)

    # Bottom row: category shares, λ distributions, paired λ
    bottom = gs[-1, :].subgridspec(1, 3, width_ratios=[1, 1.2, 1], wspace=0.45)
    ax = fig.add_subplot(bottom[0])
    left = np.zeros(len(names))
    for c in CATEGORIES:
        vals = np.array([summary["paintings"][n]["share"][c] for n in names])
        ax.barh(range(len(names)), vals, left=left, color=CATEGORY_COLORS[c], label=c)
        left += vals
    ax.set_yticks(range(len(names)), [n[:26] for n in names], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of settings", fontsize=8)
    ax.set_title("Verdicts across all settings", fontsize=9)

    ax = fig.add_subplot(bottom[1])
    data = [[r["lyapunov"] for r in records if r["painting"] == n] for n in names]
    ax.boxplot(data, orientation="horizontal", widths=0.5)
    for i, d in enumerate(data):
        ax.scatter(d, np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)),
                   s=8, alpha=0.6, color="black")
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_yticks(range(1, len(names) + 1), [n[:26] for n in names], fontsize=8)
    ax.set_xlabel("λ per step (largest attractor)", fontsize=8)
    ax.set_title("Lyapunov exponents across settings", fontsize=9)

    if summary["comparisons"]:
        c = summary["comparisons"][0]
        ax = fig.add_subplot(bottom[2])
        A = {(r["factor"], r["contrast_floor"], r["kappa"]): r for r in records if r["painting"] == c["a"]}
        B = {(r["factor"], r["contrast_floor"], r["kappa"]): r for r in records if r["painting"] == c["b"]}
        common = sorted(set(A) & set(B))
        xa = np.array([A[k]["lyapunov"] for k in common])
        yb = np.array([B[k]["lyapunov"] for k in common])
        same = np.array([A[k]["category"] == B[k]["category"] for k in common])
        ax.scatter(xa[same], yb[same], s=14, color="black", label="same verdict")
        ax.scatter(xa[~same], yb[~same], s=22, facecolors="none", edgecolors="#d62728", label="different verdict")
        lim = [min(xa.min(), yb.min()) - 0.02, max(xa.max(), yb.max()) + 0.02]
        ax.plot(lim, lim, color="gray", lw=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"λ  {c['a'][:26]}", fontsize=8)
        ax.set_ylabel(f"λ  {c['b'][:26]}", fontsize=8)
        ax.legend(fontsize=7)
        ax.set_title("Same setting, two paintings", fontsize=9)

    fig.suptitle("Largest attractor's verdict at each setting (numbers: λ per step)", y=0.995, fontsize=11)
    fig.legend(handles=[Patch(color=CATEGORY_COLORS[c], label=c) for c in CATEGORIES], loc="upper center",
               bbox_to_anchor=(0.5, 0.975), ncol=len(CATEGORIES), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path_out, dpi=dpi)
    plt.close(fig)
