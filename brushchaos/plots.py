"""Figures for a painting analysis."""
from __future__ import annotations

import numpy as np

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324"]


def overview_figure(system, result, ftle, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    img, H, W = system.image, system.H, system.W
    extent = (0, W, H, 0)
    panel_w = 6.5
    fig, axs = plt.subplots(2, 2, figsize=(2 * panel_w + 1, 2 * panel_w * H / W + 1.6))

    # A: stroke directions
    ax = axs[0, 0]
    ax.imshow(img, extent=extent)
    g = max(W, H) / 45
    U, V = np.meshgrid(np.arange(g / 2, W, g), np.arange(g / 2, H, g))
    th, c = system.orientation(U.ravel(), V.ravel())
    half = 0.48 * g * np.sqrt(np.clip(c, 0, 1))
    du, dv = half * np.cos(th), half * np.sin(th)
    segs = np.stack([np.column_stack([U.ravel() - du, V.ravel() - dv]),
                     np.column_stack([U.ravel() + du, V.ravel() + dv])], axis=1)
    ax.add_collection(LineCollection(segs, colors="black", linewidths=2.2))
    ax.add_collection(LineCollection(segs, colors="white", linewidths=1.0))
    ax.set_title("A. Stroke directions (length = how clearly oriented)")

    # B: finite-time Lyapunov exponent
    ax = axs[0, 1]
    us, vs, lam, n_steps = ftle
    ax.imshow(img.mean(axis=2), cmap="gray", extent=extent)
    lim = float(np.nanquantile(np.abs(lam), 0.98)) or 1e-9
    im = ax.imshow(lam, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.75, extent=extent, interpolation="bilinear")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="growth rate per step")
    ax.set_title(f"B. How fast nearby brush paths separate ({n_steps} steps)")

    # C: attractors and periodic orbits
    ax = axs[1, 0]
    ax.imshow(img, extent=extent, alpha=0.35)
    analysed = [a for a in result.report.get("attractors", []) if a.get("analysed")]
    handles = []
    for i, (a, pts, orbits) in enumerate(zip(analysed, result.attractor_points, result.periodic_orbits)):
        col = COLORS[i % len(COLORS)]
        ax.scatter(pts[:, 0], pts[:, 1], s=1.5, color=col, alpha=0.25, lw=0, rasterized=True)
        for orb in sorted(orbits, key=len)[:12]:
            ax.plot(orb[:, 0], orb[:, 1], "o", ms=2.5, mfc=col, mec="black", mew=0.4)
        state = {True: "chaotic", False: "not chaotic", None: "unclear"}[a["chaotic"]]
        label = f"attractor {a['id']}: {a['basin']:.0%} of starts, {state}"
        handles.append(Line2D([], [], marker="o", ls="", color=col, label=label))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    if handles:
        ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.85)
    ax.set_title("C. Where brushes end up (dots: periodic orbits found)")

    # D: separation of initially close pairs
    ax = axs[1, 1]
    for i, a in enumerate(analysed):
        curve = a.get("sensitivity", {}).get("divergence_curve")
        if curve:
            ax.plot(curve, color=COLORS[i % len(COLORS)], label=f"attractor {a['id']}")
        lam_a = a["lyapunov"]["mean"]
        if curve and lam_a and lam_a > 0:
            k = np.arange(len(curve))
            k = k[lam_a * k <= 1.1 * max(curve)]  # reference line only up to where the curve levels off
            ax.plot(k, lam_a * k, ls=":", color=COLORS[i % len(COLORS)], lw=1.2)
    ax.set_xlabel("steps")
    ax.set_ylabel("mean ln(separation / starting separation)")
    ax.set_title("D. Close pairs on each attractor (dotted: slope = Lyapunov exponent)")
    if analysed:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    rep = result.report
    verdict = (f"Devaney-chaotic attractor reached from {rep['chaotic_basin_share']:.0%} of starts"
               if rep.get("chaotic") else "No Devaney-chaotic attractor found")
    fig.suptitle(f"{system.name}: {verdict}  (step L = {system.step_len:.1f} px, kappa = {system.kappa:g})",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
