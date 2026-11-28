"""Generative art from the brush map.

painting.BrushStrokeSystem turns a stroke-orientation field into a map: a
brush with a position and a heading that turns toward the local stroke and
then moves one stroke length. Where that map is chaotic, brushes that start a
hair apart end up in different places, and one brush wanders the canvas
without ever repeating itself. This module draws those brushes.

Three styles:

  attractor  Many brushes run until they settle onto the map's attractor,
             then their paths are drawn as light on a dark ground, coloured
             by stroke direction. It is a picture of the set that the chaos
             tests in devaney.py examine.
  repaint    Brushes loaded with paint from the source image drag it along
             their paths, picking up fresh paint as they go, in coarse-to-fine
             layers of bristled strokes: the painting, repainted by its own
             brush map.
  bloom      Sensitive dependence made visible. Bundles of brushes start with
             headings a millionth of a radian apart, travel as one stroke for
             a while, then fan out. The fan opens after about
             ln(spread / start) / lambda steps.

The source can be a painting or a synthetic field (synthetic_field), so the
art needs no input image.

Paths are computed on the mirrored cover of the canvas, where the brush never
has to fold, and joined with Catmull-Rom curves through the brush positions
(every step has the same length, so the uniform spline fits). They are folded
back onto the canvas only when rasterised, so strokes reflect smoothly off
the edges. Ink is splatted bilinearly into floating-point buffers and tone
mapped at the end.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .devaney import lyapunov

STYLES = ("attractor", "repaint", "bloom")
FIELDS = ("marble", "contours", "vortices", "waves")

# Cyclic palettes: the last colour blends back into the first.
PALETTES = {
    "ember": ["#ffe29a", "#ffb04a", "#ff6a3d", "#e0245e", "#a12d8f", "#ff7eb6"],
    "ocean": ["#dffbff", "#7ae0f5", "#36a3ff", "#4a5cf0", "#8a3ffc", "#57d7e8"],
    "aurora": ["#c9f7e4", "#5ee6a8", "#21c7c0", "#3f6fd8", "#a35cf0", "#ff9ccf"],
    "starry": ["#f9d649", "#fff3b8", "#9cc4ec", "#3b6fb6", "#1f3a7a", "#5a93d6"],
    "earth": ["#f2d7a6", "#d9925b", "#a8432f", "#5c3a2e", "#6f7d3c", "#c4b35a"],
    "mono": ["#f5efe2"],
}
DARK = "#0a0c12"
PAPER = "#f3ede1"


# --- colour -------------------------------------------------------------------
def hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255.0


def palette(name):
    """A cyclic colour map t -> RGB (t taken mod 1), from a palette name or a list of hex colours."""
    cols = np.array([hex_rgb(c) for c in (PALETTES[name] if isinstance(name, str) else name)])
    n = len(cols)

    def cmap(t):
        t = np.mod(np.asarray(t, dtype=float), 1.0) * n
        i = np.floor(t).astype(int) % n
        f = (t - np.floor(t))[..., None]
        return cols[i] * (1.0 - f) + cols[(i + 1) % n] * f

    return cmap


def sample_rgb(img: np.ndarray, u, v, W: float, H: float) -> np.ndarray:
    """Bilinear colour of img at canvas points (u, v); img may have any resolution."""
    sy, sx = img.shape[0] / H, img.shape[1] / W
    coords = np.vstack([np.ravel(v) * sy - 0.5, np.ravel(u) * sx - 0.5])
    out = np.stack([ndimage.map_coordinates(img[..., c], coords, order=1, mode="nearest") for c in range(3)], -1)
    return out.reshape(np.shape(u) + (3,))


# --- synthetic sources ----------------------------------------------------------
def synthetic_field(kind: str, W: int = 256, H: int = 192, seed: int = 0) -> np.ndarray:
    """A smooth random function on a W x H canvas, scaled to [0, 1]. Strokes follow its level sets.

    marble    stripes bent by smooth turbulence (domain warping)
    contours  a random landscape: closed contour lines around hills and hollows
    vortices  stream function of a few random whirlpools
    waves     interference of five plane waves (a quasi-periodic pattern)
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W] + 0.5
    m = min(W, H)

    def smooth_noise(scale):
        n = ndimage.gaussian_filter(rng.normal(size=(H, W)), scale, mode="reflect")
        return n / (n.std() + 1e-12)

    if kind == "marble":
        ang = rng.uniform(0, np.pi)
        f = (x * np.cos(ang) + y * np.sin(ang)) / m * 4.0 + 0.9 * smooth_noise(m / 6) + 0.25 * smooth_noise(m / 18)
    elif kind == "contours":
        f = smooth_noise(m / 7) + 0.3 * smooth_noise(m / 20)
    elif kind == "vortices":
        f = np.zeros((H, W))
        for _ in range(9):
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
            s, g = rng.uniform(m / 14, m / 5), rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.0)
            f += g * s * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    elif kind == "waves":
        k, rot = 2 * np.pi / (m / 5), rng.uniform(0, 2 * np.pi)
        f = sum(np.cos(k * (x * np.cos(rot + 2 * np.pi * i / 5) + y * np.sin(rot + 2 * np.pi * i / 5))
                       + rng.uniform(0, 2 * np.pi)) for i in range(5))
    else:
        raise ValueError(f"unknown field {kind!r}; choose from {FIELDS}")
    return (f - f.min()) / (f.max() - f.min() + 1e-12)


def banded_colours(f: np.ndarray, pal, bands: float = 3.0) -> np.ndarray:
    """Colour a field by its level: bands trips around the cyclic palette from lowest to highest."""
    return pal(f * bands)


# --- brushes --------------------------------------------------------------------
def run_brushes(system, X0: np.ndarray, steps: int) -> np.ndarray:
    """States (steps + 1, n, 3) of brushes iterated on the mirrored cover (never folded)."""
    out = np.empty((steps + 1,) + X0.shape)
    out[0] = X = np.asarray(X0, dtype=float)
    for t in range(steps):
        X = system.step_cover(X)
        out[t + 1] = X
    return out


def settle(system, n: int, transient: int, rng) -> np.ndarray:
    """n random brushes after `transient` steps: points on (or very near) the attractor."""
    X = system.sample(n, rng)
    for _ in range(transient):
        X = system.step(X)
    return X


def fold(z: np.ndarray, size: float):
    """Fold cover coordinates onto [0, size] with mirror edges; also return the reflection parity."""
    z = np.mod(z, 2.0 * size)
    flip = z > size
    return np.where(flip, 2.0 * size - z, z), flip


def measure_lyapunov(system, rng, starts: int = 48, transient: int = 500, steps: int = 1500) -> dict:
    """Largest Lyapunov exponent per step from brushes on the attractor (median and quartiles)."""
    X = settle(system, starts, transient, rng)
    lam = lyapunov(system, X, steps, float(max(system.W, system.H)), rng)
    lam = lam[np.isfinite(lam)]
    q25, med, q75 = np.percentile(lam, [25, 50, 75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75),
            "chaotic_share": float(np.mean(lam > 0.01)), "starts": int(len(lam)), "steps": steps}


# --- rasterising ------------------------------------------------------------------
class Canvas:
    """Floating-point ink and colour buffers at output resolution for a system's canvas."""

    def __init__(self, system, size: int):
        self.cw, self.ch = float(system.W), float(system.H)
        s = size / max(self.cw, self.ch)
        self.W, self.H = max(1, round(self.cw * s)), max(1, round(self.ch * s))
        self.sx, self.sy = self.W / self.cw, self.H / self.ch
        self.scale = 0.5 * (self.sx + self.sy)
        self.ink = np.zeros(self.H * self.W)
        self.rgb = np.zeros((self.H * self.W, 3))

    def splat(self, x, y, w, rgb):
        """Add ink w of colour rgb at output points (x, y), shared bilinearly among four pixels."""
        x, y = x - 0.5, y - 0.5
        x0, y0 = np.floor(x), np.floor(y)
        fx, fy = x - x0, y - y0
        x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
        n = self.H * self.W
        for dx, dy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            idx = np.clip(y0 + dy, 0, self.H - 1) * self.W + np.clip(x0 + dx, 0, self.W - 1)
            wk = w * k
            self.ink += np.bincount(idx, wk, minlength=n)
            for c in range(3):
                self.rgb[:, c] += np.bincount(idx, wk * rgb[:, c], minlength=n)

    def density(self) -> np.ndarray:
        return self.ink.reshape(self.H, self.W)

    def colour(self) -> np.ndarray:
        return (self.rgb / np.maximum(self.ink, 1e-12)[:, None]).reshape(self.H, self.W, 3)


def draw_paths(canvas: Canvas, system, nodes: np.ndarray, *, node_rgb=None, brush_rgb=None, heading_pal=None,
               node_ink=None, offsets=None, bristle_ink=None, bristle_tint=None, spacing: float = 0.8,
               max_samples: int = 3_000_000) -> None:
    """Rasterise brush paths onto the canvas.

    nodes        (T + 1, n, 3) brush states on the cover, from run_brushes
    colour       one of: node_rgb (T + 1, n, 3), interpolated along each step;
                 brush_rgb (n, 3), one colour per brush; heading_pal, a cyclic
                 palette over the stroke direction as drawn on the canvas
    node_ink     (T + 1, n) ink at each node, interpolated (default 1)
    offsets      (n, m) bristle offsets across the stroke, in canvas pixels;
                 None draws one thin line per brush
    bristle_ink  (n, m) ink factor per bristle; bristle_tint (n, m) brightness factor
    spacing      distance between samples along a path, in output pixels
    """
    P = nodes[..., :2]
    T, n = P.shape[0] - 1, P.shape[1]
    if T < 1:
        return
    Pp = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])  # ghost nodes for the end tangents
    k = max(2, int(np.ceil(system.step_len * canvas.scale / spacing)))
    t = (np.arange(k) + 0.5) / k
    t1, t2, t3 = t[:, None], (t * t)[:, None], (t ** 3)[:, None]
    m = 1 if offsets is None else offsets.shape[1]
    seg_w = system.step_len * canvas.scale / k  # ink per sample = path length it stands for
    chunk = max(1, int(max_samples // (n * m * k)))

    for i0 in range(0, T, chunk):
        i1 = min(T, i0 + chunk)
        P0, P1, P2, P3 = (Pp[i0 + j:i1 + j][:, :, None, :] for j in range(4))
        m1, m2 = 0.5 * (P2 - P0), 0.5 * (P3 - P1)
        A = 3 * (P2 - P1) - 2 * m1 - m2
        B = 2 * (P1 - P2) + m1 + m2
        pts = P1 + t1 * m1 + t2 * A + t3 * B                     # (c, n, k, 2)
        der = m1 + 2 * t1 * A + 3 * t2 * B
        c = i1 - i0
        if offsets is not None:
            nrm = np.stack([-der[..., 1], der[..., 0]], -1)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
            pts = pts[:, :, None] + offsets[None, :, :, None, None] * nrm[:, :, None]  # (c, n, m, k, 2)
        else:
            pts = pts[:, :, None]
        u, fx = fold(pts[..., 0], canvas.cw)
        v, fy = fold(pts[..., 1], canvas.ch)

        w = np.full((c, n, 1, k), seg_w)
        if node_ink is not None:
            I0, I1 = node_ink[i0:i1, :, None, None], node_ink[i0 + 1:i1 + 1, :, None, None]
            w = w * (I0 + (I1 - I0) * t[None, None, None, :])
        if bristle_ink is not None:
            w = w * bristle_ink[None, :, :, None]
        w = np.broadcast_to(w, u.shape)

        if heading_pal is not None:
            theta = np.arctan2(der[..., 1], der[..., 0])[:, :, None]            # (c, n, 1, k)
            theta = np.where(fx ^ fy, -theta, theta)  # a reflection reverses the drawn angle (mod pi)
            rgb = heading_pal(np.mod(theta, np.pi) / np.pi)
        elif node_rgb is not None:
            C0, C1 = node_rgb[i0:i1, :, None, None, :], node_rgb[i0 + 1:i1 + 1, :, None, None, :]
            rgb = C0 + (C1 - C0) * t[None, None, None, :, None]
        else:
            rgb = brush_rgb[None, :, None, None, :]
        if bristle_tint is not None:
            rgb = rgb * bristle_tint[None, :, :, None, None]
        rgb = np.broadcast_to(rgb, u.shape + (3,))
        canvas.splat((u * canvas.sx).ravel(), (v * canvas.sy).ravel(), w.ravel(), rgb.reshape(-1, 3))


# --- tone mapping -----------------------------------------------------------------
def _bg(background) -> np.ndarray:
    return hex_rgb(background) if isinstance(background, str) else np.asarray(background, dtype=float)


def _is_dark(bg) -> bool:
    return float(np.dot(bg, [0.2126, 0.7152, 0.0722])) < 0.5


def tone_glow(canvas: Canvas, background, exposure: float = 1.0, gamma: float = 1.0, halo: float = 0.35,
              white: float = 99.7):
    """Light from accumulated ink: log-compressed density, coloured by the mean ink colour.

    On a dark ground the light is screen-blended (it glows); on a light ground
    it is laid on as ink of that opacity. `white` is the percentile of the
    inked pixels that maps to full brightness; `exposure` scales the rest."""
    bg = np.asarray(background, dtype=float)
    D = canvas.density()
    pos = D[D > 0]
    if pos.size == 0:
        return np.broadcast_to(bg, (canvas.H, canvas.W, 3)).copy()
    hi = np.percentile(pos, white)
    g = np.median(pos) / exposure
    v = np.clip(np.log1p(D / g) / np.log1p(hi / g), 0.0, 1.0) ** gamma
    C = canvas.colour()
    if _is_dark(bg):
        light = C * v[..., None]
        if halo > 0:
            sig = max(canvas.W, canvas.H) / 250.0
            light = light + halo * ndimage.gaussian_filter(light, (sig, sig, 0))
        out = 1.0 - (1.0 - bg) * (1.0 - np.clip(light, 0, 1))
    else:
        out = bg * (1.0 - v[..., None]) + C * v[..., None]
    return np.clip(out, 0.0, 1.0)


def composite_paint(below: np.ndarray, canvas: Canvas, thickness: float = 0.6) -> np.ndarray:
    """Lay a layer of paint over `below`: opacity 1 - exp(-ink / thickness), in the layer's mean colour."""
    alpha = 1.0 - np.exp(-canvas.density() / thickness)
    return below * (1.0 - alpha[..., None]) + canvas.colour() * alpha[..., None]


# --- the three styles ---------------------------------------------------------------
def render_attractor(system, rng, size=1600, brushes=1500, transient=400, steps=600, colour="heading",
                     pal="ember", source_rgb=None, background=DARK, exposure=0.6, white=99.7, gamma=1.15):
    """Paths of brushes that have settled onto the attractor, as light."""
    X0 = settle(system, brushes, transient, rng)
    nodes = run_brushes(system, X0, steps)
    canvas = Canvas(system, size)
    cmap = palette(pal)
    kw = {}
    if colour == "heading":
        kw["heading_pal"] = cmap
    elif colour == "source":
        u, _ = fold(nodes[..., 0], system.W)
        v, _ = fold(nodes[..., 1], system.H)
        kw["node_rgb"] = sample_rgb(source_rgb, u, v, system.W, system.H)
    elif colour == "age":
        kw["node_rgb"] = np.broadcast_to(cmap(np.linspace(0, 1, steps + 1, endpoint=False))[:, None, :],
                                         nodes.shape[:2] + (3,))
    else:
        raise ValueError(f"colour {colour!r} does not apply to the attractor style")
    draw_paths(canvas, system, nodes, **kw)
    return tone_glow(canvas, _bg(background), exposure, gamma=gamma, white=white), \
        {"brushes": brushes, "transient": transient, "steps": steps, "colour": colour}


def render_repaint(system, rng, source_rgb, size=1600, layers=(0.8, 0.5, 0.3, 0.18), coverage=(3.0, 2.0, 1.4, 1.0),
                   steps=5, pickup=0.6, bristle_gap=1.1, thickness=0.45, background=PAPER, underpaint=0.0):
    """Coarse-to-fine layers of bristled strokes that carry paint from the source along the brush map.

    layers     brush widths, as multiples of the step length L
    coverage   for each layer, (brushes x width x path length) / canvas area
    pickup     share of each step's paint taken fresh from the source under
               the brush (1: always the local colour; small: long smears)
    underpaint opacity of a blurred copy of the source laid down first
    """
    bg = _bg(background)
    canvas0 = Canvas(system, size)
    out = np.broadcast_to(bg, (canvas0.H, canvas0.W, 3)).copy()
    if underpaint > 0:
        yy, xx = (np.mgrid[0:canvas0.H, 0:canvas0.W] + 0.5)
        base = sample_rgb(source_rgb, xx / canvas0.sx, yy / canvas0.sy, system.W, system.H)
        sig = max(canvas0.W, canvas0.H) / 120.0
        out = out * (1 - underpaint) + ndimage.gaussian_filter(base, (sig, sig, 0)) * underpaint
    L = system.step_len
    counts = []
    for wf, cov in zip(layers, coverage):
        width = wf * L
        n = max(1, int(np.ceil(cov * system.W * system.H / (width * L * steps))))
        counts.append(n)
        nodes = run_brushes(system, system.sample(n, rng), steps)
        u, _ = fold(nodes[..., 0], system.W)
        v, _ = fold(nodes[..., 1], system.H)
        fresh = sample_rgb(source_rgb, u, v, system.W, system.H)
        paint = np.empty_like(fresh)
        paint[0] = fresh[0]
        for i in range(1, steps + 1):  # the brush mixes what it carries with what it passes over
            paint[i] = (1.0 - pickup) * paint[i - 1] + pickup * fresh[i]
        age = np.arange(steps + 1) / steps
        ink = np.minimum(1.0, 0.35 + 2.0 * age) * (1.0 - 0.75 * age ** 1.5)  # press down, then run dry
        m = max(1, int(round(width * canvas0.scale / bristle_gap)))  # bristles about bristle_gap px apart
        base_off = np.linspace(-width / 2, width / 2, m) if m > 1 else np.zeros(1)
        jitter = rng.uniform(-0.35, 0.35, (n, m)) * (width / max(m, 1))
        canvas = Canvas(system, size)
        draw_paths(canvas, system, nodes, node_rgb=paint, node_ink=np.broadcast_to(ink[:, None], nodes.shape[:2]),
                   offsets=base_off[None, :] + jitter, bristle_ink=rng.uniform(0.3, 1.0, (n, m)),
                   bristle_tint=1.0 + rng.normal(0, 0.05, (n, m)))
        out = composite_paint(out, canvas, thickness)
    return np.clip(out, 0.0, 1.0), {"layers": list(layers), "coverage": list(coverage), "brushes": counts,
                                    "steps": steps, "pickup": pickup}


def render_bloom(system, rng, size=1600, seeds=5, bundle=128, eps=1e-6, steps=None, lam=None, pal="aurora",
                 background=DARK, transient=500, exposure=1.0, white=98.0, after=2.5):
    """Bundles of brushes whose headings differ by eps, drawn until well after they fan apart.

    With a Lyapunov exponent lam > 0 a bundle of spread eps * bundle opens to
    about half a radian after ln(0.5 / (eps * bundle)) / lam steps; the
    brushes are drawn for `after` times that. A regular map (lam about 0)
    gets 400 steps, and its bundles stay together."""
    if steps is None:
        lam_eff = lam if lam is not None and lam > 0.005 else None
        steps = 400 if lam_eff is None else \
            int(np.clip(np.ceil(after * np.log(0.5 / (eps * bundle)) / lam_eff), 120, 1500))
    X = settle(system, seeds, transient, rng)
    j = np.arange(bundle) - (bundle - 1) / 2
    X0 = np.repeat(X, bundle, axis=0)
    X0[:, 2] += np.tile(j * eps, seeds)
    nodes = run_brushes(system, X0, steps)
    cmap = palette(pal)
    rgb = np.tile(cmap(np.arange(bundle) / bundle), (seeds, 1))
    canvas = Canvas(system, size)
    # While a bundle is tighter than a pixel its brushes draw one line `bundle` times over. Thin their
    # ink by (lines per pixel)^-0.75, so the shared trunk still glows brightest but the threads it
    # splits into stay visible. Fade in at the start and out over the last fifth.
    P = nodes[..., :2].reshape(steps + 1, seeds, bundle, 2)
    spread_px = np.sqrt(P.var(axis=2).sum(-1)) * canvas.scale               # (steps + 1, seeds)
    lines_per_px = np.maximum(1.0, bundle / np.maximum(3.5 * spread_px, 1e-9))
    t = np.arange(steps + 1)[:, None]
    fade = np.clip(t / 12.0, 0, 1) * np.clip((steps - t) / (0.2 * steps), 0, 1)
    ink = np.repeat(lines_per_px ** -0.75 * fade, bundle, axis=1)
    draw_paths(canvas, system, nodes, brush_rgb=rgb, node_ink=ink)
    opened = np.argmax(spread_px > 0.5 * system.step_len * canvas.scale, axis=0).astype(float)
    opened[~(spread_px > 0.5 * system.step_len * canvas.scale).any(axis=0)] = np.nan
    return tone_glow(canvas, _bg(background), exposure, white=white), \
        {"seeds": seeds, "bundle": bundle, "eps": eps, "steps": steps,
         "median_steps_to_open": None if np.all(np.isnan(opened)) else float(np.nanmedian(opened)),
         "bundles_opened": int(np.sum(~np.isnan(opened)))}


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
