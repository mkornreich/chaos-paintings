"""Turn a painting into a dynamical system that follows its brushstrokes.

1. Brushstrokes -> line field. The gradient structure tensor
   J = G_rho * (grad I  grad I^T), summed over the colour channels, gives at
   each pixel the stroke orientation theta (perpendicular to the dominant
   colour gradient) and a coherence c in [0, 1) (how clearly oriented the
   strokes are there). It is stored as the doubled-angle field
   (a, b) = -c (cos 2 theta, sin 2 theta), which is smooth even where
   theta is undefined.

2. Line field -> map. A stroke orientation has no arrow, and following a 2D
   field's streamlines can never be chaotic (Poincare-Bendixson). So the
   state is a brush: position (u, v) in pixels (u right, v down) plus a
   heading phi. Each step the heading turns toward the nearer of the two
   directions along the local stroke, then the brush moves one stroke
   length L:

       phi' = phi + (kappa / 2) (a sin 2 phi - b cos 2 phi)
            = phi + (kappa c / 2) sin 2 (theta - phi)
       (u', v') = (u, v) + L (cos phi', sin phi')

   kappa in (0, 2) is how strongly one stroke re-aims the brush (1 = fully,
   to first order). The canvas edges are mirrors: the field is computed on
   the image tiled with its reflections, which keeps it smooth, and states
   are folded back onto the canvas.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .devaney import finite_time_lyapunov
from .systems import TWO_PI, MapSystem


def load_image(path, work_size: int = 256) -> np.ndarray:
    """RGB image as floats in [0, 1], shrunk so its longer side is at most work_size pixels."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = work_size / max(w, h)
        if s < 1:
            im = im.resize((max(8, round(w * s)), max(8, round(h * s))), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=float) / 255.0


def mirror_tile(img: np.ndarray) -> np.ndarray:
    """The image and its three mirror images, as one periodic 2H x 2W tile."""
    top = np.concatenate([img, img[:, ::-1]], axis=1)
    return np.concatenate([top, top[::-1]], axis=0)


def stroke_field(img: np.ndarray, sigma: float = 1.0, rho: float = 3.0, eps_rel: float = 0.01):
    """Coherence-weighted doubled-angle field (a, b) of the structure tensor, on the mirrored tile."""
    M = mirror_tile(img if img.ndim == 3 else img[..., None])
    Jxx = Jxy = Jyy = 0.0
    for ch in range(M.shape[2]):
        gx = ndimage.gaussian_filter(M[..., ch], sigma, order=(0, 1), mode="wrap")
        gy = ndimage.gaussian_filter(M[..., ch], sigma, order=(1, 0), mode="wrap")
        Jxx, Jxy, Jyy = Jxx + gx * gx, Jxy + gx * gy, Jyy + gy * gy
    Jxx, Jxy, Jyy = (ndimage.gaussian_filter(J, rho, mode="wrap") for J in (Jxx, Jxy, Jyy))
    tr = Jxx + Jyy
    eps = eps_rel * float(tr.mean()) + 1e-12  # keeps flat, featureless areas from steering the brush
    return (Jxx - Jyy) / (tr + eps), 2.0 * Jxy / (tr + eps)


def estimate_stroke_length(a: np.ndarray, b: np.ndarray, H: int, W: int) -> float:
    """Distance at which the stroke-orientation correlation falls to 1/e.

    On a test image of randomly placed 12 px dashes this gives about 6.6 px,
    so it is roughly half a stroke length: one step of the brush map covers
    about half a stroke."""
    z = a + 1j * b
    C = np.fft.ifft2(np.abs(np.fft.fft2(z)) ** 2).real
    C /= C[0, 0]
    ny, nx = z.shape
    dy = np.minimum(np.arange(ny), ny - np.arange(ny))[:, None]
    dx = np.minimum(np.arange(nx), nx - np.arange(nx))[None, :]
    r = np.rint(np.hypot(dy, dx)).astype(int)
    rmax = int(min(H, W) // 2)
    sel = r <= rmax
    prof = np.bincount(r[sel], C[sel]) / np.maximum(np.bincount(r[sel]), 1)
    below = np.flatnonzero(prof < np.exp(-1.0))
    if len(below) == 0:
        L = float(rmax)
    else:
        i = int(below[0])  # interpolate the crossing between i - 1 and i
        L = i - 1 + (prof[i - 1] - np.exp(-1.0)) / (prof[i - 1] - prof[i])
    return float(np.clip(L, 2.0, min(H, W) / 8.0))


class BrushStrokeSystem(MapSystem):
    """A brush walking across a painting one stroke length at a time (see the module docstring)."""

    def __init__(self, image: np.ndarray, sigma: float = 1.0, rho: float = 3.0, step: float | None = None,
                 kappa: float = 1.0, eps_rel: float = 0.01, name: str = "painting"):
        img = np.asarray(image, dtype=float)
        if img.ndim == 2:
            img = img[..., None]
        self.image = np.repeat(img, 3, axis=2) if img.shape[2] == 1 else img[..., :3]
        self.H, self.W = img.shape[:2]
        self.sigma, self.rho, self.kappa, self.eps_rel = float(sigma), float(rho), float(kappa), float(eps_rel)
        self.a, self.b = stroke_field(img, sigma, rho, eps_rel)
        self._ca = ndimage.spline_filter(self.a, order=3, mode="grid-wrap")
        self._cb = ndimage.spline_filter(self.b, order=3, mode="grid-wrap")
        self.step_estimated = step is None
        self.step_len = estimate_stroke_length(self.a, self.b, self.H, self.W) if step is None else float(step)
        self.dim = 3
        self.period = np.array([np.inf, np.inf, TWO_PI])
        self.weight = np.array([1.0, 1.0, self.step_len])  # 1 radian of heading counts as one stroke length
        self.name = name

    # --- the field ----------------------------------------------------------
    def field(self, u, v):
        coords = np.vstack([np.asarray(v, float) - 0.5, np.asarray(u, float) - 0.5])
        a = ndimage.map_coordinates(self._ca, coords, order=3, mode="grid-wrap", prefilter=False)
        b = ndimage.map_coordinates(self._cb, coords, order=3, mode="grid-wrap", prefilter=False)
        return a, b

    def orientation(self, u, v):
        """Stroke orientation theta (mod pi) and coherence c at the given points."""
        a, b = self.field(u, v)
        return 0.5 * np.arctan2(-b, -a), np.hypot(a, b)

    # --- the map ------------------------------------------------------------
    def step_cover(self, X):
        """One step on the mirrored tile, before folding back onto the canvas."""
        u, v, phi = X[:, 0], X[:, 1], X[:, 2]
        a, b = self.field(u, v)
        phi = phi + 0.5 * self.kappa * (a * np.sin(2.0 * phi) - b * np.cos(2.0 * phi))
        return np.column_stack([u + self.step_len * np.cos(phi), v + self.step_len * np.sin(phi), phi])

    def step(self, X):
        return self.canonical(self.step_cover(X))

    def sample(self, n, rng):
        return np.column_stack([rng.uniform(0, self.W, n), rng.uniform(0, self.H, n), rng.uniform(0, TWO_PI, n)])

    # --- geometry: the canvas with mirror edges -----------------------------
    def canonical(self, X):
        X = np.asarray(X, dtype=float)
        W2, H2 = 2.0 * self.W, 2.0 * self.H
        u, v, phi = np.mod(X[:, 0], W2), np.mod(X[:, 1], H2), X[:, 2]
        fx, fy = u > self.W, v > self.H
        u = np.where(fx, W2 - u, u)
        v = np.where(fy, H2 - v, v)
        phi = np.where(fx, np.pi - phi, phi)  # reflection in a vertical edge
        phi = np.where(fy, -phi, phi)         # reflection in a horizontal edge
        return np.column_stack([u, v, np.mod(phi, TWO_PI)])

    def _images(self, B):
        """B and its reflections in the four edges and four corners, with each map's linear signs."""
        u, v, phi = B[:, 0], B[:, 1], B[:, 2]
        out, signs = [], []
        for uu, sx in ((u, 1.0), (-u, -1.0), (2.0 * self.W - u, -1.0)):
            for vv, sy in ((v, 1.0), (-v, -1.0), (2.0 * self.H - v, -1.0)):
                p = phi if sx > 0 else np.pi - phi
                p = p if sy > 0 else -p
                out.append(np.column_stack([uu, vv, p]))
                signs.append((sx, sy, sx * sy))
        return np.stack(out), np.array(signs)

    def diff_with_image(self, A, B):
        imgs, signs = self._images(np.asarray(B, dtype=float))
        D = np.asarray(A, dtype=float)[None] - imgs
        D[..., 2] = (D[..., 2] + np.pi) % TWO_PI - np.pi
        best = np.argmin(self.norm(D), axis=0)
        idx = np.arange(D.shape[1])
        return D[best, idx], np.broadcast_to(signs[best], D.shape[1:]).copy()

    def embed(self, X):
        L = self.step_len
        return np.column_stack([X[:, 0], X[:, 1], L * np.cos(X[:, 2]), L * np.sin(X[:, 2])])

    def copies(self, X):
        return list(self._images(np.asarray(X, dtype=float))[0])

    def fd_steps(self):
        return np.array([1e-6, 1e-6, 1e-7])

    def describe(self):
        return {
            "name": self.name,
            "working size (px)": f"{self.W} x {self.H}",
            "step L (px)": round(self.step_len, 2) if not self.step_estimated
            else f"{self.step_len:.2f} (stroke-orientation correlation length)",
            "kappa (turn strength)": self.kappa,
            "structure tensor sigma, rho (px)": f"{self.sigma:g}, {self.rho:g}",
            "contrast floor (eps_rel)": self.eps_rel,
        }


def ftle_map(system: BrushStrokeSystem, n_steps: int | None = None, cells: int = 80):
    """Finite-time Lyapunov exponent for brushes starting along the stroke at each grid point.

    Averaged over the two directions along the stroke. Positive values mark
    places where brushes that start close together end up far apart."""
    stride = max(1.0, max(system.W, system.H) / cells)
    us = np.arange(stride / 2, system.W, stride)
    vs = np.arange(stride / 2, system.H, stride)
    U, V = np.meshgrid(us, vs)
    theta, _ = system.orientation(U.ravel(), V.ravel())
    if n_steps is None:  # long enough to cross the canvas about twice
        n_steps = int(np.clip(round(2.0 * min(system.W, system.H) / system.step_len), 10, 60))
    lam = [finite_time_lyapunov(system, system.canonical(np.column_stack([U.ravel(), V.ravel(), phi0])), n_steps)
           for phi0 in (theta, theta + np.pi)]
    return us, vs, np.mean(lam, axis=0).reshape(U.shape), n_steps
