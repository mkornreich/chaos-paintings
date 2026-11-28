"""Discrete-time dynamical systems for the Devaney chaos tests.

A system is a map f: X -> X evaluated on many states at once. States are rows
of an (N, dim) float array in *canonical* coordinates (one fixed copy of X).
Each system also defines the metric on X, which the tests need to say what
"close", "far apart" and "dense" mean.

Besides the base class, this module holds textbook maps whose chaos (or lack
of it) is known. They are used to check that the tests give the right answers.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


class MapSystem:
    """Base class. Subclasses set dim, period and weight and implement step() and sample()."""

    name = "map"
    dim = 1
    period: np.ndarray  # per-coordinate period; np.inf means not periodic
    weight: np.ndarray  # per-coordinate weight in the metric

    # --- the map --------------------------------------------------------
    def step(self, X: np.ndarray) -> np.ndarray:
        """Apply f once. Takes and returns canonical states; NaN rows mean the orbit escaped."""
        raise NotImplementedError

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n random states spread over X (starting points for the attractor search)."""
        raise NotImplementedError

    # --- geometry of X ----------------------------------------------------
    def canonical(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=float)
        for i, L in enumerate(self.period):
            if np.isfinite(L):
                X[..., i] = np.mod(X[..., i], L)
        return X

    def diff_with_image(self, A: np.ndarray, B: np.ndarray):
        """Shortest displacement from B to A, and the sign pattern of the copy of B it used.

        On a quotient space a point has several copies (for example its mirror
        images); the displacement is taken to the nearest copy g(B). The second
        result holds the diagonal of g's linear part (all ones here)."""
        D = np.asarray(A, dtype=float) - np.asarray(B, dtype=float)
        for i, L in enumerate(self.period):
            if np.isfinite(L):
                D[..., i] = (D[..., i] + 0.5 * L) % L - 0.5 * L
        return D, np.ones_like(D)

    def diff(self, A, B):
        return self.diff_with_image(A, B)[0]

    def norm(self, D):
        return np.sqrt(np.sum((D * self.weight) ** 2, axis=-1))

    def distance(self, A, B):
        return self.norm(self.diff(A, B))

    def embed(self, X: np.ndarray) -> np.ndarray:
        """Euclidean embedding whose distances approximate the metric (used for k-d trees and cells)."""
        cols = []
        for i, L in enumerate(self.period):
            w = self.weight[i]
            if np.isfinite(L):
                r = w * L / TWO_PI
                ang = TWO_PI * X[:, i] / L
                cols += [r * np.cos(ang), r * np.sin(ang)]
            else:
                cols.append(w * X[:, i])
        return np.column_stack(cols)

    def copies(self, X: np.ndarray) -> list:
        """Every coordinate representative of the points X (a quotient space has several)."""
        return [X]

    def fd_steps(self) -> np.ndarray:
        """Finite-difference step per coordinate, for Jacobians."""
        return np.full(self.dim, 1e-7)

    def describe(self) -> dict:
        return {"name": self.name}


# ---------------------------------------------------------------------------
# Textbook maps with known answers
# ---------------------------------------------------------------------------

class Logistic(MapSystem):
    """x -> r x (1 - x) on [0, 1]. Chaotic on [0, 1] at r = 4; a stable 3-cycle at r = 3.83."""

    def __init__(self, r: float = 4.0):
        self.r = float(r)
        self.dim = 1
        self.period = np.array([np.inf])
        self.weight = np.ones(1)
        self.name = f"logistic map, r = {self.r:g}"

    def step(self, X):
        return self.r * X * (1.0 - X)

    def sample(self, n, rng):
        return rng.uniform(0.0, 1.0, (n, 1))


class Henon(MapSystem):
    """(x, y) -> (1 - a x^2 + y, b x). Has a chaotic (strange) attractor at a = 1.4, b = 0.3."""

    def __init__(self, a: float = 1.4, b: float = 0.3):
        self.a, self.b = float(a), float(b)
        self.dim = 2
        self.period = np.array([np.inf, np.inf])
        self.weight = np.ones(2)
        self.name = f"Henon map, a = {self.a:g}, b = {self.b:g}"

    def step(self, X):
        x, y = X[:, 0], X[:, 1]
        out = np.column_stack([1.0 - self.a * x * x + y, self.b * x])
        out[~(np.abs(out[:, 0]) < 1e3)] = np.nan  # escaped towards infinity
        return out

    def sample(self, n, rng):
        return np.column_stack([rng.uniform(-1.0, 1.0, n), rng.uniform(-0.3, 0.3, n)])


class CatMap(MapSystem):
    """Arnold's cat map (x, y) -> (2x + y, x + y) mod 1. Chaotic on the whole torus."""

    def __init__(self):
        self.dim = 2
        self.period = np.array([1.0, 1.0])
        self.weight = np.ones(2)
        self.name = "Arnold cat map"

    def step(self, X):
        x, y = X[:, 0], X[:, 1]
        return np.mod(np.column_stack([2.0 * x + y, x + y]), 1.0)

    def sample(self, n, rng):
        return rng.uniform(0.0, 1.0, (n, 2))


class TorusRotation(MapSystem):
    """An irrational rotation of the torus: transitive, but not sensitive and with no periodic points."""

    def __init__(self, alpha=(np.sqrt(2.0) - 1.0, np.sqrt(3.0) - 1.0)):
        self.alpha = np.asarray(alpha, dtype=float)
        self.dim = 2
        self.period = np.array([1.0, 1.0])
        self.weight = np.ones(2)
        self.name = "irrational torus rotation"

    def step(self, X):
        return np.mod(X + self.alpha, 1.0)

    def sample(self, n, rng):
        return rng.uniform(0.0, 1.0, (n, 2))


class TwistMap(MapSystem):
    """(x, y) -> (x + y mod 1, y): every horizontal circle is invariant, so it is not transitive."""

    def __init__(self):
        self.dim = 2
        self.period = np.array([1.0, np.inf])
        self.weight = np.ones(2)
        self.name = "integrable twist map"

    def step(self, X):
        return np.column_stack([np.mod(X[:, 0] + X[:, 1], 1.0), X[:, 1]])

    def sample(self, n, rng):
        return rng.uniform(0.0, 1.0, (n, 2))
