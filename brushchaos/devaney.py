"""Numerical tests of Devaney's definition of chaos for a map f: X -> X.

Devaney (1989) calls f chaotic on a closed invariant set L when
  1. f has sensitive dependence on initial conditions on L: there is a
     delta > 0 such that every x in L has points y in L, as close to x as you
     like, whose orbits eventually get more than delta apart;
  2. f is topologically transitive on L: for any open sets U, V that meet L,
     some iterate f^n(U) meets V;
  3. the periodic points of f are dense in L.
Banks et al. (1992) showed that 2 and 3 together imply 1 when L is infinite.

Here L is each attractor that the map's orbits settle onto. Each property is
checked with a finite-time, finite-precision experiment, so a "yes" is
numerical evidence, not a proof.
"""
from __future__ import annotations

import sys
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


@dataclass
class Config:
    """Settings for the experiments. Distances are fractions of the attractor's diameter."""

    # Finding attractors
    n_initial: int = 300          # random starting states
    transient: int = 2000         # steps discarded before recording
    record: int = 4000            # steps recorded per orbit
    group_resolution: int = 16    # cells per axis when comparing where orbits end up
    group_overlap: float = 0.5    # shared-cell fraction that puts two orbits on one attractor
    max_attractors: int = 4       # analyse this many attractors with the largest basins...
    min_basin: float = 0.10       # ...plus any other attractor reached from at least this share of starts
    max_cycle_check: int = 256    # longest stable cycle recognised directly

    # (1) Sensitive dependence
    sens_queries: int = 3000      # attractor points x whose nearest neighbour y on the attractor is followed
    sens_eps: float = 0.01        # y must start within this distance of x
    sens_delta: float = 0.1       # "separated" means more than this far apart
    sens_horizon: int = 1000      # steps allowed for separating (stretched for slow attractors)...
    sens_max_horizon: int = 20000  # ...up to this many
    lyap_starts: int = 64
    lyap_steps: int = 2000

    # (2) Topological transitivity
    cell_resolution: int = 8      # cells per axis of the attractor's bounding box (the open sets U, V)
    trans_pairs: int = 200        # random (U, V) pairs tried
    trans_max_steps: int = 20000  # steps allowed for an orbit from U to reach V

    # (3) Dense periodic points
    max_period: int = 0           # 0 = choose from the Lyapunov exponent (see _max_period)
    close_return_eps: float = 0.05
    candidates_per_period: int = 150
    periodic_work: int = 3000     # candidates x period per period searched (caps work on long periods)
    period_cap: int = 120         # upper limit for the automatic max period
    newton_iters: int = 30
    newton_tol: float = 1e-9

    # Verdict thresholds
    sens_threshold: float = 0.9   # share of close pairs that must separate
    trans_threshold: float = 0.95  # share of (U, V) pairs that must connect
    dense_threshold: float = 0.9  # share of attractor cells that must contain a periodic point

    seed: int = 0

    @classmethod
    def fast(cls, **overrides) -> "Config":
        """Smaller experiments for tests and quick looks."""
        base = dict(n_initial=60, transient=500, record=2500, sens_queries=1500, sens_horizon=300,
                    sens_max_horizon=6000,
                    lyap_starts=32, lyap_steps=600, trans_pairs=100, trans_max_steps=6000,
                    candidates_per_period=80, newton_iters=25)
        base.update(overrides)
        return cls(**base)


@dataclass
class Result:
    report: dict
    attractor_points: list = field(default_factory=list)   # per analysed attractor: (N, dim) sample
    periodic_orbits: list = field(default_factory=list)    # per analysed attractor: list of (p, dim) arrays


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _log(quiet: bool, msg: str) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


class CellGrid:
    """Equal boxes covering the bounding box of some embedded points."""

    def __init__(self, E: np.ndarray, res: int):
        lo, hi = E.min(axis=0), E.max(axis=0)
        span = hi - lo
        span[~(span > 0)] = 1.0
        self.lo = lo - 1e-9 * span
        self.span = span * (1 + 2e-9)
        self.res = int(res)
        self.shape = (self.res,) * E.shape[1]
        self.n_cells = self.res ** E.shape[1]

    def ids(self, E: np.ndarray) -> np.ndarray:
        finite = np.all(np.isfinite(E), axis=1)
        Z = np.where(finite[:, None], E, self.lo)
        q = np.floor((Z - self.lo) / self.span * self.res).astype(np.int64)
        inside = finite & np.all((q >= 0) & (q < self.res), axis=1)
        out = np.ravel_multi_index(tuple(np.clip(q, 0, self.res - 1).T), self.shape)
        out[~inside] = -1
        return out


def _chunked_distance(system, A, B, chunk=100_000):
    out = np.empty(len(A))
    for i in range(0, len(A), chunk):
        out[i:i + chunk] = system.distance(A[i:i + chunk], B[i:i + chunk])
    return out


def _diameter(system, pts, rng, n=500) -> float:
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) > n:
        pts = pts[rng.choice(len(pts), n, replace=False)]
    best = 0.0
    for i in range(0, len(pts), 50):
        chunk = pts[i:i + 50]
        A = np.repeat(chunk, len(pts), axis=0)
        B = np.tile(pts, (len(chunk), 1))
        best = max(best, float(np.max(system.distance(A, B))))
    return best


def jacobian(system, X):
    """f(X) and the finite-difference Jacobian Df(X), shape (N, dim, dim)."""
    n, d = X.shape
    h = system.fd_steps()
    shifted = [system.canonical(X + h[j] * np.eye(d)[j]) for j in range(d)]
    F = system.step(np.concatenate([X] + shifted)).reshape(d + 1, n, d)
    J = np.empty((n, d, d))
    for j in range(d):
        J[:, :, j] = system.diff(F[1 + j], F[0]) / h[j]
    return F[0], J


def lyapunov(system, X, steps, scale, rng) -> np.ndarray:
    """Largest Lyapunov exponent (per step) from each start, by Benettin's two-orbit method."""
    X = np.array(X, dtype=float)
    d0 = 1e-7 * scale

    def fresh(k):
        V = rng.normal(size=(k, X.shape[1]))
        return V * (d0 / system.norm(V))[:, None]

    Y = system.canonical(X + fresh(len(X)))
    acc = np.zeros(len(X))
    alive = np.ones(len(X), dtype=bool)
    for _ in range(steps):
        X, Y = system.step(X), system.step(Y)
        alive &= np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(Y), axis=1)
        D = system.diff(Y, X)
        dist = system.norm(D)
        bad = ~(dist > 0)
        acc += np.log(np.where(bad, d0, dist) / d0)
        if bad.any():  # coincident (or escaped) pairs: restart the perturbation
            D[bad] = fresh(int(bad.sum()))
            dist[bad] = d0
        Y = system.canonical(X + D * (d0 / dist)[:, None])
    lam = acc / steps
    lam[~alive] = np.nan
    return lam


def finite_time_lyapunov(system, X, n_steps) -> np.ndarray:
    """ln(largest singular value of D f^n) / n at each start: how fast nearby starts spread."""
    n, d = X.shape
    M = np.broadcast_to(np.eye(d), (n, d, d)).copy()
    acc = np.zeros(n)
    for _ in range(n_steps):
        X, J = jacobian(system, X)
        M = J @ M
        s = np.abs(M).max(axis=(1, 2))
        s[~(s > 0)] = 1.0
        M /= s[:, None, None]
        acc += np.log(s)
    sv = np.linalg.svd(M, compute_uv=False)[:, 0]
    return (acc + np.log(np.maximum(sv, 1e-300))) / n_steps


# ---------------------------------------------------------------------------
# Finding the attractors
# ---------------------------------------------------------------------------

def _cycle_periods(system, traj, max_p, tol) -> np.ndarray:
    """Period of each orbit if it has settled onto a cycle (0 otherwise)."""
    T, m, d = traj.shape
    E = system.embed(traj.reshape(-1, d)).reshape(T, m, -1)
    per = np.zeros(m, dtype=int)
    for p in range(1, min(max_p, T // 2) + 1):
        todo = per == 0
        if not todo.any():
            break
        gap = np.linalg.norm(E[T - p:, todo] - E[T - 2 * p:T - p, todo], axis=-1).max(axis=0)
        idx = np.flatnonzero(todo)[gap < tol]
        per[idx] = p
    return per


def _group_orbits(system, traj, cfg) -> list:
    """Put orbits that end up in the same place into one group (one attractor)."""
    T, m, d = traj.shape
    E = system.embed(traj.reshape(-1, d))
    rows = np.tile(np.arange(m), T)
    # Two orbits on the same attractor only share most of their cells if each orbit visits each
    # of its cells several times, so coarsen the grid until a typical orbit does (~20 visits per cell).
    for res in range(cfg.group_resolution, 2, -1):
        grid = CellGrid(E, res)
        ids = grid.ids(E)
        ok = ids >= 0
        O = sparse.csr_matrix((np.ones(ok.sum()), (rows[ok], ids[ok])), shape=(m, grid.n_cells))
        O.sum_duplicates()
        if np.median(O.getnnz(axis=1)) <= T / 20:
            break
    O.data[:] = 1.0
    inter = (O @ O.T).toarray()
    size = np.diag(inter)
    overlap = inter / np.maximum(np.minimum(size[:, None], size[None, :]), 1.0)

    parent = np.arange(m)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(overlap >= cfg.group_overlap, k=1))):
        ri, rj = root(i), root(j)
        if ri != rj:
            parent[rj] = ri
    roots = np.array([root(i) for i in range(m)])
    groups = [np.flatnonzero(roots == r) for r in np.unique(roots)]
    return sorted(groups, key=len, reverse=True)


# ---------------------------------------------------------------------------
# The three properties
# ---------------------------------------------------------------------------

def _sensitivity(system, P, diam, lam, cfg, rng) -> dict:
    """Property 1: pairs of nearby attractor points, followed forward in time.

    The definition allows any number of steps, so each pair is iterated until
    it separates or a horizon runs out. The horizon is the configured one,
    stretched to 20 times the expected separation time ln(delta/eps)/lambda
    for slowly separating attractors, up to sens_max_horizon."""
    T, m, d = P.shape
    H = cfg.sens_horizon
    if lam is not None and lam > 1e-4:
        H = max(H, int(np.ceil(20.0 * np.log(cfg.sens_delta / cfg.sens_eps) / lam)))
    H = int(min(H, cfg.sens_max_horizon))
    base = P.reshape(-1, d)  # flat index = t * m + k
    E = system.embed(base)
    tree = cKDTree(E)
    nq = min(cfg.sens_queries, len(base))
    q = rng.choice(len(base), nq, replace=False)
    k = min(6, len(base))
    dist, nb = tree.query(E[q], k=k)
    tq, kq = np.divmod(q, m)
    chosen = np.full(nq, -1)
    for col in range(1, k):
        j = nb[:, col]
        valid = j < len(base)
        tj, kj = np.divmod(np.where(valid, j, 0), m)
        ok = (valid & (chosen < 0) & (dist[:, col] > 1e-12 * diam)
              & ~((kj == kq) & (np.abs(tj - tq) < 3)))
        chosen[ok] = j[ok]
    keep = chosen >= 0
    q, chosen = q[keep], chosen[keep]
    d_init = _chunked_distance(system, base[q], base[chosen])
    close = d_init <= cfg.sens_eps * diam
    q, chosen, d_init = q[close], chosen[close], d_init[close]
    if len(q) < 20:
        return {"verdict": None, "pairs": int(len(q)),
                "note": "too few pairs of attractor points start close together to test"}

    delta = cfg.sens_delta * diam
    X, Y = base[q], base[chosen]
    n = len(q)
    K = min(300, H)  # steps kept for the average divergence curve
    logs = np.zeros((K + 1, n))
    first = np.full(n, -1)
    live = np.arange(n)  # pairs still being iterated
    for h in range(1, H + 1):
        X, Y = system.step(X), system.step(Y)
        dist = system.distance(X, Y)
        if h <= K:
            logs[h] = np.log(np.maximum(dist, 1e-300) / d_init)
        new = (first[live] < 0) & (dist > delta)
        first[live[new]] = h
        if h >= K:  # past the curve, keep iterating only the pairs that have not separated
            keep = first[live] < 0
            if not keep.any():
                break
            live, X, Y = live[keep], X[keep], Y[keep]
    separated = first > 0
    frac = float(separated.mean())
    return {
        "verdict": bool(frac >= cfg.sens_threshold),
        "fraction_separated": frac,
        "pairs": int(n),
        "median_initial_separation": float(np.median(d_init) / diam),
        "delta": cfg.sens_delta,
        "horizon_steps": H,
        "median_steps_to_separate": float(np.median(first[separated])) if separated.any() else None,
        "divergence_curve": logs.mean(axis=1).tolist(),
    }


def _cells(system, P, cfg):
    flat = P.reshape(-1, P.shape[-1])
    E = system.embed(flat)
    grid = CellGrid(E, cfg.cell_resolution)
    ids = grid.ids(E)
    cells, counts = np.unique(ids[ids >= 0], return_counts=True)
    mu = counts / counts.sum()
    # Cells too rarely visited to be reached reliably within the step budget are left out.
    mu_min = max(3.0 / len(ids), 10.0 / cfg.trans_max_steps)
    return grid, ids, cells[mu >= mu_min], mu_min


def _transitivity(system, P, diam, grid, ids, robust, mu_min, cfg, rng) -> dict:
    """Property 2: from a random cell U of the attractor, does an orbit reach a random cell V?"""
    flat = P.reshape(-1, P.shape[-1])
    if len(robust) < 2:
        return {"verdict": True, "cells": int(len(robust)),
                "note": "the attractor fits in one cell at this resolution"}
    M = cfg.trans_pairs
    U = rng.choice(robust, M)
    V = rng.choice(robust, M)
    while (same := U == V).any():
        V[same] = rng.choice(robust, int(same.sum()))
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    lo = np.searchsorted(sorted_ids, U, "left")
    hi = np.searchsorted(sorted_ids, U, "right")
    X = flat[order[lo + (rng.random(M) * (hi - lo)).astype(int)]]
    noise = rng.normal(size=X.shape)
    X = system.canonical(X + noise * (1e-6 * diam / system.norm(noise))[:, None])

    hit = np.zeros(M, dtype=bool)
    when = np.full(M, -1)
    for t in range(1, cfg.trans_max_steps + 1):
        X = system.step(X)
        new = ~hit & (grid.ids(system.embed(X)) == V)
        when[new] = t
        hit |= new
        if hit.all():
            break
    frac = float(hit.mean())
    return {
        "verdict": bool(frac >= cfg.trans_threshold),
        "fraction_reached": frac,
        "pairs": int(M),
        "cells": int(len(robust)),
        "min_cell_share": float(mu_min),
        "median_steps_to_reach": float(np.median(when[hit])) if hit.any() else None,
        "max_steps": int(cfg.trans_max_steps),
    }


def _newton_periodic(system, X0, tol, iters, max_step):
    """Refine near-closed orbit segments into periodic orbits by multiple-shooting Newton.

    X0 has shape (c, n, d): c candidate orbits of n points each. The unknowns
    are all n points; the equations are R_i = f(x_i) - g_i(x_{i+1}) = 0
    (indices mod n), where g_i picks the copy of x_{i+1} nearest f(x_i).
    Linearised: Df_i dx_i - G_i dx_{i+1} = -R_i. Writing dx_i = P_i dx_0 + q_i
    turns the cyclic block system into one d x d solve, (P_n - I) dx_0 = -q_n,
    so each Newton step costs O(n d^3) instead of O((n d)^3). P_n is the
    orbit's monodromy matrix. Rounding in the recursion grows like
    exp(lambda * n), which is harmless while lambda * n stays below about 30."""
    c, n, d = X0.shape
    X = X0.copy()
    h = system.fd_steps()
    status = np.zeros(c, dtype=int)  # 0 working, 1 converged, -1 failed
    mono = np.full((c, d, d), np.nan)
    eye = np.eye(d)
    for it in range(iters + 1):
        act = np.flatnonzero(status == 0)
        if len(act) == 0:
            break
        Xa = X[act]
        ca = len(act)
        flat = Xa.reshape(-1, d)
        stack = [flat] + [system.canonical(flat + h[j] * eye[j]) for j in range(d)]
        F = system.step(np.concatenate(stack)).reshape(d + 1, ca * n, d)
        Df = np.empty((ca * n, d, d))
        for j in range(d):
            Df[:, :, j] = system.diff(F[1 + j], F[0]) / h[j]
        R, S = system.diff_with_image(F[0], np.roll(Xa, -1, axis=1).reshape(-1, d))
        res = system.norm(R).reshape(ca, n).max(axis=1)
        bad = ~np.isfinite(res) | ~np.isfinite(Df).reshape(ca, -1).all(axis=1)
        Df = np.where(np.isfinite(Df), Df, 0.0).reshape(ca, n, d, d)
        R = np.where(np.isfinite(R), R, 0.0).reshape(ca, n, d)
        S = S.reshape(ca, n, d)

        # Forward recursion: dx_{i+1} = G_i (Df_i dx_i + R_i)  (G_i is diagonal +-1, its own inverse)
        P = np.empty((ca, n + 1, d, d))
        q = np.empty((ca, n + 1, d))
        P[:, 0], q[:, 0] = eye, 0.0
        for s in range(n):
            P[:, s + 1] = S[:, s, :, None] * (Df[:, s] @ P[:, s])
            q[:, s + 1] = S[:, s] * (np.einsum("cij,cj->ci", Df[:, s], q[:, s]) + R[:, s])
        conv = ~bad & (res < tol)
        mono[act[conv]] = P[conv, n]
        status[act[conv]] = 1
        status[act[bad]] = -1
        work = np.flatnonzero(~conv & ~bad)
        if it == iters or len(work) == 0:
            status[act[work]] = -1
            break

        A = P[work, n] - eye
        b = -q[work, n]
        try:
            dx0 = np.linalg.solve(A, b[..., None])[..., 0]
        except np.linalg.LinAlgError:
            dx0 = (np.linalg.pinv(A) @ b[..., None])[..., 0]
        delta = np.einsum("csij,cj->csi", P[work, :n], dx0) + q[work, :n]
        ok = np.all(np.isfinite(delta), axis=(1, 2))
        status[act[work[~ok]]] = -1
        work, delta = work[ok], delta[ok]
        step = system.norm(delta).max(axis=1)
        scale = np.minimum(1.0, max_step / np.maximum(step, 1e-300))
        moved = (Xa[work] + delta * scale[:, None, None]).reshape(-1, d)
        X[act[work]] = system.canonical(moved).reshape(len(work), n, d)
    return X, status == 1, mono


def _periodic_points(system, P, diam, grid, robust, max_period, cfg, rng):
    """Property 3: find periodic orbits on the attractor and see how much of it they cover."""
    T, m, d = P.shape
    flat = P.reshape(-1, d)
    sub = flat[rng.choice(len(flat), min(20000, len(flat)), replace=False)]
    Es = system.embed(sub)
    att_tree = cKDTree(Es)
    spacing = att_tree.query(Es, k=2)[0][:, 1]
    near_tol = max(2.0 * float(np.quantile(spacing, 0.95)), 1e-6 * diam)
    tol = cfg.newton_tol * max(diam, 1e-300)
    same_tol = max(1e-6 * diam, 1e3 * tol)

    E = system.embed(flat).reshape(T, m, -1)
    cell_of = grid.ids(E.reshape(T * m, -1)).reshape(T, m)
    orbits = []
    store = np.empty((0, d))
    tried = 0
    covered = np.zeros(len(robust), dtype=bool)
    done = {}  # period -> flat indices (t * m + k) of orbit stretches already refined
    searched = 0
    # Pass 1 spreads the budget over all periods. If that leaves too many cells without a periodic
    # point, pass 2 spends four times the budget, only on unused stretches through those cells.
    for mult, targeted_only in ((1, False), (4, True)):
        if targeted_only and (not len(robust) or covered.mean() >= cfg.dense_threshold):
            break
        for n in range(1, min(max_period, T - 1) + 1):
            if len(robust) and covered.all():
                break  # every cell of the attractor already holds a periodic point
            searched = max(searched, n)
            gap = np.linalg.norm(E[n:] - E[:-n], axis=-1)  # (T - n, m): how nearly the orbit closes after n steps
            lm = gap < cfg.close_return_eps * diam
            lm[1:] &= gap[1:] <= gap[:-1]
            lm[:-1] &= gap[:-1] <= gap[1:]
            tt, kk = np.nonzero(lm)
            seen = done.setdefault(n, set())
            if seen and len(tt):
                fresh = ~np.isin(tt * m + kk, np.fromiter(seen, dtype=np.int64, count=len(seen)))
                tt, kk = tt[fresh], kk[fresh]
            if len(tt) == 0:
                continue
            budget = mult * max(20, min(cfg.candidates_per_period, cfg.periodic_work // n))  # long orbits cost more
            # Stretches of orbit through cells with no periodic point yet go first.
            touches = np.isin(cell_of[tt[:, None] + np.arange(n), kk[:, None]], robust[~covered]).any(axis=1)
            sel = rng.permutation(np.flatnonzero(touches))[:budget]
            if not targeted_only:
                sel = np.concatenate([sel, rng.permutation(np.flatnonzero(~touches))[:budget - len(sel)]])
            if len(sel) == 0:
                continue
            tt, kk = tt[sel], kk[sel]
            seen.update((tt * m + kk).tolist())
            X0 = P[tt[:, None] + np.arange(n), kk[:, None]]
            tried += len(tt)
            Xc, ok, mono = _newton_periodic(system, X0, tol, cfg.newton_iters, 0.05 * diam)
            for i in np.flatnonzero(ok):
                pts = Xc[i]
                p = n
                for q in range(1, n):
                    if n % q == 0 and system.distance(pts[q:q + 1], pts[:1])[0] < same_tol:
                        p = q
                        break
                pts = pts[:p]
                if att_tree.query(system.embed(pts))[0].max() > near_tol:
                    continue  # a periodic orbit of f, but not one lying on this attractor
                if len(store) and system.distance(np.broadcast_to(pts[0], store.shape), store).min() < same_tol:
                    continue  # already found
                mu = float(np.max(np.abs(np.linalg.eigvals(mono[i]))))
                orbits.append({"period": p, "points": pts,
                               "lyapunov_per_step": float(np.log(mu) / n) if mu > 0 else float("-inf")})
                store = np.vstack([store, pts])
                covered |= np.isin(robust, grid.ids(system.embed(pts)))

    by_period = {}
    for o in orbits:
        by_period[o["period"]] = by_period.get(o["period"], 0) + 1
    out = {
        "max_period_searched": int(searched),
        "candidates_tried": int(tried),
        "orbits_found": len(orbits),
        "orbits_by_period": {str(k): v for k, v in sorted(by_period.items())},
        "unstable_orbits": int(sum(o["lyapunov_per_step"] > 1e-6 for o in orbits)),
        "cells": int(len(robust)),
    }
    if orbits and len(robust):
        allp = np.vstack([o["points"] for o in orbits])
        per = np.concatenate([[o["period"]] * len(o["points"]) for o in orbits])
        pid = grid.ids(system.embed(allp))
        coverage = float(np.isin(robust, pid).mean())
        out["coverage_by_max_period"] = [float(np.isin(robust, pid[per <= k]).mean())
                                         for k in range(1, searched + 1)]
        images = np.vstack([system.embed(c) for c in system.copies(allp)])
        gaps = cKDTree(images).query(Es)[0]
        out["distance_to_nearest_periodic_point_p90"] = float(np.quantile(gaps, 0.9) / diam)
    else:
        coverage = 0.0
        out["coverage_by_max_period"] = [0.0] * searched
        out["distance_to_nearest_periodic_point_p90"] = None
    out["cell_coverage"] = coverage
    out["verdict"] = bool(coverage >= cfg.dense_threshold)
    curve = out["coverage_by_max_period"]
    q = max(1, searched // 4)
    if (not out["verdict"] and searched == max_period and len(curve) > q
            and curve[-1] - curve[-1 - q] >= 0.02):
        out["verdict"] = None  # the search stopped while coverage was still climbing: not a "no"
        out["note"] = (f"coverage still rising when the search stopped at period {searched} "
                       f"(+{curve[-1] - curve[-1 - q]:.0%} over the last {q} periods); "
                       f"raise Config.period_cap / periodic_work to settle it")
    return out, [o["points"] for o in orbits]


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------

def _max_period(cfg, lam):
    """Longest period to search. The number of periodic orbits grows roughly like exp(h n) with
    entropy h <= lambda, so slowly separating attractors need long periods before orbits are plentiful.
    The cap keeps lambda * n near 25, where the Newton recursion is still accurate."""
    if cfg.max_period:
        return int(cfg.max_period)
    if lam is None or not lam > 0.01:
        return 24
    return int(np.clip(np.ceil(25.0 / lam), 12, cfg.period_cap))


def _analyse_attractor(system, P, periods, scale, cfg, rng, quiet):
    T, m, d = P.shape
    flat = P.reshape(-1, d)
    diam = _diameter(system, flat, rng)
    info = {"orbits": int(m), "diameter": diam}

    starts = flat[rng.choice(len(flat), min(cfg.lyap_starts, len(flat)), replace=False)]
    lam = lyapunov(system, starts, cfg.lyap_steps, max(diam, 1e-6 * scale, 1e-12), rng)
    lam = lam[np.isfinite(lam)]
    info["lyapunov"] = {"mean": float(np.mean(lam)) if len(lam) else None,
                        "std": float(np.std(lam)) if len(lam) else None,
                        "steps": int(cfg.lyap_steps), "starts": int(len(lam))}

    cyc = np.unique(periods)
    if len(cyc) == 1 and cyc[0] > 0:
        p = int(cyc[0])
        info["type"] = f"stable cycle of period {p}"
        reason = "a finite set of points: nearby orbits converge onto it instead of separating"
        info["sensitivity"] = {"verdict": False, "note": reason}
        info["transitivity"] = {"verdict": True, "note": "the cycle's points are visited in turn"}
        info["periodic_points"] = {"verdict": True, "note": "every point of the attractor is periodic",
                                   "orbits_found": 1, "orbits_by_period": {str(p): 1}}
        info["chaotic"] = False
        return info, P[-1], [P[-p:, 0]]

    info["type"] = "aperiodic"
    _log(quiet, "      (1) sensitive dependence")
    info["sensitivity"] = _sensitivity(system, P, diam, info["lyapunov"]["mean"], cfg, rng)
    _log(quiet, "      (2) topological transitivity")
    grid, ids, robust, mu_min = _cells(system, P, cfg)
    info["transitivity"] = _transitivity(system, P, diam, grid, ids, robust, mu_min, cfg, rng)
    _log(quiet, "      (3) dense periodic points")
    info["periodic_points"], orbits = _periodic_points(system, P, diam, grid, robust,
                                                       _max_period(cfg, info["lyapunov"]["mean"]), cfg, rng)

    verdicts = [info[k]["verdict"] for k in ("sensitivity", "transitivity", "periodic_points")]
    if all(v is True for v in verdicts):
        info["chaotic"] = True
    elif False not in verdicts:  # nothing failed, but at least one test could not decide
        info["chaotic"] = None
        info["note"] = "; ".join(info[k]["note"] for k in ("sensitivity", "transitivity", "periodic_points")
                                 if info[k]["verdict"] is None and info[k].get("note"))
    elif verdicts[1] is True and verdicts[2] is True:
        # Banks et al. (1992): on an infinite set, transitivity + dense periodic points imply
        # sensitivity. So the tests disagree, and the honest verdict is "unclear".
        info["chaotic"] = None
        info["note"] = ("transitive with dense periodic points but sensitivity not confirmed; on an infinite "
                        "set the first two imply the third (Banks et al. 1992), so the tests disagree: "
                        "weak or intermittent chaos, or too coarse a resolution")
    else:
        info["chaotic"] = False
    sample = flat[rng.choice(len(flat), min(20000, len(flat)), replace=False)]
    return info, sample, orbits


def analyse(system, cfg: Config | None = None, quiet: bool = False) -> Result:
    """Find the attractors of `system` and test each against Devaney's three properties."""
    cfg = cfg or Config()
    rng = np.random.default_rng(cfg.seed)
    t0 = time.time()
    d = system.dim

    _log(quiet, f"[1/2] following {cfg.n_initial} random starts for {cfg.transient} + {cfg.record} steps")
    X = system.canonical(system.sample(cfg.n_initial, rng))
    for _ in range(cfg.transient):
        X = system.step(X)
    traj = np.empty((cfg.record, len(X), d))
    for t in range(cfg.record):
        traj[t] = X
        X = system.step(X)
    alive = np.all(np.isfinite(traj), axis=(0, 2))
    traj = traj[:, alive]
    report = {"system": system.describe(), "config": asdict(cfg),
              "starts": int(cfg.n_initial), "escaped": int((~alive).sum())}
    if traj.shape[1] == 0:
        report["attractors"] = []
        report["error"] = "every orbit escaped"
        return Result(report)

    scale = _diameter(system, traj.reshape(-1, d), rng)
    periods = _cycle_periods(system, traj, cfg.max_cycle_check, 1e-8 * max(scale, 1e-12))
    groups = _group_orbits(system, traj, cfg)
    report["attractors_found"] = len(groups)

    attractors, points, periodic = [], [], []
    _log(quiet, f"[2/2] {len(groups)} attractor(s); testing the largest")
    for gi, members in enumerate(groups):
        basin = len(members) / cfg.n_initial
        entry = {"id": gi + 1, "basin": basin}
        if gi < cfg.max_attractors or basin >= cfg.min_basin:
            _log(quiet, f"   attractor {gi + 1}: reached from {basin:.0%} of starts")
            info, sample, orbits = _analyse_attractor(system, traj[:, members], periods[members],
                                                      scale, cfg, rng, quiet)
            entry.update(info)
            entry["analysed"] = True
            points.append(sample)
            periodic.append(orbits)
        else:
            entry["analysed"] = False
        attractors.append(entry)

    analysed = [a for a in attractors if a["analysed"]]
    chaotic = [a for a in analysed if a["chaotic"] is True]
    unclear = [a for a in analysed if a["chaotic"] is None]
    report["attractors"] = attractors
    report["basin_share_analysed"] = float(sum(a["basin"] for a in analysed))
    report["chaotic"] = bool(chaotic)
    report["chaotic_basin_share"] = float(sum(a["basin"] for a in chaotic))
    report["unclear_basin_share"] = float(sum(a["basin"] for a in unclear))
    report["seconds"] = round(time.time() - t0, 1)
    return Result(_jsonable(report), points, periodic)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return x if np.isfinite(x) else None
    return obj


def _yes_no(v):
    return {True: "yes", False: "no", None: "unclear"}[v]


def format_summary(report: dict) -> str:
    """A plain-text table of the verdicts."""
    lines = [f"System: {report['system'].get('name', '?')}"]
    for k, v in report["system"].items():
        if k != "name":
            lines.append(f"  {k}: {v}")
    lines.append(f"Starts: {report['starts']} random states, {report['escaped']} escaped; "
                 f"{report.get('attractors_found', 0)} attractor(s) found")
    lines.append("")
    head = f"{'#':>2}  {'basin':>5}  {'type':<26} {'λ/step':>7}  {'(1) sensitive':<16} {'(2) transitive':<16} {'(3) periodic dense':<20} chaotic"
    lines += [head, "-" * len(head)]
    for a in report.get("attractors", []):
        if not a.get("analysed"):
            continue
        lam = a["lyapunov"]["mean"]
        s, t, p = a["sensitivity"], a["transitivity"], a["periodic_points"]
        s_txt = _yes_no(s["verdict"]) + (f" ({s['fraction_separated']:.0%})" if "fraction_separated" in s else "")
        t_txt = _yes_no(t["verdict"]) + (f" ({t['fraction_reached']:.0%})" if "fraction_reached" in t else "")
        p_txt = _yes_no(p["verdict"]) + (f" ({p['cell_coverage']:.0%} cells)" if "cell_coverage" in p else "")
        lam_txt = f"{lam:+.3f}" if lam is not None else "  n/a"
        lines.append(f"{a['id']:>2}  {a['basin']:>5.0%}  {a['type']:<26} {lam_txt:>7}  {s_txt:<16} "
                     f"{t_txt:<16} {p_txt:<20} {_CHAOTIC_TXT[a['chaotic']]}")
        if a.get("note"):
            lines.append(f"    note: {a['note']}")
    skipped = [a for a in report.get("attractors", []) if not a.get("analysed")]
    if skipped:
        lines.append(f"    (+{len(skipped)} smaller attractor(s) not analysed, "
                     f"{sum(a['basin'] for a in skipped):.0%} of starts)")
    lines.append("")
    if report.get("chaotic"):
        lines.append(f"Verdict: Devaney-chaotic attractor(s) found, reached from "
                     f"{report['chaotic_basin_share']:.0%} of random starts.")
    else:
        lines.append(f"Verdict: no Devaney-chaotic attractor among those analysed "
                     f"({report.get('basin_share_analysed', 0):.0%} of starts).")
    if report.get("unclear_basin_share"):
        lines.append(f"Unclear: the tests disagree on attractors reached from "
                     f"{report['unclear_basin_share']:.0%} of starts (see notes).")
    return "\n".join(lines)


_CHAOTIC_TXT = {True: "YES", False: "no", None: "unclear"}
