"""Checks of the brushstroke model and of the analysis on synthetic paintings."""
import numpy as np
import pytest

from brushchaos import devaney, painting


def stripes(H=64, W=80, period=9.0):
    v = np.arange(H)[:, None] + 0.5 + 0 * np.arange(W)[None, :]
    return 0.5 + 0.5 * np.sin(2 * np.pi * v / period)


def swirls(H=128, W=160, seed=3):
    """A texture painted along the streamlines of a few random vortices."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W] + 0.5
    psi = np.zeros((H, W))
    for _ in range(7):
        cx, cy, s, g = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(12, 30), rng.choice([-1, 1])
        psi += g * s * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    return 0.5 + 0.5 * np.sin(psi * 1.3)


def test_stripes_give_horizontal_strokes():
    s = painting.BrushStrokeSystem(stripes())
    theta, c = s.orientation(np.array([10.0, 40.0, 70.0]), np.array([10.0, 30.0, 50.0]))
    assert np.allclose(np.sin(theta), 0, atol=1e-6)
    assert np.all(c > 0.95)


def test_canvas_edges_act_as_mirrors():
    rng = np.random.default_rng(0)
    s = painting.BrushStrokeSystem(rng.random((40, 56, 3)))
    X = s.sample(500, rng)
    u, v, phi = X.T
    mirrored = [np.column_stack([-u, v, np.pi - phi]), np.column_stack([2 * s.W - u, v, np.pi - phi]),
                np.column_stack([u, -v, -phi]), np.column_stack([u, 2 * s.H - v, -phi])]
    base = s.step(X)
    for M in mirrored:
        # the same physical state, written as its mirror image: same next state, and distance zero
        assert s.distance(s.canonical(M), X).max() < 1e-9
        assert s.distance(s.canonical(s.step_cover(M)), base).max() < 1e-9


def test_canonical_is_idempotent_and_on_canvas():
    rng = np.random.default_rng(1)
    s = painting.BrushStrokeSystem(rng.random((30, 50)))
    X = rng.normal(scale=300, size=(1000, 3))
    C = s.canonical(X)
    assert np.allclose(s.canonical(C), C)
    assert (C[:, 0] >= 0).all() and (C[:, 0] <= s.W).all() and (C[:, 1] >= 0).all() and (C[:, 1] <= s.H).all()


def test_straight_stripes_are_not_chaotic():
    s = painting.BrushStrokeSystem(stripes(), step=7.3)
    report = devaney.analyse(s, devaney.Config.fast(), quiet=True).report
    assert not report["chaotic"]
    for a in report["attractors"]:
        if a["analysed"]:
            assert abs(a["lyapunov"]["mean"]) < 0.02


@pytest.fixture(scope="module")
def swirl_result():
    s = painting.BrushStrokeSystem(swirls())
    return s, devaney.analyse(s, devaney.Config.fast(), quiet=True)


def test_swirls_are_chaotic(swirl_result):
    _, result = swirl_result
    a = result.report["attractors"][0]
    assert a["chaotic"]
    assert a["lyapunov"]["mean"] > 0.05


def test_periodic_orbits_really_close(swirl_result):
    """Every reported periodic orbit must map onto itself: f(x_i) = x_{i+1}, f(x_last) = x_0."""
    s, result = swirl_result
    orbits = result.periodic_orbits[0]
    assert len(orbits) > 10
    for orb in orbits:
        nxt = np.roll(orb, -1, axis=0)
        assert s.distance(s.step(orb), nxt).max() < 1e-5
