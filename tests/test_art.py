"""The art generator: colours, rasterising, the three styles, and the command line."""
import json

import numpy as np
import pytest

import generate
from brushchaos import art, painting
from test_painting import stripes, swirls


def test_palette_is_cyclic():
    cmap = art.palette(["#000000", "#ffffff"])
    assert np.allclose(cmap(0.0), 0) and np.allclose(cmap(0.5), 1) and np.allclose(cmap(1.0), 0)
    assert np.allclose(cmap(0.25), 0.5)


@pytest.mark.parametrize("kind", art.FIELDS)
def test_synthetic_fields(kind):
    f = art.synthetic_field(kind, 64, 48, seed=1)
    assert f.shape == (48, 64) and f.min() == 0 and np.isclose(f.max(), 1)
    assert np.array_equal(f, art.synthetic_field(kind, 64, 48, seed=1))
    assert not np.array_equal(f, art.synthetic_field(kind, 64, 48, seed=2))


def test_splat_keeps_all_ink():
    s = painting.BrushStrokeSystem(stripes())
    c = art.Canvas(s, 200)
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, c.W, 5000), rng.uniform(0, c.H, 5000)
    w = rng.uniform(0, 2, 5000)
    c.splat(x, y, w, rng.random((5000, 3)))
    assert np.isclose(c.ink.sum(), w.sum())


def test_a_straight_brush_lays_ink_equal_to_its_length():
    # On horizontal stripes a horizontal brush goes straight, crossing the canvas and reflecting off its
    # edges; the folded path stays on the canvas, so all of its length becomes ink.
    s = painting.BrushStrokeSystem(stripes(), step=5.0)
    nodes = art.run_brushes(s, np.array([[10.0, 20.0, 0.0]]), 60)
    assert np.allclose(nodes[:, 0, 1], 20.0) and np.allclose(np.diff(nodes[:, 0, 0]), 5.0)
    c = art.Canvas(s, 300)
    art.draw_paths(c, s, nodes, brush_rgb=np.ones((1, 3)))
    assert np.isclose(c.ink.sum(), 60 * 5.0 * c.scale, rtol=1e-3)


@pytest.mark.parametrize("style", art.STYLES)
def test_each_style_renders(style):
    s = painting.BrushStrokeSystem(swirls(), name="swirls")
    rng = np.random.default_rng(0)
    rgb = np.dstack([swirls()] * 3)
    if style == "attractor":
        img, _ = art.render_attractor(s, rng, size=160, brushes=200, transient=100, steps=100)
    elif style == "repaint":
        img, _ = art.render_repaint(s, rng, rgb, size=160)
    else:
        img, _ = art.render_bloom(s, rng, size=160, seeds=3, bundle=16, steps=120)
    assert img.shape == (128, 160, 3) and np.isfinite(img).all()
    assert img.min() >= 0 and img.max() <= 1 and img.std() > 0.02


def test_bundles_open_only_where_the_map_is_chaotic():
    rng = np.random.default_rng(0)
    _, chaotic = art.render_bloom(painting.BrushStrokeSystem(swirls()), rng, size=120, seeds=4, bundle=16,
                                  steps=300)
    _, regular = art.render_bloom(painting.BrushStrokeSystem(stripes(), step=7.3), rng, size=120, seeds=4,
                                  bundle=16, steps=300)
    assert chaotic["bundles_opened"] >= 3
    assert regular["bundles_opened"] == 0


def test_command_line(tmp_path):
    out = tmp_path / "art"
    assert generate.main(["--field", "waves", "--size", "160", "--brushes", "60", "--steps", "40",
                          "--kappa", "0.5", "1.5", "--out", str(out)]) == 0
    sidecars = sorted(out.glob("*.json"))
    assert len(sidecars) == 2 and (out / "waves0_attractor_sheet.png").exists()
    rec = json.loads(sidecars[0].read_text())
    assert rec["style"] == "attractor" and "median" in rec["lyapunov"]
    assert (out / rec["image"].split("/")[-1]).exists()
