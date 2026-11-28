"""The settings grid runs in parallel, labels verdicts, and pairs settings across paintings."""
import numpy as np
from PIL import Image

from brushchaos import devaney, grid
from test_painting import stripes, swirls


def _save(arr, path):
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)
    return str(path)


def test_grid_separates_stripes_from_swirls(tmp_path):
    a = _save(stripes(H=64, W=80), tmp_path / "stripes.png")
    b = _save(swirls(), tmp_path / "swirls.png")
    records = grid.run_grid([a, b], factors=(1.0, 1.5), floors=(0.01,), kappas=(1.0,),
                            config=devaney.Config.fast(), workers=2)
    assert len(records) == 4
    cats = {(r["painting"], r["factor"]): r["category"] for r in records}
    assert cats[("swirls.png", 1.0)] == "chaotic"
    assert all(cats[("stripes.png", f)] != "chaotic" for f in (1.0, 1.5))

    summary = grid.summarize(records)
    comp = summary["comparisons"][0]
    assert comp["settings"] == 2
    assert comp["b_higher_lyapunov"] == 2  # the swirls separate faster at both settings
    grid.grid_figure(records, summary, [a, b], tmp_path / "grid.png")
    assert (tmp_path / "grid.png").stat().st_size > 10_000
