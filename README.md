# Chaos in brushstrokes

Tests whether the brushstrokes of a painting define a chaotic dynamical system,
using all three conditions of Devaney's mathematical definition of chaos.

The idea comes from Shai Rahamim's Yeshiva University honors thesis, *From
brushstrokes to vector fields using a mathematical definition of chaos theory
to analyze paintings* (2024, advisor Edward Belbruno). Its abstract says it
tests one of the three conditions on a painting's brushstrokes. The thesis
itself is not available online (the repository record has another thesis's
PDF attached), so this is an independent implementation that tests all three.

## Usage

Install the dependencies (Python 3.10 or later):

```bash
python3 -m pip install -r requirements.txt
```

```bash
python3 analyze.py painting.jpg            # report + figure in chaos_out/painting/
python3 analyze.py painting.jpg --sweep    # also halve and double the brush step
python3 analyze.py --known henon           # same tests on a textbook map
python3 compare.py a.jpg b.jpg             # compare paintings over a grid of model settings
python3 generate.py painting.jpg           # art from the brush map (see "Generating art")
python3 -m pytest                          # validation suite (about 20 s)
```

Options: `--work-size` (default 256 px on the long side), `--step` (brush step
in working pixels, default estimated), `--kappa` (turn strength, default 1),
`--sigma` / `--rho` (structure tensor scales), `--contrast-floor` (default
0.01; see the results below), `--fast`, `--seed`.
A painting takes about 25–50 s; with `--sweep`, about 2 minutes.
`compare.py` runs the default 60-setting grid on two paintings in about 15
minutes on 22 cores. It takes `--factors`, `--floors`, `--kappas`,
`--workers` and `--fast`.

Outputs:

- `report.json`: every number behind every verdict.
- `overview.png`, four panels:
  - A: stroke directions.
  - B: finite-time Lyapunov exponent map.
  - C: attractors and the periodic orbits found on them.
  - D: how close pairs separate.
- `sweep.json`: written with `--sweep`.

## From brushstrokes to a dynamical system

**1. Brushstrokes become a line field.** The gradient structure tensor
J = G_ρ ∗ (∇I ∇Iᵀ), summed over the RGB channels, gives each pixel a stroke
orientation θ and a coherence c in [0, 1). θ is perpendicular to the dominant
colour gradient, and c measures how clearly the strokes are oriented there.

**2. The line field becomes a map, with a heading.** The obvious model is to
treat the strokes as a 2D vector field and follow its streamlines. That model
can never be chaotic: by the Poincaré–Bendixson theorem, a 2D flow has no
chaos. Strokes also have no arrow, so there is no vector field to follow
anyway. Instead the state is a brush: position (u, v) plus a heading φ. Each
step it turns toward the nearer of the two directions along the local stroke,
then moves a fixed step L:

```
φ'      = φ + (κ c / 2) · sin 2(θ − φ)
(u', v') = (u, v) + L (cos φ', sin φ')
```

- This is a smooth map on a 3D space (canvas × heading circle), where chaos is
  possible. Devaney's definition applies to it directly.
- κ ∈ (0, 2) is how strongly one step re-aims the brush. At κ = 1 it fully
  realigns, to first order.
- The default L is the stroke-orientation correlation length. That is about
  half a stroke: it gives 6.6 px on a test image of 12 px dashes.
- The canvas edges act as mirrors. The field is computed on the image tiled
  with its reflections, which keeps it smooth at the edges.
- With κ ≤ 1 the turning rule alone just aligns the brush. As L → 0 the map
  approaches a 2D flow, which cannot be chaotic. So any chaos found comes from
  the painting's geometry combined with a finite step, not from the rule.

## Testing the three conditions

Devaney (1989) calls f chaotic on a closed invariant set Λ when all three
hold:

1. **Sensitive dependence:** some δ > 0 works for every point. Next to any
   x ∈ Λ there are points of Λ whose orbits eventually get more than δ away
   from x's.
2. **Topological transitivity:** for any open sets U, V meeting Λ, some
   iterate fⁿ(U) meets V.
3. **Dense periodic points:** periodic points are dense in Λ.

The map is dissipative, so the tool first finds where orbits settle:

- 300 random starts run 2,000 steps, then 4,000 more are recorded.
- Orbits that visit mostly the same cells are grouped as one **attractor**.
- Each attractor is Λ for the three tests below.

| Condition | What is measured | Passes if |
|---|---|---|
| 1. Sensitive | Pairs of attractor points at most 1% of the diameter apart are iterated until they separate past δ = 10% of the diameter. The time allowed is stretched for slowly separating attractors (up to 20,000 steps). The Lyapunov exponent λ is also reported (Benettin method). | ≥ 90% of pairs separate |
| 2. Transitive | Random pairs of cells (U, V) on the attractor. A grid of 8 cells per axis covers the attractor's bounding box. A point in U, nudged by 10⁻⁶ of the diameter, must reach V within 20,000 steps. | ≥ 95% of pairs connect |
| 3. Periodic dense | Near-closed stretches of orbit are refined into periodic orbits by multiple-shooting Newton (residual < 10⁻⁹ of the diameter). Only orbits lying on the attractor count. Periods are searched up to about 25/λ, at most 120, because unstable orbits only become plentiful at long periods when λ is small. | ≥ 90% of cells hold a periodic point |

How the periodic-orbit search spends its effort:

- Stretches of orbit passing through cells that still lack a periodic point
  are tried first.
- If coverage still falls short, a second pass spends 4× the budget on those
  cells only.
- If coverage is still rising when the search reaches its period cap, the
  result is **unclear**, not "no". Raise `period_cap` / `periodic_work` in
  `Config` to settle it.

Verdicts:

- An attractor is **chaotic** only if all three pass.
- Banks et al. (1992) proved that on an infinite set, 2 and 3 imply 1. So if
  2 and 3 pass while 1 fails, the tests contradict each other and the verdict
  is **unclear**. That usually means weak or intermittent chaos.
- A stable cycle is recognised directly: not chaotic, since nearby orbits
  converge onto it.

## Validation

`tests/` checks the textbook answers:

| Map | λ per step (theory) | 1 | 2 | 3 | Verdict |
|---|---|---|---|---|---|
| Logistic, r = 4 | 0.693 (ln 2) | yes | yes | yes | chaotic |
| Hénon, a = 1.4, b = 0.3 | 0.418 (≈ 0.419) | yes | yes | yes | chaotic |
| Arnold cat map | 0.961 (ln 2.618) | yes | yes | yes | chaotic |
| Logistic, r = 3.83 | −0.37 | – | – | – | stable 3-cycle, not chaotic |
| Irrational torus rotation | 0 | no | yes | no | not chaotic |
| Integrable twist map | 0 | no | no | no | not chaotic |

The painting model is checked too:

- Stripes give horizontal strokes and a non-chaotic brush.
- The mirror edges are exact (to about 10⁻¹⁴).
- Every reported periodic orbit closes: f(xᵢ) = xᵢ₊₁.

## Results on two paintings

Both images are public-domain 1280 px scans from Wikimedia Commons, analysed
at 256 px on the long side. Outputs are in `examples/starry_night_out/` and
`examples/vermeer_out/`.

### The Starry Night (Van Gogh, 1889)

| Step L | λ per step | 1. Sensitive | 2. Transitive | 3. Periodic dense | Verdict |
|---|---|---|---|---|---|
| 7.5 px (× 0.5) | +0.047 | 100% of pairs (median 157 steps) | 100% of 200 cell pairs (159 cells) | 67 orbits, periods 42–120, 99% of cells | chaotic |
| 15 px (estimated) | +0.099 | 100% (median 57 steps) | 100% of 200 pairs (390 cells) | 49 orbits, periods 36–119, 92% of cells | chaotic |
| 30 px (× 2) | +0.206 | 100% (median 24 steps) | 100% of 200 pairs (468 cells) | 139 orbits, periods 14–103, 100% of cells | chaotic |

- Every random start ends on one chaotic attractor spanning the canvas. The
  one exception is a tiny non-chaotic loop at L = 7.5 px, reached from 0.3%
  of starts.
- Brushes roam the sky most, are funnelled along the cypress's edge, and
  cross the village less often.
- Nearby brush paths separate almost everywhere except along the cypress,
  whose long vertical strokes carry brushes together (panel B of the figure).
- In this model the chaos is not confined to the famous swirls.
- The first default run reported "not chaotic" at 15 and 30 px, because the
  periodic-orbit search ran out of candidates at long periods. The aimed
  second pass described above fixed that.

### Girl with a Pearl Earring (Vermeer, c. 1665): smooth brushwork, as a control

| Step L | λ per step | 1. Sensitive | 2. Transitive | 3. Periodic dense | Verdict |
|---|---|---|---|---|---|
| 11 px (× 0.5) | +0.027 | 35% | 76% | 73% of cells, still rising | not chaotic |
| 22 px (estimated) | +0.090 ± 0.058 | 96% | **92%** | 123 orbits, 100% of cells | not chaotic |
| 45 px (× 2) | +0.241 | 100% | 100% | 131 orbits, 100% of cells | chaotic |

At the default step the Vermeer fails only transitivity, and the cause is a
**trap along the right edge**, not slow mixing:

- With 200,000 steps instead of 20,000, still only 89.7% of region pairs
  connect. Starry Night connects 100% within 20,000.
- 61% of the failed pairs start within 15 px of the right edge, against 10%
  of the pairs that connect.
- The share of brushes inside that strip keeps rising: 27% after 3,000
  steps, 78% after 30,000. The long-run attractor is a vertical channel along
  the edge; the chaotic wandering over the rest of the canvas is a long
  transient.
- The cause is the dark background, which darkens slightly toward the edge
  (brightness 0.107 → 0.091 over the last 10 columns). That faint trend gives
  a vertical stroke field, which together with the mirror edge makes a
  channel.

### The contrast floor changes the verdicts

`--contrast-floor` (`eps_rel`) sets how much gradient energy a region needs
before its strokes steer the brush.

| Contrast floor | The Starry Night | Vermeer |
|---|---|---|
| 0.01 (default) | chaotic, λ +0.099 | not chaotic (edge trap), λ +0.090 |
| 0.05 * | chaotic, λ +0.105 | |
| 0.08 | not chaotic: λ +0.054 ± 0.044, sensitive 60%, transitive 84% | |
| 0.1 | **stable cycle of period 28** catches every start (λ −0.031) | chaotic, λ +0.063 |
| 0.12, 0.15, 0.2 * | chaotic, λ +0.09 | |
| 0.3 | chaotic, λ +0.074 | chaotic, λ +0.057 |

\* quick settings (`Config.fast`).

What this means:

- The Vermeer's "not chaotic" at the default settings comes from a faint
  brightness trend at one edge, not from its smooth brushwork. Once the floor
  ignores trends that faint, its brush map is chaotic too.
- Starry Night has a narrow periodic window around 0.1, with intermittent
  behaviour just below it. Chaotic families of maps typically look like this:
  the logistic map's chaotic range has windows of stable cycles too.
- So a verdict at one setting can land in a window or a trap. That is what
  the settings grid below is for.

### Across 60 settings

`python3 compare.py` ran both paintings at every combination of:

- brush step: 0.5, 0.75, 1, 1.5, 2 × each painting's own estimated stroke
  scale
- contrast floor: 0.01, 0.03, 0.1, 0.3
- κ: 0.5, 1, 1.5

That is 120 full-strength runs, about 15 minutes on 22 worker processes.
Output: `examples/compare_starry_vermeer/` (`grid.png`, `grid.csv`,
`grid.json`).

| | chaotic | unclear | not chaotic | stable cycle | λ per step, median [IQR] |
|---|---|---|---|---|---|
| The Starry Night | 55% | 23% | 22% | 0% | +0.083 [+0.048, +0.121] |
| Vermeer | 55% | 3% | 42% | 0% | +0.077 [+0.008, +0.145] |

Overall the two are indistinguishable:

- Each is chaotic in the same share of settings.
- Compared setting by setting, λ is higher for Starry Night in 30 settings and
  for the Vermeer in 30. The median difference is 0.000, and the paired λ
  values are correlated at r = 0.93.
- So λ is set mostly by the model's settings (step relative to the stroke
  scale, κ), not by which painting it is.
- The period-28 cycle seen earlier at contrast floor 0.1 doesn't appear here,
  because the grid's steps are fixed multiples of the default-floor stroke
  scale. That shows how narrow the window is.

They differ by step size:

| Step (× own stroke scale) | | chaotic | not chaotic | unclear | median λ | λ < 0.02 |
|---|---|---|---|---|---|---|
| ≤ 0.75 | Starry Night | 38% | 42% | 21% | +0.042 | 29% |
| | Vermeer | 21% | 75% | 4% | +0.007 | 71% |
| 1 | Starry Night | 67% | 0% | 33% | +0.094 | 0% |
| | Vermeer | 50% | 42% | 8% | +0.059 | 17% |
| ≥ 1.5 | Starry Night | 67% | 12% | 21% | +0.143 | 0% |
| | Vermeer | 92% | 8% | 0% | +0.175 | 0% |

- **At short steps the Vermeer's brush map is regular.** Its λ is near 0, and
  most of its non-chaotic runs fail all three tests. Starry Night's is
  already weakly chaotic there, or unclear.
- **At long steps the order flips:** the Vermeer is chaotic in 92% of
  settings, Starry Night in 67%.
- One reading is that Starry Night's strokes curve more within a single
  stroke length, so even a short-stepping brush feels the swirls. That fits
  Kappraff's intuition about the swirls, but this grid has not tested it.
- In short: under this model, "chaotic or not" doesn't separate these two
  paintings. What separates them is how short a brush step still produces
  chaos.
- Each setting was run with one random seed, and the verdicts use the
  thresholds described above. The comparison is descriptive; it is not a
  statistical test.

## Generating art

`generate.py` draws the brush map itself. The source can be a painting or a
synthetic stroke field (`--field marble | contours | vortices | waves`), so no
input image is needed.

```bash
python3 generate.py painting.jpg                        # attractor (default style)
python3 generate.py painting.jpg --style repaint
python3 generate.py painting.jpg --style bloom
python3 generate.py --field marble --seed 7 --palette ocean
python3 generate.py --field vortices --step 2 4 8 16    # one image per setting + a contact sheet
python3 generate.py painting.jpg --certify              # also run the three-condition test
```

Three styles, each showing a different side of the chaos:

| style | what is drawn | what it shows |
|---|---|---|
| `attractor` | 1,500 brushes, after 400 steps to settle, drawn for 600 more as light on a dark ground, coloured by stroke direction | the attractor the chaos tests examine |
| `repaint` | 4 coarse-to-fine layers of short, bristled brushes that carry paint from the source along the map, taking up fresh paint each step (`--pickup`) and running dry | the painting, repainted by its own brush map (layering after Hertzmann 1998; see Related work) |
| `bloom` | 5 bundles of 128 brushes whose headings differ by 10⁻⁶ rad, each brush in its own colour, drawn for 2.5 × ln(0.5 / spread) / λ steps | sensitive dependence: each bundle travels as one stroke, then fans out |

How it works (`brushchaos/art.py`):

- Brushes run on the mirrored cover of the canvas, so a path never has to fold.
- Paths are joined with Catmull-Rom curves through the brush positions.
  Every step has the same length, so the uniform spline fits.
- Each curve is folded back onto the canvas only when it is drawn, so strokes
  reflect smoothly off the edges.
- Ink is splatted bilinearly into floating-point buffers. `attractor` and
  `bloom` are tone mapped as glowing light; `repaint` is composited as paint.

Every image gets a JSON sidecar with its settings and the brush map's
Lyapunov exponent λ (48 orbits, 1,500 steps). If λ ≤ 0.01, the map is
regular, not chaotic, and the script says so. With `--certify`, the sidecar
also records the full Devaney verdict from the fast test configuration.
Options include `--kappa`, `--step`, `--contrast-floor`, `--size` (default
1600 px), `--palette`, `--colour`, `--background`, `--brushes`, `--steps`,
`--exposure` and `--seed`. A 1600 px attractor takes about 25 s; repaint and
bloom take a few seconds.

Examples in `examples/art/`, at 1200 px:

- Starry Night: `attractor` (certified chaotic: λ = +0.102, sensitive,
  transitive, dense periodic points), `repaint` and `bloom` (all 5 bundles
  opened, after a median of 96 steps).
- Girl with a Pearl Earring: `repaint`.
- Synthetic fields: `marble2_attractor` and `waves2_bloom`.
- `vortex_series/`: one vortex field at L = 2, 4, 8 and 16 px. The first
  three have λ ≈ 0: the brushes settle onto clean, regular loops, sharpest
  at 8 px, where they are thin closed curves. At L = 16 px, λ = +0.057, and
  the loops smear into a chaotic band.

## Caveats

- **The verdict is about the brush model built from the painting**, not the
  canvas itself. It depends on the step L, on κ and on the contrast floor:
  see the results above. A single run is not a property of the painting;
  sweep the parameters and look at the pattern.
- **Coherence ignores contrast.** A barely visible brightness trend steers
  the brush as firmly as a bold stroke, unless it falls below the contrast
  floor. That is how the Vermeer's dark background built its edge trap.
- On the synthetic swirl painting in `examples/`:
  - L = 10 px: λ = +0.022, verdict unclear (only 60% of close pairs separate
    within 2,000 steps).
  - L = 21 px: λ = +0.17, chaotic.
  - L = 42 px: λ = +0.27, chaotic.
- **This is numerical evidence, not proof.** Times, resolutions and precision
  are all finite. The thresholds above are choices, and `report.json` shows
  how far each result is from them. A periodic orbit found to a tiny residual
  guarantees a true orbit nearby only on hyperbolic sets (the shadowing lemma).
- The image is analysed at 256 px on the long side by default. Detail finer
  than about σ = 1 px at that scale is smoothed into the stroke field (raise
  `--work-size`).
- Mirror edges are a modelling choice. Orbits that leave the canvas could be
  handled other ways (wrap-around, absorption), and that would change the
  dynamics near the edges.

## Related work

A web search in November 2026 found no published paper that tests a painting's
brushstroke field against a formal definition of chaos. The nearest work:

**The source of the idea.** Shai Rahamim, *From Brushstrokes to Vector
Fields – Using a Mathematical Definition of Chaos Theory to Analyze
Paintings*, Yeshiva University honors thesis; [2025 YU Student Library
Research Award](https://www.yu.edu/ug/mathematics). Not available online.

**Turbulence statistics in Van Gogh.** These papers fit power laws to how
brightness varies with scale; none models the motion of a brush, and they
disagree about the exponent.

- J. L. Aragón, G. G. Naumis, M. Bai, M. Torres, P. K. Maini, "Turbulent
  luminance in impassioned van Gogh paintings", *J. Math. Imaging Vis.* 30,
  275–283 (2008); [arXiv:physics/0606246](https://arxiv.org/abs/physics/0606246).
  Kolmogorov-like statistics in late paintings, not in calmer ones.
- J. R. Beattie, N. Kriel, "Is The Starry Night turbulent?" (2019);
  [arXiv:1902.03381](https://arxiv.org/abs/1902.03381). Slope about −2.
- W. H. Finlay, "The midrange wavenumber spectrum of van Gogh's Starry Night
  does not obey a turbulent inertial range scaling law", *J. Turbulence* 21,
  34–38 (2020). Slope −1.
- Y. Ma, W. Cheng, S. Huang, F. G. Schmitt, X. Lin, Y. Huang, "Hidden
  turbulence in van Gogh's The Starry Night", *Phys. Fluids* 36, 095140
  (2024); [arXiv:2310.03415](https://arxiv.org/abs/2310.03415). −5/3, then
  −1 below the smallest whirls.
- T. Matsumoto, "Turbulent scaling law in Ogata Kōrin's Red and White Plum
  Blossoms" (2025); [arXiv:2501.09907](https://arxiv.org/abs/2501.09907).

**Brushstroke geometry for attribution.**

- J. Li, L. Yao, E. Hendriks, J. Z. Wang, "Rhythmic brushstrokes distinguish
  van Gogh from his contemporaries: findings via automated brushstroke
  extraction", *IEEE TPAMI* 34(6), 1159–1176 (2012).
- C. R. Johnson Jr. et al., "Image processing for artist identification",
  *IEEE Signal Processing Magazine* 25, 37–48 (2008).

**Fractals and complexity.**

- R. P. Taylor, A. P. Micolich, D. Jonas, "Fractal analysis of Pollock's drip
  paintings", *Nature* 399, 422 (1999); disputed by K. Jones-Smith,
  H. Mathur, "Revisiting Pollock's drip paintings", *Nature* 444 (2006), and
  [arXiv:0710.4917](https://arxiv.org/abs/0710.4917).
- H. Y. D. Sigaki, M. Perc, H. V. Ribeiro, "History of art paintings through
  the lens of entropy and complexity", *PNAS* 115, E8585 (2018);
  [arXiv:1809.05760](https://arxiv.org/abs/1809.05760).
- A. Singley, E. Goldwyn, M. Pitzer, J. Logue, "From pen to palette:
  mathematical analysis of van Gogh's psychological trajectory" (2026);
  [arXiv:2607.23457](https://arxiv.org/abs/2607.23457). Critical slowing
  down in the letters, with fractal dimension of the paintings.

**Chaotic systems and strokes that make images.**

- T. Sahai, G. Mathew, A. Surana, "A chaotic dynamical system that paints"
  (2015); [arXiv:1504.02010](https://arxiv.org/abs/1504.02010). The reverse
  direction: a chaotic system built so that a painting is its invariant
  measure (largest Lyapunov exponent about 0.1).
- A. Hertzmann, "Painterly rendering with curved brush strokes of multiple
  sizes", *SIGGRAPH '98*, 453–460 (1998);
  [doi:10.1145/280814.280951](https://doi.org/10.1145/280814.280951). Layered,
  coarse-to-fine curved strokes; the `repaint` style borrows its layering.

## Layout

```
analyze.py              command-line entry point
brushchaos/systems.py   map interface + textbook maps
brushchaos/devaney.py   attractor search and the three tests
brushchaos/painting.py  image -> stroke field -> brush map; finite-time Lyapunov map
brushchaos/plots.py     overview figure
brushchaos/grid.py      settings grid: parallel runs, summaries, comparison figure
compare.py              command-line entry point for the grid
brushchaos/art.py       generative art: synthetic fields, brush paths, rasteriser, three styles
generate.py             command-line entry point for the art
tests/                  validation suite
examples/               synthetic swirls, Starry Night, Vermeer: inputs and outputs
examples/art/           generated art
```

## License and citation

The code is released under the MIT License (see `LICENSE`). The two painting
reproductions in `examples/*_src/` are public-domain scans from Wikimedia
Commons: *The Starry Night* (Van Gogh, 1889; Museum of Modern Art, New York)
and *Girl with a Pearl Earring* (Vermeer, c. 1665; Mauritshuis, The Hague).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24638140.svg)](https://doi.org/10.5281/zenodo.24638140)

Version 1.0.0 is archived on Zenodo with DOI
[10.5281/zenodo.24638140](https://doi.org/10.5281/zenodo.24638140). To cite
this software, use the DOI of the version you used; the concept DOI
[10.5281/zenodo.24638139](https://doi.org/10.5281/zenodo.24638139) always
resolves to the latest version. GitHub's "Cite this repository" button gives
a ready-made citation.
