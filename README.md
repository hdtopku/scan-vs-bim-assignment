# Scan-vs-BIM Instance Assignment

After registration, which design element does each scanned point belong to?
Elements are not isolated — walls meet slabs, openings are recessed into walls,
adjacent walls share corners — so at interfaces several containers claim the
same points. This repository builds a controlled benchmark with exact ground
truth and compares four ways of resolving that conflict.

**Headline result:** surface-distance arbitration reaches **91.79%**, 4.65
points above the best container baseline (87.14%) and 36% fewer errors.

| Strategy | Accuracy | Wall P/R/IoU | Slab P/R | Door P/R | Window P/R |
|---|---|---|---|---|---|
| Container, walls first (FCFS) | 80.47% | .643/.903/.608 | .980/.847 | .000/.000 | .000/.000 |
| Container, openings first (FCFS) | 87.14% | .924/.660/.626 | .850/.989 | .733/1.000 | .786/1.000 |
| Arbitration by distance to container centre | 82.58% | .742/.812/.623 | .959/.877 | .909/.283 | .959/.374 |
| **Arbitration by distance to element surface** | **91.79%** | **.831/.917/.774** | **.984/.915** | **.876/.988** | **.927/.994** |

![ground truth and three assignment strategies](results/compare_strategies.png)

Ground truth (top left) is coloured by element type. In the other panels, grey =
assigned to the true element, red = wrong.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python compare_strategies.py     # Table 1 above
```

Other entry points: `robustness.py`, `error_analysis.py`, `make_figures.py`;
`make_synthetic_scan.py` regenerates `data/` (seed fixed). Tested with Python
3.11 and the pinned versions in `requirements.txt`. `make_figures.py` uses
Open3D's offscreen renderer and needs a GPU/display.

## Method

**Benchmark.** FZK-Haus (KIT, ArchiCAD 20): 7 element types, 40 instances;
33 walls, slabs, doors and windows are evaluated. 287,965 points are sampled
uniformly by area (200 points/m²) on the IFC meshes, each carrying its source
instance as exact ground truth. Points lie on the design surfaces, so this is an
**idealised scan** — an upper bound, not field accuracy.

**Strategies.** Containers are an axis-aligned box expanded by 0.1 m
(walls/doors/windows) or a convex hull (slabs), i.e. `n·p + d ≤ 0.1`. Conflicts
are resolved four ways: FCFS walls-first, FCFS openings-first (openbimxd
default), normalised distance to the container centre, and distance to the
element surface (KDTree over 20,000 samples per element; error ≈ half the sample
spacing, 1–2 cm).

**Metrics.** 91.79% is single-label point accuracy over the four structural
types; P/R/IoU are macro averages over instances; multi-label claims appear only
as conflict statistics. Cross-check: the re-implemented container rule gives
87.14%, against 87.15% in openbimxd.

## Key observations

- **Container assignment is under-determined.** Same data, same containers;
  changing only the processing order moves accuracy from 87.14% to 80.47%. With
  walls first, doors and windows collapse to zero because they are fully
  enclosed by wall boxes.
- **The conflict is large.** 32.4% of points are claimed by at least two
  elements (mean 1.41 claims/point) when all 40 instances are candidates.
- **Centre distance is worse than the baseline.** 82.58% is below the
  openings-first 87.14% (though above the walls-first 80.47%): normalising by the
  box diagonal still favours long thin elements.
- **Surface distance works.** 91.79% raises the baseline by 4.65 points and cuts
  the error rate from 12.86% to 8.21%; every type reaches P ≥ .831 and R ≥ .915.
- **The residual 8.2% is structural.** 51% of errors are slab points assigned to
  a wall, 25% go to a neighbouring instance of the same type, 35.5% have a margin
  below 1 cm, and 75% are cross-type. Failures sit where two elements genuinely
  share a surface.

## Robustness

| Perturbation | 0 | 0.5 cm | 1 cm | 2 cm | 3 cm | 5 cm |
|---|---|---|---|---|---|---|
| Gaussian noise (per-axis σ) | 91.79% | 91.74% | 91.58% | 91.16% | — | 87.50% |
| Global shift (Z) | — | — | 91.62% | 91.38% | 91.09% | 90.47% |

Accuracy is flat up to 2–3 cm; scanner noise (2–5 mm) is far inside that region.
A 5 cm shift stays within the 0.1 m containers, whereas noise scatters points out
of them. Under perturbation only the surface rule was evaluated
(`results/robustness.csv`).

![robustness](results/robustness.png)

## Files

```
common.py / arbitration.py       loading, containers, metrics, surface scoring
compare_strategies.py            main experiment (table above)
robustness.py / error_analysis.py
make_figures.py / make_synthetic_scan.py
data/                            AC20-FZK-Haus.ifc + synthetic_scan.ply/.npz
results/                         figures and robustness.csv
```

## Limitations

- One building, one epoch, synthetic data: no occlusion, clutter, or non-rigid
  deformation (wall tilt, slab deflection).
- Container results depend on the processing order and must state it.
- No rejection threshold: every point is assigned, so clutter would be forced
  onto the nearest element.
- Under noise only the surface-distance rule was compared, not the others.

## Credits, data and licence

- IFC model: FZK-Haus sample, KIT (ArchiCAD 20 export); included so the
  benchmark runs out of the box and remains subject to KIT's terms.
- Container baseline: follows the point-to-point family in Hu & Brilakis (2024)
  and is modelled on `IfcToLabel` from the HumanTech openbimxd project (MIT),
  used as a reference implementation only.
- The synthetic benchmark, conflict statistics, arbitration strategies,
  robustness study and error anatomy are the work of this repository.
- Code is released under the MIT licence (see `LICENSE`).

Reference: Hu, Z., & Brilakis, I. (2024). Matching design-intent planar, curved,
and linear structural instances in point clouds. *Automation in Construction*,
158, 105219.
