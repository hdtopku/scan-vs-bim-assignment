# Surface-Distance-Based Instance Assignment for Scan-vs-BIM

**Question:** After registration, which IFC element should each scanned point be assigned to when several element containers overlap?

[GitHub repository](https://github.com/hdtopku/scan-vs-bim-assignment)

This preliminary study isolates a **simplified per-point assignment subproblem** with exact ground truth. Hu & Brilakis (2024) address the broader task of detecting and segmenting a designated instance from real, coarsely aligned point clouds using IFC descriptors, PROSAC and DBSCAN; that full pipeline is neither reimplemented nor benchmarked here.

**Headline result:** surface-distance arbitration reaches **91.79% accuracy**, 4.65 percentage points above the best container baseline (87.14%), with **36% fewer errors** (8.21% against 12.86%).

## Benchmark and method

- **Data:** FZK-Haus IFC model; 40 instances from 7 element types. The evaluation covers 33 instances: 13 walls, 4 slabs, 5 doors and 11 windows.
- **Synthetic scan:** 287,965 points sampled uniformly by area (200 points/m²) on IFC meshes; each point retains its source instance as exact ground truth.
- **Candidate containers:** axis-aligned boxes expanded by 0.1 m for walls, doors and windows; convex hulls for slabs.
- **Four rules:** first-come-first-served (walls first or openings first), normalised centre distance, and distance to the element surface.
- **Metrics:** single-label point accuracy plus per-instance precision, recall and IoU. Multi-label claims are counted separately as conflicts.

## Results

| Strategy | Accuracy | Wall P/R/IoU | Slab P/R | Door P/R | Window P/R |
|---|---:|---:|---:|---:|---:|
| Container, walls first | 80.47% | .643/.903/.608 | .980/.847 | .000/.000 | .000/.000 |
| Container, openings first | 87.14% | .924/.660/.626 | .850/.989 | .733/1.000 | .786/1.000 |
| Centre-distance arbitration | 82.58% | .742/.812/.623 | .959/.877 | .909/.283 | .959/.374 |
| **Surface-distance arbitration** | **91.79%** | **.831/.917/.774** | **.984/.915** | **.876/.988** | **.927/.994** |

![Ground truth and assignment results](results/compare_strategies.png)

Ground truth is coloured by element type. In the other panels, grey points are assigned correctly and red points incorrectly.

## Main findings

- **Container assignment is order-dependent.** Changing only processing order moves accuracy from 87.14% to 80.47%; with walls first, door and window recall collapses to zero.
- **Conflicts are common.** 32.4% of points are claimed by at least two elements. Centre distance does not resolve them reliably because normalisation favours long, thin elements.
- **Surface geometry is more informative.** Every evaluated type reaches precision ≥ .831 and recall ≥ .915 under surface-distance arbitration. Residual errors are concentrated at shared surfaces and neighbouring instances.
- **The advantage depends on measurement accuracy.** Accuracy falls to 91.16% under 2 cm per-axis Gaussian noise, but to **87.50% under 5 cm** — level with the best container baseline (87.14%). A 5 cm global Z shift leaves 90.47%, because translation preserves the relative distances between a point and competing surfaces. Once geometric noise approaches the element tolerances, surface distance buys little. The other three strategies have not been re-run under noise, so this comparison is currently one-sided.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python compare_strategies.py   # strategy comparison
python robustness.py          # controlled perturbations
python error_analysis.py      # residual-error breakdown
```

Tested with Python 3.11 and the pinned dependencies. `make_synthetic_scan.py` regenerates the benchmark with a fixed seed; generated results are stored in `results/`.

## Limitations

- One building, one epoch and synthetic surfaces: points are sampled from the same meshes that define the containers, so the noise-free result is closer to an upper bound than to an estimate of field performance. No occlusion, clutter or non-rigid deformation.
- No rejection threshold: every point is assigned, so clutter would be forced onto an element.
- Container results depend on processing order, so every container figure here names the order used.

## Credits and reference

- IFC data: FZK-Haus sample, KIT (ArchiCAD 20 export), subject to the original distribution terms.
- Container baseline: modelled on `IfcToLabel` from HumanTech OpenBIMxD (MIT), used as a reference implementation only.
- The synthetic benchmark, conflict analysis, arbitration comparison, robustness tests and error analysis were developed for this repository. Code is released under the MIT licence.
- Hu, Z., & Brilakis, I. (2024). [Matching design-intent planar, curved, and linear structural instances in point clouds](https://doi.org/10.1016/j.autcon.2023.105219). *Automation in Construction*, 158, 105219.
