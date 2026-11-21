"""
Robustness: how noise and misalignment affect arbitration.

Surface-distance arbitration reaches 91.79% on perfectly clean geometry; that
is an upper bound. A real scan has two unavoidable disturbances:
  1) range noise (typically 3-5 mm)
  2) registration / as-built deviation between BIM and scan (typically 1-5 cm)
This script sweeps both and reports a "perturbation magnitude -> accuracy"
curve.

Two key implementation choices:
  - sample each element surface once and build each KDTree once (a
    perturbation only changes the query points, not the surfaces)
  - recompute `pred` for every perturbation (the bbox / hull test depends on
    the point positions)

Outputs:
  results/robustness.csv  numeric table
  results/robustness.png  two curves

Usage:
  python robustness.py          # default sweep
  python robustness.py --quick  # fewer perturbation levels, quick check
"""

import argparse
import csv
from pathlib import Path

import ifcopenshell.geom
import matplotlib
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arbitration import CANDIDATE_TYPES, arbitrate, element_mesh
from common import (OFFSET, PARSED_TYPES, USE_CONV_HULL, bbox_mask,
                    convex_hull_mask, load_all)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
N_SURFACE = 20000


def extract_elements(model, settings):
    """Extract every element's mesh once (reused by all perturbations)."""
    els = []
    for etype in CANDIDATE_TYPES:
        for idx, el in enumerate(model.by_type(etype)):
            try:
                verts, faces = element_mesh(el, settings)
            except Exception:
                continue
            if len(faces) == 0:
                continue
            els.append({"etype": etype, "idx": idx,
                        "name": el.Name or "", "verts": verts, "faces": faces})
    return els


def build_trees(els, n_samples=N_SURFACE):
    """Build one KDTree on each element surface (built once)."""
    trees = []
    for e in els:
        mesh = o3d.geometry.TriangleMesh(
            vertices=o3d.utility.Vector3dVector(e["verts"]),
            triangles=o3d.utility.Vector3iVector(e["faces"]))
        surf = np.asarray(mesh.sample_points_uniformly(n_samples).points)
        trees.append(cKDTree(surf))
    return trees


def build_gt(els, labels, n_points):
    """Ground-truth element index per point (same order as `els`); points of
    types outside the four structural types are -1."""
    gt = np.full(n_points, -1, dtype=np.int64)
    for j, e in enumerate(els):
        if e["etype"] in PARSED_TYPES:          # only the 4 structural types
            gt[labels == f'{e["etype"]}_{e["idx"]}'] = j
    return gt


def run_once(els, trees, scan, gt_el):
    """Run one full arbitration on the given (possibly perturbed) cloud."""
    S = np.full((len(els), len(scan)), np.inf, dtype=np.float32)
    for j, (e, tree) in enumerate(zip(els, trees)):
        v = e["verts"]
        if e["etype"] in USE_CONV_HULL:
            pred = convex_hull_mask(v.ravel(), scan, OFFSET)
        else:
            pred = bbox_mask(v.ravel(), scan, OFFSET)

        d, _ = tree.query(scan, k=1, workers=-1)
        S[j] = np.where(pred, d, np.inf)

    owner = arbitrate(S)
    in_table = gt_el >= 0
    acc = float(np.mean(owner[in_table] == gt_el[in_table]))
    return acc


def perturb(scan, sigma=0.0, shift=0.0, rng=None):
    """Add Gaussian noise and/or a global translation (simulating registration
    / as-built deviation)."""
    out = scan
    if sigma > 0:
        out = out + rng.normal(0.0, sigma, out.shape)
    if shift != 0:
        out = out + np.array([0.0, 0.0, shift])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer perturbation levels")
    args = ap.parse_args()

    noises = [0.0, 0.005, 0.01, 0.02, 0.05]
    shifts = [0.01, 0.02, 0.03, 0.05]
    if args.quick:
        noises = [0.0, 0.01, 0.03]
        shifts = [0.02, 0.05]

    o3d.utility.random.seed(0)          # fix surface sampling for reproducibility
    model, scan, labels = load_all()
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    print("\nExtracting element geometry ...")
    els = extract_elements(model, settings)
    print(f"  {len(els)} elements")
    print("Building surface KDTrees ...")
    trees = build_trees(els)
    gt_el = build_gt(els, labels, len(scan))

    rows = []
    print("\n=== Noise sweep (sigma, metres) ===")
    for sigma in noises:
        rng = np.random.default_rng(0)
        acc = run_once(els, trees, perturb(scan, sigma=sigma, rng=rng), gt_el)
        rows.append(("noise", sigma, acc))
        print(f"  sigma={sigma:.3f} m  ->  accuracy {acc * 100:.2f}%")

    print("\n=== Global shift sweep (metres) ===")
    for shift in shifts:
        acc = run_once(els, trees, perturb(scan, shift=shift), gt_el)
        rows.append(("shift", shift, acc))
        print(f"  shift={shift:.3f} m  ->  accuracy {acc * 100:.2f}%")

    # ---------- save CSV ----------
    csv_path = RESULTS / "robustness.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["perturbation", "magnitude_m", "accuracy"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.3f}", f"{r[2]:.4f}"])
    print(f"\nSaved {csv_path.name}")

    # ---------- plot curves ----------
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for kind, label, color in [("noise", "Gaussian noise (sigma)", "#2E86AB"),
                               ("shift", "Global shift (Z)", "#C0392B")]:
        xs = [r[1] * 100 for r in rows if r[0] == kind]      # metres -> cm
        ys = [r[2] * 100 for r in rows if r[0] == kind]
        ax.plot(xs, ys, "o-", label=label, color=color, linewidth=2, markersize=6)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8, color=color)

    ax.set_xlabel("Perturbation magnitude (cm)")
    ax.set_ylabel("Overall accuracy (%)")
    ax.set_title("Arbitration accuracy under noise and misalignment")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    png_path = RESULTS / "robustness.png"
    fig.savefig(png_path, dpi=160)
    print(f"Saved {png_path.name}")


if __name__ == "__main__":
    main()
