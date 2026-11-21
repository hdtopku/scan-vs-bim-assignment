"""
Instance assignment: when a point is claimed by several containers, which
element wins?

Container assignment (bounding box / convex hull) has no tie-breaker, so a
single point can be claimed by several elements at once. This module implements
two explicit rules and reports per-type and per-instance P/R/IoU:

  1) centre distance: distance to the container centre / container diagonal,
     the smallest wins
  2) surface distance: distance to the element's triangle mesh, the smallest
     wins

Run:
  python arbitration.py
"""

import ifcopenshell.geom
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from common import (PARSED_TYPES, OFFSET, USE_CONV_HULL, bbox_mask,
                    convex_hull_mask, load_all, metrics, pad)

# Candidate set: 4 structural types + 3 "distractor" types.
# The latter are not evaluated (they have no labels to score against) but must
# compete; otherwise their points would be absorbed by the nearest wall/slab
# and lower wall/slab precision.
CANDIDATE_TYPES = PARSED_TYPES + ["IfcBeam", "IfcStair", "IfcRailing"]


def element_mesh(element, settings):
    """Return the element's triangle mesh: (n,3) vertices + (m,3) triangles."""
    shape = ifcopenshell.geom.create_shape(settings, element)
    verts = np.asarray(shape.geometry.verts).reshape(-1, 3)
    faces = np.asarray(shape.geometry.faces).reshape(-1, 3)
    return verts, faces


def build_records(model, scan, labels, settings):
    """Turn every candidate element into one record: container mask,
    ground-truth mask, container centre and diagonal length.

    Returns:
        list[dict]: etype, idx, name, pred, gt, center(3,), diag(float)
    """
    records = []
    for etype in CANDIDATE_TYPES:
        for idx, element in enumerate(model.by_type(etype)):
            try:
                verts, faces = element_mesh(element, settings)
            except Exception as exc:
                print(f"  skip {etype}[{idx}]: {exc}")
                continue
            if len(faces) == 0:
                print(f"  skip {etype}[{idx}]: no triangles")
                continue

            if etype in USE_CONV_HULL:
                pred = convex_hull_mask(verts.ravel(), scan, OFFSET)
            else:
                pred = bbox_mask(verts.ravel(), scan, OFFSET)

            lo, hi = verts.min(axis=0), verts.max(axis=0)
            records.append({
                "etype": etype,
                "idx": idx,
                "name": element.Name or "",
                "pred": pred,
                "gt": labels == f"{etype}_{idx}",
                "center": (lo + hi) / 2.0,
                "diag": float(np.linalg.norm(hi - lo)),
                "verts": verts,
                "faces": faces,
            })
    return records


def score_matrix(records, scan):
    """Return an (n_el, N) score matrix; lower means "more likely to belong".

    Distance to the container centre divided by the diagonal: a window
    container is small while a wall container is large, so without
    normalisation the wall would always look numerically "closer".
    """
    n_el = len(records)
    S = np.zeros((n_el, len(scan)), dtype=np.float32)
    for j, r in enumerate(records):
        d = np.linalg.norm(scan - r["center"], axis=1)   # (N,) distance to centre
        s = d / max(r["diag"], 1e-6)                      # normalise by diagonal
        S[j] = np.where(r["pred"], s, np.inf)             # not a candidate -> inf
    return S


def score_matrix_surface(records, scan, n_samples=20000):
    """Score by distance to the element surface (smaller = a better fit).

    For each element, sample `n_samples` points on its triangle mesh and build
    a KDTree, then query every scan point's distance to the nearest sample.
    This approximates the point-to-surface distance, with an error of about
    half the sample spacing (~1-2 cm at 20,000 points).
    Why it beats the centre distance: doors and windows are recessed into
    walls, so a window point is ~0 from the window surface but ~2 cm from the
    wall, and the window wins.
    """
    S = np.full((len(records), len(scan)), np.inf, dtype=np.float32)
    for j, r in enumerate(records):
        mesh = o3d.geometry.TriangleMesh(
            vertices=o3d.utility.Vector3dVector(r["verts"]),
            triangles=o3d.utility.Vector3iVector(r["faces"]))
        surface = np.asarray(mesh.sample_points_uniformly(n_samples).points)
        tree = cKDTree(surface)
        d, _ = tree.query(scan, k=1, workers=-1)      # distance to nearest sample
        S[j] = np.where(r["pred"], d, np.inf)
    return S


def arbitrate(scores):
    """Assign each point to the element with the smallest score; columns that
    are all inf become -1 (unclaimed)."""
    valid = np.isfinite(scores).any(axis=0)
    owner = np.where(valid, np.argmin(scores, axis=0), -1)
    return owner


def gt_element_index(records, n_points):
    """Map each point's ground-truth element to its index in `records`.

    Only the four structural types are evaluated; points of beams / stairs /
    railings are marked -1 and excluded from accuracy, so the numbers stay
    comparable with the earlier experiments.
    """
    gt_el = np.full(n_points, -1, dtype=np.int64)
    for j, r in enumerate(records):
        if r["etype"] in PARSED_TYPES:
            gt_el[r["gt"]] = j
    return gt_el


def evaluate(records, owner, gt_el):
    """Compute the metrics after arbitration.

    Returns:
        acc      : fraction of points whose owner matches the ground truth,
                   over the points that carry a valid ground-truth type
        per_el   : list[(j, precision, recall, iou)]
        n_none   : points claimed by no element at all
        n_multi  : points claimed by >= 2 elements before arbitration
    """
    in_table = gt_el >= 0
    acc = np.mean(owner[in_table] == gt_el[in_table]) if in_table.any() else 0.0

    per_el = []
    for j, r in enumerate(records):
        p, rr, iou = metrics(owner == j, r["gt"])
        per_el.append((j, p, rr, iou))

    n_none = int((owner < 0).sum())

    claims = np.zeros(len(owner), np.int16)
    for r in records:
        claims += r["pred"]
    n_multi = int((claims >= 2).sum())

    return acc, per_el, n_none, n_multi


def main():
    o3d.utility.random.seed(0)          # fix surface sampling for reproducibility
    model, scan, labels = load_all()
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    records = build_records(model, scan, labels, settings)
    n = len(scan)
    gt_el = gt_element_index(records, n)

    # ---------- two arbitration rules ----------
    runs = {}
    for name, scorer in [("centre", score_matrix),
                         ("surface", score_matrix_surface)]:
        owner = arbitrate(scorer(records, scan))
        runs[name] = (owner, *evaluate(records, owner, gt_el))

    # ---------- per-type table (container / centre / surface) ----------
    four = [j for j, r in enumerate(records) if r["etype"] in PARSED_TYPES]
    gt_all = np.zeros(n, dtype=bool)
    pred_container = np.zeros(n, dtype=bool)
    for j in four:
        gt_all |= records[j]["gt"]
        pred_container |= records[j]["pred"]

    container_el = {j: metrics(records[j]["pred"], records[j]["gt"]) for j in four}
    center_el = {j: tuple(m) for j, *m in runs["centre"][2]}
    surface_el = {j: tuple(m) for j, *m in runs["surface"][2]}

    def block(title, el, pred, note):
        print(f"\n=== {title} ===")
        print(pad("Type", 10) + pad("P", 10, right=True)
              + pad("R", 10, right=True) + pad("IoU", 10, right=True))
        for t in PARSED_TYPES:
            js = [j for j in four if records[j]["etype"] == t]
            print(pad(t.replace("Ifc", ""), 10)
                  + pad(f"{np.mean([el[j][0] for j in js]):.3f}", 10, right=True)
                  + pad(f"{np.mean([el[j][1] for j in js]):.3f}", 10, right=True)
                  + pad(f"{np.mean([el[j][2] for j in js]):.3f}", 10, right=True))
        p, r, iou = metrics(pred, gt_all)
        print(pad("Overall", 10) + pad(f"{p:.3f}", 10, right=True)
              + pad(f"{r:.3f}", 10, right=True) + pad(f"{iou:.3f}", 10, right=True))
        print(f"({note})")

    block("1) Container bbox: no arbitration, multi-label",
          container_el, pred_container,
          "a point may be claimed by several elements; overlap lowers P/R")
    block("2) Centre-distance arbitration: single-label",
          center_el, np.isin(runs["centre"][0], four),
          f"overall accuracy {runs['centre'][1] * 100:.2f}%")
    block("3) Surface-distance arbitration: single-label",
          surface_el, np.isin(runs["surface"][0], four),
          f"overall accuracy {runs['surface'][1] * 100:.2f}%")

    # ---------- per-instance comparison ----------
    cols = ["Container P", "Container R", "Container I",
            "Centre P", "Centre R", "Centre I",
            "Surface P", "Surface R", "Surface I"]
    print("\n=== Per-instance P/R/IoU ===")
    print(pad("Instance", 10) + "".join(pad(c, 12, right=True) for c in cols))
    for j in four:
        r = records[j]
        name = f'{r["etype"].replace("Ifc", "")}_{r["idx"]:02d}'
        vals = container_el[j] + center_el[j] + surface_el[j]
        print(pad(name, 12) + "".join(pad(f"{v:.3f}", 12, right=True) for v in vals))

    # ---------- summary ----------
    _, acc, _, n_none, n_multi = runs["surface"]
    print("\n=== Summary (surface distance) ===")
    print(f"Overall accuracy (points covered by the 4 types): {acc * 100:.2f}%")
    print(f"Conflicted points before arbitration (>=2 claims): "
          f"{n_multi:,} ({n_multi / n * 100:.1f}%)")
    print(f"Unclaimed points: {n_none:,} ({n_none / n * 100:.1f}%)")
    print(f"Unique ownership per point: {np.mean(runs['surface'][0] >= 0):.3f}")


if __name__ == "__main__":
    main()
