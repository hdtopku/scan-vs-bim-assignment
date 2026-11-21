"""
Shared utilities: data loading, container tests (bounding box / convex hull),
point-level metrics and terminal padding.
"""

from pathlib import Path

import ifcopenshell
import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull


ROOT = Path(__file__).resolve().parent
IFC_PATH = ROOT / "data" / "AC20-FZK-Haus.ifc"
PCD_PATH = ROOT / "data" / "synthetic_scan.ply"
NPZ_PATH = ROOT / "data" / "synthetic_scan.npz"

PARSED_TYPES = ["IfcWall", "IfcSlab", "IfcDoor", "IfcWindow"]
OFFSET = 0.1
USE_CONV_HULL = {"IfcSlab"}  # irregular slabs use a hull; others use a bbox


def load_all():
    """Load the IFC model, the full point cloud and the ground-truth labels,
    and check that the point order of the two files matches."""
    model = ifcopenshell.open(str(IFC_PATH))
    scan = np.asarray(o3d.io.read_point_cloud(str(PCD_PATH)).points)
    npz = np.load(NPZ_PATH)
    labels = npz["labels"]
    assert np.allclose(scan, npz["points"]), "PLY and NPZ point order do not match"
    print(f"Point cloud: {len(scan):,} points · ground-truth labels: {len(labels):,}")
    return model, scan, labels


def bbox_mask(verts, scan, offset):
    """Axis-aligned bounding box test: expand each axis' min/max by `offset`
    and mark the points that fall inside."""
    verts = verts.reshape(-1, 3)
    lo = verts.min(axis=0) - offset
    hi = verts.max(axis=0) + offset
    pred = np.all((scan >= lo) & (scan <= hi), axis=1)
    return pred


def convex_hull_mask(verts, scan, offset):
    """Convex hull test: a point is inside if `n·p + d <= offset` holds for
    every hull face (used for slabs)."""
    verts = verts.reshape(-1, 3)
    hull = ConvexHull(verts)
    normals = hull.equations[:, :3]
    d = hull.equations[:, 3]
    dist = scan @ normals.T + d
    pred = np.all(dist <= offset, axis=1)
    return pred


def pad(s, width, right=False):
    """Pad a string to a terminal width, counting CJK characters as 2 columns."""
    w = sum(2 if ord(c) > 127 else 1 for c in s)
    fill = " " * max(0, width - w)
    return fill + s if right else s + fill


def metrics(pred, gt):
    """Point-level precision / recall / IoU."""
    tp = np.sum(pred & gt)
    fp = np.sum(pred & ~gt)
    fn = np.sum(~pred & gt)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    return precision, recall, iou
