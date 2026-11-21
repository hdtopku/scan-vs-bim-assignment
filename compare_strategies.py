"""
Unified comparison of four assignment strategies.

Same point cloud, same candidate elements, same metrics; only the ownership
rule changes:

  1) FCFS-walls-first  first come, first served, in the order
                       wall -> slab -> door -> window
  2) FCFS-library      first come, first served, in openbimxd's default order
                       (door -> window -> slab -> wall)
  3) centre-distance   smallest normalised distance to the container centre
  4) surface-distance  smallest distance to the element surface

Outputs one table: strategy x accuracy + macro P/R/IoU for the four types.
It also prints conflict statistics and pairwise ownership differences as a
sanity check.

Run (from the project root):
  python compare_strategies.py
"""

import ifcopenshell.geom
import numpy as np
import open3d as o3d

from arbitration import (arbitrate, build_records, gt_element_index,
                         score_matrix, score_matrix_surface)
from common import PARSED_TYPES, load_all, metrics, pad

# openbimxd's default parsing order
LIB_ORDER = ["IfcDoor", "IfcWindow", "IfcSlab", "IfcWall",
             "IfcBeam", "IfcStair", "IfcRailing"]


def arbitrate_fcfs(records, n_points, type_order):
    """First come, first served: claim points following the priority in
    `type_order`; a point that already has an owner never changes. Within one
    type, the order follows `records`."""
    owner = np.full(n_points, -1, dtype=np.int64)
    rank = {t: i for i, t in enumerate(type_order)}
    order = sorted(range(len(records)),
                   key=lambda j: (rank.get(records[j]["etype"], 99), j))
    for j in order:
        mask = records[j]["pred"] & (owner < 0)
        owner[mask] = j
    return owner


def accuracy(owner, gt_el):
    """Fraction of correct assignments over the points covered by the four
    structural types."""
    in_table = gt_el >= 0
    return float(np.mean(owner[in_table] == gt_el[in_table]))


def type_metrics(records, owner, gt_el):
    """Macro-averaged precision / recall / IoU per type (compute per instance,
    then average).

    It must be recomputed for every strategy; do not reuse a previous result.
    """
    out = {}
    for t in PARSED_TYPES:
        ps, rs, ious = [], [], []
        for j, r in enumerate(records):
            if r["etype"] != t:
                continue
            p, rr, iou = metrics(owner == j, r["gt"])
            ps.append(p)
            rs.append(rr)
            ious.append(iou)
        out[t] = (float(np.mean(ps)), float(np.mean(rs)), float(np.mean(ious)))
    return out


def main():
    o3d.utility.random.seed(0)          # fix surface sampling for reproducibility
    model, scan, labels = load_all()
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    records = build_records(model, scan, labels, settings)
    n = len(scan)
    gt_el = gt_element_index(records, n)
    print(f"Candidate elements: {len(records)} · evaluated points: "
          f"{int((gt_el >= 0).sum()):,}")

    # ---------- conflict statistics ----------
    claims = np.zeros(n, np.int16)
    for r in records:
        claims += r["pred"]
    print(f"Claims per point: mean {claims.sum() / n:.2f} · "
          f">=2: {(claims >= 2).sum():,} ({(claims >= 2).mean() * 100:.1f}%) · "
          f"unclaimed: {(claims == 0).sum():,}")

    # ---------- four strategies ----------
    owners = {}
    owners["FCFS-walls-first"] = arbitrate_fcfs(records, n, PARSED_TYPES)
    owners["FCFS-library"] = arbitrate_fcfs(records, n, LIB_ORDER)
    owners["Centre-distance"] = arbitrate(score_matrix(records, scan))
    owners["Surface-distance"] = arbitrate(score_matrix_surface(records, scan))

    # ---------- result table ----------
    W_NAME, W_ACC, W_P, W_R, W_IOU = 18, 9, 10, 10, 12

    header = pad("Strategy", W_NAME) + pad("Accuracy", W_ACC, right=True)
    for t in PARSED_TYPES:
        short = t.replace("Ifc", "")
        header += (pad(short + " P", W_P, right=True)
                   + pad(short + " R", W_R, right=True)
                   + pad(short + " IoU", W_IOU, right=True))
    print("\n" + header)

    for name, owner in owners.items():
        acc = accuracy(owner, gt_el)
        line = pad(name, W_NAME) + pad(f"{acc * 100:.2f}%", W_ACC, right=True)
        tm = type_metrics(records, owner, gt_el)
        for t in PARSED_TYPES:
            p, r, iou = tm[t]
            line += (pad(f"{p:.3f}", W_P, right=True)
                     + pad(f"{r:.3f}", W_R, right=True)
                     + pad(f"{iou:.3f}", W_IOU, right=True))
        print(line)

    # ---------- sanity check: pairwise ownership differences ----------
    print("\nOwnership differences between strategies (sanity check):")
    names = list(owners)
    for i in range(len(names)):
        for k in range(i + 1, len(names)):
            diff = int((owners[names[i]] != owners[names[k]]).sum())
            print(f"  {pad(names[i], 18)} vs {pad(names[k], 18)} {diff:>9,}")


if __name__ == "__main__":
    main()
