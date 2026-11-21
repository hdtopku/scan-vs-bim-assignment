"""
Diagnosis: what are the remaining 8.2% of errors after surface-distance
arbitration?

Outputs:
  1. error rate per type
  2. where the wrong points go (by type)
  3. distribution of the "best vs second-best" margin, to separate ties from
     systematic errors
"""

from collections import Counter

import ifcopenshell.geom
import numpy as np
import open3d as o3d

from arbitration import (arbitrate, build_records, gt_element_index,
                         score_matrix_surface)
from common import PARSED_TYPES, load_all


def main():
    o3d.utility.random.seed(0)
    model, scan, labels = load_all()
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    records = build_records(model, scan, labels, settings)
    n = len(scan)
    gt_el = gt_element_index(records, n)

    S = score_matrix_surface(records, scan)
    owner = arbitrate(S)

    in_tab = gt_el >= 0
    err = (owner != gt_el) & in_tab
    print(f"\nEvaluated points: {in_tab.sum():,}")
    print(f"Wrong points    : {err.sum():,} ({err.sum() / in_tab.sum() * 100:.2f}%)")

    # margin between the best and the second-best candidate for each point
    part = np.partition(S, 1, axis=0)
    best, second = part[0], part[1]
    gap = second - best                      # inf when there is only one candidate
    finite = np.isfinite(gap)

    print("\n=== Best vs second-best margin ===")
    for name, mask in [("correct", in_tab & ~err), ("wrong", err)]:
        g = gap[mask & finite]
        if len(g) == 0:
            continue
        print(f"{name}: median {np.median(g) * 100:5.2f} cm  "
              f"<5mm {((g < 0.005).mean() * 100):5.1f}%  "
              f"<1cm {((g < 0.01).mean() * 100):5.1f}%")

    # error rate per type and where the wrong points go
    etype_of = np.array([r["etype"] for r in records])
    gt_t = etype_of[np.clip(gt_el, 0, None)]
    asg_t = etype_of[np.clip(owner, 0, None)]

    print("\n=== Error rate per type ===")
    for t in PARSED_TYPES:
        m = in_tab & (gt_t == t)
        e = err & (gt_t == t)
        rate = e.sum() / m.sum() * 100 if m.sum() else 0
        top = Counter(asg_t[e]).most_common(2)
        top = [(k.replace("Ifc", ""), v) for k, v in top]
        print(f"{t:<12} points {m.sum():>7,}  errors {e.sum():>6,} "
              f"({rate:5.2f}%)  -> {top}")

    # share of same-type (instance confusion) vs cross-type errors
    same_type = err & (gt_t == asg_t)
    print(f"\nSame-type (different instance): {same_type.sum():,} "
          f"({same_type.sum() / max(err.sum(), 1) * 100:.1f}%)")
    print(f"Cross-type                    : {(err & ~same_type).sum():,} "
          f"({(err & ~same_type).sum() / max(err.sum(), 1) * 100:.1f}%)")


if __name__ == "__main__":
    main()
