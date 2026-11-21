"""
Render the comparison figure: ground truth plus three assignment strategies.

In each strategy panel, points assigned to their true element are grey and
wrong assignments are red. The ground-truth panel is coloured by element type
and serves as the reference.

Output: results/compare_strategies.png
"""

from pathlib import Path

import ifcopenshell.geom
import matplotlib
import numpy as np
import open3d as o3d
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arbitration import (arbitrate, build_records, gt_element_index,
                         score_matrix, score_matrix_surface)
from common import load_all
from compare_strategies import LIB_ORDER, arbitrate_fcfs

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
W, H = 1500, 950

TYPE_COLOR = {
    "IfcWall": "#bdbdbd",
    "IfcSlab": "#8e6bd0",
    "IfcDoor": "#ff8c1a",
    "IfcWindow": "#00b4d8",
}
GREY = "#a6a6a6"   # correct assignment
BAD = "#d62728"    # wrong assignment


def make_pcd(points, colors):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def render(layers, path):
    """Offscreen rendering with layered point clouds (layers added first are
    drawn below, layers added last are drawn on top)."""
    renderer = o3d.visualization.rendering.OffscreenRenderer(W, H)
    renderer.scene.set_background(np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32))
    renderer.scene.scene.set_sun_light([0.4, -0.6, -0.7], [1, 1, 1], 60000)
    renderer.scene.scene.enable_sun_light(True)
    renderer.scene.view.set_post_processing(False)   # disable tone mapping, keeps colours saturated

    for i, (pcd, size) in enumerate(layers):
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = float(size)
        renderer.scene.add_geometry(f"layer{i}", pcd, mat)

    base = np.asarray(layers[0][0].points)
    lo, hi = base.min(axis=0), base.max(axis=0)
    center = (lo + hi) / 2.0
    radius = np.linalg.norm(hi - lo) / 2.0
    direction = np.array([0.78, -0.95, 0.52])
    direction /= np.linalg.norm(direction)
    eye = center + direction * radius * 2.1
    renderer.setup_camera(50.0, center, eye, [0, 0, 1])

    img = renderer.render_to_image()
    o3d.io.write_image(str(path), img)
    return path


def main():
    o3d.utility.random.seed(0)          # fix surface sampling for reproducibility
    model, scan, labels = load_all()
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    records = build_records(model, scan, labels, settings)
    n = len(scan)
    gt_el = gt_element_index(records, n)
    evaluated = gt_el >= 0

    owners = {
        "Container + openings first (FCFS)": arbitrate_fcfs(records, n, LIB_ORDER),
        "Centre-distance arbitration": arbitrate(score_matrix(records, scan)),
        "Surface-distance arbitration": arbitrate(score_matrix_surface(records, scan)),
    }

    # (1) ground truth: colour by element type
    gt_color = np.tile(to_rgb(GREY), (n, 1))
    for r in records:
        if r["etype"] in TYPE_COLOR:
            gt_color[r["gt"]] = to_rgb(TYPE_COLOR[r["etype"]])

    cam_dir = np.array([0.78, -0.95, 0.52])
    cam_dir /= np.linalg.norm(cam_dir)
    base_grey = make_pcd(scan, np.tile(to_rgb(GREY), (n, 1)))

    panels = [("Ground truth (by element type)",
               [(make_pcd(scan, gt_color), 2.5)], "gt")]

    for name, owner in owners.items():
        acc = np.mean(owner[evaluated] == gt_el[evaluated]) * 100
        wrong = (owner != gt_el) & evaluated
        panels.append((
            f"{name}   {acc:.2f}%   (red = wrong, {int(wrong.sum()):,} pts)",
            [(base_grey, 2),
             (make_pcd(scan[wrong] + cam_dir * 0.02,
                       np.tile(to_rgb(BAD), (int(wrong.sum()), 1))), 2.5)],
            name.split()[0].lower()))

    print("Rendering ...")
    imgs, titles = [], []
    for title, layers, tag in panels:
        png = ROOT / f"_panel_{tag}.png"
        render(layers, png)
        imgs.append(plt.imread(png))
        titles.append(title)
        print(f"  {tag} done")

    # 2x2 panels + a legend strip at the bottom (captions below each panel)
    fig = plt.figure(figsize=(15, 10.4), dpi=150)
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.08],
                          hspace=0.16, wspace=0.05)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img)
        ax.set_xlabel(title, fontsize=12, labelpad=8)
        ax.tick_params(left=False, bottom=False,
                       labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # legend for the ground-truth type colours
    type_names = ["IfcWall", "IfcSlab", "IfcDoor", "IfcWindow"]
    handles = [Patch(facecolor=TYPE_COLOR[t], edgecolor="none",
                     label=t.replace("Ifc", "")) for t in type_names]
    lax = fig.add_subplot(gs[2, :])
    lax.axis("off")
    lax.legend(handles=handles, loc="center", ncol=4, frameon=False,
               fontsize=12, handlelength=1.2, columnspacing=2.4)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "compare_strategies.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out.relative_to(ROOT)}")

    for _, _, tag in panels:
        (ROOT / f"_panel_{tag}.png").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
