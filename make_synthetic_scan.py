"""
Generate a synthetic scan from an IFC model.

Each element is parsed into a triangle mesh and sampled uniformly by area,
so the resulting cloud resembles a laser scan while every point keeps an
exact ground-truth label (the instance it was sampled from).

Outputs (under data/):
  synthetic_scan.ply  — coloured cloud for visual inspection
  synthetic_scan.npz  — points + instance labels (ground truth)
"""

from pathlib import Path

import numpy as np
import ifcopenshell
import ifcopenshell.geom
import open3d as o3d

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
IFC_PATH = DATA / "AC20-FZK-Haus.ifc"
N_POINTS_PER_SQM = 200  # sampling density (points per square metre)


def explore_ifc(ifc):
    """Step 1: inspect which building elements the IFC file contains."""
    element_types = ["IfcWall", "IfcSlab", "IfcDoor", "IfcWindow",
                     "IfcBeam", "IfcColumn", "IfcRoof", "IfcStair",
                     "IfcRailing", "IfcFurnishingElement"]
    print("=== IFC element counts (the design intent of the BIM) ===")
    total = {}
    for t in element_types:
        items = ifc.by_type(t)
        if items:
            total[t] = items
            print(f"  {t:25s}: {len(items)}")
    return total


def element_to_mesh(element, settings):
    """Step 2: parse one element into a triangle mesh with IfcOpenShell."""
    try:
        shape = ifcopenshell.geom.create_shape(settings, element)
        verts = np.array(shape.geometry.verts).reshape(-1, 3)   # (N,3) vertices
        faces = np.array(shape.geometry.faces).reshape(-1, 3)   # (M,3) face indices
        if len(verts) == 0 or len(faces) == 0:
            return None
        return verts, faces
    except Exception:
        return None  # some elements have no geometry (e.g. purely semantic objects)


def mesh_to_pointcloud(verts, faces, n_points):
    """Step 3: sample points uniformly on the mesh surface, simulating what a
    laser scanner sees."""
    mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(verts),
        triangles=o3d.utility.Vector3iVector(faces))
    pcd = mesh.sample_points_uniformly(number_of_points=max(n_points, 50))
    return np.asarray(pcd.points)


def main():
    o3d.utility.random.seed(0)      # fix sampling randomness for reproducibility
    ifc = ifcopenshell.open(str(IFC_PATH))
    elements = explore_ifc(ifc)

    # USE_WORLD_COORDS: place elements in the building's global coordinates
    # (otherwise every wall sits at the origin)
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    all_points, all_labels = [], []
    print("\n=== Extracting geometry and sampling each element ===")
    for etype, items in elements.items():
        for idx, el in enumerate(items):
            geo = element_to_mesh(el, settings)
            if geo is None:
                continue
            verts, faces = geo
            area = o3d.geometry.TriangleMesh(
                vertices=o3d.utility.Vector3dVector(verts),
                triangles=o3d.utility.Vector3iVector(faces)).get_surface_area()
            n = int(area * N_POINTS_PER_SQM)
            pts = mesh_to_pointcloud(verts, faces, n)
            all_points.append(pts)
            all_labels += [f"{etype}_{idx}"] * len(pts)  # each point's "ground truth"
        print(f"  {etype:25s} cumulative points: "
              f"{sum(len(p) for p in all_points)}")

    points = np.vstack(all_points)
    labels = np.array(all_labels)
    print(f"\nSynthetic cloud: {len(points)} points covering "
          f"{len(set(labels))} element instances")

    # save: cloud + labels (used directly by the assignment experiments)
    np.savez_compressed(DATA / "synthetic_scan.npz",
                        points=points, labels=labels)
    print("Saved synthetic_scan.npz (points + labels)")

    # colour by element type and export a PLY for Open3D / CloudCompare
    palette = {"IfcWall": [0.7, 0.7, 0.7], "IfcSlab": [0.4, 0.4, 0.9],
               "IfcDoor": [0.9, 0.5, 0.1], "IfcWindow": [0.2, 0.8, 0.9],
               "IfcRoof": [0.8, 0.2, 0.2], "IfcColumn": [0.2, 0.7, 0.2],
               "IfcBeam": [0.9, 0.9, 0.2], "IfcStair": [0.6, 0.3, 0.7],
               "IfcRailing": [0.3, 0.9, 0.5], "IfcFurnishingElement": [0.5, 0.5, 0.2]}
    label_type = np.array([l.rsplit("_", 1)[0] for l in labels])
    colors = np.array([palette.get(t, [0.5, 0.5, 0.5]) for t in label_type])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(DATA / "synthetic_scan.ply"), pcd)
    print("Saved synthetic_scan.ply (open it in Open3D or CloudCompare)")


if __name__ == "__main__":
    main()
