# Open3D Poisson disk 加密采样 -> model_dense.ply (米制, 含面法向)
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path.home() / "bop_datasets" / "itodd"
PROJ = Path.home() / "itodd_pcl"

verts, faces = [], []
with open(ROOT / "models" / "obj_000025.ply") as f:
    for line in f:
        if line.strip() == "end_header":
            break
    for line in f:
        t = line.split()
        if len(t) == 6:
            verts.append([float(x) for x in t[:3]])
        elif len(t) == 4:
            faces.append([int(x) for x in t[1:4]])

V = np.asarray(verts)
F = np.asarray(faces)
print(f"原始网格: {len(V)} 顶点 {len(F)} 面")

o3d_mesh = o3d.geometry.TriangleMesh(
    o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
pcd = o3d_mesh.sample_points_poisson_disk(
    number_of_points=40000, init_factor=5, use_triangle_normal=True)

pts = np.asarray(pcd.points) / 1000.0
nrm = np.asarray(pcd.normals)
print(f"加密后: {len(pts)} 点, 法向模长范围 "
      f"[{np.linalg.norm(nrm, axis=1).min():.3f}, {np.linalg.norm(nrm, axis=1).max():.3f}]")

pcd.points = o3d.utility.Vector3dVector(pts)
pcd.normals = o3d.utility.Vector3dVector(nrm)
out = PROJ / "model_dense.ply"
# 按 PCL 兼容格式手写 ASCII PLY (property float, 与 VCGLIB 输出一致)
with open(out, "w") as f:
    f.write("ply\nformat ascii 1.0\n"
            f"element vertex {len(pts)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\n"
            "end_header\n")
    for p, n in zip(pts, nrm):
        f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
print(f"已写 {out}")
