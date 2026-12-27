# CAD 模型可视化（无头环境, matplotlib 软件渲染）
# 用法: python3 viz_cad.py [obj_id]        单模型三视角
#       python3 viz_cad.py --all           28 模型顶视画廊
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

MODELS = Path.home() / "bop_datasets" / "itodd" / "models"


def parse_ply(path):
    verts, faces = [], []
    with open(path) as f:
        n_v = n_f = 0
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "element" and t[1] == "vertex":
                n_v = int(t[2])
            elif t[0] == "element" and t[1] == "face":
                n_f = int(t[2])
            elif t[0] == "format" and "ascii" not in t[1]:
                raise SystemExit(f"只支持 ASCII PLY: {path}")
            elif t[0] == "end_header":
                break
        for _ in range(n_v):
            verts.append([float(x) for x in f.readline().split()[:3]])
        for _ in range(n_f):
            faces.append([int(x) for x in f.readline().split()[1:4]])
    return verts, faces


def render_model(ax, verts, faces, title="", elev=25, azim=-60, cull=None):
    """cull: None=双面渲染; 'top'=只画上表面(法向+z); 'bottom'=只画下表面"""
    V = np.asarray(verts)
    F = np.asarray(faces)
    if cull is not None:
        nvec = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        cent = V[F].mean(axis=1)
        outward = (np.einsum("ij,ij->i", nvec, cent - cent.mean(0)) > 0).mean()
        nz = nvec[:, 2] * (1.0 if outward > 0.5 else -1.0)
        keep = nz > 0 if cull == "top" else nz < 0
        F = F[keep]
    tris = V[F]
    mesh = Poly3DCollection(tris, facecolor="#7FB3D5", edgecolor="#1B4F72",
                            linewidths=0.3, alpha=0.95)
    ax.add_collection3d(mesh)
    pts = V.tolist()
    ax.set_xlim(min(p[0] for p in pts), max(p[0] for p in pts))
    ax.set_ylim(min(p[1] for p in pts), max(p[1] for p in pts))
    ax.set_zlim(min(p[2] for p in pts), max(p[2] for p in pts))
    ax.set_box_aspect((max(p[0] for p in pts) - min(p[0] for p in pts),
                       max(p[1] for p in pts) - min(p[1] for p in pts),
                       max(p[2] for p in pts) - min(p[2] for p in pts)))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x [mm]", labelpad=6)
    ax.set_ylabel("y [mm]", labelpad=6)
    ax.set_zlabel("z [mm]", labelpad=4)
    ax.set_title(title, fontsize=11)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        fig = plt.figure(figsize=(24, 15))
        for i in range(1, 29):
            path = MODELS / f"obj_{i:06d}.ply"
            try:
                v, f = parse_ply(path)
            except Exception as e:
                print(f"obj_{i:06d}: {e}")
                continue
            ax = fig.add_subplot(4, 7, i, projection="3d")
            render_model(ax, v, f, title=f"obj_{i:06d}", elev=85, azim=-90)
        fig.tight_layout()
        out = Path.home() / "itodd_pcl" / "cad_gallery.png"
        fig.savefig(out, dpi=70, bbox_inches="tight")
        print(f"画廊 -> {out}")
        return

    obj_id = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    path = MODELS / f"obj_{obj_id:06d}.ply"
    v, f = parse_ply(path)
    print(f"{path.name}: {len(v)} 顶点 {len(f)} 面")

    fig = plt.figure(figsize=(20, 7))
    specs = [("perspective", 25, -60, None), ("top (teeth)", 89.9, -90, "top"),
             ("bottom (blind holes)", -89.9, 90, "bottom")]
    for i, (title, elev, azim, cull) in enumerate(specs, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        render_model(ax, v, f, title=f"obj_{obj_id:06d} {title}", elev=elev, azim=azim, cull=cull)
    fig.tight_layout()
    out = Path.home() / "itodd_pcl" / f"cad_obj{obj_id:06d}_views.png"
    fig.savefig(out, dpi=90, bbox_inches="tight")
    print(f"三视角 -> {out}")


if __name__ == "__main__":
    main()
