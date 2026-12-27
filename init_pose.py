# 粗定位初值: 足迹内 3 最大封闭孔域(1 中心孔 + 2 安装孔) -> 平移 + yaw -> 6D 初值
# 只用已有深度分割结果(mask_labels.png + objB_mask.png), 无 chamfer
# 输出: init_poses.json + gear_i.pcd(实例点云) + 初值质量报告
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path.home() / "bop_datasets" / "itodd"
PROJ = Path.home() / "itodd_pcl"
scene = ROOT / "val" / "000001"
im_id = 3
THICK_HALF = 0.00284   # 模型半厚 2.84mm (米)
N_TOOTH = 12           # obj_25 对称数(仅用于报告的旋转误差取对称min)
HOLES_CAD = np.array([[0.0, -14.0], [0.0, 14.0]])   # 模型系安装孔 (CAD 实测, mm)


def save_pcd(path, P):
    with open(path, "w") as f:
        f.write(f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
                f"COUNT 1 1 1\nWIDTH {len(P)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
                f"POINTS {len(P)}\nDATA ascii\n")
        for p in P:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")


# ---- 1. 深度反投影 + 板子平面拟合(2mm 门控精化) ----
cam = json.load(open(scene / "scene_camera.json"))[str(im_id)]
K = np.array(cam["cam_K"]).reshape(3, 3)
ds = float(cam.get("depth_scale", 1.0))
depth = np.array(Image.open(scene / "depth" / f"{im_id:06d}.tif"), np.float32)
v, u = np.nonzero(depth > 0)
z = depth[v, u] * ds / 1000.0
P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)


def ransac_plane(Pt, iters=300, thr=0.005, seed=0):
    r = np.random.default_rng(seed)
    sub = Pt[r.choice(len(Pt), min(100000, len(Pt)), replace=False)]
    best = None
    for _ in range(iters):
        i = r.choice(len(sub), 3, replace=False)
        n = np.cross(sub[i[1]] - sub[i[0]], sub[i[2]] - sub[i[0]])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n /= ln
        d = -n @ sub[i[0]]
        c = (np.abs(sub @ n + d) < thr).sum()
        if best is None or c > best[0]:
            best = (c, n, d)
    A = np.hstack([sub[np.abs(sub @ best[1] + best[2]) < thr], np.ones(best[0])[:, None]])
    eq = np.linalg.eigh(A.T @ A)[1][:, 0]
    eq /= np.linalg.norm(eq[:3])
    if np.percentile(Pt @ eq[:3] + eq[3], 95) < 0:
        eq = -eq
    return eq


board = ransac_plane(P)
for _ in range(3):
    s = P @ board[:3] + board[3]
    pure = s < 0.002
    A2 = np.hstack([P[pure], np.ones(pure.sum())[:, None]])
    eq2 = np.linalg.eigh(A2.T @ A2)[1][:, 0]
    eq2 /= np.linalg.norm(eq2[:3])
    if np.percentile(P @ eq2[:3] + eq2[3], 95) < 0:
        eq2 = -eq2
    board = eq2
n0, d0 = board[:3], board[3]
sigma = P @ n0 + d0
print(f"板子平面: n={np.round(n0,4)}, d={d0:.4f}")


def px_to_board(uu, vv):
    """像素 -> 射线 -> 板子平面交点"""
    ray = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], 1)
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    s = -d0 / (ray @ n0)
    return ray * s[:, None]


def rot_axis(axis, ang):
    """Rodrigues 轴角 -> 3x3"""
    k = axis / np.linalg.norm(axis)
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * (Kx @ Kx)


# ---- 2. 逐齿轮: 3 最大封闭孔域 = 1 中心孔 + 2 安装孔 ----
objB = cv2.imread(str(PROJ / "objB_mask.png"), cv2.IMREAD_UNCHANGED)
lab_img = cv2.imread(str(PROJ / "mask_labels.png"), cv2.IMREAD_UNCHANGED)
contours = [c for c in cv2.findContours(objB, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            if cv2.contourArea(c) > 2000]

gts = json.load(open(scene / "scene_gt.json"))[str(im_id)]


def project(t_mm):
    x, y, zz = t_mm
    return K[0, 0] * x / zz + K[0, 2], K[1, 1] * y / zz + K[1, 2]


gt_list = [{"uv": project(g["cam_t_m2c"]), "R": g["cam_R_m2c"], "t": g["cam_t_m2c"]} for g in gts]

init_out = []
for gi, cnt in enumerate(contours):
    mask_in = np.zeros(objB.shape, np.uint8)
    cv2.drawContours(mask_in, [cnt], -1, 255, -1)
    px_per_mm = np.sqrt(cv2.contourArea(cnt) / np.pi) / (0.98 * 24.25)

    # 孔域: 足迹内非齿顶平面的连通域, 按面积取前 3 (1 大 = 中心孔, 2 小 = 安装孔)
    holes_bin = ((mask_in > 0) & (lab_img != 2)).astype(np.uint8)
    n_c, lbl_c = cv2.connectedComponents(holes_bin)
    comps = []
    for i in range(1, n_c):
        area = int((lbl_c == i).sum())
        if area < 30:
            continue
        ys, xs = np.nonzero(lbl_c == i)
        comps.append((area, xs.mean(), ys.mean()))
    comps.sort(reverse=True)
    print(f"齿轮{gi}: 孔域候选 {[(a, round(x), round(y)) for a, x, y in comps[:6]]}")

    fail = None
    if len(comps) < 3:
        fail = f"孔域不足 3 个({len(comps)})"
    else:
        (a1, bx1, by1), (a2, hx1, hy1), (a3, hx2, hy2) = comps[0], comps[1], comps[2]
        if a1 < 3 * a2:
            fail = f"面积层级不符: {a1}/{a2}/{a3} (大孔应 >3×次孔)"
        elif not (0.5 * a2 <= a3 <= 2.0 * a2):
            fail = f"两小孔面积不近: {a2} vs {a3}"
        else:
            # 大圆心 = 中心孔质心; 校验两小孔连线过圆心
            mid_off = np.hypot((hx1 + hx2) / 2 - bx1, (hy1 + hy2) / 2 - by1) / px_per_mm
            if mid_off >= 3.0:
                fail = f"两小孔连线偏离大圆心 {mid_off:.2f}mm >= 3.0"
    if fail:
        print(f"  FAIL: {fail} — 跳过")
        continue

    # 平移: 大圆心 -> 板面 -> 抬半厚
    bore2d = px_to_board(np.array([bx1]), np.array([by1]))[0]
    t = bore2d + n0 * THICK_HALF
    # 翻面: 中心 vs 环带 σ 凹陷测试 (孔开口朝相机 = 底面朝上)
    rr_mm = np.hypot(u - bx1, v - by1) / px_per_mm
    inside = (mask_in[v, u] > 0)
    c_pts = inside & (rr_mm < 6.0)
    r_pts = inside & (rr_mm > 8.5) & (rr_mm < 15.0)
    dep = float(sigma[r_pts].mean() - sigma[c_pts].mean())
    sz = -1.0 if dep > 0.1e-3 else 1.0
    print(f"  大圆心px=({bx1:.0f},{by1:.0f}) 面积{a1} 小孔({a2},{a3}) "
          f"凹陷{dep*1000:.2f}mm -> sz={sz:.0f}")
    # R: 坐标定义直接构造 —— 模型 z -> sz*n0, 模型 y -> 孔连线, 右手系(无角度搜索)
    h1 = px_to_board(np.array([hx1]), np.array([hy1]))[0]
    h2 = px_to_board(np.array([hx2]), np.array([hy2]))[0]
    c3 = sz * n0
    w = h2 - h1
    w = w - (w @ c3) * c3
    w /= np.linalg.norm(w)          # 孔连线投影到板面切平面
    c2 = w                           # 模型 y -> 孔连线
    c1 = np.cross(c2, c3)            # 右手系补 x 轴
    R = np.stack([c1, c2, c3], axis=1)
    # 平移用两孔 3D 中点(CAD 两孔对置, 中点即轴心)
    t = (h1 + h2) / 2.0 + n0 * THICK_HALF
    # 闭式验收: 模型孔经 R|t 变换后与实测 h1/h2 的 3D 距离(mm)
    err1 = float(np.linalg.norm(R @ np.array([0, -0.014, -0.0023]) + t - h1)) * 1000
    err2 = float(np.linalg.norm(R @ np.array([0, 0.014, -0.0023]) + t - h2)) * 1000
    print(f"  det(R)={np.linalg.det(R):+.3f}  孔3D投影误差: {err1:.2f}/{err2:.2f} mm")
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    # 匹配最近 GT + 误差报告
    d2 = sorted((np.hypot(hx1 - g["uv"][0], hy1 - g["uv"][1]), k) for k, g in enumerate(gt_list))
    _, gk = d2[0]
    gt = gt_list[gk]
    R_gt = np.array(gt["R"]).reshape(3, 3)
    t_gt = np.array(gt["t"]) / 1000.0
    terr = float(np.linalg.norm(t - t_gt)) * 1000
    rerr_min = 1e9
    for kk in range(N_TOOTH):
        Sk = rot_axis(np.array([0, 0, 1.0]), 2 * np.pi * kk / N_TOOTH)
        dR = R.T @ (R_gt @ Sk)
        rerr_min = min(rerr_min, np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    init_out.append({"gear": gi, "gt_index": gk, "T_init": T.tolist(), "T_gt":
                     (np.hstack([R_gt, t_gt[:, None]]).tolist() + [[0, 0, 0, 1]])})
    print(f"  -> GT{gk}: 平移误差 {terr:.2f} mm, 旋转误差(对称) {rerr_min:.2f}°")
    # 实例点云(剔除透孔板子点, 避免 ICP 把孔壁拉到 bogus 点上)
    sel2 = (mask_in[v, u] > 0) & (sigma < 8e-3)
    keep = np.ones(sel2.sum(), bool)
    d3 = np.linalg.norm(P[sel2] - bore2d, axis=1)
    keep &= ~((d3 < 7.5e-3) & (sigma[sel2] < 4e-3))
    save_pcd(PROJ / f"gear_{gi}.pcd", P[sel2][keep])
    print(f"  实例点云 {keep.sum()} 点(剔除透孔点 {int((~keep).sum())})")

json.dump(init_out, open(PROJ / "init_poses.json", "w"), indent=1)
print(f"已写 init_poses.json + {len(init_out)} 个点云")
