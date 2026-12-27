# CAD 孔洞雕刻 v2: 中心孔(免旋转) + 安装孔(齿相位匹配得旋转角)
# 依据: 我们的分割足迹 + obj_25 CAD 几何, 全程不用 GT
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.signal import find_peaks, savgol_filter

ROOT = Path.home() / "bop_datasets" / "itodd"
PROJ = Path.home() / "itodd_pcl"
scene = ROOT / "val" / "000001"
im_id = 3

# ---- 1. CAD 几何提取 ----
verts = []
with open(ROOT / "models" / "obj_000025.ply") as f:
    for line in f:
        if line.strip() == "end_header":
            break
    for line in f:
        t = line.split()
        if len(t) == 6:
            verts.append([float(x) for x in t[:3]])
V = np.array(verts)
r = np.linalg.norm(V[:, :2], axis=1)
R_outer = r.max()
bore_r = float(np.median(r[(r < 8) & (r > 5)]))          # 中心孔圆柱半径
mount = V[(V[:, 2] < -1.9) & (r > 8)]                     # 安装孔圆柱面(底部盲孔特征)
mr = np.linalg.norm(mount[:, :2], axis=1)
mount = mount[mr > 10]                                    # 排除中心孔
# 按角度排序, 找最大角间隙切成 2 组(两个安装孔圆柱是紧凑弧段)
ang = np.arctan2(mount[:, 1], mount[:, 0])
order = np.argsort(ang)
a_sorted = ang[order]
gaps = np.diff(np.concatenate([a_sorted, [a_sorted[0] + 2 * np.pi]]))
cut = int(np.argmax(gaps)) + 1
g1 = mount[order[:cut]]
g2 = mount[order[cut:]]
groups = [g for g in (g1, g2) if len(g) >= 6]


def fit_circle(pts):
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([x * x + y * y, x, y, np.ones_like(x)], 1)
    _, _, vh = np.linalg.svd(A)
    a, b, c, d = vh[-1]
    return np.array([-b / 2 / a, -c / 2 / a]), float(np.sqrt(max((b * b + c * c) / (4 * a * a) - d / a, 0.01)))


mount_geom = []
for g in groups:
    g = np.array(g)
    cen, rad = fit_circle(g[:, :2])
    if rad < 5.0:  #  Sanity: 安装孔应是毫米级小孔
        mount_geom.append((cen, rad))
print(f"CAD: 外半径 {R_outer:.2f}mm, 中心孔 r={bore_r:.2f}mm, "
      f"安装孔 {[(tuple(np.round(c, 1)), round(r_, 2)) for c, r_ in mount_geom]}")

# CAD 齿尖角(用于相位匹配): 外轮廓 r>R_outer*0.98 的顶点
tips_cad = V[r > R_outer * 0.98]
ang_cad = np.sort(np.arctan2(tips_cad[:, 1], tips_cad[:, 0]))
# 合并近角点(每齿可能多个顶点到半径)
merged = [ang_cad[0]]
for a in ang_cad[1:]:
    if abs(a - merged[-1]) < 0.1:
        continue
    merged.append(a)
ang_cad = np.array(merged)

# ---- 2. 我们的分割足迹 ----
objB = cv2.imread(str(PROJ / "objB_mask.png"), cv2.IMREAD_UNCHANGED)
gt = np.zeros(objB.shape, np.uint8)
for f in sorted((scene / "mask_visib").glob(f"{im_id:06d}_*.png")):
    gt |= (cv2.imread(str(f), cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)


def iou(a, b):
    a = (a > 0).astype(np.uint8)
    inter = int((a & b).sum())
    return inter / max(int((a | b).sum()), 1), inter / max(int(b.sum()), 1), inter / max(int(a.sum()), 1)


def tip_angles(pts):
    """足迹轮廓 -> 质心 -> 极角半径 -> 平滑 -> 齿尖角"""
    c = pts.mean(0)
    th = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    rr = np.linalg.norm(pts - c, axis=1)
    o = np.argsort(th)
    th, rr = th[o], rr[o]
    th_ext = np.concatenate([th - 2 * np.pi, th, th + 2 * np.pi])
    rr_ext = np.tile(rr, 3)
    win = 15 if len(rr) > 15 else len(rr) // 2 * 2 - 1
    rs = savgol_filter(rr_ext, win, 3)[len(rr):2 * len(rr)]
    tips, _ = find_peaks(rs, distance=len(rr) // 24, prominence=(rs.max() - rs.min()) * 0.15)
    return np.sort(th[tips])


carved = objB.copy()
for cnt in cv2.findContours(objB, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
    if cv2.contourArea(cnt) < 2000:
        continue
    pts = cnt[:, 0, :].astype(float)
    M = cv2.moments(cnt)
    c0 = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
    scale = np.sqrt(cv2.contourArea(cnt) / np.pi) / R_outer
    # 中心孔(轴对称, 免相位)
    cv2.circle(carved, (int(round(c0[0])), int(round(c0[1]))), max(int(round(bore_r * scale)), 2), 0, -1)
    # 安装孔: 齿尖角相位匹配求旋转角
    tips = tip_angles(pts)
    best = None
    for flip in (1, -1):                     # 试两种手性(零件正放/反放)
        for k in range(len(tips)):
            d = tips - flip * (np.roll(ang_cad, k)[:len(tips)])
            d = (d + np.pi) % (2 * np.pi) - np.pi
            alpha = np.arctan2(np.sin(d).mean(), np.cos(d).mean())
            score = np.abs((d - alpha + np.pi) % (2 * np.pi) - np.pi).sum()
            if best is None or score < best[0]:
                best = (score, alpha, flip, k)
    _, alpha, flip, _ = best
    for cen, rad in mount_geom:
        ang = np.arctan2(cen[1], cen[0]) * flip + alpha
        d = np.linalg.norm(cen)
        px = c0[0] + scale * d * np.cos(ang)
        py = c0[1] + scale * d * np.sin(ang)
        cv2.circle(carved, (int(round(px)), int(round(py))), max(int(round(rad * scale)), 1), 0, -1)

i0 = iou(objB, gt)
i1 = iou(carved, gt)
print(f"[CAD雕刻全量] 前 IoU={i0[0]:.4f} precision={i0[2]:.4f}")
print(f"[CAD雕刻全量] 后 IoU={i1[0]:.4f} precision={i1[2]:.4f} recall={i1[1]:.4f} (oracle 上限 0.9878)")

gray = cv2.imread(str(scene / "gray" / f"{im_id:06d}.tif"), cv2.IMREAD_GRAYSCALE)
vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
k3 = np.ones((3, 3), np.uint8)
for m, col in ((objB, (0, 0, 255)), (carved, (0, 255, 0)), (gt, (255, 0, 0))):
    mm = (m > 0).astype(np.uint8)
    vis[(mm - cv2.erode(mm, k3)) > 0] = col
cv2.imwrite(str(PROJ / "cadcarve_view.png"), vis)
cv2.imwrite(str(PROJ / "objB_cadcarved.png"), carved)
print(f"可视化 -> {PROJ / 'cadcarve_view.png'} (红=雕刻前 绿=雕刻后 蓝=GT)")
