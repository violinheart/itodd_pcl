# CAD 边界 + 平面多边形提取
# 核心思路转变: 不再逐像素做"轴向距离分类"(毛糙的根源),
# 而是 1) 平面方程做宽松的轴向门(±3mm, 对拟合位置不敏感)
#      2) 平面占据区用 2D 轮廓多边形(凹包, 含孔)表达 —— 边界判定是横向的
# 物体区域 = 板子外轮廓 - 板子占据区 = 板子上的"孔洞" = 齿轮足迹(天然带中心孔/安装孔)
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

gate_mm = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0   # 板子掩码轴向门
erode_it = int(sys.argv[2]) if len(sys.argv) > 2 else 0       # 物体掩码腐蚀次数

ROOT = Path.home() / "bop_datasets" / "itodd"
PROJ = Path.home() / "itodd_pcl"
scene = ROOT / "val" / "000001"
im_id = 3

# ---- 元数据 ----
cam = json.load(open(scene / "scene_camera.json"))[str(im_id)]
K = np.array(cam["cam_K"]).reshape(3, 3)
dscale = float(cam.get("depth_scale", 1.0))
obj_id = json.load(open(scene / "scene_gt.json"))[str(im_id)][0]["obj_id"]
info = json.load(open(ROOT / "models" / "models_info.json"))
t_mm = float(info[str(obj_id)]["size_z"])  # CAD 厚度
print(f"obj_{obj_id:06d} CAD 厚度 size_z = {t_mm} mm")

# ---- 全分辨率反投影 ----
depth = np.array(Image.open(scene / "depth" / f"{im_id:06d}.tif"), np.float32)
v, u = np.nonzero(depth > 0)
z = depth[v, u] * dscale / 1000.0
P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)


# ---- numpy RANSAC: 只求取向, 不定位(夹层场景内点数目标是退化的) ----
def ransac_plane(P, n_iter=300, thr=0.005, seed=0):
    rng = np.random.default_rng(seed)
    sub = P[rng.choice(len(P), min(100000, len(P)), replace=False)]
    best_inl, best_eq = None, None
    for _ in range(n_iter):
        idx = rng.choice(len(sub), 3, replace=False)
        n = np.cross(sub[idx[1]] - sub[idx[0]], sub[idx[2]] - sub[idx[0]])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n /= ln
        d = -n @ sub[idx[0]]
        inl = np.abs(sub @ n + d) < thr
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl, best_eq = inl, np.append(n, d)
    A = np.hstack([sub[best_inl], np.ones(best_inl.sum())[:, None]])
    eq = np.linalg.eigh(A.T @ A)[1][:, 0]
    eq /= np.linalg.norm(eq[:3])
    if np.percentile(P @ eq[:3] + eq[3], 95) < 0:
        eq = -eq
    return eq


# ---- 板子平面定位: 以 2mm 门(介于板子噪声带与齿顶之间)迭代精化 ----
board = ransac_plane(P)
t = t_mm / 1000.0
for it in range(3):
    s = P @ board[:3] + board[3]
    pure = s < 0.002  # 板子点(无论平面当前停在哪, 板子都在 -3mm 以内, 齿顶在 +2.8 以上)
    A2 = np.hstack([P[pure], np.ones(pure.sum())[:, None]])
    eq2 = np.linalg.eigh(A2.T @ A2)[1][:, 0]
    eq2 /= np.linalg.norm(eq2[:3])
    if np.percentile(P @ eq2[:3] + eq2[3], 95) < 0:
        eq2 = -eq2
    board = eq2
sigma = P @ board[:3] + board[3]
print(f"板子平面: {np.round(board, 4)}")
print(f"sigma 分位(mm): {np.round(np.percentile(sigma, [1, 25, 50, 75, 95, 99]) * 1000, 2)}")

# ---- GT ----
gt = np.zeros(depth.shape, np.uint8)
for f in sorted((scene / "mask_visib").glob(f"{im_id:06d}_*.png")):
    gt |= (cv2.imread(str(f), cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)


def iou(a, b):
    a = (a > 0).astype(np.uint8)
    inter = int((a & b).sum())
    return inter / max(int((a | b).sum()), 1), inter / max(int(b.sum()), 1), inter / max(int(a.sum()), 1)


# ---- 方案 A: 逐像素轴向分类(参考, 预期仍受混合像元带困扰) ----
band = 0.003
clsA = np.full(len(P), 255, np.uint8)
clsA[np.abs(sigma) < band] = 1
clsA[sigma > t + 0.003] = 0
clsA[sigma < -0.005] = 0
maskA = np.zeros(depth.shape, np.uint8)
maskA[v, u] = clsA
iA = iou(maskA == 255, gt)
print(f"[A 逐像素σ带]   IoU={iA[0]:.4f} recall={iA[1]:.4f} precision={iA[2]:.4f}"
      f"  (板子 {(clsA==1).sum()}, 物体 {(clsA==255).sum()}, 无效 {(clsA==0).sum()})")

# ---- 方案 B: 平面多边形(凹包+孔洞层级) ----
# 掩码语义: 白 = 可见且 sigma<5mm(板子+混合环,  generous 门保住拓扑)
#          黑 = 齿顶/齿壁上部/飞点 -> 齿轮足迹成为板子上的封闭孔洞
gate = gate_mm / 1000.0
m = np.zeros(depth.shape, np.uint8)
sel = sigma < gate
m[v[sel], u[sel]] = 255
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
H = hier[0]
levels = {}
for i in range(len(contours)):
    p, l = H[i][3], 0
    while p >= 0:
        l += 1
        p = H[p][3]
    levels[i] = l
# 嵌套填充: 偶数层=板子可见面(白), 奇数层=物体(黑), 子轮廓后画覆盖父
board_region = np.zeros_like(m)
hull = np.zeros_like(m)
for i in sorted(range(len(contours)), key=lambda k: levels[k]):
    if levels[i] == 1 and cv2.contourArea(contours[i]) < 2000:
        continue  # 小黑 speck 当板子
    color = 255 if levels[i] % 2 == 0 else 0
    cv2.drawContours(board_region, [contours[i]], -1, color, -1)
    if levels[i] == 0 and cv2.contourArea(contours[i]) >= 2000:
        cv2.drawContours(hull, [contours[i]], -1, 255, -1)
objB = cv2.bitwise_and(hull, cv2.bitwise_not(board_region))
if erode_it > 0:
    objB = cv2.erode(objB, np.ones((3, 3), np.uint8), iterations=erode_it)
cv2.imwrite(str(PROJ / "objB_mask.png"), objB)  # 供 anchor_spline.py 精修
n_lvl1 = sum(1 for i in range(len(contours)) if levels[i] == 1 and cv2.contourArea(contours[i]) >= 2000)
board_frac = (board_region > 0).sum() / max((depth > 0).sum(), 1)
print(f"[B 平面多边形] 物体孔洞 {n_lvl1} 个, 板子足迹占比 {board_frac * 100:.1f}%")
iB = iou(objB, gt)
print(f"[B 平面多边形] IoU={iB[0]:.4f} recall={iB[1]:.4f} precision={iB[2]:.4f}  (物体像素 {int((objB>0).sum())})")

# ---- 可视化 ----
gray = cv2.imread(str(scene / "gray" / f"{im_id:06d}.tif"), cv2.IMREAD_GRAYSCALE)
vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
k3 = np.ones((3, 3), np.uint8)
for mask, color in ((maskA == 255, (0, 0, 255)), (objB, (0, 255, 0)), (gt, (255, 0, 0))):
    m = (mask > 0).astype(np.uint8)
    vis[(m - cv2.erode(m, k3)) > 0] = color
cv2.imwrite(str(PROJ / "cad_boundary_view.png"), vis)
print(f"可视化 -> {PROJ / 'cad_boundary_view.png'} (红=方案A 绿=方案B 蓝=GT)")
