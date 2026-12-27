# 锚点样条轮廓精修: 齿尖(凸)/齿谷(凹)曲率极值点 = 不动点(超大权重),
# 齿侧等中间点 = 拟合点(普通权重 + 平滑), splprep 一次成型
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.signal import find_peaks, savgol_filter

ROOT = Path.home() / "bop_datasets" / "itodd"
PROJ = Path.home() / "itodd_pcl"
scene = ROOT / "val" / "000001"
im_id = 3

mask = cv2.imread(str(PROJ / "objB_mask.png"), cv2.IMREAD_UNCHANGED)

gt = np.zeros(mask.shape, np.uint8)
for f in sorted((scene / "mask_visib").glob(f"{im_id:06d}_*.png")):
    gt |= (cv2.imread(str(f), cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)


def iou(a, b):
    a = (a > 0).astype(np.uint8)
    inter = int((a & b).sum())
    return inter / max(int((a | b).sum()), 1), inter / max(int(b.sum()), 1), inter / max(int(a.sum()), 1)


def extrema_points(pts):
    """曲率极值检测: 平滑轮廓 -> 转向角变化率 -> 凸峰(齿尖) / 凹峰(齿谷)"""
    n = len(pts)
    w15 = 15 if n > 15 else (n // 2 * 2 - 1)
    w11 = 11 if n > 11 else (n // 2 * 2 - 1)
    x = savgol_filter(pts[:, 0], w15, 3)
    y = savgol_filter(pts[:, 1], w15, 3)
    dx, dy = np.gradient(x), np.gradient(y)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    curv = (dx * ddy - dy * ddx) / np.maximum(dx * dx + dy * dy, 1e-12) ** 1.5
    curv = savgol_filter(curv, w11, 3)
    dist = max(n // 24, 5)
    prom = np.std(curv) * 0.6
    tips, _ = find_peaks(curv, distance=dist, prominence=prom)
    valls, _ = find_peaks(-curv, distance=dist, prominence=prom)
    return np.sort(np.concatenate([tips, valls])), len(tips)


contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
# 先把孔洞轮廓收好(透孔区域=板子, 不应计入物体面积)
holes = np.zeros_like(mask)
for i, c in enumerate(contours):
    if hier[0][i][3] >= 0 and cv2.contourArea(c) > 20:  # 有父轮廓=孔
        cv2.drawContours(holes, [c], -1, 255, -1)
n_hole_px = int((holes > 0).sum())

refined = np.zeros_like(mask)
stats = []
for i, cnt in enumerate(contours):
    if hier[0][i][3] >= 0 or cv2.contourArea(cnt) < 2000:  # 只精修外层齿轮
        continue
    pts = cnt[:, 0, :].astype(float)
    anchors, n_tips = extrema_points(pts)
    # 权重: 锚点 1e6(不动点), 其余 1(拟合点)
    w = np.ones(len(pts))
    w[anchors] = 1e6
    tck, _ = splprep([pts[:, 0], pts[:, 1]], w=w, s=len(pts) * 1.2, per=1, k=3)
    u = np.linspace(0, 1, 3000)
    xy = np.stack(splev(u, tck), 1).astype(np.int32)
    cv2.fillPoly(refined, [xy], 255)
    stats.append((len(pts), len(anchors), n_tips))

refined[holes > 0] = 0  # 孔洞 carve 回来: 透孔见板底, 归板子不算物体
print(f"孔洞像素合计 {n_hole_px} (中心孔+安装孔×5)")

i0 = iou(mask, gt)
i1 = iou(refined, gt)
print("齿轮: (轮廓点数, 锚点数, 齿尖数)")
for s in stats:
    print(f"  {s}")
print(f"[精修前] IoU={i0[0]:.4f} recall={i0[1]:.4f} precision={i0[2]:.4f}")
print(f"[精修后] IoU={i1[0]:.4f} recall={i1[1]:.4f} precision={i1[2]:.4f}")

# 可视化: 绿=精修边缘 红=精修前边缘 蓝=GT
gray = cv2.imread(str(scene / "gray" / f"{im_id:06d}.tif"), cv2.IMREAD_GRAYSCALE)
vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
k3 = np.ones((3, 3), np.uint8)
for m, c in ((mask, (0, 0, 255)), (refined, (0, 255, 0)), (gt, (255, 0, 0))):
    mm = (m > 0).astype(np.uint8)
    vis[(mm - cv2.erode(mm, k3)) > 0] = c
cv2.imwrite(str(PROJ / "anchor_spline_view.png"), vis)
print(f"可视化 -> {PROJ / 'anchor_spline_view.png'}")
