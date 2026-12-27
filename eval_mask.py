# 分割结果 vs GT 掩码评估 + 2D 边缘精修对比
# 用法: ~/miniconda3/envs/bop/bin/python3 eval_mask.py [im_id] [labels.png 路径]
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import splev, splprep

ROOT = Path.home() / "bop_datasets" / "itodd"
PROJ = Path.home() / "itodd_pcl"

im_id = int(sys.argv[1]) if len(sys.argv) > 1 else 3
labels_path = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJ / "mask_labels.png"
scene = ROOT / "val" / "000001"


def iou_stats(a, b):
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union, inter / max(int(b.sum()), 1), inter / max(int(a.sum()), 1)  # IoU, recall, precision


# ---- 1. 我们的分割结果 (0 无效, 1 板子, 2 齿顶, 255 物体)
lab = cv2.imread(str(labels_path), cv2.IMREAD_UNCHANGED)
ours = ((lab == 2) | (lab == 255)).astype(np.uint8)  # 齿顶+齿壁都算物体

# ---- 2. GT: mask_visib 全部实例的并集
gt = np.zeros_like(ours)
n_inst = 0
for f in sorted((scene / "mask_visib").glob(f"{im_id:06d}_*.png")):
    gt |= (cv2.imread(str(f), cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)
    n_inst += 1

i0, r0, p0 = iou_stats(ours, gt)
print(f"[原始分割]  IoU={i0:.4f}  recall={r0:.4f}  precision={p0:.4f}"
      f"  (ours {int(ours.sum())} px, GT {n_inst} instances {int(gt.sum())} px)")

# ---- 3. 2D 边缘精修: 中值滤波 + 闭运算 + 轮廓样条平滑
ref = cv2.medianBlur(ours * 255, 5)
ref = cv2.morphologyEx(ref, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
ref_bin = (ref > 0).astype(np.uint8)

contours, _ = cv2.findContours(ref_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
smooth = np.zeros_like(ref_bin)
kept = 0
for cnt in contours:
    if len(cnt) < 50:  # 碎斑丢弃
        continue
    pts = cnt[:, 0, :].astype(float)
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=len(pts) * 1.5, per=1, k=3)
    u = np.linspace(0, 1, 600)
    x, y = splev(u, tck)
    cv2.fillPoly(smooth, [np.stack([x, y], 1).astype(np.int32)], 1)
    kept += 1

i1, r1, p1 = iou_stats(smooth, gt)
print(f"[2D精修后]  IoU={i1:.4f}  recall={r1:.4f}  precision={p1:.4f}  (kept {kept} contours)")

k3 = np.ones((3, 3), np.uint8)

# ---- 4. 形状拟合版: 齿轮齿尖落在圆上, 对轮廓做代数圆拟合(Kasa 最小二乘)
#      形状先验能把"系统性外扩"整体砍掉, 这正是样条做不到的
def fit_circle(pts):
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([x * x + y * y, x, y, np.ones_like(x)], 1)
    _, _, vh = np.linalg.svd(A)
    a, b, c, d = vh[-1]
    cx, cy = -b / (2 * a), -c / (2 * a)
    r = np.sqrt(max((b * b + c * c) / (4 * a * a) - d / a, 1.0))
    return cx, cy, r

eroded = cv2.erode(ref_bin, k3, iterations=2)  # 先收缩, 吃掉外扩带, 再在其上拟合
contours_e, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
fitted = np.zeros_like(ref_bin)
for cnt in contours_e:
    if len(cnt) < 50:
        continue
    cx, cy, r = fit_circle(cnt[:, 0, :].astype(float))
    cv2.circle(fitted, (int(round(cx)), int(round(cy))), int(round(r)), 1, -1)

i2, r2, p2 = iou_stats(fitted, gt)
print(f"[形状拟合]  IoU={i2:.4f}  recall={r2:.4f}  precision={p2:.4f}")

# ---- 5. 毛糙度: 边缘像素数对比
b0 = int((ours - cv2.erode(ours, k3)).sum())
b1 = int((smooth - cv2.erode(smooth, k3)).sum())
b2 = int((fitted - cv2.erode(fitted, k3)).sum())
print(f"[毛糙度]    边缘像素: 原始 {b0} / 样条 {b1} / 拟合 {b2}")

# ---- 6. 可视化: 红=原始边缘 绿=样条边缘 青=拟合边缘 蓝=GT边缘
gray = cv2.imread(str(scene / "gray" / f"{im_id:06d}.tif"), cv2.IMREAD_GRAYSCALE)
vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
for mask, color in ((ours, (0, 0, 255)), (smooth, (0, 255, 0)),
                    (fitted, (255, 255, 0)), (gt, (255, 0, 0))):
    edge = mask - cv2.erode(mask, k3)
    vis[edge > 0] = color
cv2.imwrite(str(PROJ / "eval_view.png"), vis)
print(f"可视化 -> {PROJ / 'eval_view.png'}")
