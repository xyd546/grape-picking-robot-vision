from __future__ import annotations
"""
从葡萄 mask 里提几何信息（更新版）。

这次没有继续沿用“PCA 主轴 = 我要的果梗方向”这个假设，
而是改成了更贴近当前任务的思路：

1. 先从 mask 里找一个更稳的“果穗主体中心”
   - 不是直接用整串 mask 的普通质心
   - 而是用距离变换后的“内核区域中心”

2. 再在果穗上部轮廓里生成很多候选点
   - 这些候选点不等于“最高点”
   - 也不等于“真正果梗点”
   - 它们只是“可能通向可剪切果梗段”的候选入口

3. 对每个候选点生成一条“可剪切搜索轴”
   - 轴 = 主体中心 C 指向候选点 q 的连线

4. 用评分函数给这些候选轴打分
   - 对称性：这条轴是否比较像把果穗分成左右两半
   - 颈缩性：候选点附近是否像“连接/过渡”的窄区域
   - 可进入性：候选点外侧是否有空间让夹剪一体末端进入
   - 重力一致性：候选轴是否大体符合下垂方向（弱约束）

5. 选分数最高的那条轴，作为“可剪切搜索轴”
   - 注意：这不是“真实生物学果梗轴”
   - 它是“最有希望带你搜到可剪切果梗段”的任务轴

为什么这样改？
因为你前面已经验证出：
- PCA 给出的统计形状轴，经常不等于你真正想找的方向
- 最高点法也很脆弱，容易被肩部、鼓包、遮挡带偏

所以这里直接把目标改成：
“找一条对采摘任务更有用的搜索轴”。
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import cv2
import numpy as np


@dataclass
class CameraIntrinsics:
    """相机内参，只保留当前需要的 4 个参数。"""

    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class GrapeGeometry:
    """
    保存一串葡萄的关键几何信息。

    这里为了尽量少改现有架构，仍然保留了 axis_vector_down / top_point 这些字段名。
    但要注意：

    - axis_vector_down：现在更准确地说是“可剪切搜索轴方向（从搜索点往果穗主体内部）”
    - top_point：现在更准确地说是“最佳候选搜索点 q*”
    - bottom_point：是在这条搜索轴方向上，果穗内部最远的参考点

    这样做的好处是：
    - 现有 pipeline / viz / stem_extract 基本不用大改
    - 你理解代码时，也能逐步从“主轴思路”过渡到“搜索轴思路”
    """

    bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]  # 现在这里保存的是“主体中心 / core center”
    median_depth_m: Optional[float]
    axis_vector_down: np.ndarray
    axis_length_px: float
    top_point: Tuple[int, int]
    bottom_point: Tuple[int, int]
    coarse_stem_center: Tuple[int, int]
    stem_roi_xyxy: Tuple[int, int, int, int]
    estimated_length_m: Optional[float]
    mask: np.ndarray
    score: float
    # 下面这些字段是新加的调试信息，方便你后面分析为什么某条搜索轴被选中
    search_axis_score: float
    symmetry_score: float
    neck_score: float
    free_score: float
    grav_score: float
    candidate_count: int


# ============================================================
# 1. 一些基础小工具
# ============================================================

def compute_mask_centroid(mask: np.ndarray) -> Tuple[int, int]:
    """
    计算 mask 的普通几何中心（质心近似）。

    这里用的是所有前景像素坐标的平均值：
        cx = mean(x)
        cy = mean(y)

    注意：
    这个中心点对葡萄来说很容易被肩部、鼓包、尾巴带偏，
    所以后面的主流程不会直接把它当最终“主体中心”。

    但这个函数仍然保留，作为：
    - 对照参考
    - 当距离变换失败时的兜底结果
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0)
    return int(np.mean(xs)), int(np.mean(ys))


def compute_mask_median_depth(depth_m: Optional[np.ndarray], mask: np.ndarray) -> Optional[float]:
    """
    计算 mask 区域内的中值深度。

    为什么不用单点深度？
    因为单点很容易踩到：
    - 深度空洞
    - 反光
    - 背景缝隙

    所以这里统一用整片 mask 的中值深度，更稳。
    """
    if depth_m is None:
        return None

    vals = depth_m[mask]
    vals = vals[np.isfinite(vals)]
    vals = vals[(vals > 0.0)]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def pixel_to_3d(u: float, v: float, z_m: float, intr: CameraIntrinsics) -> np.ndarray:
    """
    像素点 + 深度 -> 相机坐标系下的 3D 点。

    这份代码目前没有大量用到它，
    但后面你做真实 3D 剪切点时一定会经常用。
    """
    x = (u - intr.cx) * z_m / intr.fx
    y = (v - intr.cy) * z_m / intr.fy
    return np.array([x, y, z_m], dtype=np.float32)


def estimate_real_length_m(
    axis_length_px: float,
    z_m: Optional[float],
    intr: Optional[CameraIntrinsics],
) -> Optional[float]:
    """
    用像素长度 + 中值深度，粗估葡萄真实长度。

    公式本质上还是相似三角形：
        H_real ≈ (H_pixel * Z) / f_y

    注意：
    这里的 H_pixel 已经不是旧版 PCA 主轴长度，
    而是“沿可剪切搜索轴方向，从搜索点到果穗内部最远点”的长度。
    它仍然只是一个粗估值，不是严格的真实长度。
    """
    if z_m is None or intr is None:
        return None
    return float(axis_length_px * z_m / intr.fy)


def mm_to_px(mm: float, z_m: Optional[float], fy: Optional[float]) -> Optional[float]:
    """
    真实尺寸（毫米） -> 当前深度下的像素尺寸。

    例如：
    - 25mm 的偏移，在 0.5m 深度时大概对应多少像素
    - 80mm 宽的 ROI，在当前图像里应该画多宽
    """
    if z_m is None or fy is None or z_m <= 0:
        return None
    return float((mm / 1000.0) * fy / z_m)


# ============================================================
# 2. 新版几何核心：主体中心 / 候选点 / 搜索轴评分
# ============================================================

def compute_core_centroid(mask: np.ndarray, core_ratio: float = 0.45) -> Tuple[Tuple[int, int], np.ndarray, np.ndarray]:
    """
    计算“果穗主体中心（core center）”。

    原理：
    1. 对 mask 做距离变换
    2. 距离大的地方，说明更靠近果穗内部、更远离边界
    3. 这些内部区域组成“内核区域”
    4. 再对内核区域求中心

    这样得到的中心，通常会比“整串 mask 普通质心”更稳，
    因为它不容易被：
    - 上面的肩部鼓包
    - 下面的尾巴
    - 轮廓毛刺
    带偏。

    返回：
    - core_center: (cx, cy)
    - dist_map: 距离变换图，后面颈缩评分会用到
    - core_mask: 内核区域 mask，后面可视化和调试也可能会用到
    """
    mask_u8 = (mask.astype(np.uint8) * 255)
    if mask_u8.max() == 0:
        return (0, 0), np.zeros_like(mask_u8, dtype=np.float32), np.zeros_like(mask, dtype=bool)

    dist_map = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    max_dist = float(dist_map.max())

    # 如果距离图本身就很差，直接退回普通质心
    if max_dist < 1e-6:
        cx, cy = compute_mask_centroid(mask)
        return (cx, cy), dist_map, np.zeros_like(mask, dtype=bool)

    threshold = core_ratio * max_dist
    core_mask = dist_map >= threshold

    ys, xs = np.where(core_mask)
    if len(xs) < 10:
        # 内核太小，退回普通质心
        cx, cy = compute_mask_centroid(mask)
    else:
        cx = int(np.mean(xs))
        cy = int(np.mean(ys))

    return (cx, cy), dist_map, core_mask


def extract_upper_contour_candidates(
    mask: np.ndarray,
    upper_band_ratio: float = 0.32,
    sample_stride: int = 3,
    dedupe_dist2: int = 9,
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """
    在果穗上部轮廓里提取候选搜索点。

    这里的思想是：
    - 不再找“单个最高点”
    - 而是在果穗上部 25%~35% 的轮廓带里，取很多候选点

    这样更符合真实葡萄：
    - 果梗不一定就在最高点附近
    - 顶部可能有肩部、翼串、鼓包
    - 所以更合理的是“在上部搜索带里做候选线搜索”

    返回：
    - candidates: 候选点列表
    - contour: 最大外轮廓（Nx2）
    """
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [], np.zeros((0, 2), dtype=np.int32)

    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if contour.shape[0] == 0:
        return [], contour

    ys = contour[:, 1]
    y_min = int(np.min(ys))
    y_max = int(np.max(ys))
    height = max(1, y_max - y_min)
    y_limit = y_min + int(round(upper_band_ratio * height))

    upper_pts = contour[contour[:, 1] <= y_limit]
    if upper_pts.shape[0] == 0:
        upper_pts = contour[np.argsort(contour[:, 1])[: max(10, contour.shape[0] // 10)]]

    # 沿轮廓做稀疏采样，避免候选点过密、计算太慢
    sampled = upper_pts[:: max(1, sample_stride)]

    # 做一个简单去重，防止很多点几乎挤在一起
    candidates: List[Tuple[int, int]] = []
    for p in sampled:
        x, y = int(p[0]), int(p[1])
        if not candidates:
            candidates.append((x, y))
            continue
        if min((x - qx) ** 2 + (y - qy) ** 2 for qx, qy in candidates) >= dedupe_dist2:
            candidates.append((x, y))

    return candidates, contour


def _line_symmetry_score(
    mask_pts: np.ndarray,
    center: np.ndarray,
    q: np.ndarray,
    upper_part_percent: float = 100.0,
) -> float:
    """
    计算候选线的“左右平衡程度”。

    线 = center -> q

    做法：
    - 用这条线把 mask 点集分成左右两侧
    - 如果左右两边面积/点数比较平衡，分数更高

    这一步借鉴了轮廓法里“候选线束 + 对称性”的思想，
    但这里用的是更轻的点集近似版本。
    """
    v = q - center
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return 0.0

    # rel = mask_pts - center[None, :]
        # ============================================================
    # 可选：只取 mask 的上面多少百分比区域来算对称性
    # upper_part_percent = 100 表示整个 mask
    # upper_part_percent = 50  表示只看上半部分
    # upper_part_percent = 30  表示只看最上面 30%
    # ============================================================
    used_pts = mask_pts

    upper_part_percent = float(np.clip(upper_part_percent, 1.0, 100.0))
    if upper_part_percent < 100.0:
        y_min = float(np.min(mask_pts[:, 1]))
        y_max = float(np.max(mask_pts[:, 1]))
        H = max(1.0, y_max - y_min)
        y_limit = y_min + (upper_part_percent / 100.0) * H
        used_pts = mask_pts[mask_pts[:, 1] <= y_limit]

        # 防止过滤后点太少，退回整个 mask
        if used_pts.shape[0] < 20:
            used_pts = mask_pts

    rel = used_pts - center[None, :]


    # 2D 叉积的 z 分量：正负分别表示在线的左右两侧
    signed = rel[:, 0] * v[1] - rel[:, 1] * v[0]
    left = int(np.sum(signed > 0))
    right = int(np.sum(signed < 0))
    total = left + right
    if total == 0:
        return 0.0
    return float(1.0 - abs(left - right) / float(total))


def _neck_score(
    dist_map: np.ndarray,
    center: np.ndarray,
    q: np.ndarray,
    ref_width: float,
    inward_step_px: float,
) -> float:
    """
    计算“颈缩性”评分。

    直觉上：
    - 如果候选点对应的是一个鼓鼓的大果粒区域，那局部厚度会很大
    - 如果候选点更像“从主体往上连接的窄区域”，局部厚度会更小

    做法：
    - 从 q 朝果穗内部走一点，取 q_in
    - 用距离变换估计 q_in 附近的局部半径
    - 局部宽度越小，越像“连接/过渡区”，分数越高
    """
    v = center - q
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return 0.0
    direction = v / norm

    q_in = q + direction * float(inward_step_px)
    x = int(round(q_in[0]))
    y = int(round(q_in[1]))

    h, w = dist_map.shape[:2]
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))

    local_width = 2.0 * float(dist_map[y, x])
    if ref_width <= 1e-6:
        return 0.0

    score = 1.0 - (local_width / ref_width)
    return float(np.clip(score, 0.0, 1.0))


def _free_space_score(
    mask: np.ndarray,
    center: np.ndarray,
    q: np.ndarray,
    strip_len_px: float,
    strip_half_width_px: float,
) -> float:
    """
    计算候选点外侧的“可进入性”评分。

    直觉上：
    - 如果候选点外面一出去还是很多果粒，末端就难进入
    - 如果候选点外侧更空，夹剪一体末端更容易从这个方向接近

    做法：
    - 取从 center 指向 q 的外向方向
    - 在 q 的外侧，沿这个方向画一个细长条带
    - 统计条带里还有多少点落在 mask 内
    - mask 占得越少，说明越空，分数越高
    """
    v = q - center
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return 0.0
    outward = v / norm
    perp = np.array([-outward[1], outward[0]], dtype=np.float32)

    h, w = mask.shape[:2]
    ts = np.linspace(2.0, strip_len_px, num=max(6, int(strip_len_px // 2)))
    ss = np.linspace(-strip_half_width_px, strip_half_width_px, num=max(5, int(strip_half_width_px * 2) + 1))

    valid = 0
    occupied = 0
    for t in ts:
        base = q + outward * t
        for s in ss:
            p = base + perp * s
            x = int(round(p[0]))
            y = int(round(p[1]))
            if 0 <= x < w and 0 <= y < h:
                valid += 1
                if mask[y, x]:
                    occupied += 1

    if valid == 0:
        return 0.0
    return float(1.0 - occupied / float(valid))


def _gravity_score(center: np.ndarray, q: np.ndarray) -> float:
    """
    计算与图像“向下方向”的一致性评分。

    这里先用很弱的 2D 先验：
    - 图像向下方向记为 g = (0, 1)
    - 候选搜索轴方向 = center - q

    为什么只给弱约束？
    因为：
    - 相机可能有俯仰角
    - 葡萄也不一定完全竖直

    所以这项只能当一个小辅助，不能让它主导。
    """
    v = center - q
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return 0.0
    v = v / norm
    g = np.array([0.0, 1.0], dtype=np.float32)
    return float(abs(np.dot(v, g)))


def compute_cuttable_search_axis(
    mask: np.ndarray,
    core_ratio: float = 0.45,
    upper_band_ratio: float = 0.32,
    candidate_stride: int = 3,
    candidate_dedupe_dist2: int = 9,
    sym_upper_part_percent: float = 50.0,
    w_sym: float = 0.40,
    w_neck: float = 0.00,
    w_free: float = 0.15,
    w_stem: float = 0.00,
    w_grav: float = 0.45,
) -> Dict[str, Any]:
    """
    计算“可剪切搜索轴”。

    这是新版代码最核心的函数。

    输出不是“葡萄的统计主轴”，而是：
    - 一个更像“任务搜索方向”的轴
    - 一个更适合后面生成果梗粗 ROI 的候选入口点

    返回：
    - center：果穗主体中心 C
    - search_point：最优候选点 q*
    - axis_vector_down：从 q* 指向果穗主体内部的单位向量
    - axis_length_px：沿这条方向，从 q* 到果穗内部最远点的长度
    - top_point：这里等同于 q*
    - bottom_point：沿搜索轴方向的果穗内部最远点
    - 各个评分项，方便后面分析调参
    """
    ys, xs = np.where(mask)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    if len(pts) < 20:
        return {
            "center": (0, 0),
            "search_point": (0, 0),
            "axis_vector_down": np.array([0.0, 1.0], dtype=np.float32),
            "axis_length_px": 1.0,
            "top_point": (0, 0),
            "bottom_point": (0, 0),
            "search_axis_score": 0.0,
            "symmetry_score": 0.0,
            "neck_score": 0.0,
            "free_score": 0.0,
            "grav_score": 0.0,
            "candidate_count": 0,
            "core_mask": np.zeros_like(mask, dtype=bool),
        }

    center_xy, dist_map, core_mask = compute_core_centroid(mask, core_ratio=core_ratio)
    center = np.array(center_xy, dtype=np.float32)

    candidates, contour = extract_upper_contour_candidates(
    mask,
    upper_band_ratio=upper_band_ratio,
    sample_stride=candidate_stride,
    dedupe_dist2=candidate_dedupe_dist2,
    )

    # 如果上部候选点太少，退化成简单最高点法兜底
    if not candidates:
        y_min_idx = int(np.argmin(pts[:, 1]))
        q = pts[y_min_idx]
        v = center - q
        norm = float(np.linalg.norm(v))
        axis_down = v / (norm + 1e-8)
        proj = (pts - q[None, :]) @ axis_down
        idx_bottom = int(np.argmax(proj))
        bottom = pts[idx_bottom]
        return {
            "center": (int(center[0]), int(center[1])),
            "search_point": (int(q[0]), int(q[1])),
            "axis_vector_down": axis_down.astype(np.float32),
            "axis_length_px": float(max(1.0, np.max(proj))),
            "top_point": (int(q[0]), int(q[1])),
            "bottom_point": (int(bottom[0]), int(bottom[1])),
            "search_axis_score": 0.0,
            "symmetry_score": 0.0,
            "neck_score": 0.0,
            "free_score": 0.0,
            "grav_score": 0.0,
            "candidate_count": 1,
            "core_mask": core_mask,
        }

    mask_pts = pts.astype(np.float32)
    ys_all = pts[:, 1]
    H = float(max(1.0, np.max(ys_all) - np.min(ys_all)))
    bbox_w = float(max(1.0, np.max(pts[:, 0]) - np.min(pts[:, 0])))
    inward_step_px = max(3.0, 0.06 * H)
    ref_width = max(4.0, 2.0 * float(np.median(dist_map[mask])))
    strip_len_px = max(12.0, 0.12 * H)
    strip_half_width_px = max(4.0, 0.06 * bbox_w)

    best = None
    best_score = -1e9

    for qx, qy in candidates:
        q = np.array([float(qx), float(qy)], dtype=np.float32)
        if np.linalg.norm(center - q) < 3.0:
            continue

        s_sym = _line_symmetry_score(
            mask_pts,
            center,
            q,
            upper_part_percent=sym_upper_part_percent,
        )
        s_neck = _neck_score(dist_map, center, q, ref_width=ref_width, inward_step_px=inward_step_px)
        s_free = _free_space_score(mask, center, q, strip_len_px=strip_len_px, strip_half_width_px=strip_half_width_px)
        # 当前版本还没有把“真实果梗细结构证据”纳入这一层，所以先留一个中性常数。
        # 后面如果你在 ROI 内加了果梗小网络 / 热图，这一项就可以真正参与竞争。
        s_stem = 0.5
        s_grav = _gravity_score(center, q)

        score = (
            w_sym * s_sym
            + w_neck * s_neck
            + w_free * s_free
            + w_stem * s_stem
            + w_grav * s_grav
        )

        if score > best_score:
            best_score = score
            best = {
                "q": q,
                "symmetry_score": float(s_sym),
                "neck_score": float(s_neck),
                "free_score": float(s_free),
                "grav_score": float(s_grav),
                "score": float(score),
            }

    if best is None:
        q = np.array(candidates[0], dtype=np.float32)
        best = {
            "q": q,
            "symmetry_score": 0.0,
            "neck_score": 0.0,
            "free_score": 0.0,
            "grav_score": 0.0,
            "score": 0.0,
        }

    q = best["q"]
    axis_down = center - q
    axis_len = float(np.linalg.norm(axis_down))
    axis_down = axis_down / (axis_len + 1e-8)

    # 为了可视化更直观：
    # 不把 bottom_point 停在 center，而是沿搜索轴方向继续找到果穗内部最远点。
    proj = (pts - q[None, :]) @ axis_down
    proj = np.where(proj > 0.0, proj, -1.0)
    idx_bottom = int(np.argmax(proj))
    if proj[idx_bottom] <= 0:
        bottom = center
        axis_length_px = axis_len
    else:
        bottom = pts[idx_bottom]
        axis_length_px = float(np.linalg.norm(bottom - q))

    return {
        "center": (int(round(center[0])), int(round(center[1]))),
        "search_point": (int(round(q[0])), int(round(q[1]))),
        "axis_vector_down": axis_down.astype(np.float32),
        "axis_length_px": float(max(axis_length_px, 1.0)),
        "top_point": (int(round(q[0])), int(round(q[1]))),
        "bottom_point": (int(round(bottom[0])), int(round(bottom[1]))),
        "search_axis_score": float(best["score"]),
        "symmetry_score": float(best["symmetry_score"]),
        "neck_score": float(best["neck_score"]),
        "free_score": float(best["free_score"]),
        "grav_score": float(best["grav_score"]),
        "candidate_count": int(len(candidates)),
        "core_mask": core_mask,
    }


# ============================================================
# 3. 总装函数：从实例结果构建 GrapeGeometry
# ============================================================

def build_grape_geometry(
    image_shape: Tuple[int, int, int],
    instance: Dict[str, Any],
    depth_m: Optional[np.ndarray],
    intr: Optional[CameraIntrinsics],
    stem_offset_mm: float,
    roi_w_mm: float,
    roi_h_mm: float,
    roi_w_scale_by_bbox: float,
    roi_h_scale_by_axis: float,
) -> Optional[GrapeGeometry]:
    """
    把“YOLO 实例结果”加工成“果穗几何描述”。

    这是从 mask 到果梗粗 ROI 的核心步骤。

    与旧版最大的区别：
    - 旧版：PCA 主轴 -> top_point -> coarse ROI
    - 新版：可剪切搜索轴 -> search_point(q*) -> coarse ROI

    但为了少改架构：
    - 仍然沿用 axis_vector_down / top_point 等字段名
    - 只是它们的语义已经变成“搜索轴相关信息”
    """
    h, w = image_shape[:2]
    mask = instance.get("mask", None)
    if mask is None:
        return None

    x1, y1, x2, y2 = map(int, instance["bbox"])

    # 1) 先算 mask 区域内的中值深度
    median_depth_m = compute_mask_median_depth(depth_m, mask)

    # 2) 用“可剪切搜索轴”替代旧的 PCA 主轴
    axis_info = compute_cuttable_search_axis(
        mask,
        core_ratio=0.45,
        upper_band_ratio=0.32,
        candidate_stride=3,
        candidate_dedupe_dist2=9,
        sym_upper_part_percent=50.0,   # 你自己改这里：100 / 50 / 30 ...
        w_sym=0.40,
        w_neck=0.00,
        w_free=0.15,
        w_stem=0.00,
        w_grav=0.45,
    )

    cx, cy = axis_info["center"]
    axis_down = axis_info["axis_vector_down"]
    axis_length_px = axis_info["axis_length_px"]
    top_pt = axis_info["top_point"]
    bottom_pt = axis_info["bottom_point"]

    # 3) 继续保留“粗真实长度估计”这一步，方便你离线和实时时对照观察
    est_len_m = estimate_real_length_m(axis_length_px, median_depth_m, intr)

    # 4) 从 search_point(q*) 沿搜索轴反方向偏一点，作为果梗粗中心
    #    注意：axis_down 是“从 q* 往果穗内部”的方向，
    #    所以想去外侧找果梗，要减去 axis_down
    offset_px = None
    if intr is not None:
        offset_px = mm_to_px(stem_offset_mm, median_depth_m, intr.fy)
    if offset_px is None:
        offset_px = max(18.0, axis_length_px * 0.08)

    search_pt_arr = np.array(top_pt, dtype=np.float32)
    coarse_center = search_pt_arr - axis_down * float(offset_px)
    ccx, ccy = int(round(coarse_center[0])), int(round(coarse_center[1]))

    # 5) 计算果梗粗 ROI 尺寸
    roi_w_px = None
    roi_h_px = None
    if intr is not None:
        roi_w_px = mm_to_px(roi_w_mm, median_depth_m, intr.fy)
        roi_h_px = mm_to_px(roi_h_mm, median_depth_m, intr.fy)

    bbox_w = max(1, x2 - x1)
    if roi_w_px is None:
        roi_w_px = max(60.0, bbox_w * roi_w_scale_by_bbox)
    if roi_h_px is None:
        roi_h_px = max(60.0, axis_length_px * roi_h_scale_by_axis)

    half_w = int(round(roi_w_px / 2.0))
    half_h = int(round(roi_h_px / 2.0))

    # 6) 裁到图像边界内
    rx1 = max(0, ccx - half_w)
    ry1 = max(0, ccy - half_h)
    rx2 = min(w - 1, ccx + half_w)
    ry2 = min(h - 1, ccy + half_h)

    return GrapeGeometry(
        bbox=(x1, y1, x2, y2),
        centroid=(cx, cy),
        median_depth_m=median_depth_m,
        axis_vector_down=axis_down,
        axis_length_px=axis_length_px,
        top_point=top_pt,
        bottom_point=bottom_pt,
        coarse_stem_center=(ccx, ccy),
        stem_roi_xyxy=(rx1, ry1, rx2, ry2),
        estimated_length_m=est_len_m,
        mask=mask,
        score=float(instance.get("score", 0.0)),
        search_axis_score=float(axis_info["search_axis_score"]),
        symmetry_score=float(axis_info["symmetry_score"]),
        neck_score=float(axis_info["neck_score"]),
        free_score=float(axis_info["free_score"]),
        grav_score=float(axis_info["grav_score"]),
        candidate_count=int(axis_info["candidate_count"]),
    )
