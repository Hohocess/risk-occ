"""BEV 栅格化核心：将 3D box / 速度 / 地图元素投影到自车坐标系下的 BEV 网格。

坐标系约定（与 nuScenes 一致）：
  - 自车坐标系：x 向前，y 向左，z 向上，原点在车体后轴中心地面
  - BEV 网格：row 0 对应 y=+half_range（最左/北），col 0 对应 x=-half_range（最后方）
"""
import numpy as np
from typing import Optional, Sequence, Tuple, Dict, List

# 类别编码（与 nuScenes 类别映射后的统一编码）
CATEGORY_NAMES = {0: "car", 1: "bus", 2: "truck", 3: "trailer", 4: "pedestrian", 5: "bicycle", 6: "motorcycle"}


class GridGeometry:
    """自车坐标系 <-> BEV 网格像素坐标的换算。"""

    def __init__(self, half_range: float = 30.0, cell_size: float = 0.6):
        self.half_range = float(half_range)
        self.cell_size = float(cell_size)
        self.size = int(round(2.0 * self.half_range / self.cell_size))
        idx = np.arange(self.size, dtype=np.float64)
        self.x_center = (idx + 0.5) * self.cell_size - self.half_range  # (size,) 每列(px)对应的x（米）
        self.y_center = self.half_range - (idx + 0.5) * self.cell_size  # (size,) 每行(px)对应的y（米）

    # ---------- 坐标换算 ----------
    def ego_to_grid(self, xs, ys):
        """(x, y)（米，标量或数组）-> (row, col)（浮点像素坐标）。"""
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        cols = (xs + self.half_range) / self.cell_size - 0.5
        rows = (self.half_range - ys) / self.cell_size - 0.5
        return rows, cols

    def grid_to_ego(self, rows, cols):
        rows = np.asarray(rows, dtype=np.float64)
        cols = np.asarray(cols, dtype=np.float64)
        x = (cols + 0.5) * self.cell_size - self.half_range
        y = self.half_range - (rows + 0.5) * self.cell_size
        return x, y

    # ---------- 多边形 ----------
    def polygon_mask(self, poly_ego: np.ndarray) -> np.ndarray:
        """自车坐标下的多边形（N,2）-> 网格内布尔掩码（奇偶规则）。"""
        poly_ego = np.asarray(poly_ego, dtype=np.float64)
        rows, cols = self.ego_to_grid(poly_ego[:, 0], poly_ego[:, 1])
        return polygon_mask_px(np.stack([rows, cols], axis=1), self.size)

    # ---------- 圆盘 / 线段 ----------
    def disk_mask(self, cx, cy, radius_m: float) -> np.ndarray:
        r_cells = radius_m / self.cell_size
        r = int(np.ceil(r_cells))
        row0, col0 = np.round(self.ego_to_grid(cx, cy)).astype(int)
        rr = np.arange(max(0, row0 - r), min(self.size, row0 + r + 1))
        cc = np.arange(max(0, col0 - r), min(self.size, col0 + r + 1))
        mask = np.zeros((self.size, self.size), dtype=bool)
        if rr.size == 0 or cc.size == 0:
            return mask
        gx, gy = self.grid_to_ego(rr[:, None], cc[None, :])
        d2 = (gx - cx) ** 2 + (gy - cy) ** 2
        mask[np.ix_(rr, cc)] = d2 <= (radius_m ** 2)
        return mask

    def polyline_mask(self, pts_ego: np.ndarray, thickness_m: float) -> np.ndarray:
        """多段线 -> 掩码（按厚度画圆盘）。"""
        pts_ego = np.asarray(pts_ego, dtype=np.float64)
        mask = np.zeros((self.size, self.size), dtype=bool)
        if pts_ego.shape[0] == 0:
            return mask
        step = min(thickness_m / 2.0, self.cell_size * 0.5)
        sample = [pts_ego[0]]
        for i in range(1, pts_ego.shape[0]):
            a, b = pts_ego[i - 1], pts_ego[i]
            seg = np.linalg.norm(b - a)
            if seg == 0:
                continue
            n = max(1, int(np.ceil(seg / step)))
            for j in range(1, n + 1):
                sample.append(a + (b - a) * (j / n))
        for p in sample[:: max(1, len(sample) // 2000)]:
            if np.abs(p[0]) <= self.half_range and np.abs(p[1]) <= self.half_range:
                mask |= self.disk_mask(p[0], p[1], thickness_m / 2.0)
        return mask


def polygon_mask_px(poly: np.ndarray, size: int) -> np.ndarray:
    """给定像素坐标多边形（V,2, 每行 row,col），奇偶规则求网格掩码。"""
    poly = np.asarray(poly, dtype=np.float64)
    inside = np.zeros((size, size), dtype=bool)
    xs = np.arange(size, dtype=np.float64)[None, :]
    ys = np.arange(size, dtype=np.float64)[:, None]
    n = poly.shape[0]
    if n < 3:
        return inside
    for i in range(n):
        r1, c1 = poly[i]
        r2, c2 = poly[(i + 1) % n]
        if r1 == r2:
            continue
        if r1 > r2:
            r1, c1, r2, c2 = r2, c2, r1, c1
        t = (ys - r1) / (r2 - r1)
        xint = c1 + t * (c2 - c1)
        inside ^= (ys >= r1) & (ys < r2) & (xs < xint)
    return inside


def box_corners_ego(cx: float, cy: float, yaw: float, length: float, width: float) -> np.ndarray:
    """自车坐标系下的 oriented box 四角（车头朝向 yaw，length 为车长）。"""
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[length / 2, width / 2],
                        [length / 2, -width / 2],
                        [-length / 2, -width / 2],
                        [-length / 2, width / 2]], dtype=np.float64)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (rot @ corners.T).T + np.array([cx, cy])


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Andrew 单调链凸包。输入 (N,2)。"""
    pts = np.asarray(pts, dtype=np.float64)
    pts = np.unique(pts, axis=0)
    if pts.shape[0] <= 1:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def dilate_binary(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """二值掩码膨胀。优先 scipy（随 nuscenes-devkit 一起安装），无则纯 numpy 回退。"""
    if radius_cells <= 0 or not mask.any():
        return mask.copy()
    r = int(np.ceil(radius_cells))
    try:
        from scipy.ndimage import binary_dilation
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        struct = (xx.astype(np.float64) ** 2 + yy.astype(np.float64) ** 2) <= ((radius_cells) ** 2)
        return binary_dilation(mask, structure=struct)
    except Exception:
        m = mask.copy()
        for _ in range(r):
            m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
        return m


# ---------------------------------------------------------------------------
# 高层栅格化：对象 -> 静态/动态风险、上下文通道
# ---------------------------------------------------------------------------

def _box_footprint_cells(geo: GridGeometry, cx, cy, yaw, length, width):
    corners = box_corners_ego(cx, cy, yaw, length, width)
    m = geo.polygon_mask(corners)
    return m


def rasterize_static(grid: np.ndarray, geo: GridGeometry,
                     boxes: np.ndarray, cats: Sequence[int],
                     category_risk: Dict[int, float]) -> None:
    """把每个对象按其类别风险权重填充到 static 网格（max 融合，同格取最大）。"""
    for i in range(boxes.shape[0]):
        cx, cy, yaw, length, width = boxes[i]  # 自车坐标、朝向、长、宽
        m = _box_footprint_cells(geo, cx, cy, yaw, length, width)
        w = category_risk.get(int(cats[i]), 0.6)
        grid[m] = np.maximum(grid[m], w)


def swept_hull(cx, cy, yaw, length, width, vx, vy, extend_s: float) -> np.ndarray:
    """对象当前 box 与沿速度外推 extend_s 后的 box 的凸包（自车坐标多边形）。"""
    corners0 = box_corners_ego(cx, cy, yaw, length, width)
    corners1 = corners0 + np.array([vx * extend_s, vy * extend_s])
    return convex_hull(np.vstack([corners0, corners1]))


def rasterize_dynamic(grid: np.ndarray, geo: GridGeometry,
                      boxes: np.ndarray, vel_ego: np.ndarray, cats: Sequence[int],
                      category_risk: Dict[int, float], extend_s: float,
                      dilate_m: float, dilate_per_speed: float,
                      moving_thresh: float) -> None:
    """动态风险：速度 > 阈值的目标，box 沿速度外推 extend_s 秒成扫掠凸包，
    并按速度膨胀（半径 = dilate_m + speed*dilate_per_speed）。填类别风险权重。"""
    for i in range(boxes.shape[0]):
        speed = float(np.linalg.norm(vel_ego[i]))
        if speed <= moving_thresh:
            continue
        cx, cy, yaw, length, width = boxes[i]
        hull = swept_hull(cx, cy, yaw, length, width, vel_ego[i, 0], vel_ego[i, 1], extend_s)
        m = geo.polygon_mask(hull)
        radius = dilate_m + speed * dilate_per_speed
        m = dilate_binary(m, radius / geo.cell_size)
        w = category_risk.get(int(cats[i]), 0.8)
        grid[m] = np.maximum(grid[m], w)


# 语义分割类别（3 类：0=车辆 1=行人 2=两轮车）
SEM_CLASS_NAMES = {0: "vehicle", 1: "pedestrian", 2: "two_wheel"}
CAT_TO_SEM = {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 2}


def rasterize_sem(grid: np.ndarray, geo: GridGeometry, boxes: np.ndarray,
                  cats: Sequence[int], n_classes: int = 3) -> None:
    """对象 3D 框 -> BEV 语义掩码 (n_classes, H, W) 0/1（重叠类以最后写入为准）。"""
    for i in range(boxes.shape[0]):
        cls = CAT_TO_SEM.get(int(cats[i]), 0)
        if cls >= n_classes:
            continue
        m = _box_footprint_cells(geo, *boxes[i])
        grid[cls, m] = 1.0


def collect_context(geo: GridGeometry, boxes: np.ndarray, vel_ego: np.ndarray,
                    lane_mask: np.ndarray, drivable_mask: np.ndarray,
                    moving_thresh: float, max_speed_norm: float = 15.0) -> np.ndarray:
    """构建阶段1的上下文输入通道 (5, H, W)：
       0 静态占用  1 动态掩码  2 速度归一化  3 车道线  4 可行驶区
    """
    H = W = geo.size
    static_occ = np.zeros((H, W), dtype=np.float32)
    moving = np.zeros((H, W), dtype=np.float32)
    speed_ch = np.zeros((H, W), dtype=np.float32)
    for i in range(boxes.shape[0]):
        cx, cy, yaw, length, width = boxes[i]
        m = _box_footprint_cells(geo, cx, cy, yaw, length, width)
        static_occ[m] = 1.0
        sp = float(np.linalg.norm(vel_ego[i]))
        speed_ch[m] = np.maximum(speed_ch[m], min(sp / max_speed_norm, 1.0))
        if sp > moving_thresh:
            hull = swept_hull(cx, cy, yaw, length, width, vel_ego[i, 0], vel_ego[i, 1], 1.0)
            moving[geo.polygon_mask(hull)] = 1.0
    ctx = np.stack([static_occ, moving, speed_ch,
                    lane_mask.astype(np.float32), drivable_mask.astype(np.float32)], axis=0)
    return ctx


def build_map_risk(geo: GridGeometry, drivable_masks: Sequence[np.ndarray],
                   lane_masks: Sequence[np.ndarray],
                   element_masks: Sequence[np.ndarray] = (),
                   unknown: float = 0.05, non_drivable: float = 0.4,
                   element: float = 0.1) -> np.ndarray:
    """地图风险：
       - 未知区域地板 unknown（0.05）
       - 非可行驶区 non_drivable（0.4）
       - 车道线/停止线/斑马线等元素 element（0.1，取各 mask 并集）
    """
    H = W = geo.size
    m = np.full((H, W), unknown, dtype=np.float32)
    drivable = np.zeros((H, W), dtype=bool)
    for dm in drivable_masks:
        drivable |= dm
    m[~drivable] = non_drivable
    for lm in element_masks:
        m[lm] = np.maximum(m[lm], element)
    return m


def fuse_risk(static: np.ndarray, dynamic: np.ndarray, map_risk: np.ndarray) -> np.ndarray:
    """按像素取最大值：risk = max(static, dynamic, map)。map 已含 0.05 地板。"""
    return np.maximum(np.maximum(static, dynamic), map_risk)


# 供 tools 脚本复用的边界裁剪
def filter_boxes(ann: dict, half_range: float, margin: float = 5.0) -> dict:
    """过滤 BEV 范围外的对象（含移动裕量），减少无效栅格化。"""
    boxes, vel_ego, cats = ann["boxes"], ann["vel_ego"], ann["cats"]
    keep = (np.abs(boxes[:, 0]) <= half_range + margin) & (np.abs(boxes[:, 1]) <= half_range + margin)
    out = dict(ann)
    out["boxes"] = boxes[keep]
    out["vel_ego"] = vel_ego[keep]
    out["cats"] = cats[keep]
    return out
