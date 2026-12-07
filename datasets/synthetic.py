"""合成数据生成器：简化"双向交叉口"世界，零 devkit 依赖即可跑通全管线。

用途：
  - 阶段1/2 冒烟测试：不装 nuScenes-devkit、不下载真实数据即可训练/评估/可视化；
  - 阶段3 规划对比提供"已知答案"场景（停驻车/慢车/自行车/车道行人/侧向卡车等危险场景，
    以及远车/驶离车/早于自车穿过的交叉车等安全场景）。

世界（global 坐标，自车起点 (0,0)，沿 +x 行驶，速度 ego_v）：
  - 主路 ROAD_A：x in [-12,60]，y in [-3.5,3.5]（双向两车道，自车在 y in [-3.5,0]）
  - 交叉路 ROAD_B：x in [18.5,25.5]，y in [-40,40]，在 x≈22 与主路相交
  - 停止线/斑马线/车道中心线作为 HD Map 元素
每个关键帧 t = k*dt：自车仍在原点（自车系约定），世界整体平移 -ego_pos(t)，
目标按自身速度线性外推。每帧独立生成"与 nuScenes 同格式"的样本：
  annotations/<scene>/<token>.npz  （boxes/cats/vel_ego/R_e/t_e/yaw_ego/cams）
  risk_maps/<scene>/<token>.npz    （context/static/dynamic/map_risk/fused/...）
  synthetic/<scene>/<token>_<CAM>.png（三目 pinhole 渲染）
"""
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from config import default_config
from datasets.rasterizer import GridGeometry
from datasets.nuscenes_lite import NUSC_CATEGORY_MAP, build_risk_sample, save_sample, save_splits

# ---------------------------------------------------------------------------
# 世界几何（global 坐标）
# ---------------------------------------------------------------------------
ROAD_A = ((-12.0, 60.0), (-3.5, 3.5))
ROAD_B = ((18.5, 25.5), (-40.0, 40.0))
EGO_LANE = ((-12.0, 60.0), (-3.5, 0.0))
OPP_LANE = ((-12.0, 60.0), (0.0, 3.5))
NB_LANE = ((22.0, 25.5), (-40.0, 40.0))   # 北向车道（+y）
SB_LANE = ((18.5, 22.0), (-40.0, 40.0))   # 南向车道（-y）

STOP_A = ((17.4, 17.8), (-3.5, 0.0))      # 自车方向停止线（x 带）
STOP_NB = ((22.0, 25.5), (-17.8, -17.4))  # 北向停止线（y 带）
CROSS_A = ((16.0, 17.0), (-3.5, 3.5))     # 横穿主路斑马线（行人沿 ±y 走，条带沿 x）
CROSS_B = ((18.5, 25.5), (4.0, 5.0))      # 横穿交叉路斑马线（行人沿 ±x 走，条带沿 y）

EGO_LANE_Y = -1.75                         # 自车车道中心线 y
_NB_X = 23.75                              # 北向车道中心线 x


def _rect_poly(xx: Tuple[float, float], yy: Tuple[float, float]) -> np.ndarray:
    x0, x1 = xx
    y0, y1 = yy
    return np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _world_geometry() -> Dict[str, object]:
    """global 坐标的静态地图元素。"""
    drivable = [_rect_poly(*ROAD_A), _rect_poly(*ROAD_B)]
    lanes = [
        np.asarray([[-12.0, EGO_LANE_Y], [60.0, EGO_LANE_Y]]),
        np.asarray([[-12.0, 1.75], [60.0, 1.75]]),
        np.asarray([[_NB_X, -40.0], [_NB_X, 40.0]]),
        np.asarray([[20.25, -40.0], [20.25, 40.0]]),
    ]
    stop_lines = [
        np.asarray([[17.6, -3.5], [17.6, 0.0]]),
        np.asarray([[22.0, -17.6], [25.5, -17.6]]),
    ]
    crossing = [_rect_poly(*CROSS_A), _rect_poly(*CROSS_B)]
    return {"drivable_polys": drivable, "lanes": lanes,
            "stop_lines": stop_lines, "crossing_polys": crossing}


def _ego_geometry(ego_pos: np.ndarray) -> Dict[str, object]:
    """global 地图元素 -> 自车坐标（平移 -ego_pos，无旋转：自车恒沿 +x）。"""
    m = _world_geometry()
    out = {}
    for k in ("drivable_polys", "lanes", "stop_lines", "crossing_polys"):
        out[k] = [np.asarray(p, dtype=np.float64) - ego_pos[:2] for p in m[k]]
    return out


# ---------------------------------------------------------------------------
# 相机内参/外参（与 annotation_from_sample 的 cams 结构一致）
# ---------------------------------------------------------------------------
_CAM_POSE = {
    "CAM_FRONT":       ((0.5, 0.0, 1.35), 0.00, 0.02),
    "CAM_FRONT_LEFT":  ((0.5, 0.6, 1.30), 0.55, 0.04),
    "CAM_FRONT_RIGHT": ((0.5, -0.6, 1.30), -0.55, 0.04),
    "CAM_BACK":        ((-1.0, 0.0, 1.35), 3.14159, 0.02),
    "CAM_BACK_LEFT":   ((-1.0, 0.6, 1.30), 3.69159, 0.04),
    "CAM_BACK_RIGHT":  ((-1.0, -0.6, 1.30), 2.59159, 0.04),
}


def cam_params(name: str, img_w: int, img_h: int) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (K(3x3), M_ego2cam(4x4))。h fov=90°，pitch 沿"右轴"旋转（正=向下看）。"""
    pos, yaw, pitch = _CAM_POSE[name]
    pos = np.asarray(pos, dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    forward = np.array([c, s, 0.0])
    right = np.array([s, -c, 0.0])
    down = np.array([0.0, 0.0, -1.0])
    cp, sp = np.cos(pitch), np.sin(pitch)
    f0, d0 = forward.copy(), down.copy()
    forward = f0 * cp + d0 * sp
    down = -f0 * sp + d0 * cp
    R = np.stack([right, down, forward], axis=0)          # (3,3)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ pos
    f = img_w / 2.0                                        # h fov 90°
    K = np.asarray([[f, 0, img_w / 2.0],
                    [0, f, img_h / 2.0],
                    [0, 0, 1.0]], dtype=np.float64)
    return K, M


def _project(p_ego: np.ndarray, K: np.ndarray, M: np.ndarray):
    """p_ego: (N,3) -> (u, v, depth)。depth<=0 表示在相机后方。"""
    p = np.asarray(p_ego, dtype=np.float64)
    ones = np.ones((p.shape[0], 1))
    pc = np.hstack([p, ones]) @ M.T
    pc = pc[:, :3]
    depth = pc[:, 2]
    u = K[0, 0] * pc[:, 0] / np.maximum(depth, 1e-9) + K[0, 2]
    v = K[1, 1] * pc[:, 1] / np.maximum(depth, 1e-9) + K[1, 2]
    return u, v, depth


def _box_corners_xyz(cx, cy, yaw, length, width, height, z0: float):
    hl, hw = length / 2.0, width / 2.0
    local = np.asarray([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.asarray([[c, -s], [s, c]])
    xy = local @ R.T + np.asarray([cx, cy])
    return np.hstack([xy, np.full((4, 1), z0)])


# ---------------------------------------------------------------------------
# 场景模板
# ---------------------------------------------------------------------------
def _actor(**kw) -> dict:
    kw.setdefault("yaw", 0.0)
    kw.setdefault("length", 4.5)
    kw.setdefault("width", 1.9)
    kw.setdefault("height", 1.5)
    kw.setdefault("vx", 0.0)
    kw.setdefault("vy", 0.0)
    return kw


SCENE_TEMPLATES: List[dict] = [
    # ---- 危险：自车不刹车/不变道就会撞 ----
    dict(name="syn_car_brake", ego_v=5.0, trend="danger", desc="停驻车：正前方 11m 静止",
         actors=[_actor(cat="vehicle.car", x=11.0, y=EGO_LANE_Y, label="停驻车")]),
    dict(name="syn_slow_car", ego_v=5.0, trend="danger", desc="慢车：前方 7m 同向 2m/s，2.3s 内追尾",
         actors=[_actor(cat="vehicle.car", x=7.0, y=EGO_LANE_Y, vx=2.0, label="慢车")]),
    dict(name="syn_bike_brake", ego_v=5.0, trend="danger", desc="自行车：前方 9m 同向 0.8m/s",
         actors=[_actor(cat="vehicle.bicycle", x=9.0, y=EGO_LANE_Y, vx=0.8,
                        length=1.8, width=0.6, height=1.1, label="自行车")]),
    dict(name="syn_ped_lane", ego_v=5.0, trend="danger", desc="行人：车道内正前方 10m 向路边移动",
         actors=[_actor(cat="human.pedestrian.adult", x=10.0, y=-1.0, yaw=-np.pi / 2,
                        vx=0.0, vy=-0.8, length=0.7, width=0.6, height=1.7, label="车道行人")]),
    dict(name="syn_truck_side", ego_v=5.0, trend="danger", desc="侧停卡车：斜停占用直行通道",
         actors=[_actor(cat="vehicle.truck", x=10.0, y=-0.6, yaw=-0.12,
                        length=9.5, width=2.6, height=3.2, label="侧停卡车")]),
    # ---- 安全：不撞，用来检验风险规划器不误刹 ----
    dict(name="syn_cross_early", ego_v=5.0, trend="safe", desc="交叉车已早于自车穿过（安全）",
         actors=[_actor(cat="vehicle.car", x=_NB_X, y=6.0, yaw=np.pi / 2, vx=0.0, vy=5.0, label="早穿车")]),
    dict(name="syn_ped_away", ego_v=5.0, trend="safe", desc="行人远离车道（安全）",
         actors=[_actor(cat="human.pedestrian.adult", x=6.0, y=-4.2, yaw=-np.pi / 2,
                        vx=0.0, vy=-0.6, length=0.7, width=0.6, height=1.7, label="远离行人")]),
    dict(name="syn_car_fast_ahead", ego_v=5.0, trend="safe", desc="前车拉开距离（安全）",
         actors=[_actor(cat="vehicle.car", x=20.0, y=EGO_LANE_Y, vx=7.0, label="加速前车")]),
    dict(name="syn_bus_far", ego_v=5.0, trend="safe", desc="远处停靠公交（2.5s 内不可达）",
         actors=[_actor(cat="vehicle.bus.rigid", x=26.0, y=EGO_LANE_Y,
                        length=10.5, width=2.6, height=3.0, label="远处公交")]),
]


# ---------------------------------------------------------------------------
# pinhole 渲染
# ---------------------------------------------------------------------------
_ROAD = (66, 66, 70)
_SHOULDER = (52, 52, 56)
_LINE = (238, 238, 238)
_SKY = (150, 185, 210)
_ACTOR_BASE = {
    "vehicle.car": (110, 125, 150), "vehicle.bus.bendy": (175, 145, 70),
    "vehicle.bus.rigid": (175, 145, 70), "vehicle.truck": (185, 150, 70),
    "vehicle.trailer": (160, 160, 170), "human.pedestrian.adult": (205, 95, 95),
    "vehicle.bicycle": (95, 160, 205), "vehicle.motorcycle": (175, 95, 185),
}


def render_keyframe(actors_ego: List[dict], map_ego: Dict[str, object],
                    cam: str, img_size: Tuple[int, int]) -> "Image.Image":
    """渲染单目图像。actors_ego: 自车坐标 actor 列表（x/y/yaw/length/width/height/cat）。"""
    H, W = img_size
    K, M = cam_params(cam, W, H)
    img = Image.new("RGB", (W, H), _SKY)
    dr = ImageDraw.Draw(img)

    def proj(p3):
        u, v, d = _project(np.asarray(p3, dtype=np.float64).reshape(-1, 3), K, M)
        return u, v, d

    def draw_poly(p3, fill, outline=None):
        u, v, d = proj(p3)
        if (d <= 0).any():
            return
        xy = [(float(x), float(y)) for x, y in zip(u, v)]
        dr.polygon(xy, fill=fill, outline=outline)

    def draw_line(p3, width=2, fill=_LINE, dash=None):
        u, v, d = proj(p3)
        if (d <= 0).any():
            return
        pts = [(float(x), float(y)) for x, y in zip(u, v)]
        if dash is None:
            dr.line(pts, fill=fill, width=width)
        else:
            seg = dash[0] + dash[1]
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                dist = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
                if dist < 1e-6:
                    continue
                steps = int(dist / max(seg, 1.0)) + 1
                for s in range(steps):
                    t0 = s * seg / dist
                    t1 = min((s * seg + dash[0]) / dist, 1.0)
                    if t1 <= t0:
                        continue
                    dr.line([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                             (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)],
                            fill=fill, width=width)

    def draw_zebra(poly, axis):
        """斑马线：zone 矩形 poly，条带沿 axis（'x' 或 'y'，即被横穿道路的行驶方向）。"""
        x0, y0 = poly[0]
        _, y1 = poly[2] if len(poly) > 2 else (poly[1][0], poly[1][1])
        x1, _ = poly[1]
        bw = 0.35
        if axis == "x":
            rects = []
            yy = y0 + 0.3
            while yy < y1 - 0.1:
                rects.append(np.asarray([[x0, yy], [x1, yy], [x1, yy + bw], [x0, yy + bw]]))
                yy += 0.7
        else:
            rects = []
            xx = x0 + 0.3
            while xx < x1 - 0.1:
                rects.append(np.asarray([[xx, y0], [xx + bw, y0], [xx + bw, y1], [xx, y1]]))
                xx += 0.7
        for r in rects:
            p3 = np.hstack([r, np.zeros((4, 1))])
            u, v, d = proj(p3)
            if (d <= 0).any():
                continue
            dr.polygon([(float(x), float(y)) for x, y in zip(u, v)], fill=_LINE)

    # 1) 地平线：沿相机自身朝向取 500m 处地面点（后视相机看向 -x，不能用固定 (500,0,0)）
    _pos, _yaw, _ = _CAM_POSE[cam]
    _hx = _pos[0] + 500.0 * np.cos(_yaw)
    _hy = _pos[1] + 500.0 * np.sin(_yaw)
    _, v_hor, _ = proj([[float(_hx), float(_hy), 0.0]])
    v_hor = int(max(1, min(int(round(float(v_hor[0]))), H - 1)))
    dr.rectangle([0, 0, W, v_hor], fill=_SKY)
    dr.rectangle([0, v_hor, W, H], fill=_ROAD)

    # 2) 可行驶区填充 + 路肩描边
    for poly in map_ego["drivable_polys"]:
        p3 = np.hstack([np.asarray(poly, dtype=np.float64), np.zeros((len(poly), 1))])
        draw_poly(p3, _ROAD)
    for poly in map_ego["drivable_polys"]:
        cen = np.asarray(poly, dtype=np.float64).mean(axis=0)
        out = cen + (np.asarray(poly, dtype=np.float64) - cen) * 1.02
        p3 = np.hstack([out, np.zeros((len(out), 1))])
        u, v, d = proj(p3)
        if (d <= 0).any():
            continue
        dr.polygon([(float(x), float(y)) for x, y in zip(u, v)], outline=_SHOULDER)

    # 3) 车道中心虚线（主路两条 + 交叉路两条）
    lane_polys = map_ego["lanes"]
    for l in lane_polys[:2]:
        p3 = np.hstack([l, np.zeros((len(l), 1))])
        draw_line(p3, width=2, dash=(3.0, 5.0))
    for l in lane_polys[2:]:
        p3 = np.hstack([l, np.zeros((len(l), 1))])
        draw_line(p3, width=2, dash=(3.0, 5.0))

    # 4) 停止线 / 斑马线
    for sl in map_ego["stop_lines"]:
        p3 = np.hstack([sl, np.zeros((len(sl), 1))])
        draw_line(p3, width=3)
    zones = map_ego["crossing_polys"]
    if len(zones) > 0:
        draw_zebra(zones[0], "x")     # CROSS_A：横穿主路
    if len(zones) > 1:
        draw_zebra(zones[1], "y")     # CROSS_B：横穿交叉路

    # 5) 目标框：底面 + 顶面 + 四棱
    for a in actors_ego:
        if abs(a["x"]) > 45.0 or abs(a["y"]) > 45.0:
            continue
        cat = a["cat"]
        base = _ACTOR_BASE.get(cat, (150, 150, 150))
        top = tuple(min(255, c + 45) for c in base)
        b0 = _box_corners_xyz(a["x"], a["y"], a["yaw"], a["length"], a["width"], a["height"], 0.0)
        b1 = _box_corners_xyz(a["x"], a["y"], a["yaw"], a["length"], a["width"], a["height"], a["height"])
        draw_poly(b0, base)
        draw_poly(b1, top)
        u0, v0, d0 = proj(b0)
        u1, v1, d1 = proj(b1)
        if (d0 <= 0).any() or (d1 <= 0).any():
            continue
        for i in range(4):
            dr.line([(float(u0[i]), float(v0[i])), (float(u1[i]), float(v1[i]))],
                    fill=top, width=2)
    return img


# ---------------------------------------------------------------------------
# 数据集生成主流程
# ---------------------------------------------------------------------------
def generate_all(data_root: Optional[str] = None,
                 scenes: Optional[Sequence[str]] = None,
                 per_scene: int = 17, dt: float = 0.5, seed: int = 0,
                 with_images: bool = True, split_frac: float = 0.8,
                 overwrite: bool = False) -> Tuple[List[str], int]:
    """生成合成数据集（与 nuScenes 同格式）。返回 (scene_names, n_samples)。"""
    cfg = default_config()
    data_root = data_root or cfg.data.data_root
    anno_dir = os.path.join(data_root, "annotations")
    risk_dir = os.path.join(data_root, "risk_maps")
    img_dir = os.path.join(data_root, "synthetic")
    os.makedirs(anno_dir, exist_ok=True)
    os.makedirs(risk_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    grid = GridGeometry(cfg.grid.half_range, cfg.grid.cell_size)
    label_cfg = cfg.label
    img_size = cfg.data.img_size            # (H, W)
    H, W = img_size
    cameras = cfg.data.cameras

    names = scenes or [t["name"] for t in SCENE_TEMPLATES]
    templates = {t["name"]: t for t in SCENE_TEMPLATES}

    n_total = 0
    for name in names:
        tpl = templates[name]
        if os.path.isdir(os.path.join(risk_dir, name)) and not overwrite:
            print(f"[synthetic] skip existing scene {name}")
            continue
        os.makedirs(os.path.join(img_dir, name), exist_ok=True)
        ego_v = tpl["ego_v"]
        for k in range(per_scene):
            tau = k * dt
            ego_pos = np.asarray([ego_v * tau, 0.0, 0.0])
            boxes, cats, vel = [], [], []
            actors_ego = []
            for a in tpl["actors"]:
                p_w = np.asarray([a["x"], a["y"]], dtype=np.float64) +                     np.asarray([a.get("vx", 0.0), a.get("vy", 0.0)]) * tau
                p_e = p_w - ego_pos[:2]
                yaw_e = a["yaw"]
                boxes.append([p_e[0], p_e[1], yaw_e, a["length"], a["width"]])
                cats.append(a["cat"])
                vel.append([a.get("vx", 0.0), a.get("vy", 0.0)])
                actors_ego.append({"x": float(p_e[0]), "y": float(p_e[1]), "yaw": yaw_e,
                                   "length": a["length"], "width": a["width"],
                                   "height": a["height"], "cat": a["cat"]})
            token = f"{name}_{k:03d}"
            map_ego = _ego_geometry(ego_pos)

            cams = {}
            if with_images:
                for cam in cameras:
                    img = render_keyframe(actors_ego, map_ego, cam, img_size)
                    rel = f"synthetic/{name}/{token}_{cam}.png"
                    img.save(os.path.join(data_root, rel))
                    K, M = cam_params(cam, W, H)
                    cams[cam] = {"path": rel, "K": K, "M_ego2cam": M, "img_wh": (W, H)}

            cats_code = np.asarray([NUSC_CATEGORY_MAP.get(c, -1) for c in cats], dtype=np.int64)
            ann = {
                "scene_token": name, "sample_token": token,
                "boxes": np.asarray(boxes, dtype=np.float64),
                "cats": cats_code,
                "vel_ego": np.asarray(vel, dtype=np.float64),
                "R_e": np.eye(3), "t_e": np.zeros(3), "yaw_ego": 0.0,
                "cams": cams,
            }
            risk = build_risk_sample(ann, grid, label_cfg, map_ego)
            save_sample(ann, risk, anno_dir, risk_dir)
            n_total += 1
        print(f"[synthetic] scene {name}: {per_scene} frames, ego_v={ego_v} ({tpl['trend']})")

    order = [n for n in names if os.path.isdir(os.path.join(risk_dir, n))]
    n_tr = max(1, int(round(len(order) * split_frac)))
    val = order[n_tr:] if order[n_tr:] else [order[-1]]
    save_splits(data_root, order[:n_tr], val)
    print(f"[synthetic] done: {len(order)} scenes, {n_total} samples, "
          f"train={len(order[:n_tr])} val={len(val)}")
    return order, n_total


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="生成合成数据（与 nuScenes 同格式）")
    ap.add_argument("--out", default=None, help="data 根目录（默认 config.data_root）")
    ap.add_argument("--scenes", default=None, nargs="*", help="场景名列表；缺省=全部模板")
    ap.add_argument("--per-scene", type=int, default=17)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    scenes = args.scenes if args.scenes and len(args.scenes) else None
    generate_all(args.out, scenes, per_scene=args.per_scene, dt=args.dt, seed=args.seed,
                 with_images=not args.no_images, overwrite=args.overwrite)
