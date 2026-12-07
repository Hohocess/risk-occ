"""nuScenes-mini 轻量数据处理 + 训练数据集。

两个职责：
  1. 把 nuScenes-mini 原始标注转换为轻量伪标签（tools/build_pseudo_labels.py 使用）：
     静态风险（3D box 投影 + 类别权重）、动态风险（速度外推 1s 扫掠 + 膨胀）、
     地图风险（HD Map 栅格化）、未知区域地板 0.05 -> 逐像素 max 融合。
  2. RiskMapDataset：直接从已生成的 annotations/risk_maps npz 加载，训练/评估零 devkit 依赖。

坐标系：自车 x 前 y 左 z 上；BEV 网格行 0 = y+half_range。
"""
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from datasets.rasterizer import (
    GridGeometry, rasterize_static, rasterize_dynamic, collect_context,
    build_map_risk, fuse_risk, filter_boxes, rasterize_sem,
)
from config import Config, LabelCfg, GridCfg

# numpy -> torch 仅在训练代码路径需要
try:
    import torch
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False

# nuScenes 类别 -> 统一编码
NUSC_CATEGORY_MAP = {
    "vehicle.car": 0, "vehicle.bus.bendy": 1, "vehicle.bus.rigid": 1,
    "vehicle.truck": 2, "vehicle.trailer": 3,
    "human.pedestrian.adult": 4, "human.pedestrian.child": 4, "human.pedestrian.wheelchair": 4,
    "human.pedestrian.stroller": 4, "human.pedestrian.personal_mobility": 4,
    "vehicle.bicycle": 5, "vehicle.motorcycle": 6,
}

NUSC_CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")


# ---------------------------------------------------------------------------
# 1. 从 nuScenes 原始标注构建轻量标注
# ---------------------------------------------------------------------------

def annotation_from_sample(nusc, sample_token: str, cameras: Sequence[str],
                           half_range: float = 30.0) -> Optional[dict]:
    """把一个关键帧的标注转换为轻量格式（只含点云无关的 2D 信息）。"""
    from pyquaternion import Quaternion

    sample = nusc.get("sample", sample_token)
    first_cam = next((c for c in cameras if c in sample["data"]), None)
    if first_cam is None:
        return None
    cam_sd0 = nusc.get("sample_data", sample["data"][first_cam])
    ego_pose = nusc.get("ego_pose", cam_sd0["ego_pose_token"])
    R_e = Quaternion(ego_pose["rotation"]).rotation_matrix      # ego -> global
    t_e = np.asarray(ego_pose["translation"], dtype=np.float64)
    yaw_ego = float(np.arctan2(R_e[1, 0], R_e[0, 0]))

    boxes, cats, vel_ego = [], [], []
    for ann_tok in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_tok)
        cat = ann["category_name"]
        code = NUSC_CATEGORY_MAP.get(cat, 0)
        w, l, h = ann["size"]
        q = Quaternion(ann["rotation"]).rotation_matrix
        c_g = np.asarray(ann["translation"], dtype=np.float64)
        c_e = R_e.T @ (c_g - t_e)
        yaw_g = float(np.arctan2(q[1, 0], q[0, 0]))
        yaw_e = yaw_g - yaw_ego
        boxes.append([c_e[0], c_e[1], yaw_e, l, w])
        cats.append(code)
        v = np.asarray(ann.get("velocity", [0.0, 0.0]), dtype=np.float64)
        v = np.where(np.isnan(v), 0.0, v)
        vel_ego.append((R_e.T @ np.array([v[0], v[1], 0.0]))[:2])
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    vel_ego = np.asarray(vel_ego, dtype=np.float64).reshape(-1, 2)
    cats = np.asarray(cats, dtype=np.int64).reshape(-1)

    cams = {}
    for cam in cameras:
        if cam not in sample["data"]:
            continue
        cam_sd = nusc.get("sample_data", sample["data"][cam])
        cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
        K = np.asarray(cs["camera_intrinsic"], dtype=np.float64).reshape(3, 3)
        R_s2e = Quaternion(cs["rotation"]).rotation_matrix      # sensor -> ego
        t_s2e = np.asarray(cs["translation"], dtype=np.float64)
        M_cam2ego = np.eye(4)
        M_cam2ego[:3, :3] = R_s2e
        M_cam2ego[:3, 3] = t_s2e
        M_ego2cam = np.linalg.inv(M_cam2ego)
        try:
            sensor = nusc.get("sensor", cam_sd["sensor_token"])
            w_img, h_img = int(sensor["width"]), int(sensor["height"])
        except Exception:
            w_img, h_img = 1600, 900
        cams[cam] = {
            "path": str(cam_sd["filename"]),
            "K": K, "M_ego2cam": M_ego2cam, "img_wh": (w_img, h_img),
        }
    if not cams:
        return None
    return {
        "sample_token": sample_token, "scene_token": sample["scene_token"],
        "boxes": boxes, "cats": cats, "vel_ego": vel_ego,
        "R_e": R_e, "t_e": t_e, "yaw_ego": yaw_ego, "cams": cams,
    }


def map_data_from_nuscenes(nusc, scene, grid: GridGeometry,
                           half_range: float = 30.0) -> Optional[dict]:
    """从 HD Map 提取可行驶区多边形、车道线、停止线、斑马线（转自车坐标）。

    任何一步失败都降级返回 None（地图风险仅剩 unknown 地板）；调用方要容忍。
    """
    try:
        from nuscenes.map_expansion.map_api import NuScenesMap
        t_e = np.asarray(scene_ego_pos(nusc, scene["token"]), dtype=np.float64)
        log_rec = nusc.get("log", scene["log_token"])
        nmap = NuScenesMap(dataroot=nusc.dataroot, map_name=log_rec["location"])
        patch = (t_e[0], t_e[1], 2 * half_range, 2 * half_range)

        def _in_bounds(p):
            return p.shape[0] >= 2 and not (
                np.all(p[:, 0] > half_range + 10) or np.all(p[:, 0] < -half_range - 10)
                or np.all(p[:, 1] > half_range + 10) or np.all(p[:, 1] < -half_range - 10))

        def _poly_rings(geom):
            out = []
            for r in [geom.exterior] + list(geom.interiors):
                p = np.stack(r.xy, axis=-1) - t_e
                if _in_bounds(p):
                    out.append(p)
            return out

        recs = nmap.get_records_in_patch(patch, ["drivable_area", "lane", "stop_line", "ped_crossing"], "intersect")
        drivable, lanes, stop_lines, crossings = [], [], [], []
        for tok in recs.get("drivable_area", []):
            for ptok in nmap.get("drivable_area", tok).get("polygon_tokens", []):
                drivable += _poly_rings(nmap.extract_polygon(ptok))
        for tok in recs.get("lane", []):
            ptok = nmap.get("lane", tok).get("polygon_token")
            if ptok:
                lanes += _poly_rings(nmap.extract_polygon(ptok))
        for tok in recs.get("stop_line", []):
            ptok = nmap.get("stop_line", tok).get("polygon_token")
            if ptok:
                stop_lines += _poly_rings(nmap.extract_polygon(ptok))
        for tok in recs.get("ped_crossing", []):
            ptok = nmap.get("ped_crossing", tok).get("polygon_token")
            if ptok:
                crossings += _poly_rings(nmap.extract_polygon(ptok))
    except Exception as e:
        print(f"[map] 地图层解析降级：{e}")
        return None

    return {"drivable_polys": drivable, "lanes": lanes,
            "stop_lines": stop_lines, "crossing_polys": crossings,
            "ego_t": t_e}


def scene_ego_pos(nusc, scene_token: str) -> Tuple[float, float]:
    first = nusc.get("sample", nusc.get("scene", scene_token)["first_sample_token"])
    sd_tok = first["data"].get("CAM_FRONT") or next(iter(first["data"].values()))
    ep = nusc.get("ego_pose", nusc.get("sample_data", sd_tok)["ego_pose_token"])
    return tuple(ep["translation"][:2])


def rasterize_map_masks(map_data: Optional[dict], grid: GridGeometry) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """地图数据 -> (drivable_mask, lane_mask, element_masks)。地图缺失时返回空。"""
    H = W = grid.size
    drivable = np.zeros((H, W), dtype=bool)
    lane = np.zeros((H, W), dtype=bool)
    stop = np.zeros((H, W), dtype=bool)
    cross = np.zeros((H, W), dtype=bool)
    if not map_data:
        return drivable, lane, [stop, cross]
    for poly in map_data.get("drivable_polys", []):
        if poly.shape[0] >= 3:
            drivable |= grid.polygon_mask(poly)
    for line in map_data.get("lanes", []):
        if line.shape[0] >= 2:
            lane |= grid.polyline_mask(line, thickness_m=0.5)
    for line in map_data.get("stop_lines", []):
        if line.shape[0] >= 2:
            stop |= grid.polyline_mask(line, thickness_m=0.6)
    for poly in map_data.get("crossing_polys", []):
        if poly.shape[0] >= 3:
            cross |= grid.polygon_mask(poly)
    return drivable, lane, [stop, cross]


def build_risk_sample(ann: dict, grid: GridGeometry, label_cfg: LabelCfg,
                      map_data: Optional[dict] = None) -> dict:
    """从轻量标注 + 地图数据生成风险图与上下文通道。"""
    H = W = grid.size
    ann = filter_boxes(ann, grid.half_range)
    boxes, vel_ego, cats = ann["boxes"], ann["vel_ego"], ann["cats"]

    static = np.zeros((H, W), dtype=np.float32)
    dynamic = np.zeros((H, W), dtype=np.float32)
    rasterize_static(static, grid, boxes, cats, label_cfg.category_risk)
    rasterize_dynamic(dynamic, grid, boxes, vel_ego, cats, label_cfg.category_risk,
                      label_cfg.dynamic_extend_s, label_cfg.dynamic_dilate_m,
                      label_cfg.dynamic_dilate_per_speed, label_cfg.moving_speed_thresh)

    drivable, lane, element_masks = rasterize_map_masks(map_data, grid)
    map_risk = build_map_risk(grid, [drivable], [lane], element_masks,
                              unknown=label_cfg.unknown_risk,
                              non_drivable=label_cfg.non_drivable_risk,
                              element=label_cfg.map_element_risk)
    ctx = collect_context(grid, boxes, vel_ego, lane, drivable,
                          label_cfg.moving_speed_thresh)
    fused = fuse_risk(static, dynamic, map_risk)
    occ = (static > 0).astype(np.float32)
    speeds = np.linalg.norm(vel_ego, axis=1) if vel_ego.shape[0] else np.zeros(0)

    # 车道中心线（自车坐标，供规划器用）；真实数据暂用直行参考线
    lane_pts = np.zeros((0, 2), dtype=np.float64)
    if map_data and map_data.get("lanes"):
        cands = [line[(line[:, 0] > -5) & (line[:, 0] < 30)] for line in map_data["lanes"] if line.shape[0] >= 2]
        if cands:
            best = min(cands, key=lambda c: float(np.median(np.abs(c[:, 1]))))
            if best.shape[0] >= 2:
                lane_pts = best

    return {
        "context": ctx, "static": static, "dynamic": dynamic, "map_risk": map_risk,
        "fused": fused, "occ": occ, "drivable": drivable.astype(np.float32),
        "lane": lane.astype(np.float32), "lane_pts": lane_pts, "speeds": speeds,
    }


# ---------------------------------------------------------------------------
# 2. npz 存取
# ---------------------------------------------------------------------------

def save_sample(ann: dict, risk: dict, anno_dir: str, risk_dir: str):
    scene, tok = ann["scene_token"], ann["sample_token"]
    ano = os.path.join(anno_dir, scene)
    rsk = os.path.join(risk_dir, scene)
    os.makedirs(ano, exist_ok=True)
    os.makedirs(rsk, exist_ok=True)
    np.savez_compressed(os.path.join(ano, tok + ".npz"),
                        boxes=ann["boxes"], cats=ann["cats"], vel_ego=ann["vel_ego"],
                        sample_token=tok, scene_token=scene,
                        R_e=ann["R_e"], t_e=ann["t_e"], yaw_ego=ann["yaw_ego"],
                        cams=np.array([{}, ann["cams"]], dtype=object))
    np.savez_compressed(os.path.join(rsk, tok + ".npz"),
                        context=risk["context"], static=risk["static"],
                        dynamic=risk["dynamic"], map_risk=risk["map_risk"],
                        fused=risk["fused"], occ=risk["occ"],
                        drivable=risk["drivable"], lane=risk["lane"],
                        lane_pts=risk["lane_pts"])


# ---------------------------------------------------------------------------
# 3. splits 与训练数据集
# ---------------------------------------------------------------------------

def save_splits(data_root: str, train: List[str], val: List[str]):
    with open(os.path.join(data_root, "splits.json"), "w", encoding="utf-8") as f:
        json.dump({"train": train, "val": val}, f, ensure_ascii=False, indent=2)


def load_splits(data_root: str) -> Tuple[List[str], List[str]]:
    p = os.path.join(data_root, "splits.json")
    if not os.path.exists(p):
        return [], []
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    return list(d.get("train", [])), list(d.get("val", []))


def _first_sample_of(scene_dir: str) -> str:
    for name in os.listdir(scene_dir):
        if name.endswith(".npz"):
            return name[:-4]
    return ""


class RiskMapDataset(object):
    """从生成的 npz 加载样本。phase 1 返回栅格上下文；phase 2 额外返回三目图像与 LSS/IPM 投影表。"""

    def __init__(self, data_root: str, scenes: Sequence[str], cfg: Config,
                 phase: int = 1, with_images: bool = True,
                 nuscenes_dir: Optional[str] = None):
        self.data_root = data_root
        self.nuscenes_dir = (nuscenes_dir or cfg.data.nuscenes_mini_dir
                             or os.path.join(data_root, "nuscenes-mini"))
        self.scenes = [s for s in scenes if os.path.isdir(os.path.join(data_root, "risk_maps", s))]
        self.cfg = cfg
        self.grid = GridGeometry(cfg.grid.half_range, cfg.grid.cell_size)
        self.phase = phase
        self.with_images = with_images
        self.samples: List[Tuple[str, str]] = []
        for s in self.scenes:
            rd = os.path.join(data_root, "risk_maps", s)
            for name in sorted(os.listdir(rd)):
                if name.endswith(".npz"):
                    tok = name[:-4]
                    if os.path.exists(os.path.join(data_root, "annotations", s, name)):
                        self.samples.append((s, tok))
        if self.phase == 2:
            # 预过滤无相机标定的样本
            self.samples = [st for st in self.samples
                            if self._has_cam_meta(st[0], st[1])]
        self._ipm_cache = {}
        self._sem_cache = {}
        self.lss_mode = bool(getattr(self.cfg.model, "bev_source", "lss") == "lss")
        self._lss_cache = {}

    def _has_cam_meta(self, scene, tok) -> bool:
        p = os.path.join(self.data_root, "annotations", scene, tok + ".npz")
        try:
            d = np.load(p, allow_pickle=True)
            cams = d["cams"][1]
            return bool(cams) and all(c in cams for c in self.cfg.data.cameras)
        except Exception:
            return False

    def __len__(self):
        return len(self.samples)

    def _load_risk(self, scene, tok) -> dict:
        p = os.path.join(self.data_root, "risk_maps", scene, tok + ".npz")
        d = np.load(p)
        return {k: d[k] for k in ("context", "static", "dynamic", "map_risk", "fused", "occ", "lane_pts")}

    def _load_sem(self, scene, tok) -> Optional[np.ndarray]:
        """从标注框生成 BEV 语义掩码 (C,N,N)；sem_classes<=0 返回 None。"""
        n_cls = int(getattr(self.cfg.model, "sem_classes", 0))
        if n_cls <= 0:
            return None
        key = (scene, tok)
        if key in self._sem_cache:
            return self._sem_cache[key]
        sem = np.zeros((n_cls, self.grid.size, self.grid.size), dtype=np.float32)
        try:
            ap = os.path.join(self.data_root, "annotations", scene, tok + ".npz")
            d = np.load(ap, allow_pickle=True)
            ann = filter_boxes({"boxes": np.asarray(d["boxes"], dtype=np.float64).reshape(-1, 5),
                                "cats": d["cats"],
                                "vel_ego": np.asarray(d["vel_ego"], dtype=np.float64).reshape(-1, 2)},
                               self.grid.half_range)
            rasterize_sem(sem, self.grid, ann["boxes"], ann["cats"], n_cls)
        except Exception:
            pass
        self._sem_cache[key] = sem
        return sem

    def _load_images(self, scene, tok) -> Optional[dict]:
        if not self.with_images:
            return None
        p = os.path.join(self.data_root, "annotations", scene, tok + ".npz")
        d = np.load(p, allow_pickle=True)
        cams = d["cams"][1]
        if not cams:
            return None
        imgs = []
        wh = self.cfg.data.img_size
        Hf, Wf = self._feat_size(wh)
        if self.lss_mode:
            mcfg = self.cfg.model
            P = Hf * Wf * mcfg.depth_bins
            valid_all, cells_all = [], []
            count_all = None
            for ci, cam in enumerate(self.cfg.data.cameras):
                if cam not in cams:
                    return None
                meta = cams[cam]
                img_path = meta["path"]
                if not (img_path.startswith("synthetic/") or (os.sep + "synthetic" + os.sep) in img_path):
                    img_path = os.path.join(self.nuscenes_dir, img_path)
                img = self._read_image(img_path)
                if img is None:
                    img = np.zeros((3, wh[1], wh[0]), dtype=np.float32)  # CHW 零垫
                imgs.append(img)
                valid, cells, count = self._lss_for(cam, meta, wh, (Wf, Hf))
                valid_all.append(valid + ci * P)         # 相机偏移：cam c 的特征占据 [c*P, (c+1)*P)
                cells_all.append(cells)
                count_all = count if count_all is None else count_all + count
            return {
                "images": np.stack(imgs),
                "lss_valid": np.concatenate(valid_all).astype(np.int64),
                "lss_cells": np.concatenate(cells_all).astype(np.int64),
                "lss_count": count_all.astype(np.float32),
            }
        grids, masks = [], []
        for cam in self.cfg.data.cameras:
            if cam not in cams:
                return None
            meta = cams[cam]
            img_path = meta["path"]
            if not (img_path.startswith("synthetic/") or (os.sep + "synthetic" + os.sep) in img_path):
                img_path = os.path.join(self.nuscenes_dir, img_path)
            img = self._read_image(img_path)
            if img is None:
                img = np.zeros((3, wh[1], wh[0]), dtype=np.float32)  # CHW 零垫
            imgs.append(img)
            g, m = self._ipm_for(cam, meta, wh, (Wf, Hf))
            grids.append(g)
            masks.append(m)
        return {"images": np.stack(imgs), "grids": np.stack(grids), "masks": np.stack(masks)}

    def _feat_size(self, wh):
        stride = 32  # mobilenet_v3_small / resnet18 均为 stride 32
        return (max(1, wh[0] // stride), max(1, wh[1] // stride))

    def _ipm_for(self, cam, meta, img_size, feat_wh):
        key = (cam, img_size)
        if key not in self._ipm_cache:
            from models.mobilenet_bev import build_ipm_tables, scaled_intrinsics
            W, H = img_size
            K = scaled_intrinsics(meta["K"], meta["img_wh"][0], meta["img_wh"][1], W, H)
            g, m = build_ipm_tables(self.grid, K, meta["M_ego2cam"], (W, H), feat_wh)
            self._ipm_cache[key] = (g, m)
        return self._ipm_cache[key]

    def _lss_for(self, cam, meta, img_size, feat_wh):
        key = (cam, img_size)
        if key not in self._lss_cache:
            from models.mobilenet_bev import build_lss_tables, scaled_intrinsics
            W, H = img_size
            K = scaled_intrinsics(meta["K"], meta["img_wh"][0], meta["img_wh"][1], W, H)
            M_cam2ego = np.linalg.inv(np.asarray(meta["M_ego2cam"], dtype=np.float64))
            mcfg = self.cfg.model
            self._lss_cache[key] = build_lss_tables(
                self.grid, K, M_cam2ego, (W, H), feat_wh,
                mcfg.depth_start, mcfg.depth_end, mcfg.depth_bins)
        return self._lss_cache[key]

    def _read_image(self, path):
        try:
            from PIL import Image
            if not os.path.isabs(path):
                path = os.path.join(self.data_root, path)
            img = Image.open(path).convert("RGB")
            W, H = self.cfg.data.img_size
            img = img.resize((W, H), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            mean = np.asarray(self.cfg.data.img_mean, dtype=np.float32)
            std = np.asarray(self.cfg.data.img_std, dtype=np.float32)
            out = (arr - mean) / std
            return np.ascontiguousarray(out.transpose(2, 0, 1))  # HWC -> CHW
        except Exception:
            return None

    def __getitem__(self, idx):
        scene, tok = self.samples[idx]
        r = self._load_risk(scene, tok)
        out = {
            "context": torch.from_numpy(r["context"]),
            "gt": torch.from_numpy(np.stack([r["static"], r["dynamic"], r["map_risk"]], axis=0)),
            "fused": torch.from_numpy(r["fused"]),
            "occ": torch.from_numpy(r["occ"]),
            "lane_pts": torch.from_numpy(np.asarray(r["lane_pts"], dtype=np.float32)),
            "scene": scene, "token": tok,
        }
        sem = self._load_sem(scene, tok)
        if sem is not None:
            out["sem"] = torch.from_numpy(sem)
        if self.phase == 2:
            im = self._load_images(scene, tok)
            if im is None:
                n = self.grid.size
                im = {"images": np.zeros((len(self.cfg.data.cameras), 3) + tuple(self.cfg.data.img_size), dtype=np.float32)}
                if self.lss_mode:
                    im["lss_valid"] = np.zeros(0, dtype=np.int64)
                    im["lss_cells"] = np.zeros(0, dtype=np.int64)
                    im["lss_count"] = np.zeros(n * n, dtype=np.float32)
                else:
                    im["grids"] = np.zeros((len(self.cfg.data.cameras), n, n, 2), dtype=np.float32)
                    im["masks"] = np.zeros((len(self.cfg.data.cameras), n, n), dtype=bool)
            out["images"] = torch.from_numpy(im["images"])
            if self.lss_mode:
                out["lss_valid"] = torch.from_numpy(im["lss_valid"])
                out["lss_cells"] = torch.from_numpy(im["lss_cells"])
                out["lss_count"] = torch.from_numpy(im["lss_count"])
            else:
                out["grids"] = torch.from_numpy(im["grids"])
                out["masks"] = torch.from_numpy(im["masks"])
        return out
