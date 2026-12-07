# -*- coding: utf-8 -*-
"""riskocc_lite 网页可视化服务(零第三方 web 依赖: 标准库 http.server + PIL + torch)。

前端页面: web/index.html
接口:
  GET  /               -> web/index.html
  GET  /api/scenes     -> {"scenes": [{"name", "frames", "toks"}]}   9 个合成场景
  POST /api/process    {"scene", "tok"} -> 数据集样本三目推理
  POST /api/upload     {"image": b64 JPEG} -> 任意图片/视频帧(单目, 默认标定近似)

运行:  python web_app.py [--port 8899] [--checkpoint checkpoints/best_webdemo.pt]
"""
import argparse
import base64
import io
import json
import os
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT, "web")

import torch
from config import load_config

CFG = load_config([])  # 默认 lss 阶段2 配置
try:
    from config import config_from_dict
except Exception:  # pragma: no cover
    config_from_dict = None

from datasets.nuscenes_lite import RiskMapDataset, load_splits
from models.mobilenet_bev import RiskOcc4DModel, build_lss_tables, scaled_intrinsics
from datasets.rasterizer import rasterize_sem, filter_boxes

GRID = RiskMapDataset(ROOT + "/data", [], CFG, phase=2).grid  # GridGeometry(half=30, cell=0.6, N=100)
N = GRID.size
DEPTH_BINS = getattr(CFG.model, "depth_bins", 41)
DEPTH_START = float(getattr(CFG.model, "depth_start", 4.0))
DEPTH_END = float(getattr(CFG.model, "depth_end", 45.0))
DEPTH_C = np.linspace(DEPTH_START, DEPTH_END, DEPTH_BINS, dtype=np.float32)

_model = None
_model_lock = threading.Lock()


def get_model(ckpt: str):
    """单例加载阶段2 checkpoint(支持新/旧格式)。"""
    global _model
    if _model is not None:
        return _model
    if not ckpt or not os.path.exists(ckpt):
        raise RuntimeError("未找到阶段2 checkpoint: %s(先训练: python train.py --model.phase 2 ...)" % ckpt)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model" in ck:
        mcfg = config_from_dict(ck["config"]) if config_from_dict else CFG
        model = RiskOcc4DModel(mcfg)
        model.load_state_dict(ck["model"])
    else:  # 旧格式: 直接是 state_dict
        model = RiskOcc4DModel(CFG)
        model.load_state_dict(ck)
    model.eval()
    _model = model
    return _model


# ---------------------------------------------------------------------------
# 可视化渲染(零 matplotlib/tkinter 依赖)
# ---------------------------------------------------------------------------

def _hot_lut():
    """标准 hot 色表(0 黑 -> 红 -> 黄 -> 白) 256x3。"""
    t = np.linspace(0.0, 1.0, 256)
    r = np.clip(3.0 * t, 0.0, 1.0)
    gr = np.clip(3.0 * t - 1.0, 0.0, 1.0)
    b = np.clip(3.0 * t - 2.0, 0.0, 1.0)
    return (np.stack([r, gr, b], axis=-1) * 255.0).astype(np.uint8)


def _jet_lut():
    """近似 jet: 蓝(近) -> 青 -> 黄 -> 红(远)。"""
    t = np.linspace(0.0, 1.0, 256)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    gr = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    return (np.stack([r, gr, b], axis=-1) * 255.0).astype(np.uint8)


_HOT_R_LUT = _hot_lut()[::-1].copy()   # 白(安全) -> 红/黑(危险)
_JET_LUT = _jet_lut()


def draw_ego(img: Image.Image):
    """在 BEV 图中心画自车: 蓝圈 + 向右(车头 x+) 箭头。"""
    w, h = img.size
    cx, cy = w / 2.0, h / 2.0
    d = ImageDraw.Draw(img)
    r = max(4.0, w * 0.018)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(30, 144, 255), width=3)
    ln = r * 1.6
    d.line([cx, cy, cx + ln, cy], fill=(30, 144, 255), width=3)
    d.polygon([(cx + ln, cy), (cx + ln - 5, cy - 4), (cx + ln - 5, cy + 4)], fill=(30, 144, 255))
    return img


def _to_img(arr: np.ndarray, lut: np.ndarray, size: int = 420) -> Image.Image:
    a = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    idx = (a * 255.0).astype(np.uint8)
    rgb = lut[idx]
    return Image.fromarray(rgb, "RGB").resize((size, size), Image.LANCZOS)


def b64jpeg(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_risk(arr: np.ndarray, size: int = 420) -> Image.Image:
    """风险热图: 白=安全 -> 红/黑=危险。2%-98% 分位拉伸增强对比(显示用)。"""
    a = np.asarray(arr, dtype=np.float32)
    lo = float(np.percentile(a, 2))
    hi = float(np.percentile(a, 98))
    if hi > lo + 1e-6:
        a = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    img = _to_img(a, _HOT_R_LUT, size)
    return draw_ego(img)


def render_depth_viz(depth_map: np.ndarray, size: int = 420) -> Image.Image:
    """LSS 软深度加权平均 BEV: jet 色(近蓝 -> 远红), 无投影点染黑。"""
    a = np.asarray(depth_map, dtype=np.float32)
    has = a > 0
    if has.any():
        lo, hi = float(np.percentile(a[has], 2)), float(np.percentile(a[has], 98))
    else:
        lo, hi = 0.0, 1.0
    norm = np.zeros_like(a)
    if hi > lo + 1e-6:
        norm[has] = np.clip((a[has] - lo) / (hi - lo), 0.0, 1.0)
    idx = (norm * 255.0).astype(np.uint8)
    rgb = _JET_LUT[idx].copy()
    rgb[~has] = (8, 8, 8)  # 无投影 = 黑
    img = Image.fromarray(rgb, "RGB").resize((size, size), Image.LANCZOS)
    return draw_ego(img)


def _SEM_COLORS():
    """语义类别 -> RGB：0=车辆(红) 1=行人(绿) 2=两轮(黄)。"""
    return {0: (233, 70, 70), 1: (80, 200, 110), 2: (235, 185, 70)}


_SEM_COLORS_D = _SEM_COLORS()


def render_sem(probs: np.ndarray, size: int = 420) -> Image.Image:
    """语义分割概率 (C,N,N) -> 彩色叠加图(背景深灰, 每类按概率 alpha)。"""
    C, N, _ = probs.shape
    vis = np.full((N, N, 3), 16, dtype=np.float32)
    for c in range(C):
        col = np.asarray(_SEM_COLORS_D.get(c, (200, 200, 200)), dtype=np.float32)
        a = np.clip(probs[c], 0.0, 1.0)[..., None]
        vis = vis * (1.0 - a) + col[None, None, :] * a
    img = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8), "RGB")
    return draw_ego(img.resize((size, size), Image.LANCZOS))


def render_sem_gt(mask: np.ndarray, size: int = 420) -> Image.Image:
    """标注框 GT 语义掩码 (C,N,N) 0/1 -> 实色图。"""
    C, N, _ = mask.shape
    vis = np.zeros((N, N, 3), dtype=np.float32)
    for c in range(C):
        col = np.asarray(_SEM_COLORS_D.get(c, (200, 200, 200)), dtype=np.float32)
        vis[mask[c] > 0] = col
    img = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8), "RGB")
    return draw_ego(img.resize((size, size), Image.LANCZOS))


def sem_gt_for(scene: str, tok: str, n_classes: int = 3) -> np.ndarray:
    """从 annotations 的 boxes/cats 栅格化语义 GT (C,N,N)。"""
    ap = os.path.join(ROOT, "data", "annotations", scene, tok + ".npz")
    if not os.path.exists(ap):
        return None
    d = np.load(ap, allow_pickle=True)
    ann = filter_boxes({"boxes": np.asarray(d["boxes"], dtype=np.float64).reshape(-1, 5),
                        "cats": d["cats"],
                        "vel_ego": np.asarray(d["vel_ego"], dtype=np.float64).reshape(-1, 2)},
                       GRID.half_range)
    mask = np.zeros((n_classes, N, N), dtype=np.float32)
    rasterize_sem(mask, GRID, ann["boxes"], ann["cats"], n_classes)
    return mask


def sem_ious(pred_prob: np.ndarray, gt: np.ndarray) -> list:
    """逐类 IoU：pred>0.5 vs GT>0。"""
    pred = (np.asarray(pred_prob) > 0.5).astype(np.float32)
    out = []
    for c in range(pred.shape[0]):
        inter = float(((pred[c] > 0) & (gt[c] > 0)).sum())
        union = float(((pred[c] > 0) | (gt[c] > 0)).sum())
        out.append(inter / max(union, 1e-6))
    return out


def render_input_trio(images: np.ndarray) -> Image.Image:
    """images: (C,3,H,W) 归一化 -> 三目横向拼接原图。"""
    mean = np.asarray(CFG.data.img_mean, dtype=np.float32)
    std = np.asarray(CFG.data.img_std, dtype=np.float32)
    denorm = images.transpose(0, 2, 3, 1) * std + mean
    denorm = np.clip(denorm * 255.0, 0, 255).astype(np.uint8)
    trio = np.concatenate([denorm[i] for i in range(denorm.shape[0])], axis=1)
    return Image.fromarray(trio, "RGB")


# ---------------------------------------------------------------------------
# 推理管线
# ---------------------------------------------------------------------------

_ds_cache = {}
_ds_lock = threading.Lock()


def get_ds(scene: str) -> RiskMapDataset:
    key = scene
    with _ds_lock:
        if key not in _ds_cache:
            _ds_cache[key] = RiskMapDataset(
                ROOT + "/data", [scene], CFG, phase=2, with_images=True)
        return _ds_cache[key]


def list_scenes():
    """返回 9 个合成场景 [{name, frames, toks}]。"""
    train, val = load_splits(ROOT + "/data")
    scenes = []
    seen = set()
    for s in train + val:
        if s in seen:
            continue
        seen.add(s)
        ds = get_ds(s)
        toks = [t for _, t in ds.samples]
        scenes.append({"name": s, "frames": len(toks), "toks": toks})
    # 补 data/risk_maps 下其余 syn_* 场景(数据齐备即可浏览)
    for name in sorted(os.listdir(ROOT + "/data/risk_maps")):
        if not name.startswith("syn_") or name in seen:
            continue
        if os.path.isdir(ROOT + "/data/risk_maps/" + name):
            seen.add(name)
            ds = get_ds(name)
            toks = [t for _, t in ds.samples]
            scenes.append({"name": name, "frames": len(toks), "toks": toks})
    return scenes


def lss_depth_bev(model, images: np.ndarray, valid: np.ndarray,
                  cells: np.ndarray, count: np.ndarray, n_cam: int) -> np.ndarray:
    """从编码器深度概率做软深度加权聚合, 得到每 BEV 格平均深度(米)。"""
    t = torch.from_numpy(images)                      # (C,3,H,W)
    with torch.no_grad():
        feats, probs = model.enc(t)                   # (C,Df,Hf,Wf),(C,D,Hf,Wf)
    D = probs.shape[1]
    P = probs.shape[2] * probs.shape[3] * D
    prob_flat = probs.numpy().reshape(probs.shape[0], -1)  # (C, P)
    v = np.asarray(valid, dtype=np.int64)
    c = np.asarray(cells, dtype=np.int64)
    wsum = np.zeros(N * N, dtype=np.float64)
    depth = np.zeros(N * N, dtype=np.float64)
    for ci in range(min(n_cam, prob_flat.shape[0])):
        off = ci * P
        seg = (v >= off) & (v < off + P)
        if not seg.any():
            continue
        vv = v[seg] - off
        cc = c[seg]
        dv = vv % D                                   # 深度档
        p = prob_flat[ci, vv]
        np.add.at(wsum, cc, p)
        np.add.at(depth, cc, p * DEPTH_C[dv])
    dm = np.zeros(N * N, dtype=np.float32)
    nz = wsum > 0
    dm[nz] = (depth[nz] / wsum[nz]).astype(np.float32)
    return dm.reshape(N, N)


def process_sample(scene: str, tok: str, ckpt: str):
    t0 = time.time()
    model = get_model(ckpt)
    ds = get_ds(scene)
    if not tok:
        tok = ds.samples[0][1]
    pairs = dict((t, s) for s, t in ds.samples)
    if tok not in pairs:
        raise KeyError("scene=%s 无样本 tok=%s" % (scene, tok))

    def _idx():
        for i, (s, t) in enumerate(ds.samples):
            if t == tok:
                return i
        return 0

    b = ds[_idx()]
    images = b["images"].numpy()
    valid = b["lss_valid"].numpy()[None]
    cells = b["lss_cells"].numpy()[None]
    count = b["lss_count"].numpy()[None]
    with torch.no_grad():
        t_img = torch.from_numpy(images)[None]
        if getattr(model, "has_sem", False):
            logits, sem_logits = model.forward_sem(t_img, torch.from_numpy(valid),
                                                   torch.from_numpy(cells), torch.from_numpy(count))
        else:
            logits = model(t_img, torch.from_numpy(valid), torch.from_numpy(cells),
                           torch.from_numpy(count))
    risk = torch.sigmoid(logits[0]).numpy().max(axis=0)   # (N,N)
    depth = lss_depth_bev(model, images, b["lss_valid"].numpy(),
                          b["lss_cells"].numpy(), b["lss_count"].numpy(), len(CFG.data.cameras))
    gt = b["fused"].numpy() if "fused" in b else None
    cov = float((b["lss_count"].numpy() > 0).mean())
    ms = (time.time() - t0) * 1000.0
    out = {
        "scene": scene, "tok": tok, "ms": ms,
        "pred_mean": float(risk.mean()), "pred_max": float(risk.max()),
        "depth_coverage": cov,
        "input": b64jpeg(render_input_trio(images)),
        "bev_depth": b64jpeg(render_depth_viz(depth)),
        "pred": b64jpeg(render_risk(risk)),
        "gt": b64jpeg(render_risk(gt, size=420)) if gt is not None else "",
    }
    if getattr(model, "has_sem", False):
        sem_probs = torch.sigmoid(sem_logits[0]).numpy()          # (3,N,N)
        out["sem"] = b64jpeg(render_sem(sem_probs))
        sg = sem_gt_for(scene, tok, model.sem_classes)
        if sg is not None:
            out["sem_gt"] = b64jpeg(render_sem_gt(sg))
            out["sem_iou"] = [round(x, 3) for x in sem_ious(sem_probs, sg)]
    return out


_default_lss = None


def _default_lss_table():
    """预置近似标定: 第一个合成场景的 CAM_FRONT(演示任意图片/视频时几何近似)。"""
    global _default_lss
    if _default_lss is not None:
        return _default_lss
    ds = get_ds(list_scenes()[0]["name"])
    _, tok = ds.samples[0]
    import numpy as _np
    d = _np.load(ROOT + "/data/annotations/%s/%s.npz" % (list_scenes()[0]["name"], tok),
                 allow_pickle=True)
    cams = d["cams"][1]
    meta = cams["CAM_FRONT"]
    W, H = CFG.data.img_size
    K = scaled_intrinsics(meta["K"], meta["img_wh"][0], meta["img_wh"][1], W, H)
    M_cam2ego = _np.linalg.inv(_np.asarray(meta["M_ego2cam"], dtype=_np.float64))
    Hf = max(1, W // 32)
    Wf = max(1, H // 32)
    v, c, cnt = build_lss_tables(GRID, K, M_cam2ego, (W, H), (Wf, Hf),
                                 DEPTH_START, DEPTH_END, DEPTH_BINS)
    _default_lss = (v, c, cnt)
    return _default_lss


def process_upload(image_b64: str, ckpt: str, frame: int = 0):
    t0 = time.time()
    model = get_model(ckpt)
    raw = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
    W, H = CFG.data.img_size
    img = raw.resize((W, H), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.asarray(CFG.data.img_mean, dtype=np.float32)
    std = np.asarray(CFG.data.img_std, dtype=np.float32)
    x = np.ascontiguousarray(((arr - mean) / std).transpose(2, 0, 1))[None]  # (1,3,H,W)
    v, c, cnt = _default_lss_table()
    with torch.no_grad():
        t_x = torch.from_numpy(x)
        if getattr(model, "has_sem", False):
            logits, sem_logits = model.forward_sem(t_x, torch.from_numpy(v)[None],
                                                   torch.from_numpy(c)[None], torch.from_numpy(cnt)[None])
        else:
            logits = model(t_x, torch.from_numpy(v)[None],
                           torch.from_numpy(c)[None], torch.from_numpy(cnt)[None])
    risk = torch.sigmoid(logits[0]).numpy().max(axis=0)
    depth = lss_depth_bev(model, x[0], v, c, cnt, 1)
    cov = float((cnt > 0).mean())
    ms = (time.time() - t0) * 1000.0
    buf = io.BytesIO()
    raw.save(buf, "JPEG", quality=88)
    return {
        "frame": frame, "ms": ms,
        "pred_mean": float(risk.mean()), "pred_max": float(risk.max()),
        "depth_coverage": cov,
        "input": base64.b64encode(buf.getvalue()).decode("ascii"),
        "bev_depth": b64jpeg(render_depth_viz(depth)),
        "pred": b64jpeg(render_risk(risk)),
        "gt": "",
    }
    if getattr(model, "has_sem", False):
        out["sem"] = b64jpeg(render_sem(torch.sigmoid(sem_logits[0]).numpy()))
    return out


# ---------------------------------------------------------------------------
# HTTP 服务
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "RiskOcc4DWeb/1.0"

    def log_message(self, fmt, *args):  # 静默访问日志(控制台 GBK 乱码无碍)
        pass

    def _send(self, code, payload, ctype="application/json"):
        body = payload.encode("utf-8") if isinstance(payload, str) else payload
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            try:
                with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
                return
            except Exception:
                self._send(404, json.dumps({"error": "web/index.html 不存在"}))
                return
        if path == "/api/scenes":
            try:
                self._send(200, json.dumps({"scenes": list_scenes()}))
            except Exception as e:
                self._send(500, json.dumps({"error": str(e)}))
            return
        self._send(404, json.dumps({"error": "not found: " + path}))

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            ln = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(ln).decode("utf-8")) if ln else {}
        except Exception as e:
            self._send(400, json.dumps({"error": "bad body: %s" % e}))
            return
        if path == "/api/process":
            try:
                out = process_sample(req.get("scene", ""), req.get("tok", ""), self.server.ckpt)
                self._send(200, json.dumps(out))
            except Exception as e:
                self._send(500, json.dumps({"error": str(e)}))
            return
        if path == "/api/upload":
            try:
                out = process_upload(req.get("image", ""), self.server.ckpt,
                                     int(req.get("frame", 0)))
                self._send(200, json.dumps(out))
            except Exception as e:
                self._send(500, json.dumps({"error": str(e)}))
            return
        self._send(404, json.dumps({"error": "not found: " + path}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "checkpoints", "best_webdemo.pt"))
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    srv.ckpt = args.checkpoint
    print("[web] http://127.0.0.1:%d  checkpoint=%s" % (args.port, args.checkpoint))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
