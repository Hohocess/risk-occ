# -*- coding: utf-8 -*-
"""riskocc_lite 可视化窗口程序（交互式 GUI，零新增依赖：tkinter + PIL）。

用法：
  python tools/window_viewer.py                                # 浏览 val 场景 GT（无 checkpoint）
  python tools/window_viewer.py --checkpoint checkpoints/best_mini1.pt
  python tools/window_viewer.py --scene syn_bus_far --checkpoint checkpoints/best_mini1.pt
  python tools/window_viewer.py --export-dir outputs/window_smoke --max-samples 5   # headless 批量导出

按键：
  ← / →   上一个 / 下一个样本      空格    循环切换通道 fused/static/dynamic/map
  1/2/3   切换相机（阶段2）          s      保存当前帧到 outputs/window/
  q/Esc   退出
"""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageTk

from config import config_from_dict, default_config, load_config
from datasets.nuscenes_lite import RiskMapDataset, load_splits

CHANNELS = ["fused", "static", "dynamic", "map"]
CAMERAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"]
CENTER = 50  # BEV 栅格中心格（N=100）


# ---------- 渲染工具 ----------

def _hot_cmap():
    """matplotlib 'hot' 近似（黑→红→黄→白）。"""
    y = np.linspace(0.0, 1.0, 256)
    r = np.clip(3.0 * y, 0, 1)
    g = np.clip(3.0 * y - 1.0, 0, 1)
    b = np.clip(3.0 * y - 2.0, 0, 1)
    return np.stack([r, g, b], axis=-1)


CMAP = _hot_cmap()


def render_risk(m, size=300, ego=True, channel="fused"):
    """2D 风险/占用图 (N,N) → PIL RGB（白=安全 → 红=危险，自车蓝圈+箭头）。"""
    m = np.asarray(m, dtype=np.float32)
    idx = (np.clip(m, 0.0, 1.0) * 255.0).astype(np.int32)
    rgb = (CMAP[255 - idx] * 255.0).astype(np.uint8)  # hot_r：白→红/黑
    img = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
    if ego:
        d = ImageDraw.Draw(img)
        rx = size / 100.0
        cx, cy = size // 2, size // 2
        d.ellipse([cx - 3.4 * rx, cy - 3.4 * rx, cx + 3.4 * rx, cy + 3.4 * rx],
                  outline=(30, 144, 255), width=max(2, int(1.6 * rx)))
        d.line([cx, cy - 2.2 * rx, cx, cy + 5.6 * rx], fill=(30, 144, 255), width=max(2, int(2.2 * rx)))
        d.polygon([(cx - 3.2 * rx, cy + 4.2 * rx), (cx + 3.2 * rx, cy + 4.2 * rx), (cx, cy + 7.6 * rx)],
                  fill=(30, 144, 255))
    return img


def render_gray(m, size=300, ego=False):
    m = np.asarray(m, dtype=np.float32)
    a = (np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(a).resize((size, size), Image.NEAREST).convert("RGB")
    if ego:
        d = ImageDraw.Draw(img)
        rx = size / 100.0
        cx, cy = size // 2, size // 2
        d.ellipse([cx - 3.4 * rx, cy - 3.4 * rx, cx + 3.4 * rx, cy + 3.4 * rx],
                  outline=(30, 144, 255), width=max(2, int(1.6 * rx)))
    return img


def denorm_cam(img_nchw):
    """(3,H,W) 归一化相机图 → (H,W,3) 0-255 uint8。"""
    t = np.asarray(img_nchw, dtype=np.float32)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    t = t * std + mean
    t = np.clip(t, 0.0, 1.0).transpose(1, 2, 0)
    return (t * 255.0).astype(np.uint8)


def render_cam(img_nchw, max_h=260):
    arr = denorm_cam(img_nchw)
    img = Image.fromarray(arr)
    w, h = img.size
    if h > max_h:
        img = img.resize((max(1, int(w * max_h / h)), max_h), Image.BILINEAR)
    return img


# ---------- checkpoint / 模型 ----------

def norm_config(cc):
    """ck 内 config → 纯 dict（兼容旧格式 Config dataclass 对象）。"""
    if cc is None:
        return {}
    if isinstance(cc, dict):
        return cc
    out = {}
    for k, v in vars(cc).items():
        out[k] = vars(v) if hasattr(v, "__dict__") and not isinstance(v, (tuple, list)) else v
    return out


def build_model(cfgd, phase):
    from models.risk_head import RiskUNet
    if phase == 2:
        from models.mobilenet_bev import RiskOcc4DModel
        mcfg = config_from_dict({"model": cfgd.get("model", {})}) if False else None
        # RiskOcc4DModel 需要完整 Config 对象（访问 data.cameras 等）
        cfg = default_config()
        for s, d in cfgd.items():
            if hasattr(cfg, s) and isinstance(d, dict):
                for k, v in d.items():
                    if hasattr(getattr(cfg, s), k):
                        setattr(getattr(cfg, s), k, v)
        return RiskOcc4DModel(cfg)
    md = cfgd.get("model", {})
    hidden = tuple(md.get("head_hidden", (64, 128, 128)))
    return RiskUNet(md.get("context_channels", 5), md.get("out_channels", 3), hidden, out_act="none")


def load_checkpoint(path):
    """加载 ck → (model, meta dict)。旧格式(Config 对象)与新旧 torch 均兼容。"""
    try:
        ck = torch.load(path, map_location="cpu")
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    cfgd = norm_config(ck.get("config"))
    md = cfgd.get("model", {})
    phase = int(md.get("phase", 1) or 1)
    model = build_model(cfgd, phase)
    loaded = False
    if phase == 2:
        try:
            model.load_state_dict(ck["model"])
            loaded = True
        except RuntimeError as e:
            if getattr(model, "bev_source", "lss") == "lss":
                print("[window_viewer] checkpoint 为旧 IPM 阶段2，按 ipm 模式回退加载")
                md["bev_source"] = "ipm"
                model = build_model(cfgd, phase)
                model.load_state_dict(ck["model"])
                loaded = True
            else:
                raise RuntimeError(f"load_state_dict 失败: {e}")
    else:
        model.load_state_dict(ck["model"])
        loaded = True
    model.eval()
    meta = {"phase": phase, "model": md, "val": ck.get("val"), "epoch": ck.get("epoch")}
    return model, meta


def predict(model, phase, batch):
    with torch.no_grad():
        if phase == 2:
            if getattr(model, "bev_source", "lss") == "lss":
                logits = model(batch["images"][None], batch["lss_valid"][None],
                               batch["lss_cells"][None], batch["lss_count"][None])
            else:
                logits = model(batch["images"][None], batch["grids"][None], batch["masks"][None])
        else:
            logits = model(batch["context"][None])
    return torch.sigmoid(logits)[0].numpy()  # (3, N, N)


# ---------- 窗口 ----------

class Viewer(tk.Tk):
    def __init__(self, ds, model=None, meta=None, phase=1, no_ego=False):
        super().__init__()
        self.ds = ds
        self.model = model
        self.meta = meta or {}
        self.phase = phase
        self.no_ego = no_ego
        self.idx = 0
        self.n = len(ds.samples)
        self.cam_idx = 0
        self.ch_idx = 0
        self._photos = []
        self._batch = None

        self.title("riskocc_lite 可视化")
        self.geometry("1320x760")
        self.configure(bg="#20232a")
        self.bind("<Left>", lambda e: self.goto(self.idx - 1))
        self.bind("<Right>", lambda e: self.goto(self.idx + 1))
        self.bind("<space>", lambda e: self.cycle_channel())
        self.bind("<1>", lambda e: self.set_cam(0))
        self.bind("<2>", lambda e: self.set_cam(1))
        self.bind("<3>", lambda e: self.set_cam(2))
        self.bind("s", lambda e: self.save_frame())
        self.bind("q", lambda e: self.destroy())
        self.bind("<Escape>", lambda e: self.destroy())

        bar = tk.Frame(self, bg="#2b2f3a")
        bar.pack(side="top", fill="x", pady=(0, 6))
        for txt, cmd in (("◀ Prev", lambda: self.goto(self.idx - 1)),
                         ("Next ▶", lambda: self.goto(self.idx + 1))):
            tk.Button(bar, text=txt, command=cmd, bg="#3d4354", fg="#e8e8e8",
                      activebackground="#55607d", relief="flat", padx=10).pack(side="left", padx=3, pady=4)
        tk.Button(bar, text="Save PNG", command=self.save_frame, bg="#3d4354", fg="#e8e8e8",
                  relief="flat", padx=10).pack(side="left", padx=3)
        self.status = tk.Label(bar, text="", bg="#2b2f3a", fg="#f0c674", anchor="w",
                               font=("Consolas", 10))
        self.status.pack(side="left", fill="x", expand=True, padx=10)

        mid = tk.Frame(self, bg="#20232a")
        mid.pack(fill="both", expand=True, padx=8, pady=4)
        self.frames = []
        for title in ("输入", "GT", "预测"):
            f = tk.Frame(mid, bg="#20232a")
            f.pack(side="left", fill="both", expand=True, padx=4)
            tk.Label(f, text=title, bg="#20232a", fg="#9aa5b5", font=("Microsoft YaHei", 10)).pack()
            lab = tk.Label(f, bg="#14161c")
            lab.pack(pady=2)
            self.frames.append(lab)

        hint = tk.Label(self, text="←/→ 样本   空格 通道  1/2/3 相机(阶段2)   s 保存   q 退出",
                        bg="#20232a", fg="#6d7686", font=("Microsoft YaHei", 9))
        hint.pack(side="bottom", pady=4)

        self.goto(0)

    # ---- 交互 ----
    def goto(self, i):
        i = max(0, min(self.n - 1, i))
        self.idx = i
        self.render()

    def cycle_channel(self):
        self.ch_idx = (self.ch_idx + 1) % len(CHANNELS)
        self.render()

    def set_cam(self, c):
        self.cam_idx = c
        self.render()

    # ---- 渲染 ----
    def _risk_arr(self, batch, which):
        """取 fused(3ch max)或指定通道的 (N,N) 数组。"""
        if which == "fused":
            return batch["gt"].numpy().max(axis=0)
        return batch["gt"][CHANNELS.index(which) - 1].numpy()

    def render(self):
        try:
            b = self.ds[self.idx]
        except Exception as e:
            self.status.config(text=f"加载样本失败: {e}", fg="#ff6b6b")
            return
        self._batch = b
        t0 = time.time()
        self._photos = []
        ch = CHANNELS[self.ch_idx]

        # 输入列
        if self.phase == 2 and "images" in b:
            im = render_cam(b["images"][self.cam_idx].numpy())
        elif "context" in b:
            ctx = b["context"].numpy().max(axis=0)
            im = render_gray(ctx, size=300, ego=True)
        else:
            im = Image.new("RGB", (300, 300), (30, 30, 40))
        self._set(self.frames[0], im)

        # GT 列
        self._set(self.frames[1], render_risk(self._risk_arr(b, ch), ego=not self.no_ego))

        # 预测列
        t_ms = ""
        if self.model is not None:
            try:
                pred = predict(self.model, self.phase, b)
                p = pred.max(axis=0) if ch == "fused" else pred[CHANNELS.index(ch) - 1]
                self._set(self.frames[2], render_risk(p, ego=not self.no_ego))
                t_ms = f"  |  推理 {1000 * (time.time() - t0):.0f}ms"
            except Exception as e:
                self._set_text(self.frames[2], "预测失败\n" + traceback.format_exc(limit=1))
                t_ms = ""
        else:
            self._set_text(self.frames[2], "未加载 checkpoint")

        md = self.meta.get("model", {})
        info = f"[{self.idx + 1}/{self.n}]  {b['scene']} / {b['token'][:22]}  |  phase {self.phase}"
        if self.phase == 2:
            info += f"  相机 {CAMERAS[self.cam_idx]}" + (f"  bev={getattr(self.model, 'bev_source', 'lss')}" if self.model else "")
        info += f"  |  GT 通道 {ch}"
        if self.meta.get("val"):
            v = self.meta["val"]
            info += f"  |  val acc@0.3 {v.get('acc_at_30', '?'):.3f}  mae {v.get('fused_mae', '?'):.3f}"
        info += t_ms
        self.status.config(text=info, fg="#f0c674")

    def _set(self, lab, img):
        ph = ImageTk.PhotoImage(img)
        self._photos.append(ph)
        lab.config(image=ph)

    def _set_text(self, lab, txt):
        self._photos.append(None)
        lab.config(image="", text=txt, fg="#9aa5b5")

    # ---- 保存 ----
    def save_frame(self):
        outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "window")
        os.makedirs(outdir, exist_ok=True)
        b = self._batch
        ch = CHANNELS[self.ch_idx]
        parts = []
        if self.phase == 2 and "images" in b:
            parts.append(render_cam(b["images"][self.cam_idx].numpy()))
        elif "context" in b:
            parts.append(render_gray(b["context"].numpy().max(axis=0), size=300, ego=True))
        parts.append(render_risk(self._risk_arr(b, ch), ego=not self.no_ego))
        if self.model is not None:
            try:
                pred = predict(self.model, self.phase, b)
                p = pred.max(axis=0) if ch == "fused" else pred[CHANNELS.index(ch) - 1]
                parts.append(render_risk(p, ego=not self.no_ego))
            except Exception:
                parts.append(Image.new("RGB", (300, 300), (40, 30, 30)))
        w = sum(p.width for p in parts)
        h = max(p.height for p in parts)
        canvas = Image.new("RGB", (w, h), (20, 22, 28))
        x = 0
        for p in parts:
            canvas.paste(p, (x, (h - p.height) // 2))
            x += p.width
        fn = os.path.join(outdir, f"{self.idx:04d}_{b['scene']}_{b['token'][:12]}_{ch}.png")
        canvas.save(fn)
        self.status.config(text=f"saved: {fn}", fg="#7bc043")


# ---------- headless 批量导出 ----------

def export_all(ds, model, meta, phase, no_ego, outdir, max_samples):
    os.makedirs(outdir, exist_ok=True)
    v = Viewer.__new__(Viewer)  # 不创建 Tk，仅复用渲染函数
    v.ds, v.model, v.meta, v.phase, v.no_ego = ds, model, meta, phase, no_ego
    v.idx, v.cam_idx, v.ch_idx = 0, 0, 0
    v._photos, v._batch = [], None
    saved = []
    n = min(len(ds.samples), max_samples or len(ds.samples))
    for i in range(n):
        v.idx = i
        b = ds[i]
        v._batch = b
        for ch in ("fused", "static", "dynamic", "map"):
            v.ch_idx = CHANNELS.index(ch)
            save_one(v, os.path.join(outdir, f"{i:04d}_{b['scene']}_{b['token'][:12]}_{ch}.png"))
        saved.append(f"{b['scene']}/{b['token'][:12]}")
    return saved


def save_one(v, fn):
    b = v._batch
    ch = CHANNELS[v.ch_idx]
    parts = []
    if v.phase == 2 and "images" in b:
        parts.append(render_cam(b["images"][v.cam_idx].numpy()))
    elif "context" in b:
        parts.append(render_gray(b["context"].numpy().max(axis=0), size=300, ego=True))
    parts.append(render_risk(v._risk_arr(b, ch), ego=not v.no_ego))
    if v.model is not None:
        try:
            pred = predict(v.model, v.phase, b)
            p = pred.max(axis=0) if ch == "fused" else pred[CHANNELS.index(ch) - 1]
            parts.append(render_risk(p, ego=not v.no_ego))
        except Exception:
            parts.append(Image.new("RGB", (300, 300), (40, 30, 30)))
    w = sum(p.width for p in parts)
    h = max(p.height for p in parts)
    canvas = Image.new("RGB", (w, h), (20, 22, 28))
    x = 0
    for p in parts:
        canvas.paste(p, (x, (h - p.height) // 2))
        x += p.width
    canvas.save(fn)


def main():
    ap = argparse.ArgumentParser(description="riskocc_lite 可视化窗口")
    ap.add_argument("--checkpoint", default=None, help="模型权重（默认无：仅 GT 浏览）")
    ap.add_argument("--scene", action="append", default=[], help="限定场景（可多次）；默认 val 场景")
    ap.add_argument("--train", action="store_true", help="同时包含 train 场景")
    ap.add_argument("--phase", type=int, default=0, help="0=从 checkpoint 推断；1/2 显式指定")
    ap.add_argument("--no-ego", action="store_true", help="不绘制自车标记")
    ap.add_argument("--export-dir", default=None, help="给定目录则 headless 批量导出 PNG（不弹窗）")
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config([])
    model = meta = None
    phase = args.phase
    if args.checkpoint:
        model, meta = load_checkpoint(args.checkpoint)
        if not phase:
            phase = meta["phase"]
        print(f"[window_viewer] checkpoint: {os.path.basename(args.checkpoint)}  phase={phase}"
              + (f"  val={meta['val']}" if meta.get("val") else ""))
    if not phase:
        phase = 1

    scenes = list(args.scene)
    if not scenes:
        tr, va = load_splits(cfg.data.data_root)
        scenes = (tr if args.train else []) + va
    scenes = sorted(set(scenes))

    ds = RiskMapDataset(cfg.data.data_root, scenes, cfg, phase=phase, with_images=True)
    if not ds.samples:
        raise SystemExit(f"场景 {scenes} 无样本")
    print(f"[window_viewer] phase {phase}，{len(scenes)} 场景，{len(ds.samples)} 样本")

    if args.export_dir:
        saved = export_all(ds, model, meta, phase, args.no_ego, args.export_dir, args.max_samples)
        print(f"[window_viewer] 已导出 {len(saved) * 4} 张图到 {args.export_dir}")
        for s in saved[:8]:
            print("  ", s)
        return

    v = Viewer(ds, model=model, meta=meta, phase=phase, no_ego=args.no_ego)
    v.mainloop()


if __name__ == "__main__":
    main()
