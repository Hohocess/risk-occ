"""风险图多面板可视化（GT 与模型预测对比）。

用法：
  python tools/visualize_risk_map.py --scene syn_bike_brake --token syn_bike_brake_003
  python tools/visualize_risk_map.py --scene syn_bike_brake --checkpoint checkpoints/best.pt
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np

from config import Config, default_config, config_from_dict
from datasets.nuscenes_lite import RiskMapDataset
from models.risk_head import fused_risk_maps


def _load_pred(data_root, cfg, scene, token):
    """从 checkpoint 或 GT 生成预测风险图（返回 3ch 激活值或 None）。"""
    ck = cfg.get("checkpoint")
    if not ck:
        return None
    import torch
    mcfg = config_from_dict(cfg)
    if cfg.get("phase", 1) == 2:
        from models.mobilenet_bev import RiskOcc4DModel
        model = RiskOcc4DModel(mcfg)
    else:
        from models.risk_head import RiskUNet
        model = RiskUNet(cfg["context_channels"], cfg["out_channels"],
                         tuple(cfg["head_hidden"]), out_act="none")
    sd = torch.load(ck, map_location="cpu")
    try:
        model.load_state_dict(sd["model"])
    except RuntimeError as e:
        if cfg.get("phase", 1) == 2 and getattr(mcfg.model, "bev_source", "lss") == "lss":
            print("[visualize] checkpoint 为旧 IPM 阶段2，按 ipm 模式回退加载")
            mcfg.model.bev_source = "ipm"
            model = RiskOcc4DModel(mcfg)
            model.load_state_dict(sd["model"])
        else:
            raise e
    model.eval()
    ds = RiskMapDataset(data_root, [scene], mcfg,
                        phase=cfg.get("phase", 1), with_images=True)
    ds.samples = [(s, t) for s, t in ds.samples if t == token]
    if not ds.samples:
        return None
    batch = ds[0]
    with torch.no_grad():
        if cfg.get("phase", 1) == 2:
            if getattr(mcfg.model, "bev_source", "lss") == "lss":
                logits = model(batch["images"][None], batch["lss_valid"][None],
                               batch["lss_cells"][None], batch["lss_count"][None])
            else:
                logits = model(batch["images"][None], batch["grids"][None], batch["masks"][None])
        else:
            logits = model(batch["context"][None])
    return torch.sigmoid(logits)[0].numpy()


def main():
    ap = argparse.ArgumentParser(description="可视化 GT 与模型预测风险图")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--token", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--phase", type=int, default=1)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--cmap", default="hot_r", choices=["hot_r", "coolwarm"],
                    help="hot_r: 白(安全)→红/黑(危险); coolwarm: 蓝(安全)→红(危险)")
    ap.add_argument("--no-ego", action="store_true",
                    help="不绘制自车标记(蓝色圆圈 + 行进方向箭头)")
    args = ap.parse_args()

    cfg = default_config()
    data_root = args.data_root or cfg.data.data_root
    scene = args.token and args.token.rsplit("_", 1)[0] or args.scene
    rd = os.path.join(data_root, "risk_maps", scene)
    if not os.path.isdir(rd):
        raise SystemExit(f"无场景目录 {rd}")
    toks = sorted(f[:-4] for f in os.listdir(rd) if f.endswith(".npz"))
    if not toks:
        raise SystemExit("无样本")
    token = args.token or toks[0]

    risk = np.load(os.path.join(rd, f"{token}.npz"))
    static, dynamic = risk["static"], risk["dynamic"]
    map_risk, fused = risk["map_risk"], risk["fused"]
    ext = (-cfg.grid.half_range, cfg.grid.half_range)

    pred = None
    if args.checkpoint:
        mcfg = dict(context_channels=cfg.model.context_channels,
                    out_channels=cfg.model.out_channels,
                    head_hidden=cfg.model.head_hidden,
                    phase=args.phase, checkpoint=args.checkpoint,
                    bev_feat_channels=cfg.model.bev_feat_channels,
                    backbone=cfg.model.backbone,
                    backbone_pretrained=cfg.model.backbone_pretrained)
        pred = _load_pred(data_root, mcfg, scene, token)

    rows = 1 + (pred is not None)
    fig, axes = plt.subplots(rows, 4, figsize=(17, 4.0 * rows))
    axes = np.atleast_2d(axes)
    vmax = 0.35  # 低风险值也能看出结构
    ims = []

    def draw(ax, m, title):
        im = ax.imshow(m.T, origin="lower", extent=ext * 2, cmap=args.cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ims.append(im)

    draw(axes[0, 0], static, "GT 静态")
    draw(axes[0, 1], dynamic, "GT 动态")
    draw(axes[0, 2], map_risk, "GT 地图")
    draw(axes[0, 3], fused, "GT 融合(max)")
    if pred is not None:
        draw(axes[1, 0], pred[0], "pred 静态")
        draw(axes[1, 1], pred[1], "pred 动态")
        draw(axes[1, 2], pred[2], "pred 地图")
        draw(axes[1, 3], pred.max(axis=0), "pred 融合(max)")
    if not args.no_ego:
        # 自车标记：蓝色圆圈表示自车(中心)，箭头指向车头(x+，即行进方向)
        for ax in axes.flat:
            ax.add_patch(plt.Circle((0, 0), 2.0, color="tab:blue", alpha=0.9, zorder=6))
            ax.annotate("", xy=(0, 4.6), xytext=(0, -0.6),
                        arrowprops=dict(arrowstyle="-|>", color="tab:blue", lw=2.6, zorder=6))
    cbar_label = ("风险值 (蓝=安全, 红=危险)" if args.cmap == "coolwarm"
                  else "风险值 (白=安全, 红/黑=危险)")
    fig.colorbar(ims[-1], ax=axes, shrink=0.8, label=cbar_label)
    fig.suptitle(f"scene={scene} token={token}" +
                 ("  |  checkpoint 预测" if pred is not None else ""), fontsize=12)
    fig.tight_layout()
    outdir = args.outdir or os.path.join(os.path.dirname(data_root), "outputs", "viz")
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"{scene}_{token}_riskmap{'_blue' if args.cmap == 'coolwarm' else ''}.png")
    fig.savefig(out, dpi=110)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
