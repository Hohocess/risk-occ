"""3D box -> BEV 投影可视化（对任意样本，含合成数据）。

用法：
  python tools/project_boxes_to_bev.py --scene syn_car_brake --token syn_car_brake_000
  python tools/project_boxes_to_bev.py --scene syn_car_brake            # 默认取该场景第一帧
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import default_config


def load_sample(data_root: str, scene: str, token: str):
    ann = np.load(os.path.join(data_root, "annotations", scene, f"{token}.npz"),
                  allow_pickle=True)
    risk = np.load(os.path.join(data_root, "risk_maps", scene, f"{token}.npz"))
    return ann, risk


def draw_box(ax, b, yaw, color="k"):
    hl, hw = b[3] / 2.0, b[4] / 2.0
    local = np.asarray([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw], [hl, -hw]], dtype=float)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.asarray([[c, -s], [s, c]])
    xy = local @ R.T + b[:2]
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.2)


CAT_NAMES = {0: "car", 1: "bus", 2: "truck", 3: "trailer", 4: "ped", 5: "bike", 6: "moto"}


def main():
    ap = argparse.ArgumentParser(description="把 3D box + 风险图投影到 BEV 可视化")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--token", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threshold-draw", type=float, default=1e-3, help="低于该风险不画热力")
    args = ap.parse_args()

    cfg = default_config()
    data_root = args.data_root or cfg.data.data_root
    scene, token = args.scene, args.token
    if token is None:
        rd = os.path.join(data_root, "risk_maps", scene)
        toks = sorted(f[:-4] for f in os.listdir(rd) if f.endswith(".npz"))
        if not toks:
            raise SystemExit(f"场景 {scene} 无样本")
        token = toks[0]

    ann, risk = load_sample(data_root, scene, token)
    boxes, cats, vel = ann["boxes"], ann["cats"], ann["vel_ego"]
    static, dynamic = risk["static"], risk["dynamic"]
    map_risk, fused = risk["map_risk"], risk["fused"]
    drivable, lane = risk["drivable"], risk["lane"]

    ext = (-cfg.grid.half_range, cfg.grid.half_range)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    titles = ["静态风险(类别权重)", "动态风险(速度外推1s)", "融合风险(max)"]
    for ax, m, t in zip(axes, [static, dynamic, fused], titles):
        ax.imshow(m.T, origin="lower", extent=ext * 2, cmap="hot_r", vmin=0, vmax=1)
        ax.contour(drivable.T.astype(float), levels=[0.5], extent=ext * 2, colors="green",
                   linewidths=0.5, alpha=0.6)
        ax.set_title(t)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        for b, c, v in zip(boxes, cats, vel):
            draw_box(ax, b, b[2], color="w")
            ax.annotate(f"{CAT_NAMES.get(int(c), '?')}\nv=({v[0]:.1f},{v[1]:.1f})",
                        (b[0], b[1]), color="w", fontsize=6, ha="center")
            if np.linalg.norm(v) > 0.05:
                ax.annotate("", xy=(b[0] + v[0], b[1] + v[1]), xytext=(b[0], b[1]),
                            arrowprops=dict(arrowstyle="->", color="cyan", lw=1.2))
    axes[0].set_title(f"{scene}/{token}\n静态风险", fontsize=10)
    fig.suptitle(f"BEV 伪标签投影  scene={scene} token={token}", fontsize=12)
    fig.tight_layout()
    out = args.out or os.path.join(cfg.data.data_root, "..", "outputs", "viz",
                                   f"{scene}_{token}_bev.png")
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
