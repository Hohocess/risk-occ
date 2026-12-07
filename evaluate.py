"""RiskOcc4D-Lite 评估：同一批场景上对比「无风险图(几何基线)」与「加入风险图」。

指标（对应核心问题：风险占用图是否改善规划）：
  1) 风险图误差：模型预测 vs 伪标签（融合 MAE / Acc@0.3 / 高险域 P-R）—— 需 --checkpoint
  2) 规划对比：采样轨迹规划器 用 / 不用 风险代价，统计所选轨迹的
     碰撞次数、轨迹风险代价(以 GT 融合图为尺)、前进距离

用法：
  python evaluate.py --risk-source gt                     # 伪标签风险图（oracle）
  python evaluate.py --risk-source checkpoint --checkpoint checkpoints/best_phase1.pt
  python evaluate.py --scenes syn_car_brake syn_slow_car   # 只看部分场景
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config
from datasets.nuscenes_lite import load_splits
from planner.trajectory_planner import TrajectoryPlanner


def list_samples(data_root, scenes, max_per_scene):
    out = []
    for sc in scenes:
        rd = os.path.join(data_root, "risk_maps", sc)
        if not os.path.isdir(rd):
            continue
        toks = sorted(f[:-4] for f in os.listdir(rd) if f.endswith(".npz"))
        if max_per_scene:
            toks = toks[:max_per_scene]
        out.extend((sc, t) for t in toks)
    return out


def load_risk_sample(data_root, sc, tok):
    r = np.load(os.path.join(data_root, "risk_maps", sc, f"{tok}.npz"))
    lane = np.asarray(r["lane_pts"], dtype=np.float64).reshape(-1, 2)         if "lane_pts" in r and len(r["lane_pts"]) else np.empty((0, 2))
    boxes = np.empty((0, 5), dtype=np.float64)
    vel = np.empty((0, 2), dtype=np.float64)
    ap = os.path.join(data_root, "annotations", sc, f"{tok}.npz")
    if os.path.exists(ap):
        a = np.load(ap, allow_pickle=True)
        boxes = np.asarray(a["boxes"], dtype=np.float64).reshape(-1, 5)
        vel = np.asarray(a["vel_ego"], dtype=np.float64).reshape(-1, 2)
    return r["fused"].astype(np.float64), lane, boxes, vel


def make_occ_at(planner, cfg, boxes, vel):
    """t -> (N,N) bool：目标按自身速度外推的时变占用（碰撞 oracle）。"""
    m = cfg.planner.footprint_margin

    def occ(t):
        occ_map = np.zeros((planner.grid.size, planner.grid.size), dtype=bool)
        for b, v in zip(boxes, vel):
            cx = float(b[0]) + float(v[0]) * t
            cy = float(b[1]) + float(v[1]) * t
            yaw = float(b[2])
            hl = float(b[3]) / 2.0 + m
            hw = float(b[4]) / 2.0 + m
            local = np.asarray([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]],
                               dtype=np.float64)
            c, s = np.cos(yaw), np.sin(yaw)
            R = np.asarray([[c, -s], [s, c]])
            corners = local @ R.T + np.asarray([cx, cy])
            occ_map |= planner.grid.polygon_mask(corners)
        return occ_map

    return occ


def build_predictor(cfg, ckpt_path):
    """从 checkpoint 重建模型（读取其中保存的 config），返回 (model, mcfg, device)。"""
    import torch
    ck = torch.load(ckpt_path, map_location="cpu")
    mcfg = cfg if "config" not in ck else load_config([])
    from config import config_from_dict
    mcfg = config_from_dict(ck["config"])
    if mcfg.model.phase == 2:
        from models.mobilenet_bev import RiskOcc4DModel
        model = RiskOcc4DModel(mcfg)
    else:
        from models.risk_head import RiskUNet
        model = RiskUNet(mcfg.model.context_channels, mcfg.model.out_channels,
                         tuple(mcfg.model.head_hidden), out_act="none")
    try:
        model.load_state_dict(ck["model"])
    except RuntimeError as e:
        if mcfg.model.phase == 2 and getattr(mcfg.model, "bev_source", "lss") == "lss":
            # 旧阶段2 checkpoint 是 IPM 结构（无深度头），按 ipm 模式回退加载
            print("[evaluate] checkpoint 为旧 IPM 阶段2，按 ipm 模式回退加载")
            mcfg.model.bev_source = "ipm"
            model = RiskOcc4DModel(mcfg)
            model.load_state_dict(ck["model"])
        else:
            raise e
    model.eval()
    return model, mcfg


def predict_fused(model, mcfg, data_root, sc, tok, ds_cache):
    """阶段1/2 模型前向 -> 融合风险图 (N,N) float64。"""
    import torch
    from datasets.nuscenes_lite import RiskMapDataset as DS
    if sc not in ds_cache:
        ds_cache[sc] = DS(data_root, [sc], mcfg, phase=mcfg.model.phase, with_images=True)
    ds = ds_cache[sc]
    idx = next(i for i, (s, t) in enumerate(ds.samples) if t == tok)
    b = ds[idx]
    with torch.no_grad():
        if mcfg.model.phase == 2:
            if getattr(mcfg.model, "bev_source", "lss") == "lss":
                logits = model(b["images"][None], b["lss_valid"][None],
                               b["lss_cells"][None], b["lss_count"][None])
            else:
                logits = model(b["images"][None], b["grids"][None], b["masks"][None])
        else:
            logits = model(b["context"][None])
        return torch.sigmoid(logits)[0].max(dim=0).values.numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description="RiskOcc4D-Lite 评估")
    ap.add_argument("--risk-source", choices=["gt", "checkpoint"], default="gt")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--scenes", nargs="*", help="场景名；缺省用 splits.json 的 val")
    ap.add_argument("--max-per-scene", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-figures", action="store_true")
    args, rest = ap.parse_known_args()
    cfg = load_config(rest)

    data_root = cfg.data.data_root
    tr_scenes, val_scenes = load_splits(data_root)
    all_scenes = list(dict.fromkeys(tr_scenes + val_scenes))
    scenes = args.scenes or all_scenes
    samples = list_samples(data_root, scenes,
                           args.max_per_scene or cfg.eval.n_samples_per_scene)
    if not samples:
        raise SystemExit(f"无样本：{data_root}（请先生成数据）")
    print(f"[eval] scenes={len(scenes)} samples={len(samples)} risk_source={args.risk_source}")

    predictor = None
    mcfg = None
    ds_cache = {}
    if args.risk_source == "checkpoint":
        if not args.checkpoint:
            raise SystemExit("--risk-source checkpoint 需要 --checkpoint 路径")
        predictor, mcfg = build_predictor(cfg, args.checkpoint)

    planner = TrajectoryPlanner(cfg)
    agg = {"n": 0, "coll_risk": 0, "coll_base": 0,
           "risk_cost_risk": 0.0, "risk_cost_base": 0.0,
           "progress_risk": 0.0, "progress_base": 0.0}
    err = {"mae": 0.0, "acc": 0.0, "prec": 0.0, "rec": 0.0}
    n_err = 0
    rows = []
    figs_done = 0
    ext = (-cfg.grid.half_range, cfg.grid.half_range)

    for sc, tok in samples:
        fused_gt, lane, boxes, vel = load_risk_sample(data_root, sc, tok)
        risk_map = fused_gt
        if predictor is not None:
            pred = predict_fused(predictor, mcfg, data_root, sc, tok, ds_cache)
            risk_map = pred
            hi_gt = fused_gt > cfg.eval.high_risk_threshold
            hi_pr = pred > cfg.eval.high_risk_threshold
            err["mae"] += float(np.abs(pred - fused_gt).mean())
            err["acc"] += float((np.abs(pred - fused_gt) <= cfg.eval.acc_threshold).mean())
            if hi_pr.sum():
                err["prec"] += float((hi_pr & hi_gt).sum() / max(hi_pr.sum(), 1))
            if hi_gt.sum():
                err["rec"] += float((hi_pr & hi_gt).sum() / max(hi_gt.sum(), 1))
            n_err += 1

        occ_at = make_occ_at(planner, cfg, boxes, vel)
        p_risk = planner.plan(risk_map, occ_at, lane, use_risk=True)
        p_base = planner.plan(risk_map, occ_at, lane, use_risk=False)
        rc_r = planner.risk_cost_of_traj(p_risk["traj"], p_risk["yaws"], fused_gt)
        rc_b = planner.risk_cost_of_traj(p_base["traj"], p_base["yaws"], fused_gt)

        agg["n"] += 1
        agg["coll_risk"] += int(p_risk["costs"]["collision"])
        agg["coll_base"] += int(p_base["costs"]["collision"])
        agg["risk_cost_risk"] += rc_r
        agg["risk_cost_base"] += rc_b
        agg["progress_risk"] += p_risk["costs"]["progress"]
        agg["progress_base"] += p_base["costs"]["progress"]

        rows.append({"scene": sc, "token": tok,
                     "collision_baseline": int(p_base["costs"]["collision"]),
                     "collision_risk": int(p_risk["costs"]["collision"]),
                     "gt_risk_cost_baseline": round(rc_b, 5),
                     "gt_risk_cost_risk": round(rc_r, 5),
                     "idx_baseline": p_base["idx"], "idx_risk": p_risk["idx"],
                     "curv_baseline": p_base["cand"]["curv"],
                     "curv_risk": p_risk["cand"]["curv"],
                     "progress_baseline": round(p_base["costs"]["progress"], 2),
                     "progress_risk": round(p_risk["costs"]["progress"], 2)})

        if cfg.eval.save_figures and not args.no_figures and figs_done < cfg.eval.n_figures:
            import matplotlib
            matplotlib.use("Agg")
            matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 1, figsize=(6.5, 6.5))
            ax.imshow(fused_gt.T, origin="lower", extent=ext * 2, cmap="hot_r", vmin=0, vmax=1)
            ax.plot(p_base["traj"][:, 0], p_base["traj"][:, 1], "-", color="tab:blue",
                    lw=2, label=f"baseline(几何) coll={int(p_base['costs']['collision'])}")
            ax.plot(p_risk["traj"][:, 0], p_risk["traj"][:, 1], "-", color="tab:red",
                    lw=2, label=f"risk-aware coll={int(p_risk['costs']['collision'])}")
            ax.scatter([0], [0], marker="*", s=120, color="k", label="ego")
            ax.legend(fontsize=8)
            ax.set_title(f"{sc}/{tok}")
            ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
            fig.tight_layout()
            od = args.out_dir or cfg.eval.out_dir
            figs = os.path.join(od, "figs")
            os.makedirs(figs, exist_ok=True)
            fig.savefig(os.path.join(figs, f"{sc}_{tok}_traj.png"), dpi=100)
            plt.close(fig)
            figs_done += 1

    n = agg["n"]
    summary = {
        "risk_source": args.risk_source,
        "samples": n,
        "collision_count": {"baseline": agg["coll_base"], "risk_aware": agg["coll_risk"]},
        "mean_gt_risk_cost": {"baseline": agg["risk_cost_base"] / max(n, 1),
                              "risk_aware": agg["risk_cost_risk"] / max(n, 1)},
        "mean_progress_m": {"baseline": agg["progress_base"] / max(n, 1),
                            "risk_aware": agg["progress_risk"] / max(n, 1)},
        "per_sample": rows,
    }
    if n_err:
        summary["risk_map_error"] = {
            "fused_mae": err["mae"] / n_err,
            "acc_at_30": err["acc"] / n_err,
            "high_risk_precision": err["prec"] / n_err,
            "high_risk_recall": err["rec"] / n_err,
        }

    od = args.out_dir or cfg.eval.out_dir
    os.makedirs(od, exist_ok=True)
    jp = os.path.join(od, f"metrics_{args.risk_source}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    cp = os.path.join(od, "planning_compare.csv")
    if rows:
        import csv
        with open(cp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(json.dumps({k: v for k, v in summary.items() if k != "per_sample"},
                     ensure_ascii=False, indent=2))
    print(f"[eval] saved: {jp}" + (f" + {cp}" if rows else ""))


if __name__ == "__main__":
    main()
