"""RiskOcc4D-Lite 训练入口。

阶段1：栅格上下文(5通道) -> 小 U-Net -> 3通道风险图(logits)
阶段2：三目相机图像 -> MobileNetV3-Small -> LSS(软深度) 采样 BEV -> 小 U-Net -> 3通道风险图

用法：
  python train.py                                # 阶段1
  python train.py --model.phase 2                # 阶段2（生成数据时需要图像）
  python train.py --train.epochs 5 --train.batch_size 1
  python train.py --name run01                     # checkpoint 命名后缀

说明：
  - 训练目标 = 伪标签三通道（static/dynamic/map），损失 = 按通道加权 BCEWithLogits
  - 每 eval_every 个 epoch 在验证集上评估融合风险图 MAE/Acc@0.3，保存最优 checkpoint
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config, config_to_dict, load_config
from datasets.nuscenes_lite import RiskMapDataset, load_splits
from models.risk_head import RiskUNet, risk_loss
from datasets.rasterizer import rasterize_sem


def collate(batch):
    out = {}
    for k in batch[0].keys():
        v0 = batch[0][k]
        if isinstance(v0, torch.Tensor) and k != "lane_pts":
            out[k] = torch.stack([b[k] for b in batch])
        else:
            out[k] = [b[k] for b in batch]
    return out


def build_model(cfg: Config) -> torch.nn.Module:
    if cfg.model.phase == 2:
        from models.mobilenet_bev import RiskOcc4DModel
        return RiskOcc4DModel(cfg)
    # 训练统一用 logits + BCEWithLogits
    return RiskUNet(cfg.model.context_channels, cfg.model.out_channels,
                    tuple(cfg.model.head_hidden), out_act="none")


def forward_model(model, cfg, batch, device):
    if cfg.model.phase == 2:
        if getattr(cfg.model, "bev_source", "lss") == "lss":
            if getattr(model, "has_sem", False):
                return model.forward_sem(batch["images"].to(device), batch["lss_valid"].to(device),
                                         batch["lss_cells"].to(device), batch["lss_count"].to(device))
            return model(batch["images"].to(device), batch["lss_valid"].to(device),
                         batch["lss_cells"].to(device), batch["lss_count"].to(device))
        return model(batch["images"].to(device), batch["grids"].to(device),
                     batch["masks"].to(device))
    return model(batch["context"].to(device))


def sem_loss(pred_logits: torch.Tensor, target: torch.Tensor,
             pos_weight: torch.Tensor = None) -> torch.Tensor:
    """语义头 BCE：pred (B,C,N,N) logits vs target 0/1；pos_weight (C,) 选项，内部广播为 (1,C,1,1)。"""
    if pos_weight is not None:
        pos_weight = pos_weight.view(1, -1, 1, 1)
    return F.binary_cross_entropy_with_logits(pred_logits, target, pos_weight=pos_weight)


@torch.no_grad()
def evaluate(model, loader, cfg, device):
    """验证：融合预测（3通道 max 激活）与融合 GT 的 MAE / Acc@0.3。"""
    model.eval()
    mae, acc, n = 0.0, 0.0, 0
    sem_iou_sum, sem_iou_n = None, 0
    for batch in loader:
        gt = batch["gt"].to(device)
        pred = forward_model(model, cfg, batch, device)
        if isinstance(pred, tuple):
            pred, sem_lg = pred
            if sem_iou_sum is None:
                sem_iou_sum = np.zeros(sem_lg.shape[1])
            sem_gt = batch["sem"].to(device)
            sp = (torch.sigmoid(sem_lg) > 0.5).float()
            for c in range(sem_lg.shape[1]):
                inter = float(((sp[:, c] > 0) & (sem_gt[:, c] > 0)).sum())
                union = float(((sp[:, c] > 0) | (sem_gt[:, c] > 0)).sum())
                sem_iou_sum[c] += inter / max(union, 1.0)
            sem_iou_n += sem_gt.size(0)
        pred = torch.sigmoid(pred).max(dim=1).values
        gt_fused = gt.max(dim=1).values
        mae += float((pred - gt_fused).abs().mean().item()) * gt.size(0)
        acc += float(((pred - gt_fused).abs() <= cfg.eval.acc_threshold)
                     .float().mean().item()) * gt.size(0)
        n += gt.size(0)
    model.train()
    out = {"fused_mae": mae / max(n, 1), "acc_at_30": acc / max(n, 1)}
    if sem_iou_sum is not None and sem_iou_n:
        iou = sem_iou_sum / max(sem_iou_n, 1)
        out["sem_iou"] = iou.tolist()
        out["sem_miou"] = float(iou.mean())
    return out


def main():
    ap = argparse.ArgumentParser(description="RiskOcc4D-Lite 训练")
    ap.add_argument("--name", default="", help="checkpoint 命名后缀")
    args, rest = ap.parse_known_args()
    cfg = load_config(rest)

    seed = cfg.train.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    data_root = cfg.data.data_root
    train_scenes, val_scenes = load_splits(data_root)
    if not train_scenes:
        raise SystemExit("未找到 data/splits.json：请先生成数据（tools/make_synthetic_data.py 或 tools/build_pseudo_labels.py）")

    device = cfg.train.device or ("cuda" if torch.cuda.is_available() else "cpu")
    phase = cfg.model.phase
    print(f"[train] phase={phase} device={device} "
          f"train_scenes={len(train_scenes)} val_scenes={len(val_scenes)} "
          f"epochs={cfg.train.epochs} batch={cfg.train.batch_size}")

    train_ds = RiskMapDataset(data_root, train_scenes, cfg, phase=phase, with_images=True)
    val_ds = RiskMapDataset(data_root, val_scenes, cfg, phase=phase, with_images=True)
    tr_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                           num_workers=cfg.train.num_workers, collate_fn=collate)
    va_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False,
                           num_workers=0, collate_fn=collate)

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] params={n_params / 1e6:.2f}M backbone={cfg.model.backbone}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.epochs)
    use_amp = cfg.train.amp and device.startswith("cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    weights = torch.tensor(cfg.train.loss_weights, dtype=torch.float32, device=device)
    # 语义 pos_weight：按训练集各类正样本占比（防止稀疏类别学成全零）
    sem_pw = None
    n_sem = getattr(cfg.model, "sem_classes", 0)
    if n_sem > 0:
        sums = np.zeros(n_sem)
        for sc_, tk in train_ds.samples:
            try:
                ap = os.path.join(data_root, "annotations", sc_, tk + ".npz")
                d = np.load(ap, allow_pickle=True)
                sem = np.zeros((n_sem, train_ds.grid.size, train_ds.grid.size), np.float32)
                rasterize_sem(sem, train_ds.grid,
                              np.asarray(d["boxes"], dtype=np.float64).reshape(-1, 5),
                              d["cats"], n_sem)
                sums += sem.reshape(n_sem, -1).sum(axis=1)
            except Exception:
                pass
        p = sums / max(len(train_ds.samples) * (train_ds.grid.size ** 2), 1)
        sem_pw = torch.tensor(np.clip((1 - p) / np.maximum(p, 1e-4), 1.0, 50.0),
                              dtype=torch.float32, device=device)
        print("[train] sem pos_ratio=%s pos_weight=%s" %
              (np.round(p, 4).tolist(), np.round((1 - p) / np.maximum(p, 1e-4), 2).tolist()))

    os.makedirs(cfg.train.checkpoint_dir, exist_ok=True)
    suffix = args.name or f"phase{phase}"
    best_path = os.path.join(cfg.train.checkpoint_dir, f"best_{suffix}.pt")
    last_path = os.path.join(cfg.train.checkpoint_dir, f"last_{suffix}.pt")
    best_mae = float("inf")
    last_metrics = {}

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        t0 = time.time()
        total, n_iter = 0.0, 0
        for batch in tr_loader:
            gt = batch["gt"].to(device)
            use_ctx = torch.amp.autocast("cuda", enabled=use_amp) if (
                hasattr(torch, "amp")) else torch.cuda.amp.autocast(enabled=use_amp)
            with use_ctx:
                out = forward_model(model, cfg, batch, device)
                if isinstance(out, tuple):
                    logits, sem_lg = out
                    loss = risk_loss(logits, gt, weights) + cfg.train.sem_weight * sem_loss(
                        sem_lg, batch["sem"].to(device), sem_pw)
                else:
                    logits = out
                    loss = risk_loss(logits, gt, weights)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.item())
            n_iter += 1
            if n_iter % cfg.train.log_every == 0:
                print(f"    iter {n_iter:4d} loss={loss.item():.4f} "
                      f"lr={opt.param_groups[0]['lr']:.1e}")
        sched.step()
        msg = (f"[epoch {epoch:02d}/{cfg.train.epochs}] "
               f"loss={total / max(n_iter, 1):.4f} ({time.time() - t0:.1f}s)")
        if epoch % cfg.train.eval_every == 0:
            last_metrics = evaluate(model, va_loader, cfg, device)
            msg += (f"  val fused_mae={last_metrics['fused_mae']:.4f} "
                    f"acc@0.3={last_metrics['acc_at_30']:.3f}")
            if "sem_miou" in last_metrics:
                iou = last_metrics["sem_iou"]
                msg += (f"  sem_mIoU={last_metrics['sem_miou']:.3f} "
                        f"(car={iou[0]:.3f} ped={iou[1]:.3f} wheel={iou[2]:.3f})")
            if last_metrics["fused_mae"] < best_mae:
                best_mae = last_metrics["fused_mae"]
                torch.save({"model": model.state_dict(), "config": config_to_dict(cfg),
                            "epoch": epoch, "val": last_metrics}, best_path)
                msg += "  *best"
        torch.save({"model": model.state_dict(), "config": config_to_dict(cfg),
                    "epoch": epoch, "val": last_metrics}, last_path)
        print(msg)

    print(f"[train] done. best={best_path} (fused_mae={best_mae:.4f}) last={last_path}")


if __name__ == "__main__":
    main()
