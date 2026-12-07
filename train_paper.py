"""RiskOcc4D-Lite 论文对齐版训练程序（多帧时序融合 + 当前/未来风险预测头）

对应 RiskOcc4D 论文 generation(当前风险占用) + prediction(未来风险占用) 两条主线，
但全部轻量化，可在单张 RTX 4070 (8GB) 上训练：

  * 多帧时序融合  滑动窗口 T 帧相机特征沿时间维做"双向深度可分离卷积融合"
                   （近似 Bi-Mamba2 的双向序列建模，代价低一个数量级）
  * 当前风险头    预测当前关键帧的 3 通道风险图（静态 / 动态 / 地图）
  * 未来风险头    预测下一关键帧的 3 通道风险图（对应论文的未来占用/风险预测）

用法（直接运行，无需额外安装）：
  python train_paper.py                                # 默认：合成数据、相机输入、窗口 T=4
  python train_paper.py --train.epochs 10 --train.batch_size 2
  python train_paper.py --window 6                     # 加大时间窗
  python train_paper.py --future-loss-weight 1.5       # 加重未来头损失
  python train_paper.py --name paper01                 # checkpoint 命名后缀
  python train_paper.py --train.device cpu             # 无 GPU 时可用（慢）

数据要求：
  - 阶段2（相机）数据：synthetic 数据自带三目图像；真实 nuScenes 数据需先跑
    tools/build_pseudo_labels.py 生成伪标签 + images。
  - WindowDataset 按场景把单帧样本排序后滑窗：前 T 帧作上下文，第 T+1 帧标注作未来头标签。
    合成数据 token 含帧序号（f"{name}_{k:03d}"），字典序即时间序；真实数据近似按文件
    名排序（Lite 版不依赖 sample 的前后帧链，连续 2Hz 关键帧在文件系统内顺序基本即时间序）。

损失：
  loss = BCEWithLogits(当前头, gt_cur, 通道权) + future_loss_weight * BCEWithLogits(未来头, gt_fut, 通道权)
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config
from datasets.nuscenes_lite import RiskMapDataset, load_splits
from models.mobilenet_bev import CameraEncoder
from models.risk_head import RiskUNet, risk_loss, fused_risk_maps


# ---------------------------------------------------------------------------
# 数据：单帧 RiskMapDataset -> T+1 帧滑窗
# ---------------------------------------------------------------------------
class WindowDataset(Dataset):
    """把单帧 RiskMapDataset 包装成滑窗样本。

    每个窗口 = 同一场景内连续的 T+1 帧索引：
      [a, a+1, ..., a+T-1]  上下文（送入时序模型）
      [a+T]                 未来帧（其 gt 作为未来头标签）
    当前头标签 = 上下文最后一帧 (a+T-1) 的 gt。
    """

    def __init__(self, base: RiskMapDataset, window: int = 4):
        self.base = base
        self.window = window
        self.windows = []
        by_scene = {}
        for i, (scene, _) in enumerate(base.samples):
            by_scene.setdefault(scene, []).append(i)
        for scene in sorted(by_scene.keys()):
            idxs = sorted(by_scene[scene], key=lambda i: base.samples[i][1])  # 按 token 排序=时间序
            if len(idxs) < window + 1:
                continue
            for a in range(len(idxs) - window):  # 保证 a+window <= len-1，未来帧存在
                self.windows.append((scene, idxs[a:a + window], idxs[a + window]))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        scene, ctx_idx, fut_idx = self.windows[i]
        ctx = [self.base[j] for j in ctx_idx]
        fut = self.base[fut_idx]
        stack = lambda key: torch.stack([c[key] for c in ctx])
        out = {
            "images": stack("images"),      # (T, 3, 3, H, W)
            "gt_cur": ctx[-1]["gt"],        # (3, H, W)
            "gt_fut": fut["gt"],            # (3, H, W)
            "scene": scene,
            "token": ctx[-1]["token"],
        }
        if self.base.lss_mode:
            out["lss_valid"] = stack("lss_valid")  # (T, V)
            out["lss_cells"] = stack("lss_cells")  # (T, V)
            out["lss_count"] = stack("lss_count")  # (T, N*N)
        else:
            out["grids"] = stack("grids")          # (T, 3, N, N, 2)
            out["masks"] = stack("masks")          # (T, 3, N, N)
        return out


def collate_window(batch):
    out = {}
    for k in batch[0].keys():
        if isinstance(batch[0][k], torch.Tensor):
            out[k] = torch.stack([b[k] for b in batch])
        else:
            out[k] = [b[k] for b in batch]
    return out


# ---------------------------------------------------------------------------
# 模型：多帧相机 BEV + 时序融合 + 当前/未来双头
# ---------------------------------------------------------------------------
class TemporalFusion(nn.Module):
    """沿时间维的轻量双向融合（近似 Bi-Mamba2 的双向序列建模）。

    对每个 BEV 空间位置，把 T 帧特征看作一条序列，用两个深度可分离 1D 卷积
    （正向 + 时间翻转后的反向）混合相邻帧，再残差相加 + LayerNorm。
    计算量 ≈ O(T·D·N²)，远小于 Transformer/Mamba。
    """

    def __init__(self, dim: int, max_window: int = 8, kernel: int = 3):
        super().__init__()
        self.dim = dim
        self.time_pos = nn.Parameter(torch.randn(1, max_window, dim, 1, 1) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.dw_fwd = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.dw_bwd = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)

    def forward(self, x: torch.Tensor):  # (B, T, D, H, W) -> 同形状
        B, T, D, H, W = x.shape
        x = x + self.time_pos[:, :T]                                  # 可学习时间位置编码
        xr = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, D, T)        # (B*H*W, D, T)
        f = self.dw_fwd(xr)
        b = self.dw_bwd(xr.flip(dims=[-1])).flip(dims=[-1])           # 反向时间卷积
        y = 0.5 * (f + b) + xr                                        # 残差
        y = y.reshape(B, H, W, D, T).permute(0, 4, 1, 2, 3)           # (B, T, H, W, D)
        y = self.norm(y).permute(0, 1, 4, 2, 3)                       # LayerNorm 通道维 -> (B, T, D, H, W)
        return y


class TemporalRiskModel(nn.Module):
    """相机多帧 -> 每帧 LSS/IPM 采样 BEV -> 时序融合 -> 当前/未来双头风险图(logits)。"""

    def __init__(self, model_cfg, window: int = 4):
        super().__init__()
        self.bev_source = getattr(model_cfg, "bev_source", "lss")
        depth_bins = getattr(model_cfg, "depth_bins", 41) if self.bev_source == "lss" else 0
        self.cam_enc = CameraEncoder(model_cfg, depth_bins=depth_bins)
        self.fusion = TemporalFusion(model_cfg.bev_feat_channels, max_window=max(8, window))
        self.decoder_cur = RiskUNet(model_cfg.bev_feat_channels, out_channels=model_cfg.out_channels,
                                    hidden=model_cfg.head_hidden, out_act="none")
        self.decoder_fut = RiskUNet(model_cfg.bev_feat_channels, out_channels=model_cfg.out_channels,
                                    hidden=model_cfg.head_hidden, out_act="none")

    def forward(self, images, a, b=None, c=None):
        if self.bev_source == "lss":
            return self.forward_lss(images, a, b, c)
        return self.forward_ipm(images, a, b)

    def forward_lss(self, images, valid, cells, count):
        # images (B, T, C, 3, H, W); valid/cells (B, T, V); count (B, T, N*N)
        B, T, C, _, H, W = images.shape
        feats, probs = self.cam_enc(images.reshape(B * T * C, 3, H, W))  # (B*T*C, Df, Hf, Wf) / (B*T*C, D, Hf, Wf)
        _, Df, Hf, Wf = feats.shape
        _, D, _, _ = probs.shape
        feats = feats.view(B, T, C, Df, Hf, Wf)
        probs = probs.view(B, T, C, D, Hf, Wf)
        P = Hf * Wf * D
        N2 = count.shape[-1]
        N = int(round(N2 ** 0.5))
        bev = images.new_zeros((B, T, Df, N2))
        for t in range(T):
            lifted_c = []
            for c in range(C):                                        # 逐相机 lift：特征 * 软深度概率
                l = feats[:, t, c].unsqueeze(2) * probs[:, t, c].unsqueeze(1)  # (B, Df, D, Hf, Wf)
                l = l.permute(0, 1, 3, 4, 2).reshape(B, Df, P)
                lifted_c.append(l)
            lifted = torch.cat(lifted_c, dim=2)                       # (B, Df, C*P)
            for bi in range(B):                                       # 逐样本 scatter（支持不同标定）
                li = lifted[bi].index_select(1, valid[bi, t])         # (Df, V)
                bev[bi, t].scatter_add_(1, cells[bi, t][None].expand(Df, -1), li)
        bev = (bev / count.clamp(min=1.0).unsqueeze(2)).reshape(B, T, Df, N, N)
        bev = self.fusion(bev)                                        # 时序融合
        feat = bev[:, -1]                                             # 取最后(当前)帧特征
        return self.decoder_cur(feat), self.decoder_fut(feat)         # 两个 (B, 3, N, N) logits

    def forward_ipm(self, images, grids, masks):
        # images (B, T, C, 3, H, W); grids (B, T, C, N, N, 2); masks (B, T, C, N, N)
        B, T, C, _, H, W = images.shape
        N = grids.shape[3]
        feats = self.cam_enc(images.reshape(B * T * C, 3, H, W))      # (B*T*C, D, Hf, Wf)
        D = feats.shape[1]
        feats = feats.reshape(B * T, C * D, feats.shape[2], feats.shape[3])
        bev = torch.zeros(B * T, D, N * N, device=images.device, dtype=feats.dtype)
        vis = torch.zeros(B * T, 1, N * N, device=images.device, dtype=feats.dtype)
        for c in range(C):                                            # 逐相机 IPM 采样
            g = grids[:, :, c].reshape(B * T, 1, N * N, 2)
            m = masks[:, :, c].reshape(B * T, N * N).unsqueeze(1)
            ch = feats[:, c * D:(c + 1) * D]                          # (B*T, D, Hf, Wf)
            samp = F.grid_sample(ch, g, mode="bilinear", padding_mode="zeros", align_corners=False)
            samp = samp.reshape(B * T, D, N * N)
            bev += samp * m
            vis += m
        bev = (bev / vis.clamp(min=1.0)).reshape(B * T, D, N, N)
        bev = self.fusion(bev.reshape(B, T, D, N, N))                 # 时序融合
        feat = bev[:, -1]                                             # 取最后(当前)帧特征
        return self.decoder_cur(feat), self.decoder_fut(feat)         # 两个 (B, 3, N, N) logits


# ---------------------------------------------------------------------------
# 训练 / 评估
# ---------------------------------------------------------------------------
def parse_args(argv):
    p = argparse.ArgumentParser(add_help=False, description="RiskOcc4D-Lite 论文对齐版训练")
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--future-loss-weight", type=float, default=1.0)
    p.add_argument("--name", type=str, default="")
    args, rest = p.parse_known_args(argv)
    cfg = load_config(rest)  # 其余 --section.key value 全部交给统一配置解析
    return cfg, args


ACC = 0.3


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    mae_c = mae_f = acc_c = acc_f = n = 0
    for b in loader:
        img = b["images"].to(device)
        gt_cur, gt_fut = b["gt_cur"], b["gt_fut"]
        if model.bev_source == "lss":
            lc, lf = model(img, b["lss_valid"].to(device), b["lss_cells"].to(device),
                           b["lss_count"].to(device))
        else:
            lc, lf = model(img, b["grids"].to(device), b["masks"].to(device))
        pc = fused_risk_maps(torch.sigmoid(lc))
        pf = fused_risk_maps(torch.sigmoid(lf))
        gc = fused_risk_maps(gt_cur)
        gf = fused_risk_maps(gt_fut)
        mae_c += (pc - gc.to(device)).abs().sum().item()
        mae_f += (pf - gf.to(device)).abs().sum().item()
        acc_c += ((pc - gc.to(device)).abs() < ACC).sum().item()
        acc_f += ((pf - gf.to(device)).abs() < ACC).sum().item()
        n += pc.numel()
    return mae_c / n, mae_f / n, acc_c / n, acc_f / n


def main(argv=None):
    cfg, args = parse_args(argv if argv is not None else sys.argv[1:])
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    random.seed(cfg.train.seed)
    device = cfg.train.device or ("cuda" if torch.cuda.is_available() else "cpu")

    data_root = cfg.data.data_root
    train_scenes, val_scenes = load_splits(data_root)
    train_ds = WindowDataset(RiskMapDataset(data_root, train_scenes, cfg, phase=2, with_images=True),
                             window=args.window)
    val_ds = WindowDataset(RiskMapDataset(data_root, val_scenes, cfg, phase=2, with_images=True),
                           window=args.window)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                              num_workers=cfg.train.num_workers, drop_last=True, collate_fn=collate_window)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False,
                            num_workers=cfg.train.num_workers, collate_fn=collate_window)

    model = TemporalRiskModel(cfg.model, window=args.window).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.epochs)

    os.makedirs(cfg.train.checkpoint_dir, exist_ok=True)
    suffix = f"_{args.name}" if args.name else ""
    best_path = os.path.join(cfg.train.checkpoint_dir, f"best_paper{suffix}.pt")
    last_path = os.path.join(cfg.train.checkpoint_dir, f"last_paper{suffix}.pt")
    best = float("inf")

    print(f"[train] phase=2 window={args.window} device={device} "
          f"train_scenes={len(train_scenes)} val_scenes={len(val_scenes)} "
          f"epochs={cfg.train.epochs} batch={cfg.train.batch_size} params={n_params / 1e6:.2f}M")

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        t0 = time.time()
        for it, b in enumerate(train_loader):
            img = b["images"].to(device)
            gt_cur = b["gt_cur"].to(device)
            gt_fut = b["gt_fut"].to(device)
            if model.bev_source == "lss":
                lc, lf = model(img, b["lss_valid"].to(device), b["lss_cells"].to(device),
                               b["lss_count"].to(device))
            else:
                lc, lf = model(img, b["grids"].to(device), b["masks"].to(device))
            loss_cur = risk_loss(lc, gt_cur, cfg.train.loss_weights)
            loss_fut = risk_loss(lf, gt_fut, cfg.train.loss_weights)
            loss = loss_cur + args.future_loss_weight * loss_fut
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % cfg.train.log_every == 0:
                print(f"    iter {it:4d} loss={loss.item():.4f} cur={loss_cur.item():.4f} "
                      f"fut={loss_fut.item():.4f} lr={sched.get_last_lr()[0]:.1e}")
        sched.step()

        cur_mae, fut_mae, cur_acc, fut_acc = evaluate(model, val_loader, device)
        tag = ""
        if cur_mae + fut_mae < best:
            best = cur_mae + fut_mae
            tag = "  *best"
            torch.save({"model": model.state_dict(), "config": cfg, "window": args.window,
                        "cur_mae": cur_mae, "fut_mae": fut_mae}, best_path)
        torch.save({"model": model.state_dict(), "config": cfg, "window": args.window}, last_path)
        print(f"[epoch {epoch:02d}/{cfg.train.epochs}] {time.time() - t0:.1f}s  "
              f"cur_mae={cur_mae:.4f} fut_mae={fut_mae:.4f} cur_acc={cur_acc:.3f} fut_acc={fut_acc:.3f}{tag}")

    print(f"[train] done. best={best_path} (cur_mae+fut_mae={best:.4f}) last={last_path}")


if __name__ == "__main__":
    main()
