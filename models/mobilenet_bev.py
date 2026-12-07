"""阶段2模型：三目相机图像 -> BEV 特征 -> 风险图。

两条可切换路线（config.model.bev_source）：
  * lss（默认）：真 LSS —— 编码器额外输出每个特征点的 D 档软深度概率，
    逐相机把特征抬升（外积）到 D 个深度平面，用标定预计算的 scatter 表铺撒进
    BEV 格，最后按每格命中点数做平均归一化（lift-splat 的轻量实现，无 splat 卷积）。
  * ipm（旧）  ：地面平面假设(z=0)的 grid_sample 投影采样（无深度估计的简化 LSS），
    保留用于复用旧的阶段2 checkpoint 或做对照。

共同路线（轻量化，去掉论文的 Bi-Mamba2 / TQC / 多帧 Transformer）：
  camera images
      └-> MobileNetV3-Small / ResNet18（三目共享权重）
      └-> 1x1 conv 压缩到 BEV 特征通道
      └-> LSS lift-splat（默认）/ IPM 采样（可选）
      └-> 多相机累加取平均（可见点计数归一化）
      └-> 轻量 U-Net 解码器 -> 3 通道风险图（静态/动态/地图）

LSS 的 scatter 表（valid 索引 / cell 索引 / 每格计数）由车辆标定决定，不随样本
变化，因此在数据集初始化时一次算好，训练时零额外开销。
"""
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from models.risk_head import RiskUNet


def _backbone(model_cfg) -> Tuple[nn.Module, int, int]:
    """返回 (backbone, in_channels, stride)。"""
    import torchvision
    name = model_cfg.backbone
    if name == "mobilenet_v3_small":
        weights = (torchvision.models.MobileNet_V3_Small_Weights.DEFAULT
                   if model_cfg.backbone_pretrained else None)
        m = torchvision.models.mobilenet_v3_small(weights=weights)
        return m.features, 576, 32
    if name == "resnet18":
        weights = (torchvision.models.ResNet18_Weights.DEFAULT
                   if model_cfg.backbone_pretrained else None)
        m = torchvision.models.resnet18(weights=weights)
        return nn.Sequential(*list(m.children())[:-2]), 512, 32
    raise ValueError(f"unknown backbone: {name}")


class CameraEncoder(nn.Module):
    """图像编码器（三目共享权重）：backbone 特征 + 1x1 压缩。

    depth_bins > 0（LSS 模式）时额外输出每像素的 D 档深度分布
    （小深度头 1x1 conv -> softmax）；否则只输出压缩特征（ipm 模式）。
    """

    def __init__(self, model_cfg, feat_stride: int = 32, depth_bins: int = 0):
        super().__init__()
        self.feat_stride = feat_stride
        backbone, in_ch, stride = _backbone(model_cfg)
        self.feat_stride = stride
        self.backbone = backbone
        self.depth_bins = depth_bins
        self.compress = nn.Sequential(
            nn.Conv2d(in_ch, model_cfg.bev_feat_channels, 1, bias=False),
            nn.BatchNorm2d(model_cfg.bev_feat_channels),
            nn.ReLU(inplace=True),
        )
        if depth_bins > 0:
            self.depth_head = nn.Sequential(
                nn.Conv2d(model_cfg.bev_feat_channels, 128, 1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, depth_bins, 1),
            )

    def forward(self, x: torch.Tensor):
        feat = self.compress(self.backbone(x))
        if self.depth_bins > 0:
            probs = torch.softmax(self.depth_head(feat), dim=1)   # (B, D, Hf, Wf)
            return feat, probs
        return feat


def scaled_intrinsics(K: np.ndarray, img_w: int, img_h: int,
                      res_w: int, res_h: int) -> np.ndarray:
    """相机内参缩放到 resize 后的图像分辨率。K: 3x3。"""
    K = np.asarray(K, dtype=np.float64).copy()
    fx, fy = K[0, 0] * (res_w / img_w), K[1, 1] * (res_h / img_h)
    cx, cy = K[0, 2] * (res_w / img_w), K[1, 2] * (res_h / img_h)
    K[0, 0], K[1, 1] = fx, fy
    K[0, 2], K[1, 2] = cx, cy
    return K


def build_ipm_tables(geo, K_res: np.ndarray, M_ego2cam: np.ndarray,
                     res_wh: Tuple[int, int], feat_wh: Tuple[int, int],
                     z_min: float = 0.05, device: str = "cpu"):
    """[ipm 模式] 为单个相机预计算 grid_sample 表。

    返回 (grid, mask, dtype=float32)：
      - grid: (N,N,2) 归一化采样坐标（align_corners=False 的像素中心约定）
      - mask: (N,N) bool，该 BEV 格点在相机可见
    geo   : GridGeometry
    K_res : resize 后内参
    M_ego2cam: 4x4，ego -> camera
    res_wh: (W, H) resize 后图像尺寸
    feat_wh: (Wf, Hf) 特征图尺寸
    """
    N = geo.size
    xs = np.asarray(geo.x_center)          # (N,) x 每列
    ys = np.asarray(geo.y_center)          # (N,) y 每行
    gx, gy = np.meshgrid(xs, ys)           # (N,N) 自车坐标
    ones = np.ones_like(gx)
    p_ego = np.stack([gx, gy, np.zeros_like(gx), ones], axis=-1)  # (N,N,4)
    pc = p_ego.reshape(-1, 4) @ M_ego2cam.T                          # (N*N,4) 相机系
    pc = pc[:, :3] / np.maximum(pc[:, 3:4], 1e-9)
    xc, yc, zc = pc[:, 0], pc[:, 1], pc[:, 2]
    fx, fy = K_res[0, 0], K_res[1, 1]
    cx, cy = K_res[0, 2], K_res[1, 2]
    u = fx * xc / np.maximum(zc, 1e-9) + cx
    v = fy * yc / np.maximum(zc, 1e-9) + cy
    Wf, Hf = feat_wh
    Wr, Hr = res_wh
    uf = u * (Wf / Wr)
    vf = v * (Hf / Hr)
    xn = (uf + 0.5) / Wf * 2.0 - 1.0
    yn = (vf + 0.5) / Hf * 2.0 - 1.0
    valid = (zc > z_min) & (u >= 0) & (u < Wr) & (v >= 0) & (v < Hr)
    grid = np.stack([xn, yn], axis=-1).reshape(N, N, 2)
    mask = valid.reshape(N, N)
    g = torch.as_tensor(grid, dtype=torch.float32)
    m = torch.as_tensor(mask, dtype=torch.bool)
    return g.to(device), m.to(device)


def build_lss_tables(geo, K_res: np.ndarray, M_cam2ego: np.ndarray,
                     res_wh: Tuple[int, int], feat_wh: Tuple[int, int],
                     depth_start: float = 4.0, depth_end: float = 45.0,
                     depth_bins: int = 41):
    """[lss 模式] 为单个相机预计算 lift-splat 的 scatter 表。

    对特征图每个像素中心 (wf, hf) 与每个深度档 d，沿相机射线计算自车系 3D 点，
    离散到 BEV 格。返回：
      - valid_idx: (V,) int64，被采样的扁平源索引 = (hf * Wf + wf) * D + d
      - cell_idx : (V,) int64，对应 BEV 格 id = row * N + col
      - count    : (N*N,) float32，每格命中的采样点数（跨相机求和后做均值归一化）
    geo      : GridGeometry
    K_res    : resize 后内参
    M_cam2ego: 4x4，camera -> ego
    res_wh   : (W, H) resize 后图像尺寸
    feat_wh  : (Wf, Hf) 特征图尺寸
    """
    Wr, Hr = res_wh
    Wf, Hf = feat_wh
    N = geo.size
    u_px = (np.arange(Wf, dtype=np.float32) + 0.5) * (Wr / Wf)
    v_px = (np.arange(Hf, dtype=np.float32) + 0.5) * (Hr / Hf)
    U, V = np.meshgrid(u_px, v_px)                                  # (Hf, Wf)
    K_inv = np.linalg.inv(np.asarray(K_res, dtype=np.float32))
    rays_cam = np.stack([U, V, np.ones_like(U)], axis=-1) @ K_inv.T  # (Hf, Wf, 3)
    depths = np.linspace(depth_start, depth_end, depth_bins, dtype=np.float32)
    pts_cam = rays_cam[:, :, None, :] * depths[None, None, :, None]  # (Hf, Wf, D, 3)
    M = np.asarray(M_cam2ego, dtype=np.float32)
    pts_ego = pts_cam @ M[:3, :3].T + M[:3, 3]                      # (Hf, Wf, D, 3)
    x, y, z = pts_ego[..., 0], pts_ego[..., 1], pts_ego[..., 2]
    cols = np.floor((x + geo.half_range) / geo.cell_size).astype(np.int64)
    rows = np.floor((geo.half_range - y) / geo.cell_size).astype(np.int64)
    ok = (cols >= 0) & (cols < N) & (rows >= 0) & (rows < N) & (z >= 0.0)
    flat = ok.reshape(-1)
    valid_idx = np.flatnonzero(flat).astype(np.int64)
    cell_idx = (rows * N + cols).reshape(-1)[valid_idx]
    count = np.bincount(cell_idx, minlength=N * N).astype(np.float32)
    return valid_idx, cell_idx, count


class RiskOcc4DModel(nn.Module):
    """阶段2整体：三目图像 -> BEV 特征 -> 3 通道风险图。

    bev_source='lss'（默认）走 lift-splat；'ipm'（旧）走地面平面投影。
    """

    def __init__(self, cfg: Config):
        super().__init__()
        mcfg = cfg.model
        self.bev_source = getattr(mcfg, "bev_source", "lss")
        depth_bins = getattr(mcfg, "depth_bins", 41) if self.bev_source == "lss" else 0
        self.enc = CameraEncoder(mcfg, depth_bins=depth_bins)
        self.decoder = RiskUNet(in_channels=mcfg.bev_feat_channels,
                                out_channels=mcfg.out_channels,
                                hidden=mcfg.head_hidden, out_act="none")
        self.sem_classes = int(getattr(mcfg, "sem_classes", 0))
        self.has_sem = self.sem_classes > 0
        if self.has_sem:
            self.sem_head = nn.Sequential(
                nn.Conv2d(mcfg.bev_feat_channels, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, self.sem_classes, 1),
            )
        self.n_cams = len(cfg.data.cameras)

    def forward(self, images: torch.Tensor, a, b=None, c=None):
        if self.bev_source == "lss":
            return self.forward_lss(images, a, b, c)
        return self.forward_ipm(images, a, b)

    # -- LSS（默认）：lift-splat -----------------------------------------
    def _lss_bev(self, images: torch.Tensor, valid: torch.Tensor,
                 cells: torch.Tensor, count: torch.Tensor):
        """images: (B, C, 3, H, W); valid/cells: (B, V) int64（valid 已含相机偏移）;
        count: (B, N*N) float32（每格 splat 命中采样点数）。返回 BEV 特征 (B, Df, N, N)。"""
        B, C = images.shape[0], images.shape[1]
        feats, probs = self.enc(images.flatten(0, 1))   # (B*C, Df, Hf, Wf) / (B*C, D, Hf, Wf)
        _, Df, Hf, Wf = feats.shape
        _, D, _, _ = probs.shape
        feats = feats.view(B, C, Df, Hf, Wf)
        probs = probs.view(B, C, D, Hf, Wf)
        P = Hf * Wf * D
        lifted_c = []
        for c in range(C):
            # lift：特征 * 深度概率（外积），扁平顺序 (hf*Wf+wf)*D+d
            l = feats[:, c].unsqueeze(2) * probs[:, c].unsqueeze(1)   # (B, Df, D, Hf, Wf)
            l = l.permute(0, 1, 3, 4, 2).reshape(B, Df, P)
            lifted_c.append(l)
        lifted = torch.cat(lifted_c, dim=2)                            # (B, Df, C*P)
        N2 = count.shape[1]
        N = int(round(N2 ** 0.5))
        bev = lifted.new_zeros((B, Df, N2))
        for bi in range(B):
            li = lifted[bi].index_select(1, valid[bi])                 # (Df, V)
            bev[bi].scatter_add_(1, cells[bi][None].expand(Df, -1), li)
        bev = bev / count.clamp(min=1.0).unsqueeze(1)                  # (B, Df, N*N)
        return bev.reshape(B, Df, N, N)

    def forward_lss(self, images: torch.Tensor, valid: torch.Tensor,
                    cells: torch.Tensor, count: torch.Tensor):
        return self.decoder(self._lss_bev(images, valid, cells, count))

    def forward_sem(self, images: torch.Tensor, valid: torch.Tensor,
                    cells: torch.Tensor, count: torch.Tensor):
        """风险 + 语义双头输出 (risk_logits, sem_logits)，共享 LSS BEV 特征。"""
        bev = self._lss_bev(images, valid, cells, count)
        return self.decoder(bev), self.sem_head(bev)

    # -- IPM（旧模式，兼容旧 checkpoint）---------------------------------
    def forward_ipm(self, images: torch.Tensor, grids: torch.Tensor, masks: torch.Tensor):
        """images: (B, C=3, 3, H, W); grids: (B, C, N, N, 2); masks: (B, C, N, N) bool。"""
        B, C = images.shape[0], images.shape[1]
        feats = self.enc(images.flatten(0, 1))            # (B*C, D, Hf, Wf)
        _, D, Hf, Wf = feats.shape
        feats = feats.view(B, C, D, Hf, Wf)
        bev = feats.new_zeros((B, D, grids.shape[2], grids.shape[3]))
        cnt = grids.new_zeros((B, grids.shape[2], grids.shape[3]))
        for c in range(C):
            s = F.grid_sample(feats[:, c], grids[:, c], mode="bilinear",
                              padding_mode="zeros", align_corners=False)
            m = masks[:, c]
            bev = bev + s * m[:, None].to(s.dtype)
            cnt = cnt + m.to(cnt.dtype)
        cnt = cnt.clamp(min=1.0)
        bev = bev / cnt[:, None]
        return self.decoder(bev)
