"""风险预测头：轻量 U-Net。

阶段1：输入栅格上下文 (C_in=5, H, W)，输出 3 通道风险图（静态/动态/地图）。
阶段2：输入 IPM 采样得到的 BEV 特征 (C_in=BEV特征通道, H, W)，输出同样的 3 通道风险图。

设计要点（轻量化）：
  - 3 次下采样 + 3 次上采样，带跳跃连接，参数约 2~3M
  - 输出为 logits，训练用 BCEWithLogits，推理用 sigmoid 融合
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence, Dict


class _DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int, mid: int = None):
        super().__init__()
        mid = mid or cout
        self.net = nn.Sequential(
            nn.Conv2d(cin, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class _Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.mp = nn.MaxPool2d(2)
        self.conv = _DoubleConv(cin, cout)

    def forward(self, x):
        return self.conv(self.mp(x))


class _Up(nn.Module):
    def __init__(self, cin, cout, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        else:
            self.up = nn.ConvTranspose2d(cin, cin // 2, 2, stride=2)
        self.conv = _DoubleConv(cin, cout)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        dh = x2.size(2) - x1.size(2)
        dw = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class RiskUNet(nn.Module):
    """轻量 U-Net：输入任意通道网格，输出 out_channels 个 logit 通道。"""

    def __init__(self, in_channels: int, out_channels: int = 3,
                 hidden: Sequence[int] = (64, 128, 128), out_act: str = "sigmoid"):
        super().__init__()
        h1, h2, h3 = hidden
        self.inc = _DoubleConv(in_channels, h1)
        self.down1 = _Down(h1, h2)
        self.down2 = _Down(h2, h3)
        self.up1 = _Up(h3 + h2, h2)   # 桥接：x2(h3) 与跳跃 x1(h2) 拼接
        self.up2 = _Up(h2 + h1, h1)   # 桥接：up1(h2) 与跳跃 x0(h1) 拼接
        self.outc = nn.Conv2d(h1, out_channels, 1)
        self.out_act = out_act

    def forward(self, x):
        x0 = self.inc(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x = self.up1(x2, x1)
        x = self.up2(x, x0)
        out = self.outc(x)
        if self.out_act == "sigmoid":
            return torch.sigmoid(out)
        return out


def risk_loss(pred_logits: torch.Tensor, target: torch.Tensor,
              weights: Sequence[float] = (1.0, 1.5, 1.0)) -> torch.Tensor:
    """按通道加权的 BCE。pred_logits: (B,3,H,W) 未激活；target: (B,3,H,W) in [0,1]。"""
    w = torch.as_tensor(list(weights), dtype=pred_logits.dtype, device=pred_logits.device)
    loss = F.binary_cross_entropy_with_logits(pred_logits, target, reduction="none")
    return (loss.mean(dim=(2, 3)) * w).sum(dim=1).mean()


def fused_risk_maps(pred: torch.Tensor) -> torch.Tensor:
    """3 通道输出 -> 融合风险图（与标签生成一致的 max 融合）。pred 已激活 [0,1]。"""
    return pred.max(dim=1).values


# 一个轻量 MLP 后处理头（备用，默认不用）
class RiskRefineHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 1),
        )

    def forward(self, x):
        return self.net(x)
