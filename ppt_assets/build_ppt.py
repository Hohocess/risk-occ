# -*- coding: utf-8 -*-
import os, sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # riskocc_lite
OUT = os.path.join(BASE, "ppt_assets", "RiskOcc4D-Lite_演示.pptx")

# ---------- palette ----------
BG      = RGBColor(0x0E, 0x11, 0x16)
PANEL   = RGBColor(0x18, 0x1E, 0x2A)
PANEL2  = RGBColor(0x10, 0x15, 0x1F)
ACCENT  = RGBColor(0x40, 0xE0, 0xD0)
BLUE    = RGBColor(0x4A, 0x9E, 0xFF)
ORANGE  = RGBColor(0xF2, 0xA0, 0x50)
TXT     = RGBColor(0xE6, 0xEB, 0xF4)
SUB     = RGBColor(0x9A, 0xA5, 0xB8)
CODE_TX = RGBColor(0x9C, 0xE8, 0xB8)
CODE_CM = RGBColor(0x6B, 0x7A, 0x8F)
GREEN   = RGBColor(0x6F, 0xD8, 0x8E)
RED     = RGBColor(0xF07,0x58,0x60) if False else RGBColor(0xF0, 0x5A, 0x60)

SW, SH = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width, prs.slide_height = SW, SH
BLANK = prs.slide_layouts[6]

def add_slide():
    s = prs.slides.add_slide(BLANK)
    r = s.shapes.add_shape(1, 0, 0, SW, SH)  # rect
    r.fill.solid(); r.fill.fore_color.rgb = BG; r.line.fill.background()
    r.shadow.inherit = False
    return s

def tb(slide, x, y, w, h, text, size=14, color=TXT, bold=False, align=PP_ALIGN.LEFT,
       font="Microsoft YaHei", anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    p = tf.paragraphs[0]; p.alignment = align
    run = p.add_run(); run.text = text
    run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color; run.font.name = font
    return box

def panel(slide, x, y, w, h, fill=PANEL, line=PANEL2):
    r = slide.shapes.add_shape(1, x, y, w, h)
    r.fill.solid(); r.fill.fore_color.rgb = fill
    r.line.color.rgb = line; r.line.width = Pt(1)
    r.shadow.inherit = False
    return r

def title_bar(slide, text, sub=None):
    panel(slide, 0, 0, SW, Inches(0.78), fill=RGBColor(0x13, 0x18, 0x22), line=RGBColor(0x24, 0x2E, 0x40))
    tb(slide, Inches(0.5), Inches(0.13), Inches(9), Inches(0.55), text, size=24, bold=True, color=TXT)
    if sub:
        tb(slide, Inches(9.2), Inches(0.16), Inches(3.8), Inches(0.5), sub, size=11, color=SUB, align=PP_ALIGN.RIGHT)

def code_panel(slide, x, y, w, h, code, size=10.5):
    panel(slide, x, y, w, h, fill=PANEL2, line=RGBColor(0x26, 0x31, 0x44))
    box = slide.shapes.add_textbox(x + Inches(0.18), y + Inches(0.12), w - Inches(0.36), h - Inches(0.24))
    tf = box.text_frame; tf.word_wrap = True
    lines = code.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(0); p.space_before = Pt(0)
        style = CODE_CM if ln.strip().startswith("#") or ln.strip().startswith('"""') else CODE_TX
        run = p.add_run(); run.text = ln if ln else " "
        run.font.name = "Consolas"; run.font.size = Pt(size); run.font.color.rgb = style

def img_card(slide, path, x, y, w, cap, size=10, cap_color=SUB):
    if not os.path.exists(path):
        tb(slide, x, y, w, Inches(0.4), "[缺失] " + os.path.basename(path), size=10, color=RED)
        return
    from PIL import Image
    iw, ih = Image.open(path).size
    target_w = w - Inches(0.16)
    target_h = target_w * ih / iw
    maxh = Inches(2.6)
    if target_h > maxh:
        target_h = maxh; target_w = maxh * iw / ih
    left = int(x + (w - target_w) / 2)
    top = int(y + Inches(0.10))
    slide.shapes.add_picture(path, left, top, width=Emu(int(target_w)), height=Emu(int(target_h)))
    tb(slide, x, y + Inches(0.16) + Emu(int(target_h)), w, Inches(0.3), cap, size=size, color=cap_color, align=PP_ALIGN.CENTER)

def metric_table(slide, x, y, w, rows, colw, header, size=12):
    rowh = Inches(0.34)
    panel(slide, x, y, w, Emu(int(rowh * len(rows)) + Inches(0.08)), fill=PANEL, line=RGBColor(0x2A, 0x36, 0x4A))
    for ri, row in enumerate(rows):
        cx = x
        for ci, cell in enumerate(row):
            tb(slide, cx, y + Emu(int(rowh * ri)), Emu(int(colw[ci])), rowh,
               cell, size=size, bold=(ri == 0), color=(ACCENT if ri == 0 else TXT))
            cx += Emu(int(colw[ci]))

# ============================================================
# S1 封面
# ============================================================
s = add_slide()
panel(s, Inches(0.0), Inches(2.2), SW, Inches(0.03), fill=ACCENT)
tb(s, Inches(0.8), Inches(0.9), Inches(11.7), Inches(0.6), "RiskOcc4D-Lite", size=54, bold=True, color=TXT)
tb(s, Inches(0.8), Inches(1.55), Inches(11.7), Inches(0.5), "端到端 BEV 风险感知：原图 → LSS 鸟瞰特征 → 风险分布图 → 语义贴图成品",
   size=22, color=ACCENT)
tb(s, Inches(0.8), Inches(2.45), Inches(11.9), Inches(0.4),
   "三目相机编码 · Lift-Splat-Shoot 软深度 BEV · U-Net 风险头 · 语义分割头 · 连通域实例化 · AI 俯视贴图渲染",
   size=15, color=SUB)
tb(s, Inches(0.8), Inches(2.95), Inches(11.9), Inches(0.9),
   "演示视频 · checkpoint=best_webdemo.pt（8 epoch 阶段2 LSS） · 场景 syn_car_fast_ahead（验证集，17 帧逐帧推理）",
   size=13, color=SUB)
# 封面主图：输入 + BEV + 预测三拼
from PIL import Image
def trio_combo(paths, out):
    ims = [Image.open(p).convert("RGB") for p in paths]
    h = min(i.height for i in ims)
    tot = sum(int(i.width * h / i.height) for i in ims)
    c = Image.new("RGB", (tot, h), (12, 14, 20))
    x = 0
    for i in ims:
        i = i.resize((int(i.width * h / i.height), h), Image.LANCZOS)
        c.paste(i, (x, 0)); x += i.width
    c.save(out)
combo = os.path.join(os.path.dirname(OUT), "_cover_combo.png")
trio_combo([os.path.join(BASE, "ppt_assets", "full_input.png"),
            os.path.join(BASE, "ppt_assets", "full_bev_depth.png"),
            os.path.join(BASE, "ppt_assets", "full_pred.png")], combo)
s.shapes.add_picture(combo, Inches(0.8), Inches(4.0), width=Inches(11.7))
tb(s, Inches(0.8), Inches(6.95), Inches(11.7), Inches(0.4),
   "PIL 预渲染合成图：左=三目输入  中=LSS BEV 深度特征  右=预测风险图", size=11, color=SUB)

# ============================================================
# S2 系统管线 + 技术栈 + 引用文件
# ============================================================
s = add_slide()
title_bar(s, "系统管线与技术栈", "RiskOcc4D-Lite")
tb(s, Inches(0.5), Inches(1.0), Inches(7.6), Inches(4.4),
   "① 数据\n   合成场景 ~120 样本/17帧，模拟雷达 raysim + 稀疏标注(3 相机 → 前视 256×448)\n\n"
   "② 栅格化 (datasets/rasterizer.py)\n   标注框 → 自车系 BEV 掩码：静态占用 / 动态 / 速度 / 车道线 / 可行驶区 (5 通道)\n\n"
   "③ 相机编码 (models/mobilenet_bev.py)\n   MobileNetV3-Small backbone + 1×1 压缩；LSS 深度头 → 41 档软深度分布\n\n"
   "④ 拟射 (lift-splat)\n   特征 ✕ 深度概率外积 → scatter_add 到 BEV 格 → count 归一化\n\n"
   "⑤ 风险头 (models/risk_head.py)\n   RiskUNet(64→128→128) 3 通道风险 logit；融合 = max(静态/动态/地图)\n\n"
   "⑥ 语义头 + 贴图 (可选)\n   语义分割 → 连通域实例化(中心/长宽/朝向) → AI 俯视贴图按类别渲染",
   size=13, color=TXT)
tb(s, Inches(0.5), Inches(5.5), Inches(7.6), Inches(1.8),
   "演示方式：web_app.py (http.server 零第三方依赖) + ffmpeg 逐帧合成视频",
   size=12, color=SUB)
p = panel(s, Inches(8.4), Inches(1.0), Inches(4.5), Inches(5.5))
tb(s, Inches(8.6), Inches(1.1), Inches(4.1), Inches(5.2),
   "技术点\n"
   "· Python + PyTorch（CPU 可训练）\n"
   "· MobileNetV3-Small 图像 backbone\n"
   "· LSS：41 档软深度 × 散射聚合\n"
   "· 轻量 U-Net 风险解码器\n"
   "· BCE(通道加权) 风险损失\n"
   "· 语义分割头(pos_weight 防稀疏全零)\n"
   "· 连通域实例化 + 主轴朝向推断\n"
   "· PIL 贴图渲染(缩放/旋转/速度箭头)\n"
   "· AdamW + CosineAnnealing + AMP\n"
   "· 网页可视化 + ffmpeg 演示视频",
   size=12, color=ACCENT)

# ============================================================
# S3 代码1：栅格化
# ============================================================
s = add_slide()
title_bar(s, "① 数据栅格化：标注框 → BEV 掩码", "datasets/rasterizer.py")
code = '''class GridGeometry:
    """自车坐标系 <-> BEV 网格像素坐标的换算。"""
    def __init__(self, half_range=30.0, cell_size=0.6):
        self.size = int(round(2*half_range/cell_size))
        idx = np.arange(self.size, dtype=np.float64)
        self.x_center = (idx+0.5)*cell_size - half_range  # 每列对应 x(米)
        self.y_center = half_range - (idx+0.5)*cell_size  # 每行对应 y(米)

    def ego_to_grid(self, xs, ys):
        """(x,y) 米 -> (row, col) 像素坐标"""
        cols = (xs + self.half_range)/self.cell_size - 0.5
        rows = (self.half_range - ys)/self.cell_size - 0.5
        return rows, cols

def box_corners_ego(cx, cy, yaw, length, width):
    """oriented box 四角（车头沿 yaw，length 车长）"""
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[length/2, width/2],
                        [length/2,-width/2],
                        [-length/2,-width/2],
                        [-length/2, width/2]], dtype=np.float64)
    rot = np.array([[c,-s],[s,c]], dtype=np.float64)
    return (rot @ corners.T).T + np.array([cx, cy])

def rasterize_sem(grid, geo, boxes, cats, n_classes=3):
    """3D 框 -> BEV 语义掩码 (C,H,W) 0/1"""
    for i in range(boxes.shape[0]):
        cls = CAT_TO_SEM.get(int(cats[i]), 0)
        m = _box_footprint_cells(geo, *boxes[i])
        grid[cls, m] = 1.0'''
code_panel(s, Inches(0.4), Inches(1.0), Inches(7.6), Inches(6.0), code, size=11)
img_card(s, os.path.join(BASE, "ppt_assets", "full_gt.png"), Inches(8.3), Inches(1.3), Inches(4.5),
         "输出：融合风险 GT（静态/动态/地图 max）")
tb(s, Inches(8.3), Inches(4.6), Inches(4.5), Inches(2.2),
   "几何核心：60m×60m BEV、0.6m/格 → 100×100 网格；\n"
   "盒子按 yaw 旋转、奇偶规则填充像素、\n"
   "动态物体按速度做 swept hull 扩展。",
   size=12, color=SUB)

# ============================================================
# S4 代码2：LSS 编码 + 拟射
# ============================================================
s = add_slide()
title_bar(s, "② LSS：三目图像 → BEV 深度特征", "models/mobilenet_bev.py")
code = '''class CameraEncoder(nn.Module):
    """图像编码器(三目共享权重): backbone 特征 + 1x1 压缩"""
    def forward(self, x):
        feat = self.compress(self.backbone(x))
        if self.depth_bins > 0:
            probs = torch.softmax(self.depth_head(feat), dim=1)  # 41 档深度分布
            return feat, probs
        return feat

def build_lss_tables(geo, K_res, M_cam2ego, ...):
    """预计算 lift-splat scatter 表: 像素射线 x 深度档 -> BEV 格"""
    rays_cam = np.stack([U, V, np.ones_like(U)], -1) @ K_inv.T
    depths = np.linspace(4.0, 45.0, 41, np.float32)          # 4~45m 离散
    pts_cam = rays_cam[:,:,None,:] * depths[None,None,:,None]
    pts_ego = pts_cam @ M[:3,:3].T + M[:3,3]                  # 自车系 3D
    ... → valid_idx / cell_idx / count(每格命中数)             # scatter 表

def _lss_bev(self, images, valid, cells, count):
    feats, probs = self.enc(images.flatten(0,1))              # 三目共享
    l = feats[:,c].unsqueeze(2) * probs[:,c].unsqueeze(1)     # lift 外积
    lifted = torch.cat(lifted_c, dim=2)
    bev.zero_().index_add_(1, cells, lifted)                  # splat: scatter_add
    bev = bev / count.clamp(min=1.0)                          # 均值归一化'''
code_panel(s, Inches(0.4), Inches(1.0), Inches(7.6), Inches(6.0), code, size=10.5)
img_card(s, os.path.join(BASE, "ppt_assets", "full_input.png"), Inches(8.3), Inches(1.2), Inches(4.5),
         "原图：三目 前视输入 (768×448)")
img_card(s, os.path.join(BASE, "ppt_assets", "full_bev_depth.png"), Inches(8.3), Inches(3.6), Inches(4.5),
         "输出：LSS BEV 平均深度特征图（近蓝远红）")

# ============================================================
# S5 代码3：风险头 RiskUNet
# ============================================================
s = add_slide()
title_bar(s, "③ 风险解码：轻量 U-Net → 3 通道风险图", "models/risk_head.py")
code = '''class RiskUNet(nn.Module):
    """轻量 U-Net: 任意通道网格输入 -> out_channels logit"""
    def __init__(self, in_channels, out_channels=3,
                 hidden=(64,128,128), out_act="sigmoid"):
        h1, h2, h3 = hidden
        self.inc  = _DoubleConv(in_channels, h1)
        self.down1 = _Down(h1, h2)
        self.down2 = _Down(h2, h3)
        self.up1 = _Up(h3+h2, h2)   # 桥接: x2(h3) 与跳跃 x1(h2) 拼接
        self.up2 = _Up(h2+h1, h1)   # 桥接: up1(h2) 与跳跃 x0(h1) 拼接
        self.outc = nn.Conv2d(h1, out_channels, 1)
    def forward(self, x):
        x0 = self.inc(x); x1 = self.down1(x0); x2 = self.down2(x1)
        x = self.up1(x2, x1); x = self.up2(x, x0)
        return self.outc(x)                       # logits（训练用 BCE）

def risk_loss(pred_logits, target, weights=(1.0,1.5,1.0)):
    """按通道加权 BCE: (B,3,H,W) logits vs [0,1]"""
    loss = F.binary_cross_entropy_with_logits(pred_logits, target,
                                              reduction="none")
    return (loss.mean(dim=(2,3)) * w).sum(dim=1).mean()

def fused_risk_maps(pred):
    """3 通道 -> 融合风险图（与标签生成一致的 max）"""
    return pred.max(dim=1).values'''
code_panel(s, Inches(0.4), Inches(1.0), Inches(7.6), Inches(6.0), code, size=10.5)
img_card(s, os.path.join(BASE, "ppt_assets", "full_pred.png"), Inches(8.3), Inches(1.2), Inches(4.5),
         "输出：预测风险分布（白=安全 黑=危险）")
img_card(s, os.path.join(BASE, "ppt_assets", "full_gt.png"), Inches(8.3), Inches(3.6), Inches(4.5),
         "对照：标签 GT（动态车靠近 → 前方高危险区）")

# ============================================================
# S6 代码4：训练主循环
# ============================================================
s = add_slide()
title_bar(s, "④ 训练：AdamW + 余弦退火 + 语义辅助损失", "train.py")
code = '''def main():
    cfg = load_config(rest)                    # --phase 2 --sem_classes 3 ...
    device = cfg.train.device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = RiskMapDataset(root, train_scenes, cfg, phase=2, with_images=True)
    model = build_model(cfg).to(device)        # RiskOcc4DModel(enc+UNet+sem_head)
    print(f"[train] params={n_params/1e6:.2f}M")

    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=...)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 语义 pos_weight: 按训练集各类正样本占比(防稀疏类别学成全零)
    if n_sem > 0:
        sums = np.zeros(n_sem)
        for sc_, tk in train_ds.samples:
            rasterize_sem(sem, grid, boxes, d["cats"], n_sem)
            sums += sem.reshape(n_sem, -1).sum(axis=1)
        pos_weight = clip((1-p)/max(p,1e-4), 1, 50)

    for epoch in range(epochs):
        for batch in tr_loader:
            risk_logits, sem_logits = forward_model(model, cfg, batch, device)
            loss = risk_loss + sem_weight * sem_loss(sem_logits, sem,
                                                     pos_weight)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()'''
code_panel(s, Inches(0.4), Inches(1.0), Inches(7.7), Inches(6.0), code, size=10)
tb(s, Inches(8.4), Inches(1.1), Inches(4.6), Inches(1.4),
   "训练结果（8 epoch 阶段2 LSS）\n"
   "· 融合风险 MAE ≈ 0.076 · acc@0.3 ≈ 0.93\n"
   "· 单帧推理 ≈ 167ms（CPU）", size=13, color=ACCENT)
p = panel(s, Inches(8.4), Inches(2.6), Inches(4.6), Inches(4.2))
tb(s, Inches(8.6), Inches(2.75), Inches(4.2), Inches(0.4), "评估：风险感知规划对比(evaluate.py)", size=13, bold=True, color=BLUE)
metric_table(s, Inches(8.6), Inches(3.3), Inches(4.2), [
    ["指标", "基线(无风险)", "风险感知"],
    ["平均风险代价", "0.163", "0.063"],
    ["平均进度(m)", "19.34", "12.97"],
    ["碰撞数(120样本)", "5", "5"],
], [Inches(1.9), Inches(1.1), Inches(1.2)], header=True, size=11)

# ============================================================
# S7 代码5：语义贴图
# ============================================================
s = add_slide()
title_bar(s, "⑤ 语义贴图：实例化 → AI 俯视贴图渲染", "web_app.py")
code = '''def _instances_from_sem(probs, thresh=0.5):
    """语义概率 (C,N,N) -> 实例 [(cat, cx, cy, l, w, yaw)]"""
    for cat in range(probs.shape[0]):
        for rs, cs in _components(probs[cat] > thresh):   # 4-邻接连通域
            x, y = GRID.grid_to_ego(r0, c0)               # 质心 -> 自车系米
            wv, v = np.linalg.eigh(cov)                   # 协方差主轴
            u = v[:, np.argmax(wv)]                       # 主朝向
            if u[0]*cx + u[1]*(-cy) < 0: u = -u           # 车头远离自车
            yaw = np.arctan2(u[1], u[0])
            l_m = max(l_px*0.6, 0.8); w_m = max(w_px*0.6, 0.5)
            insts.append((cat, cx, cy, l_m, w_m, yaw))

def render_tex_bev(insts, size=560):
    """实例 -> 沥青底 + 贴图 BEV 图"""
    base = _load_tex(_TEX_ASPHALT).resize((size, size))
    for (cat, cx, cy, l, w, yaw) in insts:
        tex = _load_tex(_tex_pick(cat, l, w))             # 按类别选贴图
        tex = tex.resize((int(w*s), int(l*s)), LANCZOS)   # 按长宽缩放
        tex = tex.rotate(deg(yaw)-90, expand=True)        # 按朝向旋转
        base.paste(tex, (px, py), tex)                    # 居中贴图
    # 速度箭头(青) + 自车(蓝圈箭头) ...'''
code_panel(s, Inches(0.4), Inches(1.0), Inches(7.7), Inches(6.0), code, size=10.5)
img_card(s, os.path.join(BASE, "ppt_assets", "full_sem_tex_gt.png"), Inches(8.3), Inches(1.2), Inches(4.5),
         "成品：语义贴图（GT 实例 → 贴图渲染）")
img_card(s, os.path.join(BASE, "docs", "_tex_demo_dense.png"), Inches(8.3), Inches(3.6), Inches(4.5),
         "成品：密集交叉口（127 实例，7 类贴图）")

# ============================================================
# S8 演示视频
# ============================================================
s = add_slide()
title_bar(s, "演示视频：逐帧推理（best_webdemo.pt, 8-epoch）", "syn_car_fast_ahead · 17 帧 · 5fps")
movie = os.path.join(BASE, "ppt_assets", "demo_riskocc.mp4")
try:
    from pptx.util import Inches as IN
    s.shapes.add_movie(movie, Inches(0.8), Inches(1.2), Inches(8.2), Inches(4.35),
                       poster_frame_image=os.path.join(BASE, "ppt_assets", "frames", "f_000.png"),
                       mime_type="video/mp4")
    tb(s, Inches(0.8), Inches(5.7), Inches(8.2), Inches(0.5),
       "放映提示：进入放映后点击视频即可播放（h264/mp4，PowerPoint 原生兼容）；全片 16 帧、5fps，由 best_webdemo.pt 逐帧推理合成。", size=11, color=SUB)
except Exception as ex:
    tb(s, Inches(0.8), Inches(1.2), Inches(8.2), Inches(0.5),
       "视频嵌入失败: %s" % ex, size=12, color=RED)
    s.shapes.add_picture(os.path.join(BASE, "ppt_assets", "frames", "f_000.png"),
                         Inches(0.8), Inches(1.8), width=Inches(8.2))
tb(s, Inches(9.4), Inches(1.3), Inches(3.6), Inches(4.5),
   "画面布局（每帧 5 联屏）\n\n"
   "1) INPUT —— 三目相机原图\n"
   "2) LSS BEV DEPTH —— 编码器软深度聚合特征\n"
   "3) RISK PRED —— 预测融合风险图\n"
   "4) RISK GT —— 标注真值\n"
   "5) SEM TEXTURE —— 语义贴图成品\n\n"
   "同帧可见：车靠近 → 风险峰值前移、贴图按类别/朝向正确渲染。",
   size=12, color=TXT)

# ============================================================
# S9 参考文件
# ============================================================
s = add_slide()
title_bar(s, "参考文件", "技术文档索引")
tb(s, Inches(0.6), Inches(1.1), Inches(12), Inches(5.8),
   "核心代码\n"
   "· datasets/rasterizer.py — BEV 栅格化：GridGeometry / box_corners_ego / rasterize_sem / collect_context\n"
   "· datasets/nuscenes_lite.py — RiskMapDataset 样本加载（图像/上下文/语义标签）\n"
   "· models/mobilenet_bev.py — CameraEncoder / build_lss_tables / RiskOcc4DModel(forward_lss, forward_sem)\n"
   "· models/risk_head.py — RiskUNet / risk_loss / fused_risk_maps\n"
   "· train.py — 训练主循环：build_model / forward_model / sem_loss / evaluate\n"
   "· web_app.py — 网页可视化 + lss_depth_bev / _instances_from_sem / render_tex_bev\n"
   "· config.py — GridCfg / ModelCfg / TrainCfg 全量超参与 CLI 覆盖\n\n"
   "工具与数据\n"
   "· tools/make_synthetic_data.py — 合成场景生成(三目相机投影/标注)\n"
   "· data/splits.json — 7 训练 + 2 验证场景\n"
   "· data/annotations — 自车系 3D 框 + 类别 + 速度标注(npz)\n"
   "· docs/bev_textures/ — AI 生成俯视贴图(沥青底+7 类物体, 附 README 使用规则)\n\n"
   "演示与评估\n"
   "· evaluate.py — 规划器对比(risk-aware vs baseline) + 指标 JSON/CSV\n"
   "· outputs/eval/ — metrics_checkpoint.json / planning_compare.csv / figs/*_traj.png\n"
   "· README.md — 全项目文档(阶段1/2/2.5/3, §9 网页可视化, §9.2 语义贴图)\n"
   "· GitHub: https://github.com/Hohocess/risk-occ",
   size=14, color=TXT)

prs.core_properties.title = "RiskOcc4D-Lite 演示"
prs.core_properties.author = "RiskOcc4D-Lite Demo"
prs.core_properties.subject = "BEV 风险感知 · LSS · 语义贴图"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT)
print("SAVED:", OUT)

# verify
from pptx import Presentation as P2
pr = P2(OUT)
print("slides:", len(pr.slides))
for i, sl in enumerate(pr.slides, 1):
    kinds = {}
    has_v = any(sh.shape_type == 19 for sh in sl.shapes)
    print("slide", i, "shapes", len(sl.shapes), "video" if has_v else "")
