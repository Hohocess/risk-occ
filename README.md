# RiskOcc4D-Lite

轻量复现版 **RiskOcc4D**（4D 风险占用图 → 风险感知规划）：目标不是复现论文的训练规模，
而是快速回答一个因果问题——**“加入风险占用图能改善规划吗？”**。

完整论文：*RiskOcc4D: 4D Risk Map Generation and Prediction from Bird's-Eye-View for
Autonomous Driving*，[arXiv:2503.17948](https://arxiv.org/abs/2503.17948)。

## 1. 与论文的关系：裁剪了什么

| 维度 | RiskOcc4D（论文） | RiskOcc4D-Lite（本仓库） |
| --- | --- | --- |
| 数据 | nuScenes 全量（~1000 场景）+ Occ3D 标注 | nuScenes-mini 10 场景 或 内置合成数据 |
| 传感器 | 6 相机 + 多帧 | 前/左前/右前 3 相机，单帧 |
| BEV | 前后左右各 51.2m，0.4m，多尺度 | 前后左右各 30m，0.6m → 100x100 |
| 时间建模 | Bi-Mamba2 / TQC / 多帧 Transformer | 无；动态风险用速度外推 1s 近似 |
| 风险标签 | 官方 RiskOcc4D 标注 | **伪标签**：类别权重 + 速度外推 + HD Map（见 §4） |
| 模型 | 大骨干 + 多任务头 | MobileNetV3-Small / ResNet18 + 小型 U-Net |
| 规划器 | 论文闭环规划 | 采样轨迹 + 风险代价（§6） |

## 2. 目录结构

    riskocc_lite/
    ├── data/                      # 生成的数据（gitignore）
    │   ├── annotations/           # 每帧 ann npz（boxes/cats/速度/相机位姿）
    │   ├── risk_maps/             # 每帧伪标签 npz（context/static/dynamic/map/fused）
    │   ├── synthetic/             # 合成场景相机图像（可选）
    │   └── splits.json            # 场景级 train/val 划分
    ├── models/
    │   ├── risk_head.py           # RiskUNet（3 通道风险输出 + 加权 BCE 损失）
    │   └── mobilenet_bev.py       # 阶段2：MobileNetV3-Small + LSS(lift-splat) 采样 BEV
    ├── datasets/
    │   ├── rasterizer.py          # box/地图/速度 -> BEV 栅格与伪标签
    │   ├── nuscenes_lite.py       # nuScenes 读取 + RiskMapDataset
    │   └── synthetic.py           # 合成交叉口场景生成器
    ├── planner/
    │   └── trajectory_planner.py  # 采样轨迹 + 风险代价规划器
    ├── tools/
    │   ├── make_synthetic_data.py # 生成合成数据
    │   ├── build_pseudo_labels.py # nuScenes-mini -> 伪标签（需 nuscenes-devkit）
    │   ├── project_boxes_to_bev.py# 3D box -> BEV 投影可视化
    │   └── visualize_risk_map.py  # GT / 模型预测风险图对比可视化
    ├── config.py                  # 全部超参数（支持 --section.key value 覆盖）
    ├── train.py                   # 训练（阶段1/2）
    ├── evaluate.py                # 风险图误差 + 规划对比评估
    ├── quickstart.py              # 一键跑通：数据->训练->评估->可视化
    └── requirements.txt

## 3. 快速开始

### 3.1 合成数据（零下载，先跑这个）

    python quickstart.py

等价于依次执行：

    python tools/make_synthetic_data.py --no-images --per-scene 9
    python train.py --name phase1_mini --train.epochs 2 --train.batch_size 2
    python evaluate.py --risk-source gt
    python evaluate.py --risk-source checkpoint --checkpoint checkpoints/best_phase1_mini.pt
    python tools/visualize_risk_map.py --scene syn_car_brake --checkpoint checkpoints/best_phase1_mini.pt
    python tools/project_boxes_to_bev.py --scene syn_car_brake

### 3.2 真实 nuScenes-mini

先安装 devkit 并把数据放到某目录（含 v1.0-mini 与 maps）：

    pip install nuscenes-devkit
    python tools/build_pseudo_labels.py --nuscenes-mini D:/data/nuscenes-mini
    python train.py --train.epochs 10 --name nuscenes
    python evaluate.py --risk-source checkpoint --checkpoint checkpoints/best_nuscenes.pt

### 3.3 阶段2（三目相机）

    python tools/make_synthetic_data.py --per-scene 17          # 默认渲染图像
    python train.py --model.phase 2 --name phase2 --train.epochs 10 --train.batch_size 1
    # 阶段2 默认走真 LSS（软深度 lift-splat）；要对比旧地面平面 IPM 加 --model.bev_source ipm

### 3.4 阶段2 + 语义分割头（识别车辆 / 行人 / 两轮）

在 LSS 风险头旁并联一个 BEV 语义分割头（默认关闭，用 --model.sem_classes 开启）：

    python train.py --model.phase 2 --model.sem_classes 3 --train.sem_weight 1.0 --train.epochs 14 --name sem
    # 输出: checkpoints/best_sem.pt（风险 3 通道 + 语义 N 通道，双任务联合训练）
    # 语义类映射: car/bus/truck/trailer -> vehicle(0); pedestrian -> pedestrian(1); bicycle/motorcycle -> two_wheel(2)

- 语义 GT 由 annotations 的 boxes/cats 直接栅格化到 BEV（rasterize_sem），无需额外标注；
- 损失 = 风险 BCE（加权 1.0/1.5/1.0）+ sem_weight * 语义 BCE（训练前扫描训练集算逐类 pos_weight，
  解决车辆/行人/两轮样本不均衡），评估输出逐类语义 IoU 与 mIoU；

## 4. 伪标签规格（不依赖官方 RiskOcc4D 标注）

全部由 nuScenes 自带标注 / 合成世界真值生成（论文思想一致的伪标签）：

| 风险源 | 输入 | 取值 |
| --- | --- | --- |
| 静态风险 | 3D box 按类别投影 BEV | car 0.60；bus/truck/trailer 0.65；pedestrian/bicycle/motorcycle 0.80 |
| 动态风险 | box 沿速度方向外推 1s，并随速度膨胀 | 基础 0.5m + 0.15·v (m)；速度阈值 0.15 m/s |
| 地图风险 | HD Map 栅格化 | 停止线/斑马线/车道线 0.1；不可行驶区域 0.4 |
| 未知区域 | 无可靠观测的区域 | 0.05 地板 |

融合方式（与论文一致按像素取最大）：

    risk_map = max(static_risk, dynamic_risk, map_risk, unknown_risk)

## 5. 方法

### 阶段1：栅格上下文 -> 风险图（先验证“标签可学”）

输入 5 通道上下文 [静态占用 / 动态掩码(含扫掠) / 速度归一化 / 车道线 / 可行驶区]，
输出 3 通道 logits（静态/动态/地图风险），损失 = 按通道加权 BCEWithLogits
(权重 1.0 / 1.5 / 1.0)。融合 = 3 通道 max。这一阶段的目的：

- 确认伪标签生成是否正确（动态风险是否沿运动方向扩散）；
- 确认模型能学到类别权重与外推规则（预期验证集融合 MAE 很低）。

### 阶段2：三目相机 -> LSS BEV -> 风险图

    camera images (3 x 256x448)
        ↓ MobileNetV3-Small (stride 32)
        ↓ 1x1 conv → 64 通道
        ↓ LSS lift-splat：1x1 conv 输出 D=41 档软深度，特征×深度概率抬升
        ↓ 预计算 scatter 表铺撒进 BEV 格（标定射线 × 深度 bin）
        ↓ 可见点计数平均
        ↓ 小型 U-Net 解码
        → 3 通道风险图

去掉 Bi-Mamba2 / TQC / 多帧 Transformer；用标定一次性预计算 lift-splat 的
scatter 表（valid 索引 / cell 索引 / 每格计数），训练时零额外开销。
旧地面平面 IPM 作为可选项保留：--model.bev_source ipm。

### 阶段2.5：BEV 语义分割头（可选的并联多任务头）

开启 --model.sem_classes 3 后，解码器输出并联两路：

    camera images --LSS--> BEV 特征 --> [ 风险 U-Net  -> 3 通道风险 logits ]
                                        [ 语义头(2 层) -> N 通道语义 logits ]

语义头在（车/人/两轮）BEV 掩码上做逐像素二分类的 BCE（另算逐类 IoU 指标），
与风险头共享 lift-splat 的 BEV 特征，几乎不增加训练成本（+~74K 参数）。

### 阶段3：风险感知采样轨迹规划

候选 = 速度 {1.5,3,4.5,6} m/s × 曲率 {-0.3,…,0.3} 的圆弧族，足迹栅格化逐时步打分：

    trajectory_cost = collision_penalty·[碰撞]
                    + 2.0 · risk_cost          ← 风险项（可关闭，即几何基线）
                    + 0.5 · smoothness_cost
                    + 0.6 · lane_deviation
                    − 1.0 · progress

几何基线 = 上式去掉风险项。指标对比同一批场景下两者的碰撞次数、轨迹风险代价、前进距离。

## 6. 评估协议（用户指定口径）

同一批 nuScenes-mini / 合成场景上：

1. **风险图误差**：模型预测 vs 伪标签 —— 融合 MAE、Acc@0.3、高险域(>0.5) P-R；
2. **轨迹风险代价**：最优轨迹沿 GT 融合图的风险代价（风险版应 ≤ 几何基线）；
3. **碰撞次数**：规划器所选轨迹与占用(含 1s 扫掠)的碰撞次数（风险版应 ≤ 几何基线）。

运行 evaluate.py 得到 outputs/eval/metrics_<源>.json 与 planning_compare.csv。

## 7. 可行性分析

**结论：可行。这套轻量设置足以验证“风险占用图改善规划”这一因果问题，但无法复现论文定量指标。**

论证分三层：

1) **标签可学（阶段1 是流程自检）**。伪标签是确定性映射（box+速度+地图 → risk），
   且阶段1输入已含全部标签信息的栅格化表示，模型学的其实是“带权融合规则”。
   因此阶段1 期望收敛到极低融合 MAE（通常 < 0.05），它验证的是管线正确性而不是模型能力：
   - 动态风险是否沿速度方向扩散（检查 dynamic 通道与扫掠方向一致）；
   - 类别权重、地图叠加、max 融合是否正确。
   这层失败意味着管线 bug，而不是方法失败——这是它作为第一步的价值。

2) **规划对比（阶段3 是因果实验）**。规划器在两个设置上逐候选打分：
   - 几何基线：只看碰撞/平滑/车道/前进；
   - 风险感知：再加 2.0 × 风险代价。
   由于动态风险外推 1s，风险图比碰撞占用“更早”出现信号，风险版应当：
   - 在更远距离就偏移减速（提前避让可观测化）；
   - 碰撞次数 ≤ 基线；所选轨迹的 GT 风险代价 ≤ 基线。
   同一数据、同一规划器、只改一个代价项 = 干净的受控对比，这正是论文想验证的核心命题。

3) **资源与可复现性**。合成路径零外部依赖（无需下载、无需 devkit、无需 GPU），
   在 CPU/8GB 笔记本上即可完成：100x100 小型 U-Net、batch=2、10-20 epoch 约几分钟到十几分钟。
   4GB GPU 可上三目 + MobileNetV3-Small（batch=1）。

已知限制（请勿把数值与论文比较）：
- 伪标签是生成式而非人工标注，类别权重/膨胀半径是启发式；
- 10 个 mini 场景或 9 个合成场景样本量小，结论只有定性意义；
- 阶段2 默认 LSS 的深度只有 41 档离散（4~45m，~1m 一档），近距离/远处物体仍有深度量化误差；旧 IPM 模式（--model.bev_source ipm）仍依赖道路平面假设；
- 规划器偏简化（无换道语义、无速度规划优化），碰撞检验用目标按自身速度外推的时变占用近似；
- 合成数据与 nuScenes 存在域差。

**建议验证步骤**：先跑 quickstart.py（阶段1 + 规划对比），确认 dynamic 通道方向正确、
risk-aware 碰撞数 ≤ baseline；再上 nuScenes-mini 与阶段2，观察 MAE 是否保持低位、
规划收益是否保持。

## 8. 硬件与数据规模建议（用户给定映射）

| 硬件 | 建议规模 |
| --- | --- |
| CPU / 8GB | 10 场景、单摄像头、64x64 BEV（本仓库默认 100x100 也够跑，可调 --grid.cell_size 0.94） |
| 4GB GPU / 16GB | 10 场景、3 摄像头、100x100 BEV |
| 6-8GB GPU / 16GB | 20-50 场景、3-6 摄像头 |
| 无限制 | 再考虑完整 Occ3D、6 摄像头、多帧输入 |

## 9. 可视化窗口程序

交互式浏览 GT / 模型预测风险图（零新增依赖：tkinter + PIL）：

```bash
python tools/window_viewer.py                                    # 仅 GT 浏览（val 场景）
python tools/window_viewer.py --checkpoint checkpoints/best_mini1.pt   # GT + 阶段1 预测
python tools/window_viewer.py --checkpoint <阶段2.pt> --phase 2  # 阶段2（自动 ipm/lss 兼容）
python tools/window_viewer.py --scene syn_bus_far --train        # 指定/扩充场景
python tools/window_viewer.py --export-dir outputs/window_smoke --max-samples 5  # headless 批量导出
```

窗口内：左输入（阶段1=context 栅格，阶段2=相机图）、中 GT、右预测；自车蓝圈+箭头。
按键：←/→ 翻样本，空格 切换 fused/static/dynamic/map 通道，1/2/3 切换相机（阶段2），
s 保存当前帧到 outputs/window/，q/Esc 退出。支持旧格式 checkpoint（Config 对象 / weights_only 旧版）。

### 9.1 网页版 LSS 鸟瞰图可视化（web_app.py）

零第三方 web 依赖（标准库 http.server + PIL + torch），启动：

```bash
python web_app.py --port 8899                          # 默认使用 checkpoints/best_webdemo.pt（阶段2 LSS）
python web_app.py --checkpoint <任意阶段2.pt>          # 指定 checkpoint
```

浏览器打开 http://127.0.0.1:8899，页面三栏：

- **左栏**：数据集样本（场景 + 帧滑块 + 逐帧播放），或本地上传图片 / 视频（视频每 ~0.13s 抽一帧送后端，近似实时）；
- **中栏**：LSS 处理后的鸟瞰图 —— 编码器 41 档软深度概率按 scatter 表加权聚合的 BEV 平均深度图（近蓝远红，黑格 = 无相机投影点）；
- **右栏**：处理后鸟瞰图 —— 三通道风险（静态/动态/地图）逐点取最大后的融合预测图（白 = 安全、黑 = 危险，按 2%~98% 分位拉伸增强对比），附 GT 缩略图与预测均值 / 峰值 / BEV 深度覆盖 / 耗时；
- **语义分割（加载了带语义头的 checkpoint 时出现）**：右栏下方另显示 BEV 语义概率图（红 = 车辆、绿 = 行人、黄 = 两轮），并附 GT 语义缩略图与逐类 IoU（车 / 人 / 轮）。

接口：`GET /api/scenes`；`POST /api/process {"scene","tok"}`；`POST /api/upload {"image": base64 JPEG}`（任意上传帧按第一个合成场景的 CAM_FRONT 标定近似演示，仅体现管线流程）。数据集样本单帧约 380ms（首帧含模型加载），上传帧约 75ms。

### 9.2 BEV 语义贴图渲染（可选）

加载带语义头的 checkpoint 后，除语义概率图外，额外渲染一张 **语义贴图画**：语义分割输出先被实例化为独立物体（连通域 → 中心 / 长宽 / 朝向），再按类别把 `docs/bev_textures/` 的 AI 俯视贴图（轿车 / 公交 / 卡车 / 挂车 / 行人 / 自行车 / 摩托车）按标注长宽等比缩放、按朝向旋转，贴到沥青背景 BEV 网格上；带标注场景同时渲染 GT 贴图作对照。

- **预测版**：`语义分割 → 实例化 → 贴图`，即语义识别驱动贴图渲染（红 = 车辆、绿 = 行人、黄 = 两轮）；
- **GT 版**：直接由 annotations 标注框（boxes / cats / vel_ego）渲染，独立于模型、始终可看（页面缩略图）；
- 自车以蓝圈 + 箭头标注；实例有速度时附青色速度箭头；10m 网格线辅助尺度；
- 朝向：由实例主轴推断，车头取远离自车的一端（启发式）；`_TEX_HEAD_FIX` 内置对部分 AI 素材朝向的微调（如 bus 素材车头朝左，旋转 -90°），素材可人工复核替换；
- 演示图（GT，密集交叉口 scene `cc8c0b...`）：`docs/_tex_demo_dense.png`。

## 10. 致谢与参考

- RiskOcc4D, arXiv:2503.17948
- nuScenes, CVPR 2020 (Caesar et al.)
- 本仓库为研究/教学用途，伪标签与官方标注无关。
