# RiskOcc4D-Lite

轻量复现版 **RiskOcc4D**（4D 风险占用图 → 风险感知规划）。目标不是复现论文的训练规模，而是快速回答一个因果问题——**“加入风险占用图能改善规划吗？”**，并把整条链路（数据→训练→评估→可视化→演示）做到零外部依赖、CPU 可跑、开箱即用。

- 论文：*RiskOcc4D: 4D Risk Map Generation and Prediction from Bird's-Eye-View for Autonomous Driving*，[arXiv:2503.17948](https://arxiv.org/abs/2503.17948)
- 代码仓库：<https://github.com/Hohocess/risk-occ>（本目录即该仓库工作树，已 git 管理）

## 1. 项目特性

| # | 能力 | 说明 |
| --- | --- | --- |
| 1 | 三阶段递增建模 | 阶段1 栅格上下文→风险图（标签自检）→ 阶段2 三目相机+LSS→风险图 → 阶段3 风险感知采样规划 |
| 2 | 可选的 BEV 语义分割头 | 在 LSS 风险头旁并联车/人/两轮语义头（默认关闭，一行参数开启） |
| 3 | 实例级语义贴图渲染 | 语义分割 → 连通域实例化（中心/长宽/朝向）→ AI 俯视贴图按类别渲染到 BEV 画布 |
| 4 | 网页可视化 | 零第三方 web 依赖（标准库 http.server），三栏 UI + 帧播放 + 图片/视频上传 |
| 5 | 合成数据零下载 | 内置 9 个合成场景（17 帧/场景），quickstart 一键跑通全管线 |
| 6 | CPU 可训练 | MobileNetV3-Small + 100×100 轻量 U-Net，无 GPU 也能完成小规模实验 |
| 7 | 演示素材齐备 | 9 页演示 PPT（内嵌逐帧推理视频）、评估记录、贴图素材与生成脚本 |

## 2. 技术栈

| 组件 | 技术 |
| --- | --- |
| 语言 | Python 3.10+（在 3.14 / Windows 验证） |
| 深度学习 | PyTorch ≥ 2.0（CPU / CUDA 均可），torchvision ≥ 0.15 |
| 图像骨干 | MobileNetV3-Small（stride 32） |
| BEV 采样 | LSS lift-splat：41 档软深度（4~45m，约 1m/档）× 特征外积 → 预计算 scatter 表铺洒 |
| 解码器 | 小型 U-Net（RiskUNet，3 下 3 上，隐藏通道 64→128→128） |
| 损失 | 通道加权 BCE（1.0 / 1.5 / 1.0）；语义头另加逐类 pos_weight BCE |
| 优化 | AdamW（lr 1e-3）+ CosineAnnealingLR + AMP GradScaler |
| 实例化 | 4-邻接连通域 + 协方差主轴朝向估计 + 车头远离自车启发式 |
| 渲染 | PIL（贴图缩放/旋转/叠加）、numpy、scipy |
| 可视化 | matplotlib（评估图）、tkinter（窗口浏览器）、http.server（网页） |
| 其他 | pyquaternion（nuScenes 姿态）、nuscenes-devkit（可选） |

## 3. 与论文的裁剪关系

| 维度 | RiskOcc4D（论文） | RiskOcc4D-Lite（本仓库） |
| --- | --- | --- |
| 数据 | nuScenes 全量（~1000 场景）+ Occ3D 标注 | nuScenes-mini 可选 或 内置合成数据 |
| 传感器 | 6 相机 + 多帧 | 前/左前/右前 3 相机，单帧（train_paper.py 提供多帧时序版） |
| BEV | 前后左右各 51.2m，0.4m，多尺度 | 前后左右各 30m，0.6m → 100×100 |
| 时间建模 | Bi-Mamba2 / TQC / 多帧 Transformer | 动态风险用速度外推 1s 近似 |
| 风险标签 | 官方 RiskOcc4D 标注 | **伪标签**：类别权重 + 速度外推 + HD Map（见 §6.3） |
| 模型 | 大骨干 + 多任务头 | MobileNetV3-Small + 小型 U-Net（+可选语义头） |
| 规划器 | 论文闭环规划 | 采样轨迹 + 风险代价（几何基线对照，§10） |

## 4. 目录结构

    riskocc_lite/
    ├── data/                         # 数据集（随仓库分发，他机可直接训练）
    │   ├── annotations/              # 每帧标注 npz（boxes/cats/vel_ego/相机位姿/相机图）
    │   ├── risk_maps/                # 每帧伪标签 npz（context/static/dynamic/map/fused/occ…）
    │   ├── synthetic/                # 合成场景相机图像（可选）
    │   └── splits.json               # 场景级 train（7 合成场景）/ val（2 场景）划分
    ├── datasets/
    │   ├── rasterizer.py             # box/地图/速度 → BEV 栅格与伪标签；rasterize_sem 语义栅格
    │   ├── nuscenes_lite.py          # nuScenes 读取 + RiskMapDataset（阶段1/2 样本构造）
    │   └── synthetic.py              # 合成交叉口场景生成器
    ├── models/
    │   ├── risk_head.py              # RiskUNet（3 通道风险输出）+ 加权 BCE + 融合
    │   └── mobilenet_bev.py          # 阶段2：CameraEncoder + LSS lift-splat + 可选语义头
    ├── planner/
    │   └── trajectory_planner.py     # 采样轨迹 + 风险代价规划器（基线/风险两版）
    ├── tools/
    │   ├── make_synthetic_data.py    # 生成合成数据（可含相机图像）
    │   ├── build_pseudo_labels.py    # nuScenes-mini → 伪标签（需 nuscenes-devkit）
    │   ├── project_boxes_to_bev.py   # 3D box → BEV 投影可视化
    │   ├── visualize_risk_map.py     # GT / 预测风险图对比可视化
    │   └── window_viewer.py          # 交互窗口浏览器（tkinter，帧翻页/通道切换）
    ├── web/
    │   └── index.html                # 网页 UI（三栏：场景/上传，LSS BEV，风险+语义+贴图）
    ├── docs/                         # 文档与素材
    │   ├── bev_textures/             # 8 张 AI 俯视贴图（沥青底 + 7 类目标）
    │   ├── demo/                     # 语义贴图演示图（含 127 实例密集交叉口）
    │   ├── 4天计划.md                 # 开发计划
    │   └── 俯瞰图贴图清单.md          # 贴图规格 + 生图提示词
    ├── ppt_assets/                   # 演示交付物（PPT/视频/关键图/生成脚本，§14）
    ├── config.py                     # 全部超参数（--section.key value 命令行覆盖）
    ├── train.py                      # 训练主程序（阶段1/2/2.5）
    ├── train_paper.py                # 论文对齐版：多帧时序融合 + 当前/未来双风险头
    ├── evaluate.py                   # 风险图误差 + 规划对比评估
    ├── quickstart.py                 # 一键跑通：数据→训练→评估→可视化
    ├── web_app.py                    # 网页可视化服务（零第三方 web 依赖）
    ├── requirements.txt
    └── .gitignore                    # 忽略 checkpoints/、outputs/、__pycache__/ 等

## 5. 安装

    pip install -r requirements.txt

内容：torch ≥ 2.0、torchvision ≥ 0.15、numpy、matplotlib、Pillow、scipy、pyquaternion；仅当使用真实 nuScenes-mini 数据时安装 nuscenes-devkit（可选）。

- 不需要 GPU：全流程（合成数据 + 阶段1/2 + 评估 + 网页）在 CPU / 8GB 笔记本上可跑通；
- 没有外部下载：合成数据由 tools/make_synthetic_data.py 本地生成。

## 6. 数据集与伪标签

### 6.1 数据组成（data/ 随仓库分发）

| 子目录 | 内容 |
| --- | --- |
| annotations/ | 每帧 npz：boxes(N,5)=[x,y,yaw,l,w]（自车系，yaw 为车头方向）、cats(N,)（0~6）、vel_ego(N,2)（速度）、R_e/t_e/yaw_ego（自车位姿）、cams{CAM_FRONT,...}（图像路径/内参 K/外参 M_ego2cam/尺寸） |
| risk_maps/ | 每帧 npz：context(5,100,100)（静态/动态/速度/车道/可行驶 5 通道）、static/dynamic/map_risk/fused(100,100)、occ/drivable/lane/lane_pts |
| synthetic/ | 合成场景相机图（三目 256×448） |
| splits.json | train = 7 个合成场景（119 样本），val = syn_car_fast_ahead + syn_bus_far（34 样本） |

### 6.2 类别编码（7 类）

| 编码 | 类别 | nuScenes 细类 | 静态风险权重 |
| --- | --- | --- | --- |
| 0 | car 轿车 | vehicle.car | 0.60 |
| 1 | bus 公交 | bus.bendy / bus.rigid | 0.65 |
| 2 | truck 卡车 | vehicle.truck | 0.65 |
| 3 | trailer 挂车 | vehicle.trailer | 0.65 |
| 4 | pedestrian 行人 | adult/child/wheelchair/… | 0.80 |
| 5 | bicycle 自行车 | vehicle.bicycle | 0.80 |
| 6 | motorcycle 摩托 | vehicle.motorcycle | 0.80 |

语义分割头粗类映射：0~3 → vehicle(0)、4 → pedestrian(1)、5~6 → two_wheel(2)。

### 6.3 伪标签规格（不依赖官方标注）

| 风险源 | 输入 | 取值 |
| --- | --- | --- |
| 静态风险 | 3D box 按类别投影 BEV | 见上表（0.60~0.80） |
| 动态风险 | box 沿速度方向外推 1s，并随速度膨胀 | 基础 0.5m + 0.15·v (m)；速度阈值 0.15 m/s |
| 地图风险 | HD Map 栅格化 | 停止线/斑马线/车道线 0.1；不可行驶区域 0.4 |
| 未知区域 | 无可靠观测的区域 | 0.05 地板 |

融合（与论文一致，逐像素取最大）：

    fused_risk = max(static_risk, dynamic_risk, map_risk, unknown_risk)

## 7. 快速开始

### 7.1 合成数据一键跑通（零下载，先跑这个）

    python quickstart.py

### 7.2 阶段1：栅格上下文 → 风险图（标签自检）

    python tools/make_synthetic_data.py --no-images --per-scene 9
    python train.py --name phase1_mini --train.epochs 2 --train.batch_size 2
    python evaluate.py --risk-source gt
    python evaluate.py --risk-source checkpoint --checkpoint checkpoints/best_phase1_mini.pt
    python tools/visualize_risk_map.py --scene syn_car_brake --checkpoint checkpoints/best_phase1_mini.pt

### 7.3 阶段2：三目相机 → LSS BEV → 风险图

    python tools/make_synthetic_data.py --per-scene 17          # 默认渲染相机图像
    python train.py --model.phase 2 --name phase2 --train.epochs 10 --train.batch_size 1
    # 默认真 LSS（软深度 lift-splat）；对比旧 IPM：--model.bev_source ipm

### 7.4 阶段2 + 语义分割头（识别车辆 / 行人 / 两轮）

    python train.py --model.phase 2 --model.sem_classes 3 --train.sem_weight 1.0 --train.epochs 14 --name sem
    # 输出 checkpoints/best_sem.pt（风险 3 通道 + 语义 N 通道联合训练）

- 语义 GT 由 annotations 的 boxes/cats 直接栅格化（rasterize_sem），无需额外标注；
- 损失 = 风险 BCE（加权 1.0/1.5/1.0）+ sem_weight × 语义 BCE；训练前扫描训练集算逐类 pos_weight = clip((1-p)/max(p,1e-4), 1, 50)，缓解样本不均衡；评估输出逐类语义 IoU 与 mIoU（阈 0.5）。

### 7.5 网页可视化

    python web_app.py --port 8899 --checkpoint checkpoints/best_webdemo.pt
    # 端口被占用时换一个（如 --port 8901）；浏览器打开 http://127.0.0.1:<port>

### 7.6 真实 nuScenes-mini（可选）

    pip install nuscenes-devkit
    python tools/build_pseudo_labels.py --nuscenes-mini D:/data/nuscenes-mini
    python train.py --train.epochs 10 --name nuscenes
    python evaluate.py --risk-source checkpoint --checkpoint checkpoints/best_nuscenes.pt

## 8. 方法详解

### 8.1 阶段1：栅格上下文 → 风险图

输入 5 通道 context [静态占用 / 动态掩码(含扫掠) / 速度归一化 / 车道线 / 可行驶区]，输出 3 通道 logits（静态/动态/地图风险），损失 = 按通道加权 BCEWithLogits（1.0 / 1.5 / 1.0），融合 = 3 通道逐点 max。意义：确认伪标签生成正确（动态风险是否沿运动方向扩散）、模型能否学到类别权重与外推规则——预期验证集融合 MAE 很低（<0.05）。

### 8.2 阶段2：三目相机 → LSS BEV → 风险图

    camera images (3 × 256×448)
        ↓ MobileNetV3-Small（stride 32）
        ↓ 1×1 conv → 64 通道
        ↓ LSS lift-splat：1×1 conv 输出 D=41 档软深度，特征×深度概率抬升
        ↓ 预计算 scatter 表铺洒进 BEV 格（标定射线 × 深度 bin）
        ↓ 可见点计数平均（count clamp ≥ 1）
        ↓ 小型 U-Net 解码（64 → 64/128/128）
        → 3 通道风险 logits（1,3,100,100）

- 深度离散 41 档：linspace(4, 45, 41)，约 1m/档；
- lift-splat 用标定一次性预计算（valid 索引 / cell 索引 / 每格计数），训练时零额外开销；
- 旧地面平面 IPM 作为可选项保留：--model.bev_source ipm。

### 8.3 阶段2.5：BEV 语义分割头（并联多任务）

    camera images --LSS--> BEV 特征 --> [ 风险 U-Net  → 3 通道风险 logits ]
                                       [ 语义头(2 层)→ N 通道语义 logits ]

语义头与风险头共享 lift-splat 的 BEV 特征（+约 74K 参数），在（车/人/两轮）BEV 掩码上做逐像素 BCE，另算逐类 IoU 指标。由 --model.sem_classes 3 开启（默认 0 = 关闭，不影响旧权重）。

### 8.4 阶段3：风险感知采样轨迹规划

候选 = 速度 {1.5, 3, 4.5, 6} m/s × 曲率 {-0.3 … 0.3} 的圆弧族，足迹栅格化逐时步打分：

    trajectory_cost = 1.0·[碰撞] + 2.0·risk_cost + 0.5·smoothness_cost
                    + 0.6·lane_deviation − 1.0·progress

几何基线 = 上式去掉 risk 项。同一批场景对比碰撞次数、轨迹风险代价、前进距离。动态风险外推 1s，使风险图比碰撞占用“更早”出现信号——风险版应提前偏移/减速避让。

## 9. 训练配置

全部超参数集中在 config.py，命令行用 --section.key value 覆盖，例如 --model.phase 2 --model.sem_classes 3 --train.epochs 14 --grid.cell_size 0.94。

| 组 | 关键项 | 默认 |
| --- | --- | --- |
| Grid | half_range=30, cell=0.6, size=100 | 世界 60m×60m → 100×100 格 |
| Data | img_size=(256,448), cameras=前/左前/右前, imagenet mean/std | 3 目 |
| Model | phase, backbone=mobilenet_v3_small, bev_feat_channels=64, bev_source=lss, depth 4~45/41 档, head_hidden=(64,128,128), out_channels=3, sem_classes=0 | 阶段2 LSS |
| Train | epochs=20, batch_size=2, lr=1e-3, loss_weights=(1.0,1.5,1.0), sem_weight=1.0, seed=20261203 | — |

训练主循环：AdamW(lr=1e-3) + CosineAnnealingLR + 混合精度 GradScaler；阶段2 通过 model.has_sem 自动切换 forward_sem（同时输出风险 + 语义 logits）。

## 10. 评估与结果（本机已跑记录）

### 10.1 风险图指标（阶段2，8-epoch，checkpoints/best_webdemo.pt）

| 项 | 值 |
| --- | --- |
| 训练 loss | 0.6539（epoch 8） |
| 验证融合 MAE | 0.0760 |
| Acc@0.3 | 0.926 |

### 10.2 规划对比（outputs/eval/metrics_checkpoint.json，120 样本）

| 指标 | 几何基线 | 风险感知 | 变化 |
| --- | --- | --- | --- |
| 轨迹 GT 风险代价 | 0.1630 | 0.0629 | **−61%** |
| 前进距离 | 19.34 m | 12.97 m | 更保守（提前避让） |
| 碰撞次数 | 5 | 5 | 不恶化 |

GT 风险源（outputs/eval/metrics_gt.json，108 样本）：风险代价 0.0828 → 0.0634，前进 22.8 → 20.1 m。

结论：风险感知规划显著降低了所选轨迹的风险代价（提前偏移/减速），代价是前进距离变小、碰撞次数不恶化——这正是“风险占用图改善规划”的定性证据。

## 11. 网页可视化（web_app.py）

零第三方 web 依赖（标准库 http.server + PIL + torch），前端 web/index.html。

    python web_app.py --port 8899 --checkpoint checkpoints/best_webdemo.pt

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| --port | 8899 | 端口；被占用时换端口（如 8901） |
| --checkpoint | checkpoints/best_webdemo.pt | 阶段2 checkpoint（新旧格式兼容，含语义头自动启用语义面板） |

页面三栏：

- **左栏**：数据集样本（9 个合成场景 + 帧滑块 + 逐帧播放），或本地上传图片/视频（视频约 130ms 抽一帧送后端，近似实时）；
- **中栏**：LSS 处理后的鸟瞰 BEV 平均深度图（近蓝远红，黑格 = 无相机投影点）；
- **右栏**：融合风险预测图（白=安全、黑=危险，2%~98% 分位拉伸），附 GT 缩略图与预测均值/峰值/深度覆盖/耗时；加载带语义头的 checkpoint 时追加：语义概率图（红=车辆、绿=行人、黄=两轮）+ GT 缩略图 + 逐类 IoU；以及语义贴图渲染图（预测版与 GT 版，§12）。

接口：GET /api/scenes；POST /api/process {"scene","tok"}；POST /api/upload {"image": b64 JPEG}（上传帧按第一个合成场景的 CAM_FRONT 标定近似演示）。性能（CPU）：数据集样本约 380ms/帧（首帧含模型加载），上传帧约 75ms。

## 12. 语义贴图渲染（语义识别 → 实例 → 贴图）

- **素材**：docs/bev_textures/ 8 张 AI 俯视贴图：01 沥青底 + 02 轿车 / 03 公交 / 04 卡车 / 05 挂车 / 06 行人 / 07 自行车 / 08 摩托（透明底 2048²）；
- **实例化**（web_app.py _instances_from_sem）：语义概率 > 0.5 → 4-邻接连通域（min_px=4）→ 质心经 grid_to_ego 转世界坐标 → 协方差主轴（eigh）估计朝向，车头取远离自车的一端（启发式）→ 沿/垂直主轴投影范围 × 0.6 m/格 得到长宽（min 0.8 / 0.5 m）；
- **绘制**（render_tex_bev）：沥青底 + 10m 网格线 + 贴图按长宽等比缩放（像素 = 米/0.6）→ 旋转 deg(yaw) − 90（PIL 逆时针为正；已用彩块验证 yaw=0 车头朝右）→ 粘贴到实例中心，速度箭头（青色，来自 vel_ego）、自车蓝圈+箭头；
- **朝向修正**：_TEX_HEAD_FIX 内置素材级微调（如 bus 素材车头朝左旋转 −90°），素材可人工复核替换；
- 预测版由语义分割输出驱动；GT 版直接由 annotations 渲染、独立于模型；
- 演示图（GT，127 实例密集交叉口）：docs/demo/_tex_demo_dense.png；
- 一键生成“原图/LSS/风险/渲染”四件套：python ppt_assets/pick_scene.py（从已启动的 web 服务取帧）。

## 13. 评估/可视化脚本速查

    python evaluate.py --risk-source checkpoint --checkpoint checkpoints/best_webdemo.pt
    python evaluate.py --risk-source gt
    python tools/window_viewer.py --checkpoint checkpoints/best_webdemo.pt --phase 2   # 交互窗口
    python tools/window_viewer.py --export-dir outputs/window --max-samples 5         # 批量导出

## 14. 演示交付物（ppt_assets/）

| 文件 | 说明 |
| --- | --- |
| RiskOcc4D-Lite_演示.pptx | 9 页深色演示 PPT（管线/技术栈/5 段核心代码+输出图/内嵌视频/评估表/参考文件） |
| demo_riskocc.mp4 | best_webdemo.pt 对 syn_car_fast_ahead 17 帧逐帧推理合成的 5 联屏动画（5fps h264） |
| build_ppt.py / gen_assets.py | PPT 与视频素材生成脚本（改场景/文案后重跑即可） |
| full_input / full_bev_depth / full_pred / full_gt / full_sem_tex_gt.png | 单帧四件套（原图/LSS/风险/GT/贴图） |
| pick2/ | “换一组”出图示例（syn_ped_lane 最佳帧，含 combo 五联屏） |
| frames/ | 视频逐帧（f_000..f_015） |
| pick_scene.py | 从运行中的 web 服务抓取指定场景风险最高帧的四件套脚本 |

## 15. 已知限制

- 伪标签是启发式生成（类别权重/膨胀半径）而非人工标注，数值不可与论文直接比较；
- 样本量小（9 合成场景或 mini 10 场景），结论只有定性意义；
- 阶段2 LSS 深度仅 41 档离散（4~45m），近/远物体仍有深度量化误差；IPM 模式依赖道路平面假设；
- 规划器偏简化（无换道语义、无速度规划优化），碰撞用目标按自身速度外推的时变占用近似；
- 合成数据与 nuScenes 存在域差；
- 语义分割头权重（best_sem.pt）在他机训练（命令见 §7.4），回传至 checkpoints/ 后网页即可显示预测语义图与预测贴图。

## 16. 致谢与参考

- RiskOcc4D, arXiv:2503.17948
- nuScenes, CVPR 2020（Caesar et al.）
- 本仓库为研究/教学用途，伪标签与官方标注无涉。

