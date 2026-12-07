"""RiskOcc4D-Lite 全局配置。所有超参数集中于此，命令行 --key value 可覆盖常用项。

设计目标（对应论文 RiskOcc4D 的轻量验证版）：
  * 数据集     nuScenes-mini（10 场景）或内置合成数据（无需下载、可离线跑通全流程）
  * 传感器     仅前视/左前/右前三目相机（阶段2才用到，阶段1只用栅格上下文）
  * 时间      单帧输入；动态风险用目标速度外推 1 秒形成扫掠区域
  * BEV       前后左右各 30 m，分辨率 0.6 m → 100x100 网格
  * 模型      阶段1：小型 U-Net（栅格上下文 -> 风险图）
              阶段2：MobileNetV3-Small（3目图像 -> LSS lift-splat BEV 特征 -> CNN 解码 -> 风险图）
  * 规划器    采样轨迹 + 风险代价（collision + 2.0*risk + 0.5*smooth + 几何项）
"""
import os
from dataclasses import dataclass, field
from typing import Tuple, Optional, List, Dict

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class GridCfg:
    half_range: float = 30.0      # 前后左右各多少米
    cell_size: float = 0.6        # 米/像素

    @property
    def size(self) -> int:
        return int(round(2.0 * self.half_range / self.cell_size))


@dataclass
class LabelCfg:
    # 静态风险：按类别给权重（论文思想一致的自定义伪标签，非官方 RiskOcc4D 标注）
    # 类别编码: 0=car 1=bus 2=truck 3=trailer 4=pedestrian 5=bicycle 6=motorcycle
    category_risk: Dict[int, float] = field(default_factory=lambda: {
        0: 0.60, 1: 0.65, 2: 0.65, 3: 0.65, 4: 0.80, 5: 0.80, 6: 0.80})
    dynamic_extend_s: float = 1.0          # 动态风险沿速度方向外推的秒数
    dynamic_dilate_m: float = 0.5          # 基础膨胀半径（米）
    dynamic_dilate_per_speed: float = 0.15 # 额外膨胀 = speed * 该值（米）
    moving_speed_thresh: float = 0.15      # 高于该速度视为动态目标（m/s）
    unknown_risk: float = 0.05             # 未知区域风险地板
    non_drivable_risk: float = 0.4         # 不可行驶区域风险
    map_element_risk: float = 0.1          # 停止线/斑马线/车道线风险


@dataclass
class DataCfg:
    data_root: str = field(default_factory=lambda: os.path.join(PROJECT_ROOT, "data"))
    nuscenes_mini_dir: str = ""            # nuScenes-mini 根目录（含 v1.0-mini 与 maps），真实数据路径必填
    nuscenes_version: str = "v1.0-mini"
    cameras: Tuple[str, ...] = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
    keyframe_stride: int = 2               # 每个场景每隔 N 个关键帧取 1 帧
    max_keyframes_per_scene: int = 80
    img_size: Tuple[int, int] = (256, 448) # (H, W)，须为 16 的倍数
    img_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    img_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class ModelCfg:
    phase: int = 1                         # 1=栅格上下文->风险图; 2=三目相机->BEV->风险图
    backbone: str = "mobilenet_v3_small"   # 或 resnet18
    backbone_pretrained: bool = False
    context_channels: int = 5              # 阶段1输入：静态占用/动态掩码/速度/车道线/可行驶区
    bev_feat_channels: int = 64            # LSS/IPM 采样后 BEV 特征通道数
    bev_source: str = "lss"                # 阶段2 BEV 构建方式: lss=真LSS(软深度 lift-splat, 默认) / ipm=旧地面平面IPM(兼容旧checkpoint)
    depth_start: float = 4.0               # LSS 深度 bin 范围（米）
    depth_end: float = 45.0
    depth_bins: int = 41                   # 深度离散档数
    head_hidden: Tuple[int, ...] = (64, 128, 128)
    out_channels: int = 3                  # 输出：静态风险/动态风险/地图风险（融合=max）
    sem_classes: int = 0                   # 语义分割头类别数 0=关；3=车辆/行人/两轮


@dataclass
class TrainCfg:
    epochs: int = 20
    batch_size: int = 2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    loss_weights: Tuple[float, float, float] = (1.0, 1.5, 1.0)  # 静/动/图
    sem_weight: float = 1.0                # 语义分割损失权重（sem_classes>0 时生效）
    seed: int = 20261203
    device: str = ""                       # 空=自动选择 cuda/cpu
    amp: bool = True
    num_workers: int = 0
    eval_every: int = 1
    checkpoint_dir: str = field(default_factory=lambda: os.path.join(PROJECT_ROOT, "checkpoints"))
    log_every: int = 20


@dataclass
class PlannerCfg:
    horizon_s: float = 4.0
    dt_s: float = 0.25                     # 代价采样步长（足迹栅格化间隔）
    speeds: Tuple[float, ...] = (1.5, 3.0, 4.5, 6.0)
    curvatures: Tuple[float, ...] = (-0.30, -0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20, 0.30)
    ego_width: float = 1.9
    ego_length: float = 4.5
    footprint_margin: float = 0.3
    collision_penalty: float = 1e4
    risk_weight: float = 2.0               # 用户指定的风险代价权重
    smoothness_weight: float = 0.5
    lane_weight: float = 0.6               # 沿车道中心衡量（几何基线也用它）
    progress_weight: float = 1.0           # 前进距离奖励，防止"停在原地=零风险"
    max_candidates: Optional[int] = None


@dataclass
class EvalCfg:
    n_samples_per_scene: int = 12
    acc_threshold: float = 0.3
    high_risk_threshold: float = 0.5
    future_check_extend_s: float = 1.5     # 碰撞检验：占用沿速度外推的秒数
    out_dir: str = field(default_factory=lambda: os.path.join(PROJECT_ROOT, "outputs", "eval"))
    save_figures: bool = True
    n_figures: int = 8


@dataclass
class Config:
    grid: GridCfg = field(default_factory=GridCfg)
    label: LabelCfg = field(default_factory=LabelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    planner: PlannerCfg = field(default_factory=PlannerCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)


def default_config() -> Config:
    return Config()


def config_to_dict(cfg: Config) -> Dict:
    d = {}
    for name in ("grid", "label", "data", "model", "train", "planner", "eval"):
        d[name] = dict(vars(getattr(cfg, name)))
    return {"_riskocc_lite_config_v1": True, **d}


def config_from_dict(d: Dict) -> Config:
    cfg = Config()
    for name in ("grid", "label", "data", "model", "train", "planner", "eval"):
        if name in d:
            for k, v in d[name].items():
                setattr(getattr(cfg, name), k, v)
    return cfg


def _parse_cli(cfg: Config, argv: Optional[List[str]] = None) -> Config:
    """支持形如 --grid.cell_size 0.5 --train.epochs 5 的覆盖写法。"""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    kept = []
    j = 0
    while j < len(argv):
        a = argv[j]
        if a == "--profile":
            if j + 1 < len(argv):
                apply_profile(cfg, argv[j + 1])
                j += 2
                continue
            j += 1
            continue
        if a.startswith("--profile="):
            apply_profile(cfg, a[len("--profile="):])
            j += 1
            continue
        kept.append(a)
        j += 1
    argv = kept
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--") and "=" in a:
            key, val = a[2:].split("=", 1)
            _assign(cfg, key, val)
            i += 1
        elif a.startswith("--") and i + 1 < len(argv):
            _assign(cfg, a[2:], argv[i + 1])
            i += 2
        else:
            i += 1
    return cfg


def _assign(cfg: Config, key: str, val: str):
    parts = key.split(".")
    obj = cfg
    for p in parts[:-1]:
        obj = getattr(obj, p, None)
        if obj is None:
            return
    cur = getattr(obj, parts[-1], None)
    if isinstance(cur, bool):
        setattr(obj, parts[-1], val.lower() in ("1", "true", "yes", "on"))
    elif isinstance(cur, int):
        setattr(obj, parts[-1], int(float(val)))
    elif isinstance(cur, float):
        setattr(obj, parts[-1], float(val))
    elif isinstance(cur, (tuple, list)):
        setattr(obj, parts[-1], tuple(float(x) for x in val.replace(" ", "").split(",")))
    else:
        setattr(obj, parts[-1], val)


PROFILES: Dict[str, Dict] = {
    # 贴近论文：6 相机关键帧；图像缩小以适配 4070(12GB) 的多帧训练
    "paper": {
        "data": {"cameras": ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                             "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"),
                 "img_size": (192, 336)},
        "train": {"batch_size": 2, "epochs": 20, "num_workers": 4},
    },
    # 阶段1（栅格上下文 -> 风险图）在 GPU 上的较快配置
    "gpu": {
        "train": {"batch_size": 8, "epochs": 30, "num_workers": 4},
    },
}


def apply_profile(cfg: Config, name: str) -> Config:
    """应用命名预设（--profile paper / gpu）；之后命令行 --section.key 仍可逐项覆盖。"""
    prof = PROFILES.get(name)
    if prof:
        for sec, kv in prof.items():
            for k, v in kv.items():
                setattr(getattr(cfg, sec), k, v)
    return cfg


def load_config(argv: Optional[List[str]] = None) -> Config:
    return _parse_cli(default_config(), argv)
