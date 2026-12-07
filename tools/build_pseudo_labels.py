"""从 nuScenes-mini 原始标注生成 RiskOcc4D-Lite 伪标签。

前置：pip install nuscenes-devkit，并已下载 nuScenes-mini（含 v1.0-mini 与 maps）。
用法：
  python tools/build_pseudo_labels.py --nuscenes-mini D:/data/nuscenes-mini
  python tools/build_pseudo_labels.py --nuscenes-mini D:/data/nuscenes-mini          --scenes scene-0061 scene-0103        # 指定场景
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import os
from typing import List

import numpy as np

from config import default_config
from datasets.rasterizer import GridGeometry
from datasets.nuscenes_lite import (annotation_from_sample, build_risk_sample,
                                    map_data_from_nuscenes, save_sample, save_splits)


def main():
    ap = argparse.ArgumentParser(description="nuScenes-mini -> 风险伪标签")
    ap.add_argument("--nuscenes-mini", required=True, help="nuScenes-mini 根目录（含 v1.0-mini）")
    ap.add_argument("--data-root", default=None, help="输出 data 根（默认 config.data_root）")
    ap.add_argument("--scenes", nargs="*", help="场景名列表；缺省=全部 10 个")
    ap.add_argument("--keyframe-stride", type=int, default=None, help="覆盖 config 的 stride")
    ap.add_argument("--version", default="v1.0-mini")
    args = ap.parse_args()

    try:
        from nuscenes import NuScenes
    except ImportError:
        raise SystemExit("未安装 nuscenes-devkit：pip install nuscenes-devkit")

    cfg = default_config()
    data_root = args.data_root or cfg.data.data_root
    anno_dir = os.path.join(data_root, "annotations")
    risk_dir = os.path.join(data_root, "risk_maps")
    os.makedirs(anno_dir, exist_ok=True)
    os.makedirs(risk_dir, exist_ok=True)

    nusc = NuScenes(version=args.version, dataroot=args.nuscenes_mini, verbose=False)
    grid = GridGeometry(cfg.grid.half_range, cfg.grid.cell_size)

    wanted = set(args.scenes or [])
    chosen = [s for s in nusc.scene if not wanted or s["name"] in wanted]
    if args.scenes:
        missing = wanted - {s["name"] for s in chosen}
        if missing:
            print(f"WARN 找不到场景: {sorted(missing)}；可用: {[s['name'] for s in nusc.scene]}")

    stride = args.keyframe_stride or cfg.data.keyframe_stride
    n = 0
    for scene in chosen:
        map_data = map_data_from_nuscenes(nusc, scene, grid)
        tok = scene["first_sample_token"]
        count = 0
        while tok and count < cfg.data.max_keyframes_per_scene:
            ann = annotation_from_sample(nusc, tok, cfg.data.cameras)
            if ann is None:
                tok = nusc.get("sample", tok)["next"]
                continue
            risk = build_risk_sample(ann, grid, cfg.label, map_data)
            save_sample(ann, risk, anno_dir, risk_dir)
            n += 1
            count += 1
            for _ in range(stride):
                s = nusc.get("sample", tok)
                tok = s["next"]
                if not tok:
                    break
        print(f"[labels] {scene['name']:12s} {count:3d} 帧")
    train = [s["token"] for s in chosen[:8]]
    val = [s["token"] for s in chosen[8:]] or [chosen[-1]["token"]]
    train = [s for s in train if os.path.isdir(os.path.join(risk_dir, s))]
    val = [s for s in val if os.path.isdir(os.path.join(risk_dir, s))]
    save_splits(data_root, train, val)
    print(f"完成：{len(chosen)} 场景 / {n} 样本 -> {data_root}")


if __name__ == "__main__":
    main()
