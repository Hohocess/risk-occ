"""一键生成合成数据（零 nuScenes 依赖）。
等价于 python -m datasets.synthetic。示例：
  python tools/make_synthetic_data.py --out data --per-scene 17 --no-images
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from datasets.synthetic import SCENE_TEMPLATES, generate_all


def main():
    ap = argparse.ArgumentParser(description="生成合成数据（与 nuScenes 同格式）")
    ap.add_argument("--out", default=None, help="data 根目录（默认 config.data_root）")
    ap.add_argument("--scenes", default=None, nargs="*", help="场景名；缺省=全部模板")
    ap.add_argument("--per-scene", type=int, default=17)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-images", action="store_true", help="跳过相机渲染（阶段1够用）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    names = [t["name"] for t in SCENE_TEMPLATES]
    print("场景模板：")
    for t in SCENE_TEMPLATES:
        print(f"  {t['name']:16s} [{t['trend']:6s}] {t['desc']}")
    if args.scenes:
        bad = [s for s in args.scenes if s not in names]
        if bad:
            ap.error(f"未知场景名 {bad}，可用: {names}")
    generate_all(args.out, args.scenes, per_scene=args.per_scene, dt=args.dt,
                 seed=args.seed, with_images=not args.no_images,
                 overwrite=args.overwrite)


if __name__ == "__main__":
    main()
