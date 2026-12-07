"""一键跑通：合成数据 -> 阶段1(2 epoch) -> 评估(gt + checkpoint) -> 可视化。

用法：python quickstart.py
可调参数：--per-scene 9 --epochs 2 --batch-size 2 [--with-images] [--skip-*]
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(step, cmd):
    print(f"\n==> [{step}] " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"步骤失败：{step}")


def main():
    ap = argparse.ArgumentParser(description="RiskOcc4D-Lite 快速开始")
    ap.add_argument("--per-scene", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--with-images", action="store_true",
                    help="渲染相机图像（阶段2用；阶段1不需要）")
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-viz", action="store_true")
    args = ap.parse_args()
    py = sys.executable

    if not args.skip_gen:
        cmd = [py, "tools/make_synthetic_data.py", "--per-scene", str(args.per_scene)]
        if not args.with_images:
            cmd.append("--no-images")
        run("生成合成数据", cmd)
    if not args.skip_train:
        run("阶段1训练", [py, "train.py", "--name", "phase1_mini",
                          "--train.epochs", str(args.epochs),
                          "--train.batch_size", str(args.batch_size)])
    if not args.skip_eval:
        run("评估(真值风险图 oracle)", [py, "evaluate.py", "--risk-source", "gt"])
        ck = os.path.join(ROOT, "checkpoints", "best_phase1_mini.pt")
        run("评估(模型预测风险图)", [py, "evaluate.py", "--risk-source", "checkpoint",
                                   "--checkpoint", ck])
    if not args.skip_viz:
        ck = os.path.join(ROOT, "checkpoints", "best_phase1_mini.pt")
        run("可视化风险图", [py, "tools/visualize_risk_map.py", "--scene", "syn_car_brake",
                            "--checkpoint", ck])
        run("可视化 box->BEV", [py, "tools/project_boxes_to_bev.py",
                                "--scene", "syn_car_brake"])
    print("\n全部完成 ✓  结果见 checkpoints/ 与 outputs/")


if __name__ == "__main__":
    main()
