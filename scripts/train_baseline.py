# -*- coding: utf-8 -*-
"""YOLOv8s 10 轮基线训练（纯 CPU）。

作者：思渡鸢（孙德勇，2023203754）
用途：复现报告中的短训练基线，与 100 轮主实验和 40 轮增强对照比较。
用法（项目根目录）：python scripts/train_baseline.py
产出：runs/pcb_yolov8s_full/（本次整理后仅保留 args.yaml、results.csv、results.png）

说明：训练前需准备预训练权重 yolov8s.pt 于项目根目录；该权重体积较大，
不纳入 Git，可从 Ultralytics 官方发布获取。
"""
import os
import sys
import traceback
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "data.yaml"
BASE_WEIGHTS = ROOT / "yolov8s.pt"
PROJECT = ROOT / "runs"


def main():
    n_cpu = os.cpu_count() or 4
    n_threads = max(2, n_cpu - 2)
    torch.set_num_threads(n_threads)
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    print(f"[train_baseline] CPU={n_cpu}, torch线程数={n_threads}", flush=True)

    model = YOLO(str(BASE_WEIGHTS))
    model.train(
        data=str(DATA),
        epochs=10,
        imgsz=640,
        batch=8,
        device="cpu",
        project=str(PROJECT),
        name="pcb_yolov8s_full",
        workers=0,
        exist_ok=True,
        cache="ram",
        plots=True,
    )
    print("[train_baseline] 训练完成", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
