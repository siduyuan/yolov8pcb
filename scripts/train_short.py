# -*- coding: utf-8 -*-
"""关闭 mosaic 的短轮数对照训练（从预训练权重训练 40 轮）。

作者：思渡鸢（孙德勇，2023203754）
本实验用于与 100 轮主实验比较训练增强和轮数的影响。关闭 mosaic 与
Random Erasing，保留缩放、平移、翻转和亮度增强；其余设置尽量与主实验一致。

注意：脚本中保留了早期尝试传入的 lr0=0.0005，但 optimizer=auto 时
Ultralytics 8.4.193 会忽略该值并自动取 AdamW lr0=0.001。因此实际生效的
是“关闭 mosaic/erasing、训练 40 轮”，不是降低学习率；最终数据以
runs/pcb_v8s_nomosaic/args.yaml 和 results.csv 为准。

用法（项目根目录）：python scripts/train_short.py（CPU 约 7 小时）
产出：runs/pcb_v8s_nomosaic/（权重、曲线 results.png 等）
"""
import os
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "data.yaml"
BASE_WEIGHTS = ROOT / "yolov8s.pt"
PROJECT = ROOT / "runs"
NAME = "pcb_v8s_nomosaic"  # 独立目录，不覆盖 100 轮实验

EPOCHS = 40


def main():
    n_cpu = os.cpu_count() or 4
    n_threads = max(2, n_cpu - 2)
    torch.set_num_threads(n_threads)
    os.environ["OMP_NUM_THREADS"] = str(n_threads)

    print(f"[train_short] 从头训练 YOLOv8s，epochs={EPOCHS}，mosaic=0（关闭）", flush=True)

    model = YOLO(str(BASE_WEIGHTS))
    model.train(
        data=str(DATA),
        epochs=EPOCHS,
        imgsz=640,
        batch=8,
        device="cpu",
        project=str(PROJECT),
        name=NAME,
        exist_ok=True,
        workers=0,
        cache="ram",
        plots=True,
        lr0=0.0005,       # 历史参数：optimizer=auto 时会忽略此值，实际 lr0=0.001（见文件头说明）
        # ---------- 关闭 mosaic，仅保留单图增强 ----------
        mosaic=0.0,       # 关闭四图拼接，仅保留单图增强
        scale=0.5,        # 随机缩放，制造更多小尺度目标
        translate=0.1,
        fliplr=0.5,
        degrees=0.0,      # PCB 版面方向固定，不做旋转
        shear=0.0,
        perspective=0.0,
        hsv_h=0.0,        # 数据集为灰度图，色调/饱和度无意义
        hsv_s=0.0,
        hsv_v=0.3,        # 只保留亮度扰动
        erasing=0.0,      # 关闭 Random Erasing（默认 0.4）
    )

    print(f"\n[train_short] 训练结束，best 权重: {PROJECT / NAME / 'weights' / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
