# -*- coding: utf-8 -*-
"""生成终稿报告使用的数据图表（训练/分辨率/架构等）。

作者：孙德勇（2023203754）
用法：python tools/report_builder/make_charts.py（需要 matplotlib、numpy）
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "assets"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10
TEAL = "#159d97"; TEAL_L = "#72cfc5"; NAVY = "#1f4f78"; BLUE = "#5b9bd5"; AMBER = "#e69a2d"; RED = "#d95c5c"; GREY = "#758694"


def save(fig, name):
    fig.savefig(OUT / name, dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---------------- figure: resolution accuracy / latency ----------------
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"width_ratios": [1.38, 1]})
ax = axes[0]
sizes = [640, 768, 960]
val = [0.6911, 0.7942, 0.7960]
test = [0.6976, 0.8013, 0.8045]
x = np.arange(3); w = 0.34
b1 = ax.bar(x - w / 2, val, w, label="验证集（300 张）", color=TEAL_L, edgecolor="white", linewidth=.8)
b2 = ax.bar(x + w / 2, test, w, label="测试集（150 张）", color=TEAL, edgecolor="white", linewidth=.8)
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .012, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=8.5, color="#27404a")
ax.set_xticks(x); ax.set_xticklabels([f"imgsz = {s}" for s in sizes])
ax.set_ylim(0.55, 0.90); ax.set_ylabel("mAP50-95")
ax.set_title("严格定位精度随推理输入分辨率的变化", fontsize=12, pad=12, fontweight="bold", color="#153e4b")
ax.legend(frameon=False, fontsize=8.8, loc="upper left")
ax.grid(axis="y", linestyle="--", alpha=.28); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax = axes[1]
lat = [139.1, 197.2, 300.9]
bars = ax.bar([f"{s}" for s in sizes], lat, width=.52, color=["#91a8b5", AMBER, "#b7c4ce"], edgecolor="white", linewidth=.8)
for b, s in zip(bars, sizes):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 7, f"{b.get_height():.1f} ms", ha="center", fontsize=8.8, color="#4a3b25")
ax.set_ylim(0, 360); ax.set_ylabel("CPU 单张推理耗时 / ms"); ax.set_xlabel("推理输入尺寸 imgsz")
ax.set_title("同一权重在 CPU 上的推理耗时", fontsize=12, pad=12, fontweight="bold", color="#153e4b")
ax.grid(axis="y", linestyle="--", alpha=.28); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.text(0.5, -0.035, "注：普通推理，不启用 TTA；权重固定为 100 轮最佳权重；置信度 0.001 用于计算 AP/P/R，实测耗时来自验证过程。", ha="center", fontsize=8.2, color="#5d6f77")
fig.tight_layout()
save(fig, "fig_resolution_comparison.png")


# ---------------- figure: per-class AP50-95 before/after ----------------
classes = ["开路 open", "短路 short", "鼠咬 mousebite", "毛刺 spur", "铜箔 copper", "针孔 pin-hole"]
a640 = [0.6508, 0.6570, 0.6768, 0.6541, 0.7968, 0.7503]
a768 = [0.7518, 0.7217, 0.7836, 0.7704, 0.8936, 0.8867]
fig, ax = plt.subplots(figsize=(10.2, 4.0))
y = np.arange(len(classes))[::-1]; h = .34
ax.barh(y + h / 2, a640, height=h, label="imgsz = 640", color="#a9bec6")
ax.barh(y - h / 2, a768, height=h, label="imgsz = 768", color=TEAL)
for yi, v in zip(y + h / 2, a640):
    ax.text(v + .008, yi, f"{v:.4f}", va="center", fontsize=8.2, color="#5c737d")
for yi, v in zip(y - h / 2, a768):
    ax.text(v + .008, yi, f"{v:.4f}", va="center", fontsize=8.5, color="#0d6862", fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels(classes, fontsize=9.2)
ax.set_xlim(0, 1.02); ax.set_xlabel("测试集 AP50-95")
ax.set_title("提高推理分辨率后六类缺陷的严格定位精度均提升", fontsize=12.5, pad=12, fontweight="bold", color="#153e4b")
ax.legend(loc="upper right", frameon=False, fontsize=9)
ax.grid(axis="x", linestyle="--", alpha=.28); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
save(fig, "fig_class_ap_before_after.png")


# ---------------- figure: clean-template false alarm probe ----------------
fig, ax = plt.subplots(figsize=(8.7, 3.5))
groups = ["imgsz = 640\n（对照抽样）", "imgsz = 768\n（最终推理配置）"]
# conf .25 and >=.50 only; 640 at .50=14.00; 768 .50=9.67. We also tested .80 at768 only.
xs = np.arange(2); w = .34
r25 = [29.67, 23.33]; r50 = [14.00, 9.67]
b1 = ax.bar(xs - w / 2, r25, w, color=RED, label="conf ≥ 0.25（默认阈值）")
b2 = ax.bar(xs + w / 2, r50, w, color="#f2b37b", label="conf ≥ 0.50")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .6, f"{b.get_height():.2f}%", ha="center", fontsize=9.2, fontweight="bold", color="#623a2a")
ax.set_xticks(xs); ax.set_xticklabels(groups); ax.set_ylim(0, 36)
ax.set_ylabel("被画出至少一个缺陷框的模板比例 / %")
ax.set_title("无缺陷模板抽样压力测试（n = 300 / 1501）", fontsize=12.3, pad=12, fontweight="bold", color="#5b2727")
ax.legend(frameon=False, loc="upper right", fontsize=9)
ax.grid(axis="y", linestyle="--", alpha=.25); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.text(0.5, -0.06, "注：干净模板为 DeepPCB 原始 *_temp.jpg，seed=42 抽样；imgsz=768 且 conf≥0.80 时为 2.67%（8/300）。", ha="center", fontsize=8.1, color="#6c5a55")
fig.tight_layout()
save(fig, "fig_clean_template_false_alarms.png")


# ---------------- figure: system architecture flow ----------------
fig, ax = plt.subplots(figsize=(11.2, 6.15))
ax.set_xlim(0, 112); ax.set_ylim(0, 58); ax.axis("off")

def box(x, y, w, h, title, lines, fc="#eef7f7", ec="#1a948e", tc="#123f46", fs=10.0, bold=True):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.4", linewidth=1.15, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 1.9, title, ha="center", va="top", fontsize=fs, fontweight="bold" if bold else "normal", color=tc)
    for i, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 4.9 - i * 2.35, s, ha="center", va="top", fontsize=8.2, color="#314e56")

def arrow(x1, y1, x2, y2, color="#277c7a"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, linewidth=1.35, color=color, shrinkA=1, shrinkB=1))

# ---------- Lane A: offline (browser WASM) ----------
ax.text(1, 56.4, "A  离线单文件版（file://）—— 无需网络与后端，模型、ORT Web、WASM 全部内嵌，在浏览器内推理", fontsize=9.2, color="#5d4a91", fontweight="bold")
offline_steps = [
    (1.0, 42.5, 18.0, 12.2, "输入与样例", ["上传 / 拖拽 / 粘贴", "4 个内置测试样例", "单文件 ≈72.5 MB"], "#f3effb", "#8069bb", "#463379"),
    (21.6, 42.5, 19.0, 12.2, "浏览器预处理", ["Letterbox → 768²", "RGB/255、float32 NCHW", "Canvas → 张量"], "#f3effb", "#8069bb", "#463379"),
    (43.2, 42.5, 21.0, 12.2, "ONNX Runtime Web", ["内嵌 WASM 单线程 SIMD", "同一 ONNX @768", "输出 [1,10,12096]"], "#f3effb", "#8069bb", "#463379"),
    (66.8, 42.5, 19.0, 12.2, "解码与后处理", ["conf 过滤 / 逐类 NMS", "还原原图坐标", "最高 300 框"], "#f3effb", "#8069bb", "#463379"),
    (88.4, 42.5, 21.0, 12.2, "结果输出（浏览器）", ["Canvas 六类着色框+置信度", "六类计数 + 明细表", "下载 PNG / 导出 JSON"], "#f3effb", "#8069bb", "#463379"),
]
for st in offline_steps:
    box(*st)
for x1, x2 in [(19.5, 21.2), (41.0, 42.8), (64.6, 66.4), (86.2, 88.0)]:
    arrow(x1, 48.6, x2, 48.6, "#8069bb")
ax.text(57.6, 40.3, "桌面 Chrome / Edge 内 WASM 约 1.23 s/张（i5-13500H）；不占用服务器", ha="center", fontsize=8.1, color="#6a5697")

# ---------- Lane B: online (server native CPU) ----------
ax.text(1, 34.3, "B  在线版（https://ssw.sdy20h.cn/yolov8/）—— 首屏不下载模型/WASM，图像上传至 sdyserver，由原生 ONNX Runtime CPU 推理", fontsize=9.2, color="#8a5810", fontweight="bold")
online_steps = [
    (1.0, 18.3, 19.0, 12.2, "浏览器：输入", ["上传 / 拖拽 / 粘贴", "≤650 KB直传；大图无损分片", "页面 ≈378 KB（无模型）"], "#fff8ee", "#c28a31", "#6c4707"),
    (22.2, 18.3, 20.2, 12.2, "Nginx → ssw.service", ["HTTPS → 127.0.0.1:60817", "/opt/ssw/app.py", "POST /yolov8/api/detect"], "#fff8ee", "#c28a31", "#6c4707"),
    (44.6, 18.3, 24.2, 12.2, "yolov8_api.py · 服务端", ["PIL Letterbox 768、RGB/255", "原生 ONNX Runtime 1.23.2 CPU", "6 线程 · 常驻 RSS ≈270–360 MB"], "#fff8ee", "#c28a31", "#6c4707"),
    (71.0, 18.3, 17.6, 12.2, "解码 → JSON 返回", ["[1,10,12096] 解码", "conf 过滤 / 逐类 NMS", "坐标还原 + 耗时统计"], "#fff8ee", "#c28a31", "#6c4707"),
    (90.8, 18.3, 18.6, 12.2, "浏览器：绘制/导出", ["Canvas 六类框+置信度", "六类统计 + 明细表", "下载 PNG / 导出 JSON"], "#fff8ee", "#c28a31", "#6c4707"),
]
for st in online_steps:
    box(*st)
for x1, x2 in [(20.2, 22.0), (42.4, 44.4), (68.8, 70.8), (88.6, 90.6)]:
    arrow(x1, 24.4, x2, 24.4, "#c28a31")
ax.text(56.0, 14.9, "实测：首屏 0.48–0.58 s（旧浏览器版 8.87 s，约 18×）；单张端到端 0.57–0.67 s，服务端纯处理 0.44–0.49 s。",
        ha="center", fontsize=8.5, color="#8a5810", fontweight="bold")
ax.text(56.0, 12.8, "服务端仅加载同一 ONNX；原图分片重组后推理，不缩放/不重编码；内存处理、不落盘；推理调用串行化。", ha="center", fontsize=8.1, color="#8a5810")

# ---------- provenance / boundary ----------
box(1, 0.8, 110.0, 9.0, "模型来源与边界", ["YOLOv8s 100 轮最佳权重（epoch 79）→ ONNX opset 12 / 42.7 MB / 固定输入 768×768；未重新训练、未量化；离线与在线使用同一模型。",
    "教学演示原型：结果仅供辅助检视，不作为质量放行依据；模型在无缺陷模板上存在误报。"], fc="#f5f8f9", ec="#9bb0b8", tc="#39515b", fs=9.0)
fig.tight_layout(pad=.6)
save(fig, "fig_system_architecture.png")
