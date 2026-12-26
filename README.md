# 基于 YOLOv8 的 PCB 六类缺陷检测系统

> 课程设计（项目二：软件阶段）· 小专业课结项作业

**作者：思渡鸢（孙德勇，2023203754）**

- **在线演示：** [在线检测工作台](https://ssw.sdy20h.cn/yolov8/)（https://ssw.sdy20h.cn/yolov8/ ）
- **源码仓库：** [GitHub · siduyuan/yolov8pcb](https://github.com/siduyuan/yolov8pcb)（https://github.com/siduyuan/yolov8pcb ）

## 一、项目简介

使用 YOLOv8s 对 DeepPCB 电路板图像中的 **开路 open、短路 short、鼠咬 mousebite、毛刺 spur、杂铜 copper、针孔 pin-hole** 六类缺陷进行检测与定位。项目完成了数据转换与划分、模型迁移训练、验证/测试、推理分辨率实验，并将最佳权重导出为 ONNX，提供两种演示形态：

- **离线单文件版**：把模型、ONNX Runtime Web WASM、界面与样例全部内嵌到一个约 72.5 MB 的 HTML，双击即可在本机浏览器内推理，不联网、无需本地服务。
- **在线服务端加速版**：部署于 sdyserver 的 `/yolov8/`。服务端用原生 ONNX Runtime CPU 6 线程推理，页面不下载模型/WASM；大图按 768 KB 切片无损上传，在服务器内存重组后检测、不落盘。首屏约 0.5 s，单张端到端约 0.57–0.67 s。

### 主要结果（同一份 100 轮 best.pt，不重新训练）

| 设置 | Precision | Recall | mAP50 | mAP50-95 | F1 | CPU 推理 ms/张 |
|---|---:|---:|---:|---:|---:|---:|
| 验证集 @640 | 0.9817 | 0.9557 | 0.9851 | 0.6911 | 0.9685 | 139.1 |
| 验证集 @768 | 0.9796 | 0.9774 | 0.9868 | 0.7942 | 0.9785 | 197.2 |
| **测试集 @640（基线）** | 0.9750 | 0.9640 | 0.9816 | 0.6976 | 0.9695 | 138.4 |
| **测试集 @768（最终）** | 0.9751 | 0.9779 | **0.9912** | **0.8013** | 0.9765 | 192.8 |

仅将推理输入由 640 提高到 768，测试 mAP50-95 提高 **0.1037**、mAP50 达 **0.9912**；960 的严格 mAP 仅再高 0.0032 但更慢且 F1 更低，因此终稿选用 **768**。

> **使用边界：** 数据按图像随机 7:2:1 划分，11 个源板组同时出现在训练/验证/测试，指标不能外推为“新板泛化”；训练与常规测试无干净负样本，默认 conf=0.25@768 在 300 张无缺陷模板抽样中仍有 70 张（23.33%）被画出至少一个框。本模型是**带缺陷图像的定位分类辅助工具**，不是整板合格判定器。详见终稿第 3.2、5.3 节。

## 二、最终交付物

- **结项报告终稿（17 页，最终提交）**：[终稿 DOCX](<report/基于YOLOv8的PCB六类缺陷检测系统结项报告-孙德勇-2023203754-终稿.docx>)，含数据与训练、640/768/960 结果、逐类与误差分析、无缺陷模板误报、系统架构、无损上传、压缩影响实测、真实 Edge 截图；文档内在线检测与 GitHub 均为可点击超链接，后面同时给出括号内文字网址。
- **结项报告完整版（38 页，备查）**：[完整版 DOCX](<report/基于YOLOv8的PCB六类缺陷检测系统结项报告-孙德勇-2023203754-完整版.docx>)，为前期较完整的版本，仅作过程备查，提交以终稿为准。
- **离线检测工作台**：[web/offline/PCB缺陷检测工作台-离线版.html](web/offline/PCB缺陷检测工作台-离线版.html)（约 72.5 MB，自包含，双击打开）。
- **在线检测工作台**：<https://ssw.sdy20h.cn/yolov8/>（已部署，可直接访问）。
- **演示视频用测试图**：[demo/PCB_demo_6classes.jpg](demo/PCB_demo_6classes.jpg)（640×640，六类各 1 处；实际上传原图，预览见 [demo/README.md](demo/README.md)）。
- **部署与实测说明**：[web/README.md](web/README.md)；机器可读实测：[web/e2e-test-report.json](web/e2e-test-report.json)；压缩影响原始数据：[tools/report_builder/compression-study.json](tools/report_builder/compression-study.json)。

> `report/` 目录只保留上述**完整版与终稿两份 DOCX**，不提交 PDF、PPT 或旧版报告。

## 三、项目目录

```text
PCB_Yolov8/
├── README.md                  # 项目入口（本文件）
├── LICENSE                    # GPL-3.0
├── NOTICE                     # 作者与第三方说明
├── .gitignore                 # 忽略权重/缓存/日志/旧稿/临时文件
├── demo/                      # 演示视频用测试图、真实检测结果与带框预览
│   ├── PCB_demo_6classes.jpg  # 上传这张原图（六类各1处）
│   ├── …_annotated.png        # 实际推理结果预览（仅供核对，不用于上传）
│   └── …_result.json          # 在线接口真实返回
├── scripts/                   # 数据准备与训练脚本（均标明作者）
│   ├── prepare_dataset.py     # DeepPCB → YOLO 标签并固定种子 7:2:1 划分
│   ├── train_baseline.py      # 10 轮基线（原 train.py，整理后更名）
│   ├── train_incremental.py   # 100 轮主实验：分次断点续训
│   ├── train_rest.py          # 主实验：一次续训到 100 轮
│   └── train_short.py         # 40 轮关闭 mosaic/erasing 对照（实际 lr0=0.001）
├── delivery/                  # 最简交付包
│   ├── best.pt                # 最终权重（本地保留，大文件不入 Git）
│   ├── data.yaml              # 交付集配置（相对路径）
│   ├── test.py                # 可独立运行的测试评估脚本
│   ├── README.md              # 交付包用途、运行方式与权重说明
│   └── dataset/               # 交付用测试图与标签（150 张）
├── dataset/                   # 转换后的 YOLO 数据集（train/val/test）
├── DeepPCB/                   # 公开原始数据（仓库既有）
├── runs/                      # 本地训练产物（.gitignore；仅保留必要结果）
│   ├── pcb_v8s_100/           # 主实验：args.yaml、results.csv、曲线、best.pt
│   ├── pcb_v8s_nomosaic/      # 40 轮对照：仅 args.yaml、results.csv、results.png
│   ├── pcb_yolov8s_full/      # 10 轮基线：仅 args.yaml、results.csv、results.png
│   └── eval_final/summary.txt # 640 的普通/TTA/阈值扫描历史评估记录
├── web/                       # Web 工作台
│   ├── src/                   # 模板 HTML、CSS、双模式 app.js、build_web.py
│   ├── server/yolov8_api.py   # sdyserver 原生 ONNX Runtime 服务端模块
│   ├── online/                # 在线页 index.html + 构建输入 assets/
│   ├── offline/               # 离线单 HTML（构建产物，直接分发）
│   ├── screenshots/           # 自动化与真实 Edge 截图
│   ├── build-info.json / e2e-test-report.json
│   └── README.md              # 架构、接口、无损上传、实测与部署
├── report/                    # 只保留两份 Word 文档
│   ├── …-终稿.docx             # 最终提交稿（17 页）
│   └── …-完整版.docx           # 前期完整版（38 页，供备查）
├── tools/report_builder/      # 报告构建支持（不在 report/ 内）
│   ├── assets/                # 终稿全部图表
│   ├── build_report_brief.py  # 终稿生成脚本（python-docx，仅输出 DOCX）
│   ├── make_charts.py         # 报告图表生成脚本
│   └── compression-study.json # JPEG 压缩对检测影响的实验数据
└── docs/历史材料/              # 早期草稿与PPT，仅本地保留，不入 Git
```

**仅本地保留、不提交 Git 的内容**：`delivery/best.pt`、`yolov8s.pt`、`runs/`、`web/online/assets/pcb_yolov8s_768.onnx`，以及旧版报告和早期过程文档。这样仓库只保留可读源码、必要证据和最终交付物；离线单 HTML 已内嵌全部运行所需模型与 WASM，可直接使用。

## 四、快速使用

### 1. 在线版（无需安装）

打开 <https://ssw.sdy20h.cn/yolov8/>，等待“模型已就绪 · 服务端加速”，点击内置样例或上传/拖拽/Ctrl+V 载入图片；**载入后需点击“开始检测”才会首次推理**。检测完成后可拖动 conf 与 NMS IoU 滑块自动重检，并查看六类统计与明细、下载标注 PNG、导出 JSON。在线版图像会送到 sdyserver 内存中推理，不保存、不落盘。

### 2. 离线版（无需安装）

双击 [离线单 HTML](web/offline/PCB缺陷检测工作台-离线版.html)，用现代 Chrome/Edge 打开。模型和 WASM 均在文件内部，断网也能检测；首次解码约 1 s，推理在访问者本机 CPU 上完成。

### 3. 运行交付评估脚本

```bash
pip install torch ultralytics pillow numpy
python delivery/test.py --weights delivery/best.pt
```

`delivery/test.py` 使用相对路径，可整体拷走；默认做普通评估、TTA 和置信度扫描，`--no-tta` 可跳过 TTA。最终权重 `best.pt` 因体积较大不入 Git，但保留在本地交付目录。

### 4. 复现数据处理与训练（纯 CPU，较耗时）

```bash
# 需 pip install torch ultralytics pillow numpy；预训练权重放到项目根目录 yolov8s.pt
python scripts/prepare_dataset.py
python scripts/train_incremental.py   # 主实验 100 轮，多次执行完成；或按 README 的断点续训方式
python scripts/train_baseline.py      # 可选：10 轮基线
python scripts/train_short.py         # 可选：40 轮关闭 mosaic/erasing 对照（约 7 小时 CPU）
```

主实验为 YOLOv8s、输入 640、batch=8、100 轮、AdamW lr0=0.001、纯 CPU，最佳验证在第 79 轮。注意：`train_short.py` 里早期尝试的 `lr0=0.0005` 被 `optimizer=auto` 忽略，实际仍为 AdamW lr0=0.001；其对照结论只归因于关闭增强与训练轮数，详见终稿第 4.3 节和 `runs/pcb_v8s_nomosaic/args.yaml`。

### 5. 重新构建 Web 与报告

```bash
python web/src/build_web.py          # 仅标准库；生成在线页与离线单 HTML
python tools/report_builder/build_report_brief.py  # 需 python-docx、Pillow；生成 report/ 终稿 DOCX
# 报告图表可用 python tools/report_builder/make_charts.py 生成（需 matplotlib、numpy）
```

## 五、在线版实测摘要

| 指标 | 旧版：浏览器 WASM | 现版：sdyserver 原生 CPU |
|---|---:|---:|
| 首屏/页面就绪 | 约 8.87 s（下载模型与 WASM） | 0.48–0.58 s（3 次中位 0.498 s，约 18 倍） |
| 单张端到端 | 约 1.2 s（依赖访问者 CPU） | 0.57–0.67 s（服务端纯处理 0.44–0.49 s） |
| 首屏大文件 | ONNX 42.7 MB + WASM/JS 约 12 MB | 无；页面约 378 KB |

服务端为 AMD Ryzen 5 2400G（4 核 8 线程）上的 Python 3.12 + onnxruntime 1.23.2 CPU，6 intra-op 线程，常驻内存约 270–390 MB。原图无损分片上传：≤650 KB 单请求，大图按 768 KB 切片，Nginx 默认 1 MB 限制无需修改；实测 1,449,900 B PNG 分两片 786,432 + 663,468 B，服务端 `uploadMode=chunked-lossless`，`uploadBytes=1,449,900`，不压缩、不缩放。真实 Chrome 自动化、真实桌面 Edge 点击截图与压缩影响数据见 [web/README.md](web/README.md) 与终稿第 6 节。

## 六、作者与许可

- **作者：思渡鸢（孙德勇，2023203754）**，青岛大学电子信息学院。
- 本项目课程作业代码与报告采用 **GNU GPL-3.0**，见 [LICENSE](LICENSE)；署名与使用的第三方组件见 [NOTICE](NOTICE)。
- DeepPCB、Ultralytics YOLOv8、ONNX Runtime / ONNX Runtime Web、PyTorch 等归各自作者与项目所有，本项目仅用于课程学习与演示，不用于工业质量放行。
