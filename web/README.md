# PCB 缺陷检测工作台 · Web 演示

**作者：思渡鸢（孙德勇，2023203754）**

基于 YOLOv8s（DeepPCB 六类缺陷）的六类目标检测演示。**离线版**把模型与 ONNX Runtime Web 全部内嵌在单个 HTML 中；**在线版已升级为 sdyserver 服务端原生 ONNX Runtime CPU 推理**，浏览器只负责上传、绘制与交互，不再下载 42.7 MB 模型。

- 在线访问：<https://ssw.sdy20h.cn/yolov8/>
- 离线文件：[`offline/PCB缺陷检测工作台-离线版.html`](offline/PCB缺陷检测工作台-离线版.html)（约 72.5 MB，单文件自包含）
- 服务端模块：[`server/yolov8_api.py`](server/yolov8_api.py)
- 模型来源：`../delivery/best.pt`（100 轮实验第 79 轮最佳权重，未重新训练、未量化）
- 报告中的系统章节：[`../report/基于YOLOv8的PCB六类缺陷检测系统结项报告-孙德勇-2023203754-终稿.docx`](../report/基于YOLOv8的PCB六类缺陷检测系统结项报告-孙德勇-2023203754-终稿.docx) 第 6 节（终稿；report/ 仅保留完整版与终稿两份 DOCX）

## 1. 性能速览（真实 Chrome 159 + Playwright 自动化实测，2026-12-26）

| 指标 | 旧在线版（浏览器 WASM） | **现在线版（sdyserver 原生 CPU）** |
|---|---:|---:|
| 首次打开到页面可操作 | 约 8.87 s（含下载 ~54 MB 静态资源） | **481–580 ms（3 次全新上下文，中位 498 ms）**；早先多次实测约 0.37–0.39 s，受 CDN/网络波动 |
| 首屏需下载的推理运行时/模型 | ORT JS + 11.9 MB WASM + 42.7 MB ONNX | **0；仅页面本身（约 378 KB 含内嵌样例）与 `/api/health` 约 590 字节** |
| 单张检测端到端（上传→服务端推理→返回→绘制） | 约 1.2 s（依赖访问者 CPU） | **约 0.57–0.67 s**（4 个样例 569.4/620.9/667.0/598.8 ms） |
| 服务端纯处理耗时（预处理+推理+后处理） | — | **约 0.44–0.49 s**（6 线程） |
| 首屏提升 | — | **约 18 倍**（8.87 s → 中位 0.50 s；多次实测约 15–24 倍） |

服务端环境：AMD Ryzen 5 2400G（4 核 8 线程），ONNX Runtime **1.23.2 CPUExecutionProvider**，`intra_op_num_threads=6`。实测模型加载约 0.29 s、空输入预热约 0.47 s（`ssw.service` 启动时后台自动完成）；加载后/单次推理后进程 RSS 约 **270–360 MB**。同一 sdyserver 上原有 `ssw` `/`、`/mc`、`/health` 均保持 HTTP 200。

> 说明：以上为从本机通过公网 HTTPS 访问 `ssw.sdy20h.cn` 的实测值，受网络、CDN、客户端影响。首次访问若恰逢 `ssw.service` 刚重启，后台预热尚未结束，首次健康检查会自动等待模型加载，通常增加不到 1 s；之后常驻内存。服务端推理有全局串行锁，高并发时会排队，适合课程演示/个人使用。

## 2. 目录

```
web/
├── offline/
│   └── PCB缺陷检测工作台-离线版.html      # 离线单文件：内嵌 ORT Web + WASM + ONNX + 样例
├── online/                                # 部署到 /opt/ssw/yolov8/ 的静态页面
│   ├── index.html                         # 服务端模式页面（约 378 KB，内嵌 4 样例 base64，无 ORT/模型引用）
│   └── assets/
│       └── pcb_yolov8s_768.onnx           # ONNX 模型（42.7 MB），现由服务端读取
│       （ort.wasm.min.js / *.mjs / *.wasm 仍保留作离线构建输入，在线页不会请求）
├── server/
│   └── yolov8_api.py                      # 服务端懒加载 ORT、PIL 预处理、NumPy 解码与逐类 NMS、HTTP API 处理
├── src/
│   ├── index.template.html                # 页面模板
│   ├── style.css                          # 样式（无外部字体/CDN）
│   ├── app.js                             # 前端内核：offline=ORT Web WASM；server=POST /api/detect
│   └── build_web.py                       # 构建离线单文件与服务端模式在线页面（仅标准库）
├── screenshots/
│   ├── offline-desktop.png                # 离线版真实 Chrome 截图
│   ├── online-desktop.png                 # 服务端加速在线版真实截图（顶部“在线版·服务端加速”）
│   ├── online-mobile.png                  # 390×844 移动端截图（无横向溢出）
│   ├── edge-live-result-top.png           # 用户本机真实 Microsoft Edge 点击样例后的桌面截图（结果/耗时）
│   └── edge-live-result-details.png       # 同一真实桌面实测向下滚动：六类统计、明细、参数
├── e2e-test-report.json                   # 最新 Playwright 实测记录（服务端模式 + 离线回归）
├── ../tools/report_builder/compression-study.json  # 150 张测试图的模拟压缩影响原始数据
└── build-info.json                        # 产物大小与 SHA-256 清单
```

## 3. 离线版（保持浏览器内推理）

双击 `offline/PCB缺陷检测工作台-离线版.html`，用现代 Chrome / Edge 打开。页面加载时从 HTML 内嵌 base64 还原 ORT WASM-only 运行时、WASM 二进制、ONNX 模型并初始化单线程 WASM 会话；全程不联网、不开服务器、不安装 Python。

实现：WASM 胶水模块以 blob URL 动态导入；Emscripten 原本用 `new URL(".", import.meta.url)` 解析相对路径，在 blob 模块下非法，因此离线内嵌副本把该基址替换为 `globalThis.location.href`，并用 `ort.env.wasm.wasmBinary` 直接注入 WASM 字节。只影响资源定位，不改变模型计算。

最终构建实测：页面到就绪约 **0.67 s**，首张推理（含预处理/后处理）约 **1.23 s**（WASM 单线程，CPU i5-13500H），六类综合样例输出 6 个框，离线回归通过，无控制台错误/失败请求。离线版不占用服务器，是把演示文件拷给他人即可运行的分发形态。

## 4. 在线版：服务端原生推理架构

公开地址：<https://ssw.sdy20h.cn/yolov8/> （`/yolov8` 会 302 到带斜杠的 `/yolov8/`）。未改 Nginx 配置，沿用现有 ssw 反向代理。

```
浏览器
  ├─ GET /yolov8/                  → 378 KB 页面（无模型/WASM 下载）
  ├─ GET /yolov8/api/health        → 服务端模型状态
  └─ POST /yolov8/api/detect?conf=0.25&iou=0.70
body = 原始图片字节：≤650 KB 单请求直传；>650 KB 按 768 KB 分片（X-Upload-Id / X-Chunk-Index / X-Chunk-Total）
            │
Nginx ssw.sdy20h.cn（2052/2053 CDN 回源）→ proxy_pass 127.0.0.1:60817
            │
/opt/ssw/app.py（systemd: ssw.service，Python 3.12）
  ├─ 原有 /、/mc、/health、/api/mc/*      保持原样
  ├─ /yolov8/ 静态文件（/opt/ssw/yolov8/）
  └─ /yolov8/api/* → import /opt/ssw/yolov8_api.py
        ├─ onnxruntime 1.23.2 CPU（/opt/ssw/yolov8/pylibs，--target 安装）
        ├─ PIL 等比缩放 + Letterbox 768 + RGB/255 → float32 NCHW
        ├─ InferenceSession.run → [1,10,12096]
        └─ NumPy 置信度过滤 + 逐类贪心 NMS + 坐标还原 → JSON detections/counts/耗时
```

- **模型不重训**：服务端加载的就是同一份 `pcb_yolov8s_768.onnx`（由 `delivery/best.pt` 导出，opset 12，输入[1,3,768,768]，输出[1,10,12096]）。
- **服务端 API**：
  - `GET /yolov8/api/health` → `{ok, ready, runtime, intraOpThreads, loadMs, warmupMs, rssMb, ...}`；首次调用会懒加载模型，`ssw.service` 启动时已调用 `warmup_async()` 预加载并用全零张量预热。
  - `POST /yolov8/api/detect?conf=..&iou=..`，`Content-Type` 为图片字节，返回 `{ok,width,height,conf,iou,detections:[{class_id,class,class_zh,confidence,bbox}],counts,total,elapsed_ms:{preprocess,infer,postprocess,total},serverWallMs,runtime}`。
- **线程与内存**：一个全局 `InferenceSession`，`_load_lock` 保护懒加载，`_infer_lock` 串行化实际 ORT 调用，避免 4 核 CPU 被并发占满或内存膨胀。选 6 个 intra-op 线程为实测甜点（本机服务上 2/4/6/8 线程中位耗时约 587/532/468/470 ms）。
- **线上页面** `index.html` 配置 `{"mode":"server","apiBase":"./api/"}`，不再请求 `.onnx/.wasm/.mjs/ort.wasm.min.js`。浏览器只保留 Canvas 绘制、明细表、统计与 PNG/JSON 导出功能。
- **隐私**：在线版上传的图像会发到用户自己的 sdyserver，在 `ssw` 进程内存中处理，不写文件、不入库；离线版仍完全在浏览器内推理。界面在线版已明示“推理由 sdyserver 服务端原生 ONNX Runtime 完成，图像仅用于本次检测、不保存”。
- **上传：原图无损分片，不缩放、不重编码。** Nginx 未显式配置 `client_max_body_size`（默认约 1 MB），当前 SSH 账号无免密 sudo 权限，因此保持 Nginx 配置不动。前端 `prepareServerUpload` 只取原始 `File/Blob`：≤650 KB 单 POST 直传；>650 KB 按 **768 KB（786,432 B）字节切片**，以相同 `X-Upload-Id` 和递增 `X-Chunk-Index`、总片数 `X-Chunk-Total` 逐片 POST 至同一个 `/yolov8/api/detect`，每片都低于 1 MB。服务端 `yolov8_api.detect_chunk` 在内存中按索引重组原始文件，收齐全部分片才调用 `detect_bytes`；单张累计上限 20 MB、最多 64 片、TTL 120 s。实测 1,449,900 B PNG 截图发送 2 片 786,432 B + 663,468 B，服务端返回 `uploadMode=chunked-lossless`、`uploadBytes=1,449,900`、`uploadChunks=2`，宽高与原图一致，端到端 1,339.2 ms（其中服务端推理532.7 ms）。小样例31,052 B `uploadMode=direct-lossless`。当前前端没有任何 Canvas 压缩/缩放上传代码。若需提升单请求上限可自行给 Nginx 加 `client_max_body_size`，但当前方案已无需修改。
- **部署文件**：sdyserver 上 `/opt/ssw/app.py`（新增 `/yolov8/api/health` GET、`do_POST /yolov8/api/detect`、`/yolov8/` 静态路由、`warmup_async()` 调用）、`/opt/ssw/yolov8_api.py`、`/opt/ssw/yolov8/pylibs/onnxruntime`（约 53 MB）、`/opt/ssw/yolov8/assets/pcb_yolov8s_768.onnx`。备份：`app.py.bak.20261226-yolov8-before`（原始，无 yolov8）、`app.py.bak.20261226-yolov8-before-serverapi`（浏览器在线版阶段）。重启方式沿用 systemd `ssw.service`（Restart=always，TERM 主进程后自动拉起）。
- 如果 ORT 加载失败：`health` 返回 `{ok:false,ready:false,error}`，页面显示“服务端模型未就绪”，不影响原有 ssw 路由。`/opt/ssw/yolov8/pylibs` 仅含 `onnxruntime==1.23.2` cp312 manylinux wheel，依赖系统 numpy 1.26.4 / Pillow 10.2.0；安装包离线拷贝，未改变系统 Python 其他包。

## 5. 前端推理/交互实现

`src/app.js` 是纯原生 JS，无框架、无构建依赖，按 `PCB_CONFIG.mode` 分支：

- **server（在线版）**：启动只 `fetch('./api/health')`；点击/上传/样例仅载入图像，必须点击“开始检测”后才调用 `prepareServerUpload` 返回原始 `state.sourceBlob`（不压缩），小图直接 POST，大图分片 POST 并显示“正在无损上传原图 n%…”；最终片返回检测 JSON，映射 `class_id/confidence/bbox` 到内部对象并用 Canvas 重绘。计时：总耗时=浏览器端到端（含上传/网络/服务端），预处理/推理/后处理三项=服务端返回，另记录 `serverWallMs`、`uploadMode/uploadBytes/uploadChunks`（JSON 导出也含这些字段）。
- **offline（离线版）**：保留完整原浏览器流水线：Letterbox→RGB/255→CHW→ORT Web WASM→[1,10,12096]解码→conf筛选→逐类NMS→坐标还原→Canvas。详见 `src/app.js`，此处不再赘述。
- **共用 UI**：点击选择/拖拽/Ctrl+V粘贴或点击内置样例都只载入原图，**首次推理统一由“开始检测”按钮（或 Ctrl+Enter）触发**；已有结果后拖动 conf 0.05–0.90（默认0.25）或 NMS IoU 0.30–0.90（默认0.70）才自动重检；类别着色框+中文标签+置信度；六类统计卡、平均置信度、明细表、分项耗时；下载带框 PNG、导出 JSON；清空复位；响应式布局。
- **自检**：URL 加 `?autotest=0` 或 `?autotest=all` 会载入样例并自动推理，把结果写入 `<html data-selftest>`；正常用户访问无影响。Console 可用 `window.PCB_APP` 查看 `state` / `exportPayload()`。

## 6. 最新端到端实测（Playwright 1.66 + Chrome 159，2026-12-26）

完整机器可读记录：[`e2e-test-report.json`](e2e-test-report.json)。

### 6.1 在线服务端模式

| 项目 | 实测 |
|---|---|
| 首屏（3 次全新上下文） | 580 / 498 / 481 ms（中位 498 ms）；`state.readyMs` 154 / 205 / 132 ms |
| 首屏资源 | 仅导航 HTML + `/api/health`（590 B）+ favicon；**无 ONNX、WASM、MJS、ORT JS 请求** |
| 在线 `?autotest=all` 4 样例 | 6 / 11 / 11 / 3 框；端到端 569.4 / 620.9 / 667.0 / 598.8 ms；状态全部 ok |
| 样例1（六类综合）交互检测 | 6 框六类各1；服务端 preprocess 22.3 ms、infer 463.0 ms、post 1.0 ms、serverWall 486.5 ms；浏览器端到端 573.7 ms；上传 `direct-lossless` 31,052 B 1片 |
| 难例 90100027 调阈值 | conf 0.25 → 输出 11 框；调到 0.50 → 8 框（自动重检成功）；该图标注仅 5 框，说明密集走线误报明显 |
| **大图无损分片上传** | 1,449,900 B PNG → 两片 786,432 + 663,468 B（同 uploadId，均 <1 MiB）→ 服务端重组 `uploadMode=chunked-lossless, uploadBytes=1,449,900, uploadChunks=2`，原图宽高一致；端到端 1,339.2 ms（pre 103.8 / infer 532.7 / post 0.4 ms，serverWall 637.5 ms）。测试图是界面截图仅验证通路，输出0框不具精度意义 |
| 下载 | 00041142 标注 PNG 113,126 B；JSON total=6、uploadMode=direct-lossless、runtime “ONNX Runtime 1.23.2 · CPUExecutionProvider · 6 threads” |
| 移动端 390×844 | 无横向溢出（scrollWidth=390），六类卡、6 条明细正常，badge“在线版·服务端加速” |
| 稳定性 | console errors / page errors / failed requests 均为 0 |
| 服务端状态 | ONNX Runtime 1.23.2 CPU；6线程；loadMs 292.4；warmupMs 466.2；rssMb 约352.9；原 `/` `/mc` `/health` 保持 200 |

样例说明（服务端最终预处理）：00041142（标注6，输出6，六类各1）；13000022（标注12，输出11，mousebite少1）；90100027（标注5，默认输出11，多报明显）；20085164（标注3，输出3）。这些是功能烟测，不等同测试集准确率；服务端 PIL Bilinear 预处理与旧浏览器 Canvas 重采样在个别难例上输出框数可差1（旧浏览器版该难例为10），属预处理数值差异。正式指标以第5章验证/测试集 PyTorch 结果为准；ONNX Runtime Python + Ultralytics 评测为 mAP50-95 0.7877，略低于 PyTorch 0.8013。

### 6.2 离线回归

重建后的离线单 HTML 仍在真实 Chrome `file://` 下通过：就绪约0.67 s；上传 `92000049_test.jpg` 原图直传输出5框，端到端约1.41 s（pre 8.9 / infer 1394.6 / post 1.9 ms），六类样例自检输出6，console errors=0、失败请求=0。离线版行为未被在线服务端改动破坏。

### 6.3 用户本机真实桌面 Microsoft Edge 操作截图

除无头自动化外，按用户授权在本机可见的 Microsoft Edge 中打开 https://ssw.sdy20h.cn/yolov8/ ，通过桌面模拟鼠标点击底部「六类综合」样例（未使用脚本注入 DOM 点击）。这是修复“载入后自动推理”之前的历史实测：当时点击样例立即推理；修复后完成同样操作还需再点击“开始检测”。当时实际得到：

- 界面显示“检测完成 · 检出 **6 处 · 649 ms**”，六类各1框；平均置信度 **88.1%**；分项：总耗时649 ms、预处理21 ms、ONNX推理417 ms、解码+NMS1 ms；后端“服务端 CPU · 6 线程”。
- 真实窗口截图（浏览器地址栏与个人标签可见，收藏夹栏已临时隐藏并恢复）：`screenshots/edge-live-result-top.png`（结果区）、`screenshots/edge-live-result-details.png`（向下滚动后的六类统计、六条明细、参数区与底部说明）。两图已嵌入终稿报告图6-3、图6-4。
- 测试完成已关闭新增标签页并恢复收藏夹栏；未关闭或改动原有其他标签页内容。

### 6.4 JPEG 压缩影响评估（为何改为无损）

旧版仅在原图 >650 KB 时在浏览器用 Canvas 等比缩放（最长边≤2048）并 JPEG q90 压缩到 ≤650 KB。为回答“压缩影响大吗”，用同一服务端模块、同一 ONNX 权重对完整150张测试图进行模拟（`tools/report_builder/compression-study.json`）：

| 情景 | 图片数 | 参考框/输出框 | 匹配框 | 相对参考保留率 | 匹配框平均IoU | 匹配框置信度平均绝对差 | 平均坐标偏移 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原图640 → RGB JPEG q90 重编码 | 150 | 1058 / 1054 | 1052 | 99.43% | 0.9915 | 0.0029 | 0.081 px |
| 原图640 → JPEG q50 强压缩 | 150 | 1058 / 1053 | 1035 | 97.83% | 0.9155 | 0.0162 | 0.850 px |
| 1920×1920无损PNG（>650KB的31张）→旧规则 JPEG q90（全部≤650KB，中位369KB） | 31 | 261 / 260 | 260 | 99.62% | 0.9974 | 0.0012 | 0.071 px |

结论：旧版高质量 q90 的影响很小（150张保留率99.43%，高分辨率子集99.62%，置信度变化约0.001–0.003）；强压缩 q50 有可测影响（保留率97.83%、IoU降至0.9155、置信度变化0.016）。且原始测试集150张文件全部≤650 KB（中位28.4 KB、最大130.2 KB），旧版也原本就直传未压缩，所以报告中的 mAP 从未受上传压缩影响。最终版本直接移除压缩，改用无损分片，更稳妥；代价是 >650KB 原图需要多个请求，端到端略长（1.45 MB示例约1.34 s）。

### 6.5 手动“开始检测”按钮回归（最新修复）

问题：上传或点击样例后，旧逻辑自动调用推理，导致“开始检测”按钮看起来没用。修复：删除上传/样例/粘贴路径中的自动推理触发；载入后只显示原图并提示“图像已载入 · 请点击「开始检测」”，按钮变为可点击；首次推理只能由“开始检测”按钮（或 Ctrl+Enter）触发。已有结果后拖动 conf/NMS IoU 滑块仍自动重检。

真实 Chrome 回归（`web/tests/manual_trigger_regression.py`，结果 `web/manual-trigger-report.json`）：

| 检查项 | 在线版 | 离线单 HTML |
|---|---|---|
| 上传 `demo/PCB_demo_6classes.jpg` 后等待 | `hasResult=false`，0 个框，`/api/detect` 请求数 **0**，按钮可用，提示“请点击「开始检测」” | 等待 1.8 s 后 `hasResult=false`、0 个框，按钮可用，同一提示 |
| 点击“开始检测”后 | `/api/detect` 请求数变为1；输出6框六类各1，端到端569.6 ms（pre 24.6 / infer 416.5 / post 0.9） | 输出6框六类各1，端到端1174.4 ms（pre 8.6 / infer 1164.4 / post 1.4） |
| 已有结果后拖 conf 0.25→0.90 | 自动重检发出第2次请求，结果为2框 | 同逻辑（本次只自动验证在线） |
| 清空后点“六类综合”样例等待 | 不推理，`hasResult=false`，请求数仍为2，按钮可点击 | — |
| 样例载入后再点“开始检测” | 发出第3次请求，输出6框 | — |
| 控制台/页面错误、失败请求 | 均为0 | 均为0 |

## 7. 重新构建 / 更新部署

当前无需 `.build` 临时目录：构建脚本直接读取 `web/online/assets/` 中已准备好的 ORT Web 文件与导出的 ONNX。运行：

```bash
python web/src/build_web.py
```

- `web/online/index.html`：服务端模式页面，部署到 `/opt/ssw/yolov8/index.html`。
- `web/offline/PCB缺陷检测工作台-离线版.html`：单文件离线版（内嵌模型/运行时），直接分发。
- `web/build-info.json`：产物哈希。
- 修改 `web/server/yolov8_api.py` 后上传到 `/opt/ssw/yolov8_api.py`；修改 `app.py` 需重启 `ssw.service`（终止主PID由systemd自动拉起）。服务端目录不是公开静态路由（`/yolov8/api/../../app.py` 等路径无法越出静态根）。

ONNX 模型导出（本地曾用 onnx 1.23.2 + torch2.14.0+cpu 验证）：

```python
from ultralytics import YOLO
YOLO("delivery/best.pt").export(format="onnx", imgsz=768, opset=12,
                                simplify=False, dynamic=False, device="cpu", nms=False)
```

服务端安装的 wheel 为 `onnxruntime-1.23.2-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`，通过 `pip install --no-deps --target /opt/ssw/yolov8/pylibs` 离线安装；可删除服务器上不再使用的 `assets/ort.wasm.min.js`、`*.mjs`、`*.wasm`（在线页不请求），但保留 `assets/pcb_yolov8s_768.onnx` 供服务端加载。

## 8. 已知限制

- 模型未重训：板组重叠、无负样本训练问题仍在（终稿第3.2、5.3节）；干净模板误报明显（默认conf0.25@768 仍23.33%模板出现框），页面/报告明示仅供辅助检视，不是质量放行依据。
- 在线版为单进程 CPU 推理，6线程实测约0.44–0.49 s/张服务端处理（含网络0.57–0.67 s）；并发请求在 `_infer_lock` 排队，未做多 worker/负载均衡；坚持原图无损分片上传（≤650KB直传，>650KB按768KB切片，上限20MB），超大图请求数更多、端到端更长；若需生产级吞吐可另加原生多进程/OpenVINO/量化等。
- 离线版仍依赖客户端 WASM，约1.2 s/张，首次打开需加载72.5 MB单文件。
- 系统测试覆盖 Chrome 159 与用户本机 Microsoft Edge 的真实桌面操作；Safari/Firefox、极旧版本与更高并发未系统测试。
- ONNX Runtime Web / WASM（离线内嵌）与原生 onnxruntime 归其各自版权方；YOLOv8s 权重/Ultralytics遵循原项目许可，本项目仅用于课程学习演示。
