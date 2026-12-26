# 最简交付包

**作者：思渡鸢（孙德勇，2023203754）**

- `best.pt`：最终交付权重（100 轮主实验第 79 轮最优）；体积约21.5 MB，仅本地保留，不提交 Git。
- `data.yaml`：相对路径数据集配置，`dataset/images|labels/test` 为150张测试图与标签。
- `test.py`：普通评估 + TTA + 置信度扫描；默认 `conf=0.001` 计算AP，默认权重为本目录 `best.pt`。

在项目根目录运行：

```bash
pip install torch ultralytics pillow numpy
python delivery/test.py --weights delivery/best.pt
```

更便捷的演示入口：在线 <https://ssw.sdy20h.cn/yolov8/>（https://ssw.sdy20h.cn/yolov8/ ），离线 `web/offline/PCB缺陷检测工作台-离线版.html`。完整结果与局限以 `report/` 终稿为准。
