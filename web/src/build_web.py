# -*- coding: utf-8 -*-
"""构建在线静态页和自包含的离线单文件 HTML。

作者：思渡鸢（孙德勇，2023203754）
输入（均已放在 web/online/assets/ 与项目数据中）：
  ort.wasm.min.js / ort-wasm-simd-threaded.mjs / .wasm   onnxruntime-web 1.23.2
  pcb_yolov8s_768.onnx                                   YOLOv8s best.pt 导出的静态 768 模型
  dataset/images/test/*.jpg                              四个内置演示样例
输出：
  web/online/index.html + web/online/assets/*   （在线服务端模式）
  web/offline/PCB缺陷检测工作台-离线版.html       （单文件浏览器推理）
用法（项目根目录）：python web/src/build_web.py
仅依赖 Python 标准库。
"""
import base64, hashlib, json, shutil, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
WEB = SRC.parent
ROOT = WEB.parent
BUILD = ROOT / ".build"
OUT_ONLINE = WEB / "online"
OUT_OFFLINE = WEB / "offline"
ASSETS = OUT_ONLINE / "assets"
# Prebuilt runtime/ONNX inputs live next to the online assets so the web bundle
# can be rebuilt after the temporary .build workspace has been cleaned.
DIST = ASSETS if (ASSETS / "ort.wasm.min.js").exists() else BUILD / "npm/package/dist"
MODEL = ASSETS / "pcb_yolov8s_768.onnx" if (ASSETS / "pcb_yolov8s_768.onnx").exists() else BUILD / "export/pcb_yolov8s_best.onnx"
SAMPLES = [
    ("六类综合", "00041142_test.jpg"),
    ("密集多缺陷", "13000022_test.jpg"),
    ("密集走线难例", "90100027_test.jpg"),
    ("稀疏小缺陷", "20085164_test.jpg"),
]
VERSION = "2026-12-26"


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def samples_js() -> str:
    rows = []
    for label, fn in SAMPLES:
        p = ROOT / "dataset/images/test" / fn
        if not p.exists():
            raise FileNotFoundError(p)
        rows.append({"label": label, "filename": fn, "src": "data:image/jpeg;base64," + b64(p)})
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))


def main():
    for d in (ASSETS, OUT_OFFLINE):
        d.mkdir(parents=True, exist_ok=True)

    html = (SRC / "index.template.html").read_text(encoding="utf-8")
    css = (SRC / "style.css").read_text(encoding="utf-8")
    js = (SRC / "app.js").read_text(encoding="utf-8")
    if "</script" in js.lower():
        js = js.replace("</script", "<\\/script")
    html = html.replace("/*__APP_CSS__*/", css).replace("/*__APP_JS__*/", js)

    # ---------- online assets ----------
    # Online edition: browser no longer downloads the 42.7 MB ONNX / 11.9 MB WASM.
    # sdyserver runs native ONNX Runtime CPU and the page only calls /yolov8/api/*.
    # The model and ORT web files stay in assets/ as offline-build inputs / server model.
    if DIST.resolve() != ASSETS.resolve():
        for name in ("ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm", "ort.wasm.min.js"):
            shutil.copyfile(DIST / name, ASSETS / name)
        shutil.copyfile(MODEL, ASSETS / "pcb_yolov8s_768.onnx")
    cfg_online = {"mode": "server", "apiBase": "./api/", "version": VERSION}
    online_runtime = ""
    online_data = "<script>\nwindow.PCB_CONFIG=" + json.dumps(cfg_online, ensure_ascii=False) + ";\nwindow.PCB_CONFIG.samples=" + samples_js() + ";\n</script>"
    online_html = html.replace("<!--__RUNTIME_SCRIPTS__-->", online_runtime).replace("<!--__DATA_SCRIPTS__-->", online_data)
    (OUT_ONLINE / "index.html").write_text(online_html, encoding="utf-8")

    # ---------- offline single file ----------
    ort_js = (DIST / "ort.wasm.min.js").read_text(encoding="utf-8")
    if "</script" in ort_js.lower():
        ort_js = ort_js.replace("</script", "<\\/script")
    offline_runtime = "<script>\n/* ONNX Runtime Web 1.23.2 · WASM-only build · MIT License · inlined for offline use */\n" + ort_js + "\n</script>"
    cfg_offline = {"mode": "offline", "version": VERSION}
    # The WASM glue Emscripten module resolves its base directory with
    # `new URL(".", import.meta.url)`.  When the module is imported from a
    # blob: URL (needed to keep everything inside one offline HTML), relative
    # URL construction is invalid.  For the offline copy only, point that base
    # at the page's own location instead; the actual WASM bytes are still
    # supplied directly through ort.env.wasm.wasmBinary.
    mjs_offline = (DIST / "ort-wasm-simd-threaded.mjs").read_text(encoding="utf-8").replace("import.meta.url", "globalThis.location.href")
    data_parts = [
        "<script>window.PCB_CONFIG=" + json.dumps(cfg_offline, ensure_ascii=False) + ";window.PCB_CONFIG.samples=" + samples_js() + ";</script>",
        '<script id="mjs-data" type="application/octet-stream">' + base64.b64encode(mjs_offline.encode("utf-8")).decode("ascii") + "</script>",
        '<script id="wasm-data" type="application/octet-stream">' + b64(DIST / "ort-wasm-simd-threaded.wasm") + "</script>",
        '<script id="model-data" type="application/octet-stream">' + b64(MODEL) + "</script>",
    ]
    offline_html = html.replace("<!--__RUNTIME_SCRIPTS__-->", offline_runtime).replace("<!--__DATA_SCRIPTS__-->", "\n".join(data_parts))
    offline_file = OUT_OFFLINE / "PCB缺陷检测工作台-离线版.html"
    offline_file.write_text(offline_html, encoding="utf-8")

    # ---------- manifest ----------
    def info(p: Path):
        return {"path": str(p.relative_to(ROOT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

    manifest = {
        "version": VERSION,
        "runtime": {"offline": "onnxruntime-web 1.23.2 (ort.wasm.min.js classic, single-thread WASM)", "online": "sdyserver native onnxruntime 1.23.2 CPUExecutionProvider (6 threads)"},
        "source_weights": "delivery/best.pt (identical to runs/pcb_v8s_100/weights/best.pt)",
        "onnx": {"input": "images [1,3,768,768] float32 RGB 0..1", "output": "output0 [1,10,12096]", "opset": 12, "size": MODEL.stat().st_size},
        "online": [info(OUT_ONLINE / "index.html")] + [info(ASSETS / n) for n in ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm", "pcb_yolov8s_768.onnx")],
        "offline": [info(offline_file)],
    }
    (WEB / "build-info.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("online index:", (OUT_ONLINE / "index.html").stat().st_size, "bytes; assets copied:", len(list(ASSETS.iterdir())))
    print("offline single html:", offline_file, f"{offline_file.stat().st_size:,} bytes ({offline_file.stat().st_size/1048576:.1f} MB)")
    print("manifest:", WEB / "build-info.json")


if __name__ == "__main__":
    main()
