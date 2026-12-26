# -*- coding: utf-8 -*-
"""Server-side inference for the online PCB demo.

作者：思渡鸢（孙德勇，2023203754）
Lives at /opt/ssw/yolov8_api.py on sdyserver and is called lazily by app.py.
Uses system Python 3.12 + onnxruntime 1.23.2 (CPU) installed under
/opt/ssw/yolov8/pylibs.  The model is the exact same best.pt exported at 768.

Thread-safety: one global InferenceSession, loaded lazily under a lock; actual
ORT runs are serialized so concurrent browser requests do not oversubscribe the
4-core/8-thread Ryzen CPU or exhaust memory.
"""
import io
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYLIBS = HERE / "yolov8" / "pylibs"
if PYLIBS.is_dir() and str(PYLIBS) not in sys.path:
    sys.path.insert(0, str(PYLIBS))

MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", str(HERE / "yolov8" / "assets" / "pcb_yolov8s_768.onnx"))
INPUT_SIZE = 768
MAX_IMAGE_PIXELS = 50_000_000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_CHUNKS = 64
UPLOAD_TTL_SEC = 120
ORT_THREADS = int(os.environ.get("YOLO_ORT_THREADS", "6"))
CLASSES = [
    {"key": "open", "en": "open", "zh": "开路"},
    {"key": "short", "en": "short", "zh": "短路"},
    {"key": "mousebite", "en": "mousebite", "zh": "鼠咬"},
    {"key": "spur", "en": "spur", "zh": "毛刺"},
    {"key": "copper", "en": "copper", "zh": "杂铜"},
    {"key": "pin-hole", "en": "pin-hole", "zh": "针孔"},
]

_session = None
_input_name = None
_output_name = None
_load_lock = threading.Lock()
_infer_lock = threading.Lock()
_UPLOADS = {}
_UPLOADS_LOCK = threading.Lock()
_STATE = {"loadMs": None, "warmupMs": None, "error": None, "loadedAt": None, "runs": 0}


def _rss_mb():
    try:
        with open("/proc/self/status", encoding="ascii", errors="ignore") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return None


def _get_session():
    """Lazy load ONNX Runtime and the exported YOLOv8s model (once)."""
    global _session, _input_name, _output_name
    if _session is not None:
        return _session
    with _load_lock:
        if _session is not None:
            return _session
        t0 = time.perf_counter()
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = ORT_THREADS
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.log_severity_level = 3
            sess = ort.InferenceSession(MODEL_PATH, sess_options=so, providers=["CPUExecutionProvider"])
            _session = sess
            _input_name = sess.get_inputs()[0].name
            _output_name = sess.get_outputs()[0].name
            _STATE["loadMs"] = round((time.perf_counter() - t0) * 1000.0, 1)
            _STATE["loadedAt"] = int(time.time())
            _STATE["error"] = None
            _STATE["runs"] = 0
            return sess
        except Exception as exc:  # noqa: BLE001
            _STATE["error"] = "%s: %s" % (type(exc).__name__, exc)
            raise


def health(load=True):
    if load:
        try:
            _get_session()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "ready": False, "error": _STATE["error"] or str(exc), "runtime": "onnxruntime CPU", "pid": os.getpid()}
    try:
        import onnxruntime as ort
        ver = ort.__version__
    except Exception:
        ver = None
    return {
        "ok": _session is not None and _STATE["error"] is None,
        "ready": _session is not None and _STATE["error"] is None,
        "runtime": "ONNX Runtime %s / CPUExecutionProvider" % ver,
        "runtimeShort": "ONNX Runtime · CPU",
        "model": "YOLOv8s · DeepPCB · 100 轮 best.pt（未重训）",
        "modelBytes": os.path.getsize(MODEL_PATH) if os.path.exists(MODEL_PATH) else None,
        "inputSize": INPUT_SIZE,
        "intraOpThreads": ORT_THREADS,
        "maxUploadMB": MAX_UPLOAD_BYTES // (1024 * 1024),
        "losslessChunkUpload": True,
        "loadMs": _STATE["loadMs"], "warmupMs": _STATE["warmupMs"],
        "loadedAt": _STATE["loadedAt"], "runs": _STATE["runs"],
        "rssMb": _rss_mb(), "error": _STATE["error"], "pid": os.getpid(),
    }


def warmup_async():
    """Load the session and run one blank forward in a daemon thread at service start."""
    def work():
        try:
            sess = _get_session()
            if _STATE["warmupMs"] is not None:
                return
            import numpy as np
            t0 = time.perf_counter()
            blank = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
            with _infer_lock:
                sess.run(None, {_input_name: blank})
            _STATE["warmupMs"] = round((time.perf_counter() - t0) * 1000.0, 1)
        except Exception as exc:  # noqa: BLE001
            _STATE["error"] = "%s: %s" % (type(exc).__name__, exc)
            try:
                sys.stderr.write("[yolov8_api] warmup failed: %r\n" % (exc,))
                sys.stderr.flush()
            except Exception:
                pass
    threading.Thread(target=work, name="yolov8-warmup", daemon=True).start()


def _preprocess(image_bytes, size=INPUT_SIZE):
    from PIL import Image, ImageOps
    import numpy as np
    im = Image.open(io.BytesIO(image_bytes))
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGB":
        im = im.convert("RGB")
    w, h = im.size
    if w < 1 or h < 1:
        raise ValueError("invalid image size")
    if w * h > MAX_IMAGE_PIXELS:
        raise ValueError("image too large: %d x %d" % (w, h))
    gain = min(size / float(w), size / float(h))
    nw, nh = max(1, int(round(w * gain))), max(1, int(round(h * gain)))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    arr = np.ascontiguousarray(arr)
    return arr, {"origW": w, "origH": h, "gain": gain, "padX": float(pad_x), "padY": float(pad_y)}


def _nms(raw, conf_th, iou_th, meta, max_det=300):
    import numpy as np
    a = np.asarray(raw, dtype=np.float32).T          # [12096, 10]
    scores = a[:, 4:10]
    cls = scores.argmax(axis=1)
    conf = scores[np.arange(a.shape[0]), cls]
    mask = conf >= conf_th
    if not mask.any():
        return []
    boxes = a[mask, :4]
    conf = conf[mask].astype(np.float32)
    cls = cls[mask].astype(np.int32)
    xy = np.stack([boxes[:, 0] - boxes[:, 2] / 2.0, boxes[:, 1] - boxes[:, 3] / 2.0,
                   boxes[:, 0] + boxes[:, 2] / 2.0, boxes[:, 1] + boxes[:, 3] / 2.0], axis=1)
    order = np.argsort(-conf)
    suppressed = np.zeros(len(order), dtype=bool)
    kept = []

    def iou_many(b, q):
        ix1 = np.maximum(b[:, 0], q[0]); iy1 = np.maximum(b[:, 1], q[1])
        ix2 = np.minimum(b[:, 2], q[2]); iy2 = np.minimum(b[:, 3], q[3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        qa = (q[2] - q[0]) * (q[3] - q[1])
        return inter / (area + qa - inter + 1e-9)

    for pos in range(len(order)):
        if suppressed[pos]:
            continue
        kept.append(int(order[pos]))
        if len(kept) >= max_det:
            break
        rest = np.arange(pos + 1, len(order))
        if rest.size == 0:
            break
        same = cls[order[rest]] == cls[order[pos]]
        if not same.any():
            continue
        hit = rest[same][iou_many(xy[order[rest[same]]], xy[order[pos]]) > iou_th]
        suppressed[hit] = True
    out = []
    W, H, gain, px, py = meta["origW"], meta["origH"], meta["gain"], meta["padX"], meta["padY"]
    for i in kept:
        b = xy[i]
        x1 = max(0.0, min(float(W), (float(b[0]) - px) / gain))
        y1 = max(0.0, min(float(H), (float(b[1]) - py) / gain))
        x2 = max(0.0, min(float(W), (float(b[2]) - px) / gain))
        y2 = max(0.0, min(float(H), (float(b[3]) - py) / gain))
        if x2 - x1 < 0.5 or y2 - y1 < 0.5:
            continue
        ci = int(cls[i])
        c = CLASSES[ci]
        out.append({"class_id": ci, "class": c["en"], "key": c["key"], "class_zh": c["zh"],
                    "confidence": round(float(conf[i]), 4),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]})
    return out


def detect_bytes(image_bytes, conf=0.25, iou=0.70):
    """Run the full detection pipeline on raw uploaded image bytes; return JSON-safe dict."""
    if not image_bytes:
        raise ValueError("empty image")
    try:
        conf = float(conf); iou = float(iou)
    except (TypeError, ValueError):
        raise ValueError("invalid threshold")
    conf = max(0.01, min(0.99, conf)); iou = max(0.05, min(0.95, iou))
    t0 = time.perf_counter()
    arr, meta = _preprocess(image_bytes)
    t1 = time.perf_counter()
    sess = _get_session()
    import numpy as np
    with _infer_lock:
        outputs = sess.run([_output_name], {_input_name: arr})
        _STATE["runs"] += 1
    raw = np.asarray(outputs[0]).reshape((10, -1))
    t2 = time.perf_counter()
    dets = _nms(raw, conf, iou, meta, 300)
    t3 = time.perf_counter()
    counts = {c["key"]: 0 for c in CLASSES}
    for d in dets:
        counts[d["key"]] += 1
    return {
        "ok": True,
        "width": meta["origW"], "height": meta["origH"],
        "conf": conf, "iou": iou,
        "detections": dets, "counts": counts, "total": len(dets),
        "elapsed_ms": {"preprocess": round((t1 - t0) * 1000, 1), "infer": round((t2 - t1) * 1000, 1),
                       "postprocess": round((t3 - t2) * 1000, 1), "total": round((t3 - t0) * 1000, 1)},
        "runtime": "ONNX Runtime %s · CPUExecutionProvider · %d threads" % (__import__("onnxruntime").__version__, ORT_THREADS),
        "inputSize": INPUT_SIZE,
        "rssMb": _rss_mb(),
    }


def detect_chunk(upload_id, index, total, chunk, conf=0.25, iou=0.70):
    """Lossless chunked upload: reassemble the ORIGINAL image bytes in memory, then detect.

    Each HTTP request carries one chunk well below Nginx's default 1 MB body limit, so the
    online page never has to downscale or JPEG-recompress a user's image.  The final chunk
    returns the same JSON schema as detect_bytes plus uploadMode/uploadBytes/uploadChunks.
    Partial chunks return {"ok": True, "partial": True, "received": n, "total": total}.
    """
    if not isinstance(upload_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,80}", upload_id):
        raise ValueError("invalid upload id")
    try:
        index = int(index); total = int(total)
    except (TypeError, ValueError):
        raise ValueError("invalid chunk index")
    if total < 1 or total > MAX_UPLOAD_CHUNKS or index < 0 or index >= total:
        raise ValueError("invalid chunk range")
    if not chunk or len(chunk) > 2 * 1024 * 1024:
        raise ValueError("invalid chunk size")
    now = time.time()
    final = None
    with _UPLOADS_LOCK:
        for key in list(_UPLOADS.keys()):
            if now - _UPLOADS[key]["updated"] > UPLOAD_TTL_SEC:
                del _UPLOADS[key]
        rec = _UPLOADS.get(upload_id)
        if rec is None:
            if index != 0:
                raise ValueError("upload session not found; first chunk must have index 0")
            if len(_UPLOADS) >= 12:
                # drop oldest stale in-progress session; at most 12*20 MB is only a hard upper bound,
                # real personal-demo usage has one or two concurrent uploads.
                oldest = min(_UPLOADS, key=lambda k: _UPLOADS[k]["updated"])
                del _UPLOADS[oldest]
            rec = {"total": total, "parts": [None] * total, "bytes": 0, "updated": now}
            _UPLOADS[upload_id] = rec
        if rec["total"] != total:
            del _UPLOADS[upload_id]
            raise ValueError("chunk total changed within an upload")
        old = rec["parts"][index]
        if old is not None:
            rec["bytes"] -= len(old)
        value = bytes(chunk)
        rec["parts"][index] = value; rec["bytes"] += len(value); rec["updated"] = now
        if rec["bytes"] > MAX_UPLOAD_BYTES:
            del _UPLOADS[upload_id]
            raise ValueError("upload exceeds %d MB limit" % (MAX_UPLOAD_BYTES // (1024 * 1024)))
        received = sum(1 for x in rec["parts"] if x is not None)
        if received < total:
            return {"ok": True, "partial": True, "received": received, "total": total,
                    "bytesReceived": rec["bytes"], "uploadMode": "chunked-lossless"}
        final = b"".join(rec["parts"])
        del _UPLOADS[upload_id]
    result = detect_bytes(final, conf=conf, iou=iou)
    result["uploadMode"] = "chunked-lossless"
    result["uploadBytes"] = len(final)
    result["uploadChunks"] = total
    return result
