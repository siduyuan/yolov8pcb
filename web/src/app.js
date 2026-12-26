/* PCB 缺陷检测工作台 — 离线浏览器推理 / 在线服务端推理双模式
 * 作者：思渡鸢（孙德勇，2023203754）
 * 模型：YOLOv8s / DeepPCB 六类缺陷 / 固定输入 768×768 / 权重未重新训练
 * 说明：offline 模式用 ONNX Runtime Web 在浏览器内推理；server 模式把原始图像
 *       无损上传到 sdyserver，由服务端原生 ONNX Runtime CPU 推理后返回检测框。
 */
(function () {
  'use strict';

  var CFG = window.PCB_CONFIG || {};
  var IMGSZ = 768;
  var MAX_FILE = 20 * 1024 * 1024;
  var CLASSES = [
    { key: 'open',      zh: '开路',   en: 'open',      desc: 'OPEN CIRCUIT', color: '#ff8177' },
    { key: 'short',     zh: '短路',   en: 'short',     desc: 'SHORT',        color: '#ffb454' },
    { key: 'mousebite', zh: '鼠咬',   en: 'mousebite', desc: 'MOUSE BITE',   color: '#bfa8ff' },
    { key: 'spur',      zh: '毛刺',   en: 'spur',      desc: 'SPUR',         color: '#3ddbc8' },
    { key: 'copper',    zh: '杂铜',   en: 'copper',    desc: 'SPURIOUS CU',  color: '#6fb9ff' },
    { key: 'pin-hole',  zh: '针孔',   en: 'pin-hole',  desc: 'PIN HOLE',     color: '#ff93cb' }
  ];

  var state = {
    session: null, ready: false, loading: true, readyMs: 0,
    busy: false, pending: false, image: null, imageName: '', imageVersion: 0, imageObjectUrl: null,
    detections: [], hasResult: false, elapsed: null, lastConf: 0.25, lastIou: 0.70,
    modelBytes: 0, debounce: null, autoRun: false,
    sourceBlob: null, sourceType: '', serverInfo: null, serverWallMs: 0, uploadMode: '', uploadBytes: 0, uploadChunks: 0
  };
  var el = {};

  function $(id) { return document.getElementById(id); }
  function nextPaint() { return new Promise(function (r) { setTimeout(r, 30); }); }
  function fmtMs(ms) { return ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : Math.round(ms) + ' ms'; }
  function fmtBytes(n) { return (n / 1048576).toFixed(1) + ' MB'; }
  function stripExt(name) { return String(name || 'pcb').replace(/\.[^.]+$/, ''); }
  function pct(v) { return (v * 100).toFixed(1) + '%'; }

  // 将 base64 分块解码为 Uint8Array；用于离线单文件内嵌的模型与 WASM。
  function base64ToBytes(b64) {
    var clean = String(b64 || '').replace(/[^A-Za-z0-9+/=]/g, '');
    var bin = atob(clean);
    var len = bin.length;
    var bytes = new Uint8Array(len);
    var step = 0x8000;
    for (var i = 0; i < len; i += step) {
      var sub = bin.substring(i, i + step);
      var chunk = new Uint8Array(sub.length);
      for (var j = 0; j < sub.length; j++) chunk[j] = sub.charCodeAt(j);
      bytes.set(chunk, i);
    }
    return bytes;
  }

  // ------------------------------------------------------------------ UI 初始化
  function initUI() {
    el.modelStateBox = $('modelStateBox'); el.modelLed = $('modelLed'); el.modelStateText = $('modelStateText');
    el.modelStateSub = $('modelStateSub'); el.loadBar = $('loadBar'); el.loadBarFill = $('loadBarFill');
    el.runtimeTag = $('runtimeTag'); el.modeBadge = $('modeBadge'); el.fileInput = $('fileInput'); el.privacyNote = $('privacyNote'); el.footerTech = $('footerTech');
    el.dropZone = $('dropZone'); el.fileInfo = $('fileInfo'); el.sampleGrid = $('sampleGrid');
    el.confRange = $('confRange'); el.iouRange = $('iouRange'); el.confOut = $('confOut'); el.iouOut = $('iouOut');
    el.detectBtn = $('detectBtn'); el.detectBtnText = $('detectBtnText'); el.clearBtn = $('clearBtn');
    el.srcCanvas = $('srcCanvas'); el.resCanvas = $('resCanvas'); el.srcPlaceholder = $('srcPlaceholder');
    el.resPlaceholder = $('resPlaceholder'); el.srcWrap = $('srcWrap'); el.resWrap = $('resWrap');
    el.resultMeta = $('resultMeta'); el.boxBadge = $('boxBadge'); el.origDims = $('origDims');
    el.timingBar = $('timingBar'); el.tTotal = $('tTotal'); el.tPre = $('tPre'); el.tInfer = $('tInfer');
    el.tPost = $('tPost'); el.tBackend = $('tBackend'); el.countSummary = $('countSummary');
    el.classSummary = $('classSummary'); el.detailBody = $('detailBody'); el.detailCount = $('detailCount');
    el.downloadImageBtn = $('downloadImageBtn'); el.downloadJsonBtn = $('downloadJsonBtn');

    // 模式标识
    el.modeBadge.classList.toggle('offline', CFG.mode === 'offline');
    el.modeBadge.classList.toggle('online', CFG.mode !== 'offline');
    el.modeBadge.querySelector('span').textContent = CFG.mode === 'offline' ? '离线单文件版' : '在线版 · 服务端加速';
    el.runtimeTag.textContent = CFG.mode === 'offline' ? 'ONNX Runtime Web · WASM · 自包含' : 'ONNX Runtime · CPU · sdyserver';
    if (CFG.mode === 'server' && el.privacyNote) el.privacyNote.textContent = '推理由 sdyserver 服务端原生 ONNX Runtime 完成，图像仅用于本次检测、不保存';
    if (CFG.mode === 'server' && el.footerTech) el.footerTech.textContent = 'YOLOv8s · 服务端 ONNX Runtime CPU · 768×768 · 权重未重新训练';

    // 六类统计卡
    var html = '';
    CLASSES.forEach(function (c) {
      html += '<div class="class-card zero" id="classCard-' + c.key + '" style="--c:' + c.color + '">' +
        '<div class="cc-top"><span class="cc-dot"></span>' + c.zh + '</div>' +
        '<span class="cc-en">' + c.en + ' · ' + c.desc + '</span>' +
        '<div class="cc-num"><span id="cnt-' + c.key + '">0</span><small>处</small></div></div>';
    });
    el.classSummary.innerHTML = html;

    // 样例按钮
    var samples = CFG.samples || [];
    el.sampleGrid.innerHTML = '';
    samples.forEach(function (s, idx) {
      var b = document.createElement('button');
      b.type = 'button'; b.className = 'sample-btn'; b.title = '载入样例：' + s.label + '（点击后自动检测）';
      b.dataset.sampleIndex = String(idx);
      var im = document.createElement('img'); im.src = s.src; im.alt = s.label; im.draggable = false;
      var tx = document.createElement('span'); tx.textContent = s.label;
      b.appendChild(im); b.appendChild(tx);
      b.addEventListener('click', function () {
        if (state.busy) { toast('当前正在检测，请稍候…'); return; }
        Array.prototype.forEach.call(el.sampleGrid.children, function (x) { x.classList.remove('active'); });
        b.classList.add('active');
        state.autoRun = true;
        loadImageFromSrc(s.src, s.filename, 'sample');
      });
      el.sampleGrid.appendChild(b);
    });

    // 上传交互
    el.dropZone.addEventListener('click', function () { el.fileInput.click(); });
    el.dropZone.addEventListener('keydown', function (ev) {
      if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); el.fileInput.click(); }
    });
    el.fileInput.addEventListener('change', function () { if (el.fileInput.files && el.fileInput.files[0]) handleFile(el.fileInput.files[0]); });
    ['dragenter', 'dragover'].forEach(function (n) {
      el.dropZone.addEventListener(n, function (ev) { ev.preventDefault(); ev.stopPropagation(); el.dropZone.classList.add('dragover'); });
    });
    ['dragleave', 'dragend'].forEach(function (n) {
      el.dropZone.addEventListener(n, function (ev) { ev.preventDefault(); el.dropZone.classList.remove('dragover'); });
    });
    el.dropZone.addEventListener('drop', function (ev) {
      ev.preventDefault(); ev.stopPropagation(); el.dropZone.classList.remove('dragover');
      var fs = ev.dataTransfer && ev.dataTransfer.files;
      if (fs && fs.length) handleFile(fs[0]);
    });
    window.addEventListener('dragover', function (ev) { ev.preventDefault(); });
    window.addEventListener('drop', function (ev) { ev.preventDefault(); });
    window.addEventListener('paste', function (ev) {
      var items = ev.clipboardData && ev.clipboardData.items; if (!items) return;
      for (var i = 0; i < items.length; i++) {
        if (items[i].type && items[i].type.indexOf('image/') === 0) {
          var f = items[i].getAsFile();
          if (f) { handleFile(f, '剪贴板截图-' + new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19) + '.png'); }
          break;
        }
      }
    });

    // 滑块
    function sliderUI(range, out) {
      var min = parseFloat(range.min), max = parseFloat(range.max), v = parseFloat(range.value);
      out.textContent = v.toFixed(2);
      range.style.setProperty('--fill', ((v - min) / (max - min) * 100).toFixed(1) + '%');
    }
    el.confRange.addEventListener('input', function () {
      sliderUI(el.confRange, el.confOut);
      if (state.hasResult && state.image) scheduleAutoDetect();
    });
    el.iouRange.addEventListener('input', function () {
      sliderUI(el.iouRange, el.iouOut);
      if (state.hasResult && state.image) scheduleAutoDetect();
    });
    sliderUI(el.confRange, el.confOut); sliderUI(el.iouRange, el.iouOut);

    el.detectBtn.addEventListener('click', function () { requestDetect(); });
    el.clearBtn.addEventListener('click', clearAll);
    el.downloadImageBtn.addEventListener('click', downloadAnnotated);
    el.downloadJsonBtn.addEventListener('click', downloadJson);
    window.addEventListener('keydown', function (ev) {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === 'Enter') { ev.preventDefault(); requestDetect(); }
    });
    syncButtons();
  }

  function syncButtons() {
    el.detectBtn.disabled = !(state.ready && state.image) || state.busy;
    el.clearBtn.disabled = !state.image && !state.hasResult;
    el.downloadImageBtn.disabled = !state.hasResult;
    el.downloadJsonBtn.disabled = !state.hasResult;
    el.confRange.disabled = false; el.iouRange.disabled = false;
  }

  function setModelState(kind, title, sub) {
    el.modelStateBox.classList.remove('ready', 'error');
    if (kind === 'ready') el.modelStateBox.classList.add('ready');
    if (kind === 'error') el.modelStateBox.classList.add('error');
    el.modelStateText.textContent = title;
    if (sub !== undefined) el.modelStateSub.textContent = sub;
  }
  function setLoadProgress(p, done) {
    el.loadBarFill.style.width = Math.max(0, Math.min(100, p)) + '%';
    if (done) el.loadBar.classList.add('done'); else el.loadBar.classList.remove('done');
  }

  var toastTimer = null;
  function toast(msg) {
    var t = $('toast'); if (!t) { t = document.createElement('div'); t.id = 'toast'; t.className = 'toast'; document.body.appendChild(t); }
    t.textContent = msg; t.classList.add('show');
    clearTimeout(toastTimer); toastTimer = setTimeout(function () { t.classList.remove('show'); }, 2600);
  }

  // ------------------------------------------------------------------ 模型加载
  async function fetchModelWithProgress(url, onProgress) {
    var resp = await fetch(url, { cache: 'force-cache' });
    if (!resp.ok) throw new Error('模型下载失败 HTTP ' + resp.status);
    var total = parseInt(resp.headers.get('Content-Length') || '0', 10);
    if (!resp.body || !resp.body.getReader) return new Uint8Array(await resp.arrayBuffer());
    var reader = resp.body.getReader();
    var chunks = [], received = 0;
    while (true) {
      var r = await reader.read();
      if (r.done) break;
      chunks.push(r.value); received += r.value.length;
      if (onProgress) onProgress(received, total);
    }
    var out = new Uint8Array(received), off = 0;
    for (var i = 0; i < chunks.length; i++) { out.set(chunks[i], off); off += chunks[i].length; }
    return out;
  }

  // 在线版：模型与原生 ONNX Runtime 都在 sdyserver 上，页面只需确认服务已就绪。
  async function initServerRuntime(t0) {
    try {
      setModelState('loading', '正在连接 sdyserver 推理服务…', '在线版：服务端原生 ONNX Runtime · 无需下载模型');
      setLoadProgress(18, false);
      await nextPaint();
      var resp = await fetch((CFG.apiBase || './api/') + 'health', { cache: 'no-store' });
      var h = await resp.json();
      if (!resp.ok || !h.ready) throw new Error(h.error || ('服务暂时不可用 HTTP ' + resp.status));
      state.serverInfo = h; state.modelBytes = h.modelBytes || 0;
      state.ready = true; state.loading = false; state.readyMs = performance.now() - t0;
      setLoadProgress(100, true);
      setModelState('ready', '模型已就绪 · 服务端加速', (h.runtimeShort || 'ONNX Runtime · CPU') + ' · YOLOv8s 六类权重 ' + fmtBytes(state.modelBytes) + ' · 输入 ' + h.inputSize + '×' + h.inputSize + ' · ' + h.intraOpThreads + ' 线程 · 页面就绪 ' + (state.readyMs / 1000).toFixed(2) + ' s');
      syncButtons();
      return true;
    } catch (err) {
      console.error('[PCB] server model init failed', err);
      state.ready = false; state.loading = false;
      setModelState('error', '服务端模型未就绪', '无法连接 sdyserver 检测服务：' + String(err && err.message ? err.message : err));
      setLoadProgress(100, false);
      el.resultMeta.textContent = '模型未就绪'; el.resultMeta.className = 'result-meta warn';
      syncButtons();
      return false;
    }
  }

  async function initRuntime() {
    var t0 = performance.now();
    if (CFG.mode === 'server') return initServerRuntime(t0);
    try {
      if (!window.ort || !window.ort.InferenceSession) throw new Error('ONNX Runtime Web 未正确载入');
      setModelState('loading', '正在准备推理环境…', CFG.mode === 'offline' ? '离线单文件：正在解码内嵌的模型与 WASM' : '在线版：正在从 ssw 获取模型文件');
      setLoadProgress(3, false);
      await nextPaint();
      ort.env.logLevel = 'error';
      ort.env.wasm.numThreads = 1;      // 静态页面未启用跨源隔离，使用单线程 WASM
      ort.env.wasm.simd = true;
      ort.env.wasm.proxy = false;

      var modelBytes;
      if (CFG.mode === 'offline') {
        var mjsB64 = $('mjs-data').textContent;
        var wasmB64 = $('wasm-data').textContent;
        var modelB64 = $('model-data').textContent;
        var mjsBytes = base64ToBytes(mjsB64);
        setLoadProgress(8, false);
        await nextPaint();
        var wasmBytes = base64ToBytes(wasmB64);
        setLoadProgress(18, false);
        await nextPaint();
        var mjsUrl = URL.createObjectURL(new Blob([mjsBytes], { type: 'text/javascript' }));
        var wasmUrl = URL.createObjectURL(new Blob([wasmBytes], { type: 'application/wasm' }));
        ort.env.wasm.wasmBinary = wasmBytes;
        ort.env.wasm.wasmPaths = { mjs: mjsUrl, wasm: wasmUrl };
        state._blobUrls = [mjsUrl, wasmUrl];
        setLoadProgress(24, false);
        await nextPaint();
        modelBytes = base64ToBytes(modelB64);
        state.modelBytes = modelBytes.length;
        setLoadProgress(46, false);
      } else {
        // ORT resolves a relative wasmPaths against its own script directory,
        // so hand it an absolute URL based on the page location.
        ort.env.wasm.wasmPaths = new URL(CFG.assetBase || './assets/', location.href).href;
        var base = CFG.assetBase || './assets/';
        modelBytes = await fetchModelWithProgress(CFG.modelUrl || (base + 'pcb_yolov8s_768.onnx'), function (got, total) {
          var frac = total ? got / total : Math.min(1, got / 42700000);
          setLoadProgress(4 + frac * 46, false);
        });
        state.modelBytes = modelBytes.length;
        setLoadProgress(52, false);
      }
      await nextPaint();
      setModelState('loading', '正在初始化 ONNX 会话…', '模型 ' + fmtBytes(state.modelBytes) + ' · 固定输入 768 × 768 · 首次初始化稍慢');
      state.session = await ort.InferenceSession.create(modelBytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      state.ready = true; state.loading = false; state.readyMs = performance.now() - t0;
      setLoadProgress(100, true);
      setModelState('ready', '模型已就绪 · 可以开始检测', 'YOLOv8s 六类权重 ' + fmtBytes(state.modelBytes) + ' · 768×768 · WASM 单线程 · ' + (state.readyMs / 1000).toFixed(1) + ' s');
      syncButtons();
      return true;
    } catch (err) {
      console.error('[PCB] model init failed', err);
      state.ready = false; state.loading = false;
      setModelState('error', '模型加载失败', String(err && err.message ? err.message : err));
      setLoadProgress(100, false);
      el.resultMeta.textContent = '模型未就绪'; el.resultMeta.className = 'result-meta warn';
      syncButtons();
      return false;
    }
  }

  // ------------------------------------------------------------------ 图像载入与显示
  function revokeImageUrl() {
    if (state.imageObjectUrl) { try { URL.revokeObjectURL(state.imageObjectUrl); } catch (e) {} state.imageObjectUrl = null; }
  }

  function handleFile(file, customName) {
    if (!file) return;
    var okType = file.type ? /^image\//.test(file.type) : /\.(jpe?g|png|webp|bmp)$/i.test(file.name || '');
    if (!okType) { toast('请选择 JPG / PNG / WEBP / BMP 图像'); return; }
    if (file.size > MAX_FILE) { toast('图像超过 20 MB，请压缩后再试'); return; }
    revokeImageUrl();
    var url = URL.createObjectURL(file);
    state.imageObjectUrl = url;
    state.sourceBlob = file; state.sourceType = file.type || 'application/octet-stream';
    Array.prototype.forEach.call(el.sampleGrid.children, function (x) { x.classList.remove('active'); });
    el.fileInfo.textContent = '已载入 · ' + (file.name || customName || '图像') + ' · ' + fmtBytes(file.size);
    el.fileInfo.classList.add('has-file');
    state.autoRun = true;
    loadImageFromSrc(url, customName || file.name || 'upload.png', 'upload');
  }

  function loadImageFromSrc(src, name, kind) {
    return new Promise(function (resolve) {
      var img = new Image();
      img.decoding = 'async';
      img.onload = function () {
        state.image = img; state.imageName = name; state.imageVersion += 1; state.detections = [];
        state.hasResult = false; state.elapsed = null;
        if (CFG.mode === 'server' && kind === 'sample' && /^data:image\//.test(src)) {
          state.sourceBlob = dataUrlToBlob(src); state.sourceType = state.sourceBlob.type || 'image/jpeg';
        }
        if (kind === 'sample') {
          el.fileInfo.textContent = '样例已载入 · ' + name;
          el.fileInfo.classList.add('has-file');
        }
        drawSource();
        resetResultForNewImage();
        syncButtons();
        resolve(true);
        if (state.autoRun) { state.autoRun = true; if (state.ready) requestDetect(); else setModelState('loading', '图像已载入，等待模型就绪…', '模型加载后会自动开始检测'); }
      };
      img.onerror = function () { toast('图像解码失败：请换一张 JPG / PNG / WEBP 图像'); resolve(false); };
      img.src = src;
    });
  }

  function sourceDisplaySize() {
    var w = state.image.naturalWidth, h = state.image.naturalHeight, k = Math.min(1, 1400 / Math.max(w, h));
    return { w: Math.max(1, Math.round(w * k)), h: Math.max(1, Math.round(h * k)) };
  }

  function drawSource() {
    var d = sourceDisplaySize();
    el.srcCanvas.width = d.w; el.srcCanvas.height = d.h;
    var ctx = el.srcCanvas.getContext('2d');
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(state.image, 0, 0, d.w, d.h);
    el.srcCanvas.hidden = false; el.srcWrap.classList.add('has-image');
    el.origDims.textContent = state.image.naturalWidth + ' × ' + state.image.naturalHeight + ' px';
  }

  function resetResultForNewImage() {
    el.resCanvas.hidden = true; el.resWrap.classList.remove('has-image');
    try { el.resCanvas.width = 1; el.resCanvas.height = 1; } catch (e) {}
    el.resPlaceholder.querySelector('span').textContent = state.ready ? '点击「开始检测」查看缺陷框与置信度' : '模型就绪后点击「开始检测」';
    el.resultMeta.className = 'result-meta'; el.resultMeta.textContent = '等待检测';
    el.boxBadge.textContent = '0 处'; updateTimingEmpty(); updateCountsZero(); renderDetailsEmpty('检测后在此列出每个缺陷框的类别、置信度与位置。');
    el.downloadImageBtn.disabled = true; el.downloadJsonBtn.disabled = true;
    clearTimeout(state.debounce);
  }

  function updateTimingEmpty() { ['tTotal', 'tPre', 'tInfer', 'tPost'].forEach(function (id) { el[id].textContent = '—'; }); }
  function updateCountsZero() {
    CLASSES.forEach(function (c) {
      $('cnt-' + c.key).textContent = '0';
      var card = $('classCard-' + c.key); card.className = 'class-card zero'; card.style.setProperty('--c', c.color);
    });
    el.countSummary.textContent = '尚未检测'; el.detailCount.textContent = '0 条';
  }
  function renderDetailsEmpty(msg) { el.detailBody.innerHTML = '<tr><td colspan="4" class="empty-row">' + msg + '</td></tr>'; }

  function clearAll() {
    revokeImageUrl();
    state.image = null; state.imageVersion += 1; state.detections = []; state.hasResult = false; state.elapsed = null; state.busy = false; state.pending = false;
    state.sourceBlob = null; state.sourceType = ''; state.serverWallMs = 0; state.uploadMode = ''; state.uploadBytes = 0; state.uploadChunks = 0;
    el.fileInput.value = ''; el.fileInfo.textContent = '尚未选择文件'; el.fileInfo.classList.remove('has-file');
    el.srcCanvas.hidden = true; el.srcWrap.classList.remove('has-image'); el.srcCanvas.width = 1; el.srcCanvas.height = 1;
    el.origDims.textContent = '—'; el.resWrap.classList.remove('busy');
    resetResultForNewImage();
    el.resPlaceholder.querySelector('span').textContent = '点击「开始检测」查看缺陷框与置信度';
    el.resultMeta.textContent = '等待输入图像';
    Array.prototype.forEach.call(el.sampleGrid.children, function (x) { x.classList.remove('active'); });
    clearTimeout(state.debounce); syncButtons();
  }

  // ------------------------------------------------------------------ 预处理 / 后处理
  function preprocess(img, size) {
    var w = img.naturalWidth, h = img.naturalHeight;
    var gain = Math.min(size / w, size / h);
    var nw = Math.round(w * gain), nh = Math.round(h * gain);
    var padX = (size - nw) / 2, padY = (size - nh) / 2;
    var cv = document.createElement('canvas'); cv.width = size; cv.height = size;
    var ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = 'rgb(114,114,114)'; ctx.fillRect(0, 0, size, size);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, padX, padY, nw, nh);
    var rgba = ctx.getImageData(0, 0, size, size).data;
    var area = size * size, f = new Float32Array(area * 3);
    for (var i = 0, j = 0; j < area; i += 4, j++) {
      f[j] = rgba[i] / 255.0; f[area + j] = rgba[i + 1] / 255.0; f[2 * area + j] = rgba[i + 2] / 255.0;
    }
    return { tensor: new ort.Tensor('float32', f, [1, 3, size, size]), meta: { origW: w, origH: h, gain: gain, padX: padX, padY: padY, size: size } };
  }

  function iou(a, b) {
    var ix1 = Math.max(a.x1, b.x1), iy1 = Math.max(a.y1, b.y1);
    var ix2 = Math.min(a.x2, b.x2), iy2 = Math.min(a.y2, b.y2);
    var iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1), inter = iw * ih;
    var ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua > 1e-9 ? inter / ua : 0;
  }

  // 输出已由导出图解码为 [1, 10, 12096]：前 4 行为 cx,cy,w,h（输入像素坐标），后 6 行为类别分数。
  function postprocess(raw, dims, meta, confTh, iouTh, maxDet) {
    var n = dims[2], stride = dims[1], nc = stride - 4, size = meta.size;
    var cands = [];
    for (var i = 0; i < n; i++) {
      var off = (4 * n) + i, best = raw[off], cls = 0;
      for (var c = 1; c < nc; c++) { var s = raw[(4 + c) * n + i]; if (s > best) { best = s; cls = c; } }
      if (best < confTh) continue;
      var cx = raw[i], cy = raw[n + i], bw = raw[2 * n + i], bh = raw[3 * n + i];
      var x1 = (cx - bw / 2 - meta.padX) / meta.gain, y1 = (cy - bh / 2 - meta.padY) / meta.gain;
      var x2 = (cx + bw / 2 - meta.padX) / meta.gain, y2 = (cy + bh / 2 - meta.padY) / meta.gain;
      x1 = Math.max(0, Math.min(meta.origW, x1)); y1 = Math.max(0, Math.min(meta.origH, y1));
      x2 = Math.max(0, Math.min(meta.origW, x2)); y2 = Math.max(0, Math.min(meta.origH, y2));
      if (x2 - x1 < 0.5 || y2 - y1 < 0.5) continue;
      cands.push({ cls: cls, score: best, x1: x1, y1: y1, x2: x2, y2: y2 });
    }
    cands.sort(function (a, b) { return b.score - a.score; });
    var sup = new Uint8Array(cands.length), keep = [];
    for (var a = 0; a < cands.length; a++) {
      if (sup[a]) continue;
      var cur = cands[a]; keep.push(cur);
      if (keep.length >= (maxDet || 300)) break;
      for (var b = a + 1; b < cands.length; b++) {
        if (sup[b] || cands[b].cls !== cur.cls) continue;
        if (iou(cur, cands[b]) > iouTh) sup[b] = 1;
      }
    }
    return keep;
  }

  // ------------------------------------------------------------------ 检测主流程
  function requestDetect() {
    if (!state.image) { toast('请先上传一张 PCB 图像，或点击上方测试样例'); return; }
    if (!state.ready) { state.autoRun = true; toast('模型仍在加载，就绪后会自动检测'); return; }
    if (state.busy) { state.pending = true; return; }
    detectCurrent();
  }
  function scheduleAutoDetect() {
    clearTimeout(state.debounce);
    state.debounce = setTimeout(function () { if (state.image && state.ready) requestDetect(); }, 180);
  }

  function dataUrlToBlob(dataUrl) {
    var parts = dataUrl.split(','), mime = (parts[0].match(/data:([^;]+)/) || [])[1] || 'image/jpeg';
    var bin = atob(parts[1]), bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Blob([bytes], { type: mime });
  }
  function makeUploadId() {
    var a = new Uint8Array(12);
    if (window.crypto && crypto.getRandomValues) crypto.getRandomValues(a); else for (var i = 0; i < a.length; i++) a[i] = Math.floor(Math.random() * 256);
    var s = ''; for (var j = 0; j < a.length; j++) s += ('0' + a[j].toString(16)).slice(-2);
    return 'up' + Date.now().toString(36) + s;
  }

  // 在线版坚持无损上传原始字节：≤650 KB 单请求直传；更大的原图在浏览器按 768 KB 分片，
  // 逐片 POST（每片低于 Nginx 默认 1 MB 限制），服务端在内存中按序重组原始文件后再推理。
  // 不缩放、不重编码、不丢字节；服务端最终返回的 width/height 即原图尺寸。
  async function prepareServerUpload(img) {
    var blob = state.sourceBlob;
    if (!blob) throw new Error('原始图像数据不可用，请重新载入图像');
    if (blob.size > 20 * 1024 * 1024) throw new Error('在线版单张原图上限为 20 MB');
    return { blob: blob, type: state.sourceType || blob.type || 'application/octet-stream', width: img.naturalWidth, height: img.naturalHeight, compressed: false };
  }

  async function detectCurrent() {
    if (!state.ready || !state.image) return;
    if (state.busy) { state.pending = true; return; }
    state.busy = true; state.pending = false;
    var version = state.imageVersion, img = state.image;
    var conf = parseFloat(el.confRange.value), iouTh = parseFloat(el.iouRange.value);
    el.resWrap.classList.add('busy'); el.detectBtn.classList.add('busy'); el.detectBtnText.textContent = '检测中…';
    el.resultMeta.className = 'result-meta'; el.resultMeta.textContent = '正在推理…'; syncButtons();
    try {
      await nextPaint();
      var t0 = performance.now();
      var dets;
      if (CFG.mode === 'server') {
        var payload = await prepareServerUpload(img);
        var api = (CFG.apiBase || './api/') + 'detect?conf=' + encodeURIComponent(conf.toFixed(2)) + '&iou=' + encodeURIComponent(iouTh.toFixed(2));
        var blob = payload.blob, data = null;
        var DIRECT_MAX = 650 * 1024, CHUNK_BYTES = 768 * 1024;
        if (blob.size <= DIRECT_MAX) {
          var resp = await fetch(api, { method: 'POST', headers: { 'Content-Type': payload.type || 'application/octet-stream' }, body: blob, cache: 'no-store' });
          try { data = await resp.json(); } catch (parseErr) { data = null; }
          if (!resp.ok || !data || !data.ok) throw new Error((data && data.error) || ('服务端检测失败 HTTP ' + resp.status));
          state.uploadMode = data.uploadMode || 'direct-lossless'; state.uploadBytes = blob.size; state.uploadChunks = 1;
        } else {
          var uploadId = makeUploadId(), total = Math.ceil(blob.size / CHUNK_BYTES);
          for (var ci = 0; ci < total; ci++) {
            if (version !== state.imageVersion) { state.pending = true; return; }
            var part = blob.slice(ci * CHUNK_BYTES, Math.min(blob.size, (ci + 1) * CHUNK_BYTES));
            var cr = await fetch(api, { method: 'POST', cache: 'no-store', body: part, headers: { 'Content-Type': payload.type || 'application/octet-stream', 'X-Upload-Id': uploadId, 'X-Chunk-Index': String(ci), 'X-Chunk-Total': String(total) } });
            var cj = null; try { cj = await cr.json(); } catch (parseErr2) { cj = null; }
            if (!cr.ok || !cj || !cj.ok) throw new Error((cj && cj.error) || ('原图分片上传失败 HTTP ' + cr.status));
            if (ci < total - 1) {
              if (cj.partial !== true) throw new Error('服务端分片响应异常');
              el.resultMeta.textContent = '正在无损上传原图 ' + Math.round((ci + 1) / total * 100) + '%…';
            } else { data = cj; }
          }
          state.uploadMode = data.uploadMode || 'chunked-lossless'; state.uploadBytes = blob.size; state.uploadChunks = total;
        }
        if (version !== state.imageVersion) { state.pending = true; return; }
        var tEnd = performance.now();
        var sx = img.naturalWidth / data.width, sy = img.naturalHeight / data.height;
        dets = (data.detections || []).map(function (d) {
          return { cls: d.class_id, score: d.confidence, x1: d.bbox[0] * sx, y1: d.bbox[1] * sy, x2: d.bbox[2] * sx, y2: d.bbox[3] * sy };
        });
        state.elapsed = { pre: data.elapsed_ms.preprocess, infer: data.elapsed_ms.infer, post: data.elapsed_ms.postprocess, total: tEnd - t0 };
        state.serverWallMs = data.serverWallMs || data.elapsed_ms.total;
        state.serverInfo = state.serverInfo || {};
        state.serverInfo.lastRuntime = data.runtime;
      } else {
        var pp = preprocess(img, IMGSZ);
        var t1 = performance.now();
        var feeds = {}; feeds[state.session.inputNames[0]] = pp.tensor;
        var outputs = await state.session.run(feeds);
        if (version !== state.imageVersion) { state.pending = true; return; }
        var t2 = performance.now();
        var out = outputs[state.session.outputNames[0]];
        dets = postprocess(out.data, out.dims, pp.meta, conf, iouTh, 300);
        var t3 = performance.now();
        state.elapsed = { pre: t1 - t0, infer: t2 - t1, post: t3 - t2, total: t3 - t0 };
      }
      state.detections = dets; state.hasResult = true;
      state.lastConf = conf; state.lastIou = iouTh;
      drawResult(); updateResultUI();
    } catch (err) {
      console.error('[PCB] detection failed', err);
      el.resultMeta.className = 'result-meta warn'; el.resultMeta.textContent = '检测失败：' + (err && err.message ? err.message : err);
      toast('检测失败，请重试或清空后重新载入图像');
    } finally {
      state.busy = false; el.resWrap.classList.remove('busy'); el.detectBtn.classList.remove('busy'); el.detectBtnText.textContent = '开始检测'; syncButtons();
      if (state.pending) { state.pending = false; if (state.ready && state.image) detectCurrent(); }
    }
  }

  // ------------------------------------------------------------------ 结果绘制
  function roundRectPath(ctx, x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h); ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r); ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y); ctx.closePath();
  }
  function hexToRgba(hex, a) {
    var n = parseInt(hex.slice(1), 16); return 'rgba(' + ((n >> 16) & 255) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')';
  }

  function drawResult() {
    var img = state.image, d = sourceDisplaySize();
    var cv = el.resCanvas; cv.width = d.w; cv.height = d.h;
    var ctx = cv.getContext('2d');
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, d.w, d.h);
    var sx = d.w / img.naturalWidth, sy = d.h / img.naturalHeight;
    var minD = Math.min(d.w, d.h);
    var lw = Math.max(2, Math.round(minD / 230)), fs = Math.max(11, Math.round(minD * 0.022));
    var dets = state.detections;
    // 低分先画、高分后画，避免高分框被低分框遮挡
    for (var i = dets.length - 1; i >= 0; i--) {
      var o = dets[i], c = CLASSES[o.cls] || CLASSES[0];
      var x = o.x1 * sx, y = o.y1 * sy, w = (o.x2 - o.x1) * sx, h = (o.y2 - o.y1) * sy;
      ctx.save();
      ctx.fillStyle = hexToRgba(c.color, 0.10); ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = c.color; ctx.lineWidth = lw; ctx.shadowColor = c.color; ctx.shadowBlur = lw * 2.2;
      ctx.strokeRect(x, y, w, h);
      ctx.restore();

      var label = c.zh + ' ' + (o.score * 100).toFixed(1) + '%';
      ctx.save();
      ctx.font = '700 ' + fs + 'px "Microsoft YaHei UI","Microsoft YaHei","PingFang SC",sans-serif';
      var tw = ctx.measureText(label).width, ph = fs + 8, pw = tw + 14;
      var px = x, py = y - ph - 2; if (py < 2) py = y + 2;
      if (px + pw > d.w - 1) px = d.w - pw - 1; if (px < 1) px = 1;
      ctx.fillStyle = c.color; roundRectPath(ctx, px, py, pw, ph, 4); ctx.fill();
      ctx.fillStyle = '#06151f'; ctx.textBaseline = 'middle'; ctx.fillText(label, px + 7, py + ph / 2 + 0.5);
      ctx.restore();
    }
    cv.hidden = false; el.resWrap.classList.add('has-image');
  }

  function counts6() {
    var counts = [0, 0, 0, 0, 0, 0];
    state.detections.forEach(function (d) { counts[d.cls] += 1; });
    return counts;
  }

  function updateResultUI() {
    var dets = state.detections, counts = counts6(), elapsed = state.elapsed;
    var total = dets.length;
    el.boxBadge.textContent = total + ' 处';
    el.resultMeta.className = 'result-meta ' + (total ? 'ok' : 'warn');
    el.resultMeta.textContent = total ? ('检测完成 · 检出 ' + total + ' 处 · ' + fmtMs(elapsed.total)) : ('当前阈值下未检出缺陷 · ' + fmtMs(elapsed.total));
    el.tTotal.textContent = fmtMs(elapsed.total); el.tPre.textContent = fmtMs(elapsed.pre); el.tInfer.textContent = fmtMs(elapsed.infer); el.tPost.textContent = fmtMs(elapsed.post);
    el.tBackend.textContent = CFG.mode === 'server' ? ('服务端 CPU · ' + ((state.serverInfo && state.serverInfo.intraOpThreads) || 6) + ' 线程') : 'WASM · 单线程';
    var kinds = 0, avg = 0;
    CLASSES.forEach(function (c, i) {
      var n = counts[i]; if (n) { kinds++; avg += dets.reduce(function (s, d) { return s + (d.cls === i ? d.score : 0); }, 0); }
      $('cnt-' + c.key).textContent = String(n);
      var card = $('classCard-' + c.key); card.className = 'class-card ' + (n ? 'hit pop' : 'zero');
    });
    if (total) avg = avg / total;
    el.countSummary.textContent = total ? ('共检出 ' + total + ' 处 · 涉及 ' + kinds + ' / 6 类 · 平均置信度 ' + (avg * 100).toFixed(1) + '%') : '未检出缺陷，可尝试降低置信度阈值';
    el.detailCount.textContent = dets.length + ' 条';
    if (!dets.length) {
      renderDetailsEmpty('当前阈值下未检出缺陷。可尝试降低置信度阈值后重检；单张图片的结果不代表整板质量结论。');
    } else {
      var rows = '';
      dets.forEach(function (d, i) {
        var c = CLASSES[d.cls];
        rows += '<tr><td class="idx">' + String(i + 1).padStart(2, '0') + '</td>' +
          '<td class="cls-cell"><span class="pill" style="--c:' + c.color + '"><i></i>' + c.zh + '<small>' + c.en + '</small></span></td>' +
          '<td class="conf-cell"><div class="conf-wrap"><div class="conf-bar"><i style="width:' + (d.score * 100).toFixed(1) + '%"></i></div><span class="conf-val">' + (d.score * 100).toFixed(1) + '%</span></div></td>' +
          '<td><span class="coord">' + Math.round(d.x1) + ', ' + Math.round(d.y1) + ', ' + Math.round(d.x2) + ', ' + Math.round(d.y2) + '</span></td></tr>';
      });
      el.detailBody.innerHTML = rows;
    }
    syncButtons();
  }

  // ------------------------------------------------------------------ 导出
  function safeStem() { return stripExt(state.imageName).replace(/[\\/:*?"<>|]/g, '_') || 'pcb'; }
  function downloadBlob(blob, name) {
    var a = document.createElement('a'), url = URL.createObjectURL(blob);
    a.href = url; a.download = name; document.body.appendChild(a); a.click();
    setTimeout(function () { URL.revokeObjectURL(url); a.remove(); }, 500);
  }
  function downloadAnnotated() {
    if (!state.hasResult || el.resCanvas.hidden) return;
    el.resCanvas.toBlob(function (blob) { if (blob) downloadBlob(blob, safeStem() + '_detected.png'); else toast('导出图片失败'); }, 'image/png');
  }
  function exportPayload() {
    var counts = {};
    counts6().forEach(function (n, i) { counts[CLASSES[i].key] = n; });
    return {
      image: state.imageName, imageWidth: state.image.naturalWidth, imageHeight: state.image.naturalHeight,
      model: 'YOLOv8s (DeepPCB 6-class)', weights: 'pcb_v8s_100 best.pt @ epoch 79',
      runtime: CFG.mode === 'server' ? ((state.serverInfo && (state.serverInfo.lastRuntime || state.serverInfo.runtime)) || 'ONNX Runtime CPU · sdyserver') : 'ONNX Runtime Web 1.23.2 / WASM',
      inputSize: [IMGSZ, IMGSZ], confThreshold: state.lastConf, iouThreshold: state.lastIou,
      elapsedMs: { preprocess: +state.elapsed.pre.toFixed(1), inference: +state.elapsed.infer.toFixed(1), postprocess: +state.elapsed.post.toFixed(1), total: +state.elapsed.total.toFixed(1) },
      serverWallMs: +Number(state.serverWallMs || 0).toFixed(1),
      uploadMode: state.uploadMode || '', uploadBytes: state.uploadBytes || 0, uploadChunks: state.uploadChunks || 0,
      totalDefects: state.detections.length, countsByClass: counts,
      detections: state.detections.map(function (d, i) {
        return { id: i + 1, class: CLASSES[d.cls].en, classZh: CLASSES[d.cls].zh, confidence: +d.score.toFixed(4), bbox: [Math.round(d.x1), Math.round(d.y1), Math.round(d.x2), Math.round(d.y2)] };
      }),
      note: '教学演示结果，仅供辅助检视，不构成质量放行依据；无缺陷模板上可能存在误报。'
    };
  }
  function downloadJson() {
    if (!state.hasResult) return;
    var blob = new Blob([JSON.stringify(exportPayload(), null, 2)], { type: 'application/json;charset=utf-8' });
    downloadBlob(blob, safeStem() + '_detections.json');
  }

  // ------------------------------------------------------------------ 接口 / 自动自检
  async function selfTest(which) {
    var samples = CFG.samples || [], idxs = [];
    if (which === 'all') { for (var i = 0; i < samples.length; i++) idxs.push(i); } else { idxs.push(parseInt(which, 10) || 0); }
    var results = [];
    for (var k = 0; k < idxs.length; k++) {
      var s = samples[idxs[k]];
      state.autoRun = false;
      var ok = await loadImageFromSrc(s.src, s.filename, 'sample');
      if (!ok) { results.push({ sample: s.filename, status: 'load_error' }); continue; }
      await detectCurrent();
      while (state.busy) await new Promise(function (r) { setTimeout(r, 30); });
      var counts = {}; counts6().forEach(function (n, j) { counts[CLASSES[j].key] = n; });
      results.push({
        sample: s.filename, status: state.hasResult ? 'ok' : 'detect_failed', total: state.detections.length, counts: counts,
        conf: state.lastConf, iou: state.lastIou,
        elapsedMs: state.elapsed ? { pre: +state.elapsed.pre.toFixed(1), infer: +state.elapsed.infer.toFixed(1), post: +state.elapsed.post.toFixed(1), total: +state.elapsed.total.toFixed(1) } : null,
        detections: state.detections.map(function (d) { return [CLASSES[d.cls].en, +d.score.toFixed(4), Math.round(d.x1), Math.round(d.y1), Math.round(d.x2), Math.round(d.y2)]; })
      });
    }
    var payload = { status: 'ok', mode: CFG.mode, readyMs: +state.readyMs.toFixed(0), modelBytes: state.modelBytes, results: results };
    document.documentElement.setAttribute('data-selftest', JSON.stringify(payload));
    document.title = 'SELFTEST_OK · PCB 缺陷检测工作台';
    return payload;
  }

  window.PCB_APP = {
    state: state, classes: CLASSES, preprocess: preprocess, postprocess: postprocess, counts6: counts6, exportPayload: exportPayload,
    loadImageFromSrc: loadImageFromSrc, detectCurrent: detectCurrent, clearAll: clearAll, selfTest: selfTest
  };

  async function boot() {
    initUI();
    var ok = await initRuntime();
    if (!ok) {
      document.documentElement.setAttribute('data-selftest', JSON.stringify({ status: 'model_init_failed', mode: CFG.mode }));
      return;
    }
    var q = new URLSearchParams(location.search);
    if (q.has('autotest')) {
      try { await selfTest(q.get('autotest') || '0'); }
      catch (err) { console.error(err); document.documentElement.setAttribute('data-selftest', JSON.stringify({ status: 'selftest_error', message: String(err && err.stack || err) })); }
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
