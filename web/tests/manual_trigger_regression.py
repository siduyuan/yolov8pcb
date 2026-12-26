# -*- coding: utf-8 -*-
"""回归：上传/样例只载入图像，首次推理必须点击“开始检测”；已有结果后滑块仍自动重检。

作者：孙德勇（2023203754）
依赖：pip install playwright（使用本机 Chrome）。
用法（项目根目录）：python web/tests/manual_trigger_regression.py
结果同时写入 web/manual-trigger-report.json。
"""
import json
import os
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
ONLINE = "https://ssw.sdy20h.cn/yolov8/"
DEMO = ROOT / "demo" / "PCB_demo_6classes.jpg"
OUT = ROOT / "web" / "manual-trigger-report.json"
CHROME = os.environ.get("CHROME_PATH", r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def attach(page):
    errors, failed = [], []
    page.on("pageerror", lambda e: errors.append("pageerror: " + str(e)))
    page.on("console", lambda m: errors.append("console.error: " + m.text) if m.type == "error" else None)
    page.on("requestfailed", lambda r: failed.append(r.url + " :: " + str(r.failure)))
    return errors, failed


def wait_idle(page, timeout=30000):
    page.wait_for_function("() => !PCB_APP.state.busy && !PCB_APP.state.loading", timeout=timeout)


with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=CHROME, headless=True, args=["--disable-gpu", "--no-sandbox", "--allow-file-access-from-files"])
    report = {"status": "passed", "online": {}, "offline": {}}

    # ------------------------------------------------------------------ 在线版
    ctx = browser.new_context(viewport={"width": 1480, "height": 1250}, locale="zh-CN")
    page = ctx.new_page()
    errors, failed = attach(page)
    detect_requests = []
    page.on("request", lambda r: detect_requests.append(r.url) if "/api/detect" in r.url else None)
    page.goto(ONLINE, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_function("() => window.PCB_APP && PCB_APP.state.ready", timeout=60000)
    assert page.locator("#detectBtn").is_disabled()
    page.set_input_files("#fileInput", str(DEMO))
    page.wait_for_function("() => PCB_APP.state.imageName === 'PCB_demo_6classes.jpg' && !PCB_APP.state.loading", timeout=30000)
    page.wait_for_timeout(1200)
    before = page.evaluate("({image:PCB_APP.state.imageName,hasResult:PCB_APP.state.hasResult,detections:PCB_APP.state.detections.length,ready:PCB_APP.state.ready,meta:document.getElementById('resultMeta').textContent,btnDisabled:document.getElementById('detectBtn').disabled,btnText:document.getElementById('detectBtnText').textContent})")
    assert before["hasResult"] is False and before["detections"] == 0 and before["btnDisabled"] is False
    assert "请点击" in before["meta"] and before["btnText"] == "开始检测" and len(detect_requests) == 0
    report["online"]["after_upload"] = {"image": before["image"], "hasResult": before["hasResult"], "detect_requests": len(detect_requests), "meta": before["meta"], "button_disabled": before["btnDisabled"]}
    page.click("#detectBtn")
    page.wait_for_function("() => PCB_APP.state.hasResult && !PCB_APP.state.busy && PCB_APP.state.detections.length === 6", timeout=30000)
    after = page.evaluate("({total:PCB_APP.state.detections.length,elapsed:PCB_APP.exportPayload().elapsedMs,conf:PCB_APP.state.lastConf})")
    assert len(detect_requests) == 1
    report["online"]["after_click"] = {"total": after["total"], "elapsedMs": after["elapsed"], "detect_requests": len(detect_requests)}
    # 已有结果后，滑块仍应自动重检
    page.evaluate("() => { const r=document.getElementById('confRange'); r.value='0.90'; r.dispatchEvent(new Event('input',{bubbles:true})); }")
    page.wait_for_function("() => PCB_APP.state.lastConf === 0.9 && PCB_APP.state.hasResult && !PCB_APP.state.busy", timeout=30000)
    page.wait_for_timeout(500)
    slider = page.evaluate("({total:PCB_APP.state.detections.length,conf:PCB_APP.state.lastConf})")
    assert slider["conf"] == 0.9 and slider["total"] == 2 and len(detect_requests) == 2
    report["online"]["after_slider_conf_0_90"] = {"total": slider["total"], "detect_requests": len(detect_requests)}
    # 样例只载入、不推理；再次点击按钮后才推理
    page.evaluate("() => { PCB_APP.clearAll(); const r=document.getElementById('confRange'); r.value='0.25'; r.dispatchEvent(new Event('input',{bubbles:true})); }")
    page.locator(".sample-btn").first.click()
    page.wait_for_function("() => PCB_APP.state.imageName === '00041142_test.jpg' && !PCB_APP.state.busy", timeout=30000)
    page.wait_for_timeout(900)
    sample_before = page.evaluate("({hasResult:PCB_APP.state.hasResult,detections:PCB_APP.state.detections.length,btnDisabled:document.getElementById('detectBtn').disabled,meta:document.getElementById('resultMeta').textContent})")
    assert sample_before["hasResult"] is False and sample_before["detections"] == 0 and sample_before["btnDisabled"] is False and len(detect_requests) == 2
    page.click("#detectBtn")
    page.wait_for_function("() => PCB_APP.state.hasResult && !PCB_APP.state.busy && PCB_APP.state.detections.length === 6", timeout=30000)
    assert len(detect_requests) == 3
    report["online"]["sample_then_click"] = {"sample": "00041142_test.jpg", "before_click_hasResult": sample_before["hasResult"], "before_click_detect_requests": 2, "after_click_total": 6, "after_click_detect_requests": 3}
    report["online"]["console_errors"] = errors
    report["online"]["failed_requests"] = failed
    assert not errors and not failed
    ctx.close()

    # ------------------------------------------------------------------ 离线版
    ctx = browser.new_context(viewport={"width": 1480, "height": 1250}, locale="zh-CN")
    page = ctx.new_page()
    errors, failed = attach(page)
    offline = ROOT / "web" / "offline" / "PCB缺陷检测工作台-离线版.html"
    page.goto(offline.as_uri(), wait_until="load", timeout=120000)
    page.wait_for_function("() => window.PCB_APP && PCB_APP.state.ready", timeout=90000)
    page.set_input_files("#fileInput", str(DEMO))
    page.wait_for_function("() => PCB_APP.state.imageName === 'PCB_demo_6classes.jpg'", timeout=30000)
    page.wait_for_timeout(1800)
    before = page.evaluate("({hasResult:PCB_APP.state.hasResult,detections:PCB_APP.state.detections.length,btnDisabled:document.getElementById('detectBtn').disabled,meta:document.getElementById('resultMeta').textContent})")
    assert before["hasResult"] is False and before["detections"] == 0 and before["btnDisabled"] is False and "请点击" in before["meta"]
    report["offline"]["after_upload"] = {"hasResult": before["hasResult"], "detections": before["detections"], "button_disabled": before["btnDisabled"], "meta": before["meta"]}
    t0 = time.time()
    page.click("#detectBtn")
    page.wait_for_function("() => PCB_APP.state.hasResult && !PCB_APP.state.busy && PCB_APP.state.detections.length === 6", timeout=60000)
    after = page.evaluate("({total:PCB_APP.state.detections.length,elapsed:PCB_APP.exportPayload().elapsedMs})")
    report["offline"]["after_click"] = {"total": after["total"], "elapsedMs": after["elapsed"], "wallMs": round((time.time() - t0) * 1000, 1)}
    report["offline"]["console_errors"] = errors
    report["offline"]["failed_requests"] = failed
    assert not errors and not failed
    ctx.close()
    browser.close()

OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
print("MANUAL_TRIGGER_REGRESSION_OK")
