#!/usr/bin/env python3
"""Real desktop VM: screenshot, input, save/restore, and the web page (needs docker, /dev/kvm, desktop.qcow2, playwright)."""
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cli"))
import vm as V  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
m = V.VM("desk-smoke", "one")
desk = None
try:
    t = time.time()
    m.ensure(desktop=True)
    print(f"created and booted in {time.time() - t:.0f}s")
    for _ in range(60):
        if m.run("pgrep -x chrome >/dev/null", record=False)[0] == 0:
            break
        time.sleep(2)
    time.sleep(6)
    shot = m.screen()
    open(os.path.join(out, "shot1.png"), "wb").write(shot)
    m.input("key", key="ctrl+l")
    m.input("type", text="data:text/html,<h1 style='font-size:90px'>日本語 OK 4713</h1>")
    m.input("key", key="Return")
    time.sleep(4)
    open(os.path.join(out, "shot2.png"), "wb").write(m.screen())
    t = time.time()
    m.save()
    assert m.state() == "saved"
    print(f"saved in {time.time() - t:.1f}s")
    token = m.desk_token()
    desk = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "cli", "vm_desk.py")])
    time.sleep(1)
    base = "http://127.0.0.1:8476"
    for bad in ("/", "/d/" + "x" * 43 + "/", "/d/" + token + "/../../../etc/passwd"):
        try:
            urllib.request.urlopen(base + bad, timeout=10)
            raise AssertionError("served " + bad[:20])
        except urllib.error.HTTPError as e:
            assert e.code == 404, e.code
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1280, "height": 860})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{base}/d/{token}/")                    # restores the saved VM
        page.wait_for_selector("canvas")
        time.sleep(5)
        page.screenshot(path=os.path.join(out, "web1.png"))
        page.locator("canvas").click(position={"x": 400, "y": 60})
        page.keyboard.press("Control+l")
        page.keyboard.type("data:text/plain,typed-from-the-web", delay=30)
        page.keyboard.press("Enter")
        time.sleep(4)
        page.screenshot(path=os.path.join(out, "web2.png"))
        assert not errors, errors
        b.close()
    print("state after the web visit:", m.state())
    print("PASSED")
finally:
    if desk:
        desk.terminate()
        desk.wait()
    m.destroy()
