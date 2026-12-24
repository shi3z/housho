"""Browser ツール (Playwright + インストール済みの Chrome)。

Playwright の同期 API は作ったスレッドからしか使えないので、専用のスレッドで全部の操作を行う。
ブラウザは利用者のふだんのプロファイルを使わない。HOUSHO_BROWSER_PROFILE にディレクトリを指定すると、
そのプロファイル (ログイン状態などを保持) を使う。
"""
import json
import os
import queue
import threading

ACTION_TIMEOUT = 15000  # ミリ秒
_jobs = queue.Queue()
_thread = None
_guard = threading.Lock()


def _worker():
    from playwright.sync_api import sync_playwright
    state = {"pw": None, "browser": None, "shared": None, "pages": {}}
    while True:
        fn, box, done = _jobs.get()
        try:
            if state["pw"] is None:
                state["pw"] = sync_playwright().start()
            box["result"] = fn(state)
        except BaseException as e:
            box["error"] = e
        done.set()


def _run(fn):
    global _thread
    with _guard:
        if _thread is None:
            _thread = threading.Thread(target=_worker, daemon=True)
            _thread.start()
    box, done = {}, threading.Event()
    _jobs.put((fn, box, done))
    done.wait()
    if "error" in box:
        raise RuntimeError(str(box["error"]).split("\nCall log:")[0][:600])
    return box["result"]


def _launch(state):
    if state["browser"] is None or not state["browser"].is_connected():
        state["browser"] = state["pw"].chromium.launch(channel="chrome")
    return state["browser"]


def _new_page(state):
    size = {"width": 1280, "height": 900}
    profile = os.environ.get("HOUSHO_BROWSER_PROFILE")
    if profile:
        if state["shared"] is None:
            state["shared"] = state["pw"].chromium.launch_persistent_context(
                os.path.expanduser(profile), channel="chrome", headless=True, viewport=size)
        return state["shared"].new_page()
    return _launch(state).new_context(viewport=size).new_page()


def _page(state, key):
    item = state["pages"].get(key)
    if item is None:
        raise RuntimeError("開いているページがない。先に action=open")
    return item["page"]


def _settle(page):
    """読み込み直後の空の画面を撮らないように、通信が落ち着くのを少し待つ (常時通信するページは打ち切る)"""
    try:
        page.wait_for_load_state("networkidle", timeout=3000)
    except Exception:
        pass
    page.wait_for_timeout(500)


def _summary(item):
    page = item["page"]
    errors, item["errors"] = item["errors"], []
    note = "\nページのエラー:\n" + "\n".join(errors[-5:]) if errors else ""
    return f"{page.title()} <{page.url}>{note}"


def _open(state, key, url):
    item = state["pages"].get(key)
    if item is None:
        page = _new_page(state)
        page.set_default_timeout(ACTION_TIMEOUT)
        item = state["pages"][key] = {"page": page, "errors": []}
        page.on("pageerror", lambda e, i=item: i["errors"].append(str(e)[:300]))
        page.on("console", lambda m, i=item: m.type == "error" and i["errors"].append(m.text[:300]))
    response = item["page"].goto(url, timeout=30000)
    _settle(item["page"])
    status = f"HTTP {response.status} " if response else ""
    return status + _summary(item)


def _close(state, key):
    item = state["pages"].pop(key, None)
    if item is None:
        return False
    page = item["page"]
    context = page.context
    page.close()
    if context is not state["shared"]:
        context.close()
    return True


def _action(state, key, action, url, selector, text, script, ms):
    if action == "open":
        if not url:
            raise RuntimeError("open には url が必要")
        return _open(state, key, url)
    if action == "close":
        return "閉じた" if _close(state, key) else "開いているページはない"
    page = _page(state, key)
    item = state["pages"][key]
    if action == "snapshot":
        return _summary(item) + "\n" + page.locator(selector or "body").aria_snapshot()
    if action == "screenshot":
        return ("png", _summary(item), page.screenshot(full_page=False))
    if action == "click":
        page.locator(selector).first.click()
        _settle(page)
        return "クリックした: " + _summary(item)
    if action == "type":
        page.locator(selector).first.fill(text or "")
        return "入力した: " + _summary(item)
    if action == "evaluate":
        return json.dumps(page.evaluate(script), ensure_ascii=False, default=str) + "\n" + _summary(item)
    if action == "wait":
        if selector:
            page.locator(selector).first.wait_for(timeout=ms or ACTION_TIMEOUT)
        else:
            page.wait_for_timeout(min(ms or 1000, 30000))
        return "待った: " + _summary(item)
    raise RuntimeError("action は open/snapshot/screenshot/click/type/evaluate/wait/close")


def browser_tool(tools, action, url=None, selector=None, text=None, script=None, ms=None):
    needs = {"click": selector, "type": selector, "evaluate": script}
    if action in needs and not needs[action]:
        return f"引数エラー: {action} には {'script' if action == 'evaluate' else 'selector'} が必要"
    result = _run(lambda state: _action(state, id(tools), action, url, selector, text, script, ms))
    if isinstance(result, tuple):
        import tempfile

        import toolkit
        _, summary, png = result
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            f.write(png)
            f.flush()
            image = toolkit._store(["-i", f.name], 1568)
        if tools.vision is False:
            return f"{summary}\nいまのモデルは画像を見られない。snapshot を使うこと"
        return toolkit.Media(f"画面 {summary}", [image], [f"画面 {summary}"[:120]])
    return result


def close(tools):
    """そのエージェントのページを閉じる"""
    if _thread is not None:
        _run(lambda state: _close(state, id(tools)))


def render(url):
    """JavaScript を実行した後の (URL, HTML)"""
    def fn(state):
        context = _launch(state).new_context()
        try:
            page = context.new_page()
            page.goto(url, timeout=30000)
            _settle(page)
            return page.url, page.content()
        finally:
            context.close()
    return _run(fn)
