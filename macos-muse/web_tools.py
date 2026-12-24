"""WebSearch と WebFetch。

検索先は交換できる: HOUSHO_SEARCH_URL に SearXNG の URL を置くとそこだけを使う (失敗しても外部の検索には
流さない)。無ければ DuckDuckGo、結果が無ければ Bing の RSS。
"""
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request
from xml.etree import ElementTree

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/120.0 Safari/537.36")
CACHE_SECONDS = 600
_pages = {}


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.headers.get("Content-Type", ""), r.read(2_000_000).decode("utf-8", "replace"), r.geturl()


def html_to_text(src):
    src = re.sub(r"(?is)<(script|style|noscript|svg|head|template)\b[^>]*>.*?</\1>", " ", src)
    src = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|section|article)>", "\n", src)
    text = html.unescape(re.sub(r"<[^>]+>", " ", src))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"(?: ?\n ?)+", "\n", text).strip()


def extract(page):
    """(タイトル, 本文)。article か main に十分な量があれば、そこだけを本文にする"""
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", page)
    title = re.sub(r"\s+", " ", html.unescape(m.group(1))).strip() if m else ""
    for tag in ("article", "main"):
        blocks = re.findall(rf"(?is)<{tag}\b[^>]*>(.*?)</{tag}>", page)
        text = html_to_text(" ".join(blocks))
        if len(text) >= 500:
            return title, text
    body = re.sub(r"(?is)<(nav|footer|header|aside)\b[^>]*>.*?</\1>", " ", page)
    return title, html_to_text(body)


# ---------------------------------------------------------------- 検索

def _searxng(base, query):
    _, body, _ = _get(base.rstrip("/") + "/search?" + urllib.parse.urlencode({"q": query, "format": "json"}))
    return [(r.get("title", ""), r.get("url", ""), r.get("content", "")) for r in json.loads(body)["results"]]


def _ddg(query):
    _, page, _ = _get("https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query}))
    results = []
    for m in re.finditer(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>(.*?)(?=class="result__a"|\Z)',
                         page, re.DOTALL):
        href, title, rest = m.groups()
        if "duckduckgo.com/y.js" in href:
            continue
        href = html.unescape(href)
        target = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query).get("uddg", [href])[0]
        sn = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', rest, re.DOTALL)
        results.append((html_to_text(title), target, html_to_text(sn.group(1)) if sn else ""))
    return results


def _bing(query):
    _, page, _ = _get("https://www.bing.com/search?" + urllib.parse.urlencode({"format": "rss", "q": query}))
    return [(i.findtext("title") or "", i.findtext("link") or "", html_to_text(i.findtext("description") or ""))
            for i in ElementTree.fromstring(page).iter("item")]


def web_search(tools, query, limit=5):
    base = os.environ.get("HOUSHO_SEARCH_URL")
    results = _searxng(base, query) if base else (_ddg(query) or _bing(query))
    return "\n".join(f"{i}. {title}\n   {url}\n   {snippet[:300]}" for i, (title, url, snippet)
                     in enumerate(results[:max(1, int(limit))], 1)) or "検索結果なし"


# ---------------------------------------------------------------- 取得

def web_fetch(tools, url, offset=0, limit=8000, render=False):
    """render=True は JavaScript を実行してから本文を取る (ブラウザを使う)"""
    if not re.match(r"^https?://", url):
        return "エラー: http(s):// で始まるURLを指定してください"
    key = (url, bool(render))
    cached = _pages.get(key)
    if not cached or time.time() - cached[0] > CACHE_SECONDS:
        if render:
            import browser
            final, page = browser.render(url)
            title, text = extract(page)
        else:
            ctype, body, final = _get(url)
            if "html" in ctype.lower() or "<html" in body[:500].lower():
                title, text = extract(body)
            else:
                title, text = "", body
        if len(_pages) >= 32:
            _pages.pop(min(_pages, key=lambda k: _pages[k][0]))
        cached = _pages[key] = (time.time(), final, title, text)
    fetched, final, title, text = cached
    offset, limit = max(0, int(offset)), max(200, min(int(limit), 10000))
    part = text[offset:offset + limit]
    end = offset + len(part)
    head = (f"URL: {final}\nタイトル: {title}\n取得日時: {time.strftime('%Y-%m-%d %H:%M:%S %z', time.localtime(fetched))}\n"
            f"範囲: {offset}-{end} / {len(text)} 文字" + (f" (続きは offset={end})" if end < len(text) else ""))
    hint = "" if text or render else "\n本文が取れない。JavaScript が必要なページなら render=true"
    return f"{head}{hint}\n---\n{part}"
