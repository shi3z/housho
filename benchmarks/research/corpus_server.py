#!/usr/bin/env python3
"""Serves the fixed corpus (corpus.py) on six local ports with a simulated, deterministic latency per path.

    python3 corpus_server.py --base-port 18400 --questions OUT.json [--latency 0.3,1.5] [--log access.jsonl]

Loopback only. Every request is logged (time, host index, path, User-Agent, status); GET /__stats on host 0 returns
the counts per path, which is how a benchmark cell counts the HTTP requests that really arrived (independent of the
client's own counters). GET /__reset clears them. /search?q= on host 0 is the corpus's own site search: term overlap
over titles and text (lexical; no embedding).
"""
import argparse, json, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import html as htmllib

sys.dont_write_bytecode = True
import corpus

ap = argparse.ArgumentParser()
ap.add_argument("--base-port", type=int, default=18400)
ap.add_argument("--questions")
ap.add_argument("--latency", default="0.3,1.5")
ap.add_argument("--log")
A = ap.parse_args()
LO, HI = [float(x) for x in A.latency.split(",")]
PAGES, META = corpus.build(A.base_port)
if A.questions:
    json.dump(META, open(A.questions, "w"), indent=1, ensure_ascii=False)
LOCK = threading.Lock()
COUNTS = {}
AGENTS = set()
LOGF = open(A.log, "a") if A.log else None
T0 = time.time()

strip = lambda b: re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?s)<(script|style).*?</\1>", " ", b.decode("utf-8", "replace")))))
INDEX = []                                   # (url, title, text) of every HTML page, for the site search
for h, site in enumerate(PAGES):
    for path, (ct, data) in site.items():
        if ct.startswith("text/html") and not path.startswith(("/private/", "/c/")):
            m = re.search(r"<title>(.*?)</title>", data.decode("utf-8", "replace"))
            INDEX.append((META["origins"][h] + path, m.group(1) if m else path, strip(data).lower()))


def search(q):
    terms = [t for t in re.findall(r"[a-z0-9-]+", q.lower()) if len(t) > 1]
    scored = []
    for url, title, text in INDEX:
        s = sum((3 if t in title.lower() else 0) + min(3, text.count(t)) for t in terms)
        if s > 0:
            scored.append((-s, url, title))
    scored.sort()
    items = "\n".join("<li><a href=\"%s\">%s</a></li>" % (u, htmllib.escape(t)) for _, u, t in scored[:6]) or "<li>no result</li>"
    return ("<!DOCTYPE html>\n<html><head><title>Search: %s</title></head><body><h1>Search results</h1>\n<ol>\n%s\n</ol></body></html>\n" % (htmllib.escape(q), items)).encode()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    host_index = 0

    def log_message(self, *a):
        pass

    def reply(self, status, ct, body, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        key = "%d%s" % (self.host_index, u.path)
        if u.path == "/__stats":
            with LOCK:
                return self.reply(200, "application/json", json.dumps({"counts": COUNTS, "total": sum(COUNTS.values()), "user_agents": sorted(AGENTS)}).encode())
        if u.path == "/__reset":
            with LOCK:
                COUNTS.clear()
            return self.reply(200, "text/plain", b"ok\n")
        with LOCK:
            COUNTS[key] = COUNTS.get(key, 0) + 1
            AGENTS.add(self.headers.get("User-Agent", ""))
        site = PAGES[self.host_index]
        status = 200
        if u.path == "/search" and self.host_index == 0:
            time.sleep(corpus.latency(self.path, LO, HI))
            body, ct, extra = search(parse_qs(u.query).get("q", [""])[0]), "text/html; charset=utf-8", None
        elif u.path in site:
            ct, body = site[u.path]
            time.sleep(0.05 if u.path == "/robots.txt" else corpus.latency(u.path, LO, HI))
            extra = None
            if ct == "redirect":
                status, extra, ct, body = 302, {"Location": body.decode()}, "text/plain", b"moved\n"
        else:
            status, ct, body, extra = 404, "text/plain", b"not found\n", None
        if LOGF:
            with LOCK:
                LOGF.write(json.dumps({"t": round(time.time() - T0, 3), "host": self.host_index, "path": self.path, "status": status,
                                       "ua": self.headers.get("User-Agent", ""), "cookie": self.headers.get("Cookie", ""), "auth": self.headers.get("Authorization", "")}) + "\n")
                LOGF.flush()
        self.reply(status, ct, body, extra)


servers = []
for i in range(6):
    cls = type("H%d" % i, (H,), {"host_index": i})
    s = ThreadingHTTPServer(("127.0.0.1", A.base_port + i), cls)
    s.daemon_threads = True
    servers.append(s)
    threading.Thread(target=s.serve_forever, daemon=True).start()
print("corpus server ready on 127.0.0.1:%d-%d (latency %.2f-%.2f s)" % (A.base_port, A.base_port + 5, LO, HI), flush=True)
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    pass
