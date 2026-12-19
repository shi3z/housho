"""Reference implementation of the Tracker service. It exists to validate the hidden tests (it must pass all of
them) and is never shown to the agents."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime, timezone
from urllib.parse import parse_qs

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, salt BLOB, hash BLOB);
CREATE TABLE IF NOT EXISTS tokens(token TEXT PRIMARY KEY, user_id INTEGER);
CREATE TABLE IF NOT EXISTS projects(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, key TEXT UNIQUE, owner_id INTEGER, next_n INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS members(project_id INTEGER, user_id INTEGER, role TEXT, PRIMARY KEY(project_id, user_id));
CREATE TABLE IF NOT EXISTS issues(id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER, n INTEGER, key TEXT UNIQUE, title TEXT,
  description TEXT, status TEXT, assignee_id INTEGER, reporter_id INTEGER);
CREATE TABLE IF NOT EXISTS comments(id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, author_id INTEGER, body TEXT, created_at TEXT, edited INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS activity(id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER, actor_id INTEGER, action TEXT, issue_key TEXT,
  created_at TEXT, old TEXT, new TEXT);
"""
TRANSITIONS = {("open", "in_progress"), ("in_progress", "done"), ("in_progress", "open"), ("done", "open")}
STATUSES = ("open", "in_progress", "done")
HTTP = {200: "200 OK", 201: "201 Created", 204: "204 No Content", 400: "400 Bad Request", 401: "401 Unauthorized", 403: "403 Forbidden",
        404: "404 Not Found", 409: "409 Conflict"}
CODES = {400: "validation_error", 401: "unauthorized", 403: "forbidden", 404: "not_found", 409: "conflict"}

INDEX = """<!doctype html><html><head><meta charset="utf-8"><title>Tracker</title></head><body>
<form id="login"><input name="username" placeholder="username"><input name="password" type="password" placeholder="password">
<button>Sign in</button></form><div id="app"></div><script src="/static/app.js"></script></body></html>"""
APP_JS = """let token = null;
const app = document.getElementById('app');
async function api(path, opts = {}) {
  const headers = { 'Content-Type': 'application/json' };
  if (token) headers['Authorization'] = 'Bearer ' + token;
  const r = await fetch(path, Object.assign({ headers }, opts));
  return r.status === 204 ? null : r.json();
}
async function showIssues(p) {
  const list = await api('/api/projects/' + p.id + '/issues');
  const ul = document.createElement('ul');
  for (const i of list.items) { const li = document.createElement('li'); li.textContent = i.key + ' [' + i.status + '] ' + i.title; ul.appendChild(li); }
  app.querySelectorAll('ul.issues').forEach(e => e.remove()); ul.className = 'issues'; app.appendChild(ul);
}
async function showProjects() {
  app.textContent = '';
  for (const p of await api('/api/projects')) {
    const b = document.createElement('button'); b.textContent = p.key + ' ' + p.name; b.onclick = () => showIssues(p); app.appendChild(b);
  }
}
document.getElementById('login').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const r = await api('/api/login', { method: 'POST', body: JSON.stringify({ username: f.get('username'), password: f.get('password') }) });
  if (r.token) { token = r.token; showProjects(); } else { app.textContent = r.error.message; }
});
"""


class Err(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def create_app(db_path):
    init = sqlite3.connect(db_path)
    init.executescript(SCHEMA)
    init.close()

    def app(environ, start_response):
        db = sqlite3.connect(db_path)
        db.row_factory = sqlite3.Row
        try:
            status, body, ctype = handle(db, environ)
            db.commit()
        except Err as e:
            db.rollback()
            status, body, ctype = e.status, {"error": {"code": CODES[e.status], "message": e.message}}, None
        finally:
            db.close()
        if ctype:
            data = body.encode()
        elif status == 204:
            data, ctype = b"", None
        else:
            data, ctype = json.dumps(body).encode(), "application/json"
        headers = [("Content-Length", str(len(data)))] + ([("Content-Type", ctype)] if ctype else [])
        start_response(HTTP[status], headers)
        return [data]

    return app


def handle(db, env):
    method, path = env["REQUEST_METHOD"], env.get("PATH_INFO", "")
    query = {k: v[-1] for k, v in parse_qs(env.get("QUERY_STRING", ""), keep_blank_values=True).items()}
    if method == "GET" and path == "/":
        return 200, INDEX, "text/html; charset=utf-8"
    if method == "GET" and path == "/static/app.js":
        return 200, APP_JS, "application/javascript; charset=utf-8"

    def body():
        try:
            n = int(env.get("CONTENT_LENGTH") or 0)
            data = json.loads(env["wsgi.input"].read(n).decode("utf-8")) if n else {}
        except (ValueError, UnicodeDecodeError):
            raise Err(400, "request body is not valid JSON")
        if not isinstance(data, dict):
            raise Err(400, "request body must be a JSON object")
        return data

    def text(data, field, lo, hi, required=True):
        if field not in data:
            if required:
                raise Err(400, field + " is required")
            return None
        v = data[field]
        if not isinstance(v, str) or not lo <= len(v) <= hi:
            raise Err(400, "%s must be a string of %d to %d characters" % (field, lo, hi))
        return v

    # ---- accounts ----
    if (method, path) == ("POST", "/api/register"):
        d = body()
        u, p = d.get("username"), d.get("password")
        if not isinstance(u, str) or not re.fullmatch(r"[a-z0-9_]{3,32}", u):
            raise Err(400, "username must be 3 to 32 characters of a-z, 0-9 and _")
        if not isinstance(p, str) or len(p) < 8:
            raise Err(400, "password must have at least 8 characters")
        if db.execute("SELECT 1 FROM users WHERE username=?", (u,)).fetchone():
            raise Err(409, "username is taken")
        salt = os.urandom(16)
        cur = db.execute("INSERT INTO users(username, salt, hash) VALUES(?,?,?)", (u, salt, hashlib.pbkdf2_hmac("sha256", p.encode(), salt, 20000)))
        return 201, {"id": cur.lastrowid, "username": u}, None
    if (method, path) == ("POST", "/api/login"):
        d = body()
        row = db.execute("SELECT * FROM users WHERE username=?", (str(d.get("username")),)).fetchone()
        if not row or not isinstance(d.get("password"), str) or not hmac.compare_digest(
                row["hash"], hashlib.pbkdf2_hmac("sha256", d["password"].encode(), row["salt"], 20000)):
            raise Err(401, "wrong username or password")
        tok = secrets.token_hex(24)
        db.execute("INSERT INTO tokens VALUES(?,?)", (tok, row["id"]))
        return 200, {"token": tok}, None

    if not path.startswith("/api/"):
        raise Err(404, "no such route")
    auth = env.get("HTTP_AUTHORIZATION", "")
    token = auth[7:] if auth.startswith("Bearer ") else ""
    me = db.execute("SELECT u.id, u.username FROM tokens t JOIN users u ON u.id=t.user_id WHERE t.token=?", (token,)).fetchone()
    parts = path.strip("/").split("/")[1:]
    known = parts and parts[0] in ("me", "logout", "projects", "issues", "comments")
    if not me:
        raise Err(401 if known else 404, "a valid token is required" if known else "no such route")
    uid = me["id"]

    if (method, path) == ("GET", "/api/me"):
        return 200, {"id": uid, "username": me["username"]}, None
    if (method, path) == ("POST", "/api/logout"):
        db.execute("DELETE FROM tokens WHERE token=?", (token,))
        return 204, None, None

    def role_in(project):
        if project["owner_id"] == uid:
            return "owner"
        m = db.execute("SELECT role FROM members WHERE project_id=? AND user_id=?", (project["id"], uid)).fetchone()
        return m["role"] if m else None

    def project(pid, need="read"):
        row = db.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone() if str(pid).isdigit() else None
        role = role_in(row) if row else None
        if not role:
            raise Err(404, "no such project")
        if need == "write" and role == "viewer":
            raise Err(403, "viewers cannot change anything")
        if need == "owner" and role != "owner":
            raise Err(403, "only the owner can do this")
        return row, role

    def pjson(p):
        return {"id": p["id"], "name": p["name"], "key": p["key"], "owner_id": p["owner_id"]}

    def ijson(i):
        n = db.execute("SELECT COUNT(*) FROM comments WHERE issue_id=?", (i["id"],)).fetchone()[0]
        return {"id": i["id"], "key": i["key"], "project_id": i["project_id"], "title": i["title"], "description": i["description"],
                "status": i["status"], "assignee_id": i["assignee_id"], "reporter_id": i["reporter_id"], "comment_count": n}

    def cjson(c, key):
        return {"id": c["id"], "issue_key": key, "author_id": c["author_id"], "body": c["body"], "created_at": c["created_at"], "edited": bool(c["edited"])}

    def issue(key, need="read"):
        row = db.execute("SELECT * FROM issues WHERE key=?", (key,)).fetchone()
        if not row:
            raise Err(404, "no such issue")
        p, role = project(row["project_id"])
        if need == "write" and role == "viewer":
            raise Err(403, "viewers cannot change anything")
        return row, p, role

    def assignable(p, a):
        if a is None:
            return None
        ok = isinstance(a, int) and not isinstance(a, bool) and (a == p["owner_id"] or db.execute(
            "SELECT 1 FROM members WHERE project_id=? AND user_id=? AND role='member'", (p["id"], a)).fetchone())
        if not ok:
            raise Err(400, "assignee must be the owner or a member of the project")
        return a

    def page():
        out = []
        for name, default, lo, hi in (("limit", 20, 1, 100), ("offset", 0, 0, 10 ** 12)):
            v = query.get(name)
            if v is None:
                out.append(default)
            elif not re.fullmatch(r"\d+", v) or not lo <= int(v) <= hi:
                raise Err(400, "invalid " + name)
            else:
                out.append(int(v))
        return out

    def log(pid, action, key, old=None, new=None):
        db.execute("INSERT INTO activity(project_id, actor_id, action, issue_key, created_at, old, new) VALUES(?,?,?,?,?,?,?)",
                   (pid, uid, action, key, now(), old, new))

    # ---- projects ----
    if parts == ["projects"]:
        if method == "POST":
            d = body()
            name = text(d, "name", 1, 80)
            key = d.get("key")
            if not isinstance(key, str) or not re.fullmatch(r"[A-Z]{2,6}", key):
                raise Err(400, "key must be 2 to 6 uppercase letters")
            if db.execute("SELECT 1 FROM projects WHERE key=?", (key,)).fetchone():
                raise Err(409, "project key is taken")
            cur = db.execute("INSERT INTO projects(name, key, owner_id) VALUES(?,?,?)", (name, key, uid))
            return 201, pjson(db.execute("SELECT * FROM projects WHERE id=?", (cur.lastrowid,)).fetchone()), None
        if method == "GET":
            rows = db.execute("SELECT * FROM projects WHERE owner_id=? OR id IN (SELECT project_id FROM members WHERE user_id=?) ORDER BY id", (uid, uid))
            return 200, [pjson(r) for r in rows], None
    if len(parts) == 2 and parts[0] == "projects":
        if method == "GET":
            return 200, pjson(project(parts[1])[0]), None
        if method == "PATCH":
            p, _ = project(parts[1], "owner")
            d = body()
            if "key" in d:
                raise Err(400, "the key cannot be changed")
            db.execute("UPDATE projects SET name=? WHERE id=?", (text(d, "name", 1, 80), p["id"]))
            return 200, pjson(project(parts[1])[0]), None
        if method == "DELETE":
            p, _ = project(parts[1], "owner")
            db.execute("DELETE FROM comments WHERE issue_id IN (SELECT id FROM issues WHERE project_id=?)", (p["id"],))
            for t in ("issues", "members", "activity"):
                db.execute("DELETE FROM %s WHERE project_id=?" % t, (p["id"],))
            db.execute("DELETE FROM projects WHERE id=?", (p["id"],))
            return 204, None, None
    if len(parts) >= 3 and parts[0] == "projects" and parts[2] == "members":
        if len(parts) == 3 and method == "GET":
            p, _ = project(parts[1])
            rows = db.execute("SELECT m.user_id, u.username, m.role FROM members m JOIN users u ON u.id=m.user_id WHERE project_id=? ORDER BY m.user_id", (p["id"],))
            return 200, [dict(r) for r in rows], None
        if len(parts) == 3 and method == "POST":
            p, _ = project(parts[1], "owner")
            d = body()
            if d.get("role") not in ("member", "viewer"):
                raise Err(400, "role must be member or viewer")
            u = db.execute("SELECT * FROM users WHERE username=?", (str(d.get("username")),)).fetchone()
            if not u:
                raise Err(404, "no such user")
            if u["id"] == p["owner_id"]:
                raise Err(400, "the owner cannot be added as a member")
            existed = db.execute("SELECT 1 FROM members WHERE project_id=? AND user_id=?", (p["id"], u["id"])).fetchone()
            db.execute("INSERT OR REPLACE INTO members VALUES(?,?,?)", (p["id"], u["id"], d["role"]))
            if d["role"] == "viewer":
                db.execute("UPDATE issues SET assignee_id=NULL WHERE project_id=? AND assignee_id=?", (p["id"], u["id"]))
            return (200 if existed else 201), {"user_id": u["id"], "username": u["username"], "role": d["role"]}, None
        if len(parts) == 4 and method == "DELETE":
            p, _ = project(parts[1], "owner")
            cur = db.execute("DELETE FROM members WHERE project_id=? AND user_id=?", (p["id"], parts[3]))
            if not cur.rowcount:
                raise Err(404, "no such member")
            db.execute("UPDATE issues SET assignee_id=NULL WHERE project_id=? AND assignee_id=?", (p["id"], parts[3]))
            return 204, None, None
    if len(parts) == 3 and parts[0] == "projects" and parts[2] == "activity" and method == "GET":
        p, _ = project(parts[1])
        limit, offset = page()
        out = []
        for r in db.execute("SELECT * FROM activity WHERE project_id=? ORDER BY id DESC LIMIT ? OFFSET ?", (p["id"], limit, offset)):
            e = {"id": r["id"], "actor_id": r["actor_id"], "action": r["action"], "issue_key": r["issue_key"], "created_at": r["created_at"]}
            if r["action"] == "status_changed":
                e["from"], e["to"] = r["old"], r["new"]
            out.append(e)
        return 200, out, None

    # ---- issues ----
    if len(parts) == 3 and parts[0] == "projects" and parts[2] == "issues":
        if method == "POST":
            p, _ = project(parts[1], "write")
            d = body()
            title = text(d, "title", 1, 200)
            desc = text(d, "description", 0, 100000, required=False) or ""
            a = assignable(p, d.get("assignee_id"))
            n = p["next_n"]
            db.execute("UPDATE projects SET next_n=? WHERE id=?", (n + 1, p["id"]))
            key = "%s-%d" % (p["key"], n)
            cur = db.execute("INSERT INTO issues(project_id, n, key, title, description, status, assignee_id, reporter_id) VALUES(?,?,?,?,?,'open',?,?)",
                             (p["id"], n, key, title, desc, a, uid))
            log(p["id"], "issue_created", key)
            return 201, ijson(db.execute("SELECT * FROM issues WHERE id=?", (cur.lastrowid,)).fetchone()), None
        if method == "GET":
            p, _ = project(parts[1])
            limit, offset = page()
            where, args = "project_id=?", [p["id"]]
            if "status" in query:
                where, args = where + " AND status=?", args + [query["status"]]
            if "assignee_id" in query:
                where, args = where + " AND assignee_id=?", args + [query["assignee_id"]]
            total = db.execute("SELECT COUNT(*) FROM issues WHERE " + where, args).fetchone()[0]
            rows = db.execute("SELECT * FROM issues WHERE " + where + " ORDER BY n LIMIT ? OFFSET ?", args + [limit, offset]).fetchall()
            return 200, {"items": [ijson(r) for r in rows], "total": total}, None
    if len(parts) == 2 and parts[0] == "issues":
        if method == "GET":
            return 200, ijson(issue(parts[1])[0]), None
        if method == "PATCH":
            i, p, _ = issue(parts[1], "write")
            d = body()
            title = text(d, "title", 1, 200, required=False)
            desc = text(d, "description", 0, 100000, required=False)
            a = assignable(p, d["assignee_id"]) if "assignee_id" in d else i["assignee_id"]
            status = i["status"]
            if "status" in d:
                if d["status"] not in STATUSES:
                    raise Err(400, "unknown status")
                if (status, d["status"]) not in TRANSITIONS:
                    raise Err(409, "status cannot change from %s to %s" % (status, d["status"]))
                log(p["id"], "status_changed", i["key"], status, d["status"])
                status = d["status"]
            db.execute("UPDATE issues SET title=?, description=?, assignee_id=?, status=? WHERE id=?",
                       (title if title is not None else i["title"], desc if desc is not None else i["description"], a, status, i["id"]))
            return 200, ijson(issue(parts[1])[0]), None
        if method == "DELETE":
            i, p, _ = issue(parts[1], "write")
            db.execute("DELETE FROM comments WHERE issue_id=?", (i["id"],))
            db.execute("DELETE FROM issues WHERE id=?", (i["id"],))
            log(p["id"], "issue_deleted", i["key"])
            return 204, None, None

    # ---- comments ----
    if len(parts) == 3 and parts[0] == "issues" and parts[2] == "comments":
        if method == "POST":
            i, p, _ = issue(parts[1], "write")
            b = text(body(), "body", 1, 5000)
            cur = db.execute("INSERT INTO comments(issue_id, author_id, body, created_at) VALUES(?,?,?,?)", (i["id"], uid, b, now()))
            log(p["id"], "comment_added", i["key"])
            return 201, cjson(db.execute("SELECT * FROM comments WHERE id=?", (cur.lastrowid,)).fetchone(), i["key"]), None
        if method == "GET":
            i, _, _ = issue(parts[1])
            return 200, [cjson(c, i["key"]) for c in db.execute("SELECT * FROM comments WHERE issue_id=? ORDER BY id", (i["id"],))], None
    if len(parts) == 2 and parts[0] == "comments" and method in ("PATCH", "DELETE"):
        c = db.execute("SELECT * FROM comments WHERE id=?", (parts[1],)).fetchone()
        i = db.execute("SELECT * FROM issues WHERE id=?", (c["issue_id"],)).fetchone() if c else None
        if not i:
            raise Err(404, "no such comment")
        p, role = project(i["project_id"])
        if method == "PATCH":
            if c["author_id"] != uid:
                raise Err(403, "only the author can edit a comment")
            db.execute("UPDATE comments SET body=?, edited=1 WHERE id=?", (text(body(), "body", 1, 5000), c["id"]))
            return 200, cjson(db.execute("SELECT * FROM comments WHERE id=?", (c["id"],)).fetchone(), i["key"]), None
        if c["author_id"] != uid and role != "owner":
            raise Err(403, "only the author or the project owner can delete a comment")
        db.execute("DELETE FROM comments WHERE id=?", (c["id"],))
        return 204, None, None

    raise Err(404, "no such route")
