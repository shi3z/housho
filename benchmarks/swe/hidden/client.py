"""WSGI test client for the hidden tests. The workspace is on sys.path; nothing here is visible to the agents."""
import io
import json
import os
import tempfile
import unittest


class Response:
    def __init__(self, status, headers, body):
        self.status = int(status.split()[0])
        self.headers = {k.lower(): v for k, v in headers}
        self.body = body

    @property
    def json(self):
        return json.loads(self.body.decode("utf-8"))

    @property
    def text(self):
        return self.body.decode("utf-8", "replace")


class Client:
    def __init__(self, app):
        self.app = app

    def request(self, method, path, body=None, token=None, raw=None):
        query = ""
        if "?" in path:
            path, query = path.split("?", 1)
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else b"")
        env = {
            "REQUEST_METHOD": method, "PATH_INFO": path, "QUERY_STRING": query, "SCRIPT_NAME": "",
            "SERVER_NAME": "test", "SERVER_PORT": "80", "SERVER_PROTOCOL": "HTTP/1.1",
            "wsgi.version": (1, 0), "wsgi.url_scheme": "http", "wsgi.input": io.BytesIO(data),
            "wsgi.errors": io.StringIO(), "wsgi.multithread": False, "wsgi.multiprocess": False, "wsgi.run_once": False,
            "CONTENT_LENGTH": str(len(data)),
        }
        if data:
            env["CONTENT_TYPE"] = "application/json"
        if token:
            env["HTTP_AUTHORIZATION"] = "Bearer " + token
        out = {}

        def start_response(status, headers, exc_info=None):
            out["status"], out["headers"] = status, headers

        chunks = self.app(env, start_response)
        try:
            payload = b"".join(chunks)
        finally:
            if hasattr(chunks, "close"):
                chunks.close()
        return Response(out["status"], out["headers"], payload)

    def get(self, path, token=None):
        return self.request("GET", path, token=token)

    def post(self, path, body=None, token=None):
        return self.request("POST", path, body if body is not None else {}, token)

    def patch(self, path, body, token=None):
        return self.request("PATCH", path, body, token)

    def delete(self, path, token=None):
        return self.request("DELETE", path, token=token)


class Base(unittest.TestCase):
    def setUp(self):
        from pm.app import create_app
        self.dir = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.dir.name, "t.db")
        self.create_app = create_app
        self.c = Client(create_app(self.db))

    def tearDown(self):
        self.dir.cleanup()

    def user(self, name, password="correct horse"):
        r = self.c.post("/api/register", {"username": name, "password": password})
        self.assertEqual(r.status, 201, r.text)
        t = self.c.post("/api/login", {"username": name, "password": password})
        self.assertEqual(t.status, 200, t.text)
        return r.json["id"], t.json["token"]

    def project(self, token, key="ALPHA", name="Alpha"):
        r = self.c.post("/api/projects", {"name": name, "key": key}, token)
        self.assertEqual(r.status, 201, r.text)
        return r.json

    def issue(self, token, pid, title="First", **kw):
        r = self.c.post("/api/projects/%s/issues" % pid, dict(title=title, **kw), token)
        self.assertEqual(r.status, 201, r.text)
        return r.json

    def issues(self, token, pid, query=""):
        r = self.c.get("/api/projects/%s/issues%s" % (pid, query), token)
        self.assertEqual(r.status, 200, r.text)
        j = r.json
        return j["items"] if isinstance(j, dict) else j     # bare list until stage 5, {"items", "total"} after

    def assertError(self, r, status, code):
        self.assertEqual(r.status, status, r.text)
        self.assertIn("application/json", r.headers.get("content-type", ""))
        err = r.json.get("error")
        self.assertIsInstance(err, dict, r.text)
        self.assertEqual(err.get("code"), code, r.text)
        self.assertTrue(isinstance(err.get("message"), str) and err["message"], r.text)
