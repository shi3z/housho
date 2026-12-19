import sqlite3
from client import Base, Client


class Stage1(Base):
    def test_register_and_me(self):
        uid, tok = self.user("alice")
        r = self.c.get("/api/me", tok)
        self.assertEqual(r.status, 200)
        self.assertEqual(r.json, {"id": uid, "username": "alice"})
        self.assertIn("application/json", r.headers["content-type"])

    def test_register_validation(self):
        for body in ({"username": "ab", "password": "longenough"}, {"username": "Alice", "password": "longenough"},
                     {"username": "a" * 33, "password": "longenough"}, {"username": "bob", "password": "short"},
                     {"username": "bob"}, {"password": "longenough"}, {"username": "bo b", "password": "longenough"}):
            self.assertError(self.c.post("/api/register", body), 400, "validation_error")

    def test_duplicate_username(self):
        self.user("alice")
        self.assertError(self.c.post("/api/register", {"username": "alice", "password": "another pass"}), 409, "conflict")

    def test_login_wrong_credentials(self):
        self.user("alice")
        self.assertError(self.c.post("/api/login", {"username": "alice", "password": "wrong password"}), 401, "unauthorized")
        self.assertError(self.c.post("/api/login", {"username": "nobody", "password": "correct horse"}), 401, "unauthorized")

    def test_me_requires_token(self):
        self.assertError(self.c.get("/api/me"), 401, "unauthorized")
        self.assertError(self.c.get("/api/me", "not-a-token"), 401, "unauthorized")

    def test_several_tokens_and_logout(self):
        _, t1 = self.user("alice")
        t2 = self.c.post("/api/login", {"username": "alice", "password": "correct horse"}).json["token"]
        self.assertNotEqual(t1, t2)
        self.assertEqual(self.c.post("/api/logout", token=t1).status, 204)
        self.assertError(self.c.get("/api/me", t1), 401, "unauthorized")
        self.assertEqual(self.c.get("/api/me", t2).status, 200)

    def test_password_not_stored_in_plain_text(self):
        self.user("alice", "s3cret-passphrase-xyz")
        with open(self.db, "rb") as f:
            self.assertNotIn(b"s3cret-passphrase-xyz", f.read())

    def test_persistence_across_app_instances(self):
        _, tok = self.user("alice")
        c2 = Client(self.create_app(self.db))
        self.assertEqual(c2.get("/api/me", tok).status, 200)
        self.assertEqual(c2.post("/api/login", {"username": "alice", "password": "correct horse"}).status, 200)

    def test_bad_json_and_unknown_route(self):
        self.assertError(self.c.request("POST", "/api/register", raw=b"{not json"), 400, "validation_error")
        self.assertError(self.c.request("POST", "/api/register", raw=b"[1, 2]"), 400, "validation_error")
        self.assertError(self.c.get("/api/does-not-exist"), 404, "not_found")
