from client import Base


class Stage2(Base):
    def test_create_and_get(self):
        uid, tok = self.user("alice")
        p = self.project(tok)
        self.assertEqual({k: p[k] for k in ("name", "key", "owner_id")}, {"name": "Alpha", "key": "ALPHA", "owner_id": uid})
        r = self.c.get("/api/projects/%s" % p["id"], tok)
        self.assertEqual(r.status, 200)
        self.assertEqual(r.json, p)

    def test_requires_token(self):
        self.assertError(self.c.post("/api/projects", {"name": "A", "key": "AA"}), 401, "unauthorized")
        self.assertError(self.c.get("/api/projects"), 401, "unauthorized")

    def test_key_validation(self):
        _, tok = self.user("alice")
        for key in ("A", "ABCDEFG", "ab", "A1", "A-B", ""):
            self.assertError(self.c.post("/api/projects", {"name": "X", "key": key}, tok), 400, "validation_error")
        self.assertError(self.c.post("/api/projects", {"name": "", "key": "OK"}, tok), 400, "validation_error")
        self.assertError(self.c.post("/api/projects", {"name": "x" * 81, "key": "OK"}, tok), 400, "validation_error")

    def test_key_unique_across_users(self):
        _, a = self.user("alice")
        _, b = self.user("bob")
        self.project(a, "SAME")
        self.assertError(self.c.post("/api/projects", {"name": "B", "key": "SAME"}, b), 409, "conflict")

    def test_list_only_own_ordered(self):
        _, a = self.user("alice")
        _, b = self.user("bob")
        p1 = self.project(a, "AA")
        self.project(b, "BB")
        p3 = self.project(a, "CC")
        r = self.c.get("/api/projects", a)
        self.assertEqual([p["id"] for p in r.json], [p1["id"], p3["id"]])

    def test_foreign_project_is_not_found(self):
        _, a = self.user("alice")
        _, b = self.user("bob")
        p = self.project(a)
        self.assertError(self.c.get("/api/projects/%s" % p["id"], b), 404, "not_found")
        self.assertError(self.c.patch("/api/projects/%s" % p["id"], {"name": "Mine"}, b), 404, "not_found")
        self.assertError(self.c.delete("/api/projects/%s" % p["id"], b), 404, "not_found")
        self.assertError(self.c.get("/api/projects/999999", a), 404, "not_found")

    def test_rename_but_not_rekey(self):
        _, a = self.user("alice")
        p = self.project(a)
        r = self.c.patch("/api/projects/%s" % p["id"], {"name": "Renamed"}, a)
        self.assertEqual(r.status, 200)
        self.assertEqual(r.json["name"], "Renamed")
        self.assertError(self.c.patch("/api/projects/%s" % p["id"], {"key": "BETA"}, a), 400, "validation_error")
        self.assertError(self.c.patch("/api/projects/%s" % p["id"], {"name": ""}, a), 400, "validation_error")
        self.assertEqual(self.c.get("/api/projects/%s" % p["id"], a).json["key"], "ALPHA")

    def test_delete_frees_key(self):
        _, a = self.user("alice")
        p = self.project(a)
        self.assertEqual(self.c.delete("/api/projects/%s" % p["id"], a).status, 204)
        self.assertError(self.c.get("/api/projects/%s" % p["id"], a), 404, "not_found")
        self.project(a, "ALPHA", "Again")
