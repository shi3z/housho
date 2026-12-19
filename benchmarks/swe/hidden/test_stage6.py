from client import Base


class Stage6(Base):
    def setUp(self):
        super().setUp()
        self.oid, self.owner = self.user("owner")
        self.mid, self.member = self.user("member")
        self.vid, self.viewer = self.user("viewer")
        _, self.outsider = self.user("outsider")
        self.p = self.project(self.owner, "TRK")
        self.pid = self.p["id"]
        self.c.post("/api/projects/%s/members" % self.pid, {"username": "member", "role": "member"}, self.owner)
        self.c.post("/api/projects/%s/members" % self.pid, {"username": "viewer", "role": "viewer"}, self.owner)

    def activity(self, tok=None, q=""):
        r = self.c.get("/api/projects/%s/activity%s" % (self.pid, q), tok or self.owner)
        self.assertEqual(r.status, 200, r.text)
        self.assertIsInstance(r.json, list)
        return r.json

    def test_records_actions_newest_first(self):
        self.issue(self.owner, self.pid, "one")
        self.c.patch("/api/issues/TRK-1", {"status": "in_progress"}, self.member)
        self.c.post("/api/issues/TRK-1/comments", {"body": "note"}, self.member)
        self.c.patch("/api/issues/TRK-1", {"title": "renamed"}, self.owner)          # not an activity
        a = self.activity()
        self.assertEqual([e["action"] for e in a], ["comment_added", "status_changed", "issue_created"])
        self.assertEqual([e["actor_id"] for e in a], [self.mid, self.mid, self.oid])
        self.assertTrue(all(e["issue_key"] == "TRK-1" for e in a))
        self.assertEqual((a[1]["from"], a[1]["to"]), ("open", "in_progress"))
        self.assertTrue(all(e["created_at"].endswith("Z") for e in a))
        self.assertEqual(len({e["id"] for e in a}), 3)

    def test_rejected_changes_are_not_logged(self):
        self.issue(self.owner, self.pid, "one")
        self.c.patch("/api/issues/TRK-1", {"status": "done"}, self.owner)             # conflict
        self.c.post("/api/issues/TRK-1/comments", {"body": "x"}, self.viewer)         # forbidden
        self.assertEqual([e["action"] for e in self.activity()], ["issue_created"])

    def test_survives_issue_deletion(self):
        self.issue(self.owner, self.pid, "one")
        self.c.delete("/api/issues/TRK-1", self.owner)
        a = self.activity()
        self.assertEqual([(e["action"], e["issue_key"]) for e in a], [("issue_deleted", "TRK-1"), ("issue_created", "TRK-1")])

    def test_gone_with_project(self):
        self.issue(self.owner, self.pid, "one")
        self.c.delete("/api/projects/%s" % self.pid, self.owner)
        p2 = self.project(self.owner, "TRK", "Again")
        r = self.c.get("/api/projects/%s/activity" % p2["id"], self.owner)
        self.assertEqual(r.json, [])

    def test_visibility(self):
        self.issue(self.owner, self.pid, "one")
        self.assertEqual(len(self.activity(self.viewer)), 1)
        self.assertEqual(len(self.activity(self.member)), 1)
        self.assertError(self.c.get("/api/projects/%s/activity" % self.pid, self.outsider), 404, "not_found")
        self.assertError(self.c.get("/api/projects/%s/activity" % self.pid), 401, "unauthorized")

    def test_pagination_rules(self):
        for i in range(25):
            self.issue(self.owner, self.pid, "n%d" % i)
        self.assertEqual(len(self.activity()), 20)
        self.assertEqual([e["issue_key"] for e in self.activity(q="?limit=3&offset=1")], ["TRK-24", "TRK-23", "TRK-22"])
        self.assertEqual(len(self.activity(q="?limit=100")), 25)
        for q in ("?limit=0", "?limit=101", "?limit=abc", "?offset=-1"):
            self.assertError(self.c.get("/api/projects/%s/activity%s" % (self.pid, q), self.owner), 400, "validation_error")

    def test_index_page(self):
        r = self.c.get("/")
        self.assertEqual(r.status, 200)
        self.assertTrue(r.headers["content-type"].startswith("text/html"))
        html = r.text
        self.assertIn('name="username"', html)
        self.assertIn('name="password"', html)
        self.assertIn('id="app"', html)
        self.assertIn("/static/app.js", html)
        self.assertIn("<form", html.lower())

    def test_static_js(self):
        r = self.c.get("/static/app.js")
        self.assertEqual(r.status, 200)
        ct = r.headers["content-type"]
        self.assertTrue(ct.startswith("application/javascript") or ct.startswith("text/javascript"), ct)
        self.assertIn("/api/login", r.text)
        self.assertIn("/api/projects", r.text)
        self.assertIn("Authorization", r.text)
        self.assertError(self.c.get("/static/../pm/app.py"), 404, "not_found")
        self.assertError(self.c.get("/static/nope.js"), 404, "not_found")

    def test_ground_rules_still_hold(self):
        self.assertError(self.c.request("POST", "/api/projects", raw=b"nope", token=self.owner), 400, "validation_error")
        self.assertError(self.c.get("/api/nothing/here", self.owner), 404, "not_found")
        self.assertError(self.c.post("/api/logout"), 401, "unauthorized")
        self.assertEqual(self.c.post("/api/logout", token=self.viewer).status, 204)
        self.assertError(self.c.get("/api/projects/%s/activity" % self.pid, self.viewer), 401, "unauthorized")
        self.assertError(self.c.patch("/api/projects/%s" % self.pid, {"key": "NEW"}, self.owner), 400, "validation_error")
