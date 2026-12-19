from client import Base


class Stage3(Base):
    def setUp(self):
        super().setUp()
        self.uid, self.tok = self.user("alice")
        self.p = self.project(self.tok, "TRK")

    def test_create_defaults(self):
        i = self.issue(self.tok, self.p["id"], "Fix login")
        for k, v in dict(key="TRK-1", project_id=self.p["id"], title="Fix login", description="", status="open", assignee_id=None, reporter_id=self.uid).items():
            self.assertEqual(i[k], v, k)

    def test_numbering_per_project_and_never_reused(self):
        other = self.project(self.tok, "OTH")
        a = self.issue(self.tok, self.p["id"])
        b = self.issue(self.tok, self.p["id"])
        self.assertEqual((a["key"], b["key"]), ("TRK-1", "TRK-2"))
        self.assertEqual(self.issue(self.tok, other["id"])["key"], "OTH-1")
        self.assertEqual(self.c.delete("/api/issues/TRK-2", self.tok).status, 204)
        self.assertError(self.c.get("/api/issues/TRK-2", self.tok), 404, "not_found")
        self.assertEqual(self.issue(self.tok, self.p["id"])["key"], "TRK-3")

    def test_validation(self):
        pid = self.p["id"]
        self.assertError(self.c.post("/api/projects/%s/issues" % pid, {"title": ""}, self.tok), 400, "validation_error")
        self.assertError(self.c.post("/api/projects/%s/issues" % pid, {"title": "x" * 201}, self.tok), 400, "validation_error")
        self.assertError(self.c.post("/api/projects/%s/issues" % pid, {"description": "no title"}, self.tok), 400, "validation_error")
        self.assertError(self.c.post("/api/projects/%s/issues" % pid, {"title": "t", "assignee_id": 424242}, self.tok), 400, "validation_error")
        self.assertError(self.c.post("/api/projects/999999/issues", {"title": "t"}, self.tok), 404, "not_found")

    def test_status_transitions(self):
        self.issue(self.tok, self.p["id"])
        step = lambda s: self.c.patch("/api/issues/TRK-1", {"status": s}, self.tok)
        self.assertError(step("done"), 409, "conflict")
        self.assertError(step("open"), 409, "conflict")
        self.assertEqual(step("in_progress").json["status"], "in_progress")
        self.assertEqual(step("open").json["status"], "open")
        self.assertEqual(step("in_progress").status, 200)
        self.assertEqual(step("done").json["status"], "done")
        self.assertError(step("in_progress"), 409, "conflict")
        self.assertEqual(step("open").json["status"], "open")
        self.assertError(step("closed"), 400, "validation_error")

    def test_patch_fields(self):
        self.issue(self.tok, self.p["id"])
        r = self.c.patch("/api/issues/TRK-1", {"title": "New", "description": "Body", "assignee_id": self.uid}, self.tok)
        self.assertEqual(r.status, 200)
        self.assertEqual((r.json["title"], r.json["description"], r.json["assignee_id"]), ("New", "Body", self.uid))
        self.assertEqual(self.c.patch("/api/issues/TRK-1", {"assignee_id": None}, self.tok).json["assignee_id"], None)
        self.assertError(self.c.patch("/api/issues/TRK-1", {"title": ""}, self.tok), 400, "validation_error")
        self.assertEqual(self.c.get("/api/issues/TRK-1", self.tok).json["title"], "New")

    def test_list_and_filters(self):
        pid = self.p["id"]
        self.issue(self.tok, pid, "a", assignee_id=self.uid)
        self.issue(self.tok, pid, "b")
        self.issue(self.tok, pid, "c", assignee_id=self.uid)
        self.c.patch("/api/issues/TRK-2", {"status": "in_progress"}, self.tok)
        self.assertEqual([i["key"] for i in self.issues(self.tok, pid)], ["TRK-1", "TRK-2", "TRK-3"])
        self.assertEqual([i["key"] for i in self.issues(self.tok, pid, "?status=in_progress")], ["TRK-2"])
        self.assertEqual([i["key"] for i in self.issues(self.tok, pid, "?assignee_id=%d" % self.uid)], ["TRK-1", "TRK-3"])
        self.assertEqual([i["key"] for i in self.issues(self.tok, pid, "?status=open&assignee_id=%d" % self.uid)], ["TRK-1", "TRK-3"])

    def test_outsider_sees_nothing(self):
        _, bob = self.user("bob")
        self.issue(self.tok, self.p["id"])
        self.assertError(self.c.get("/api/issues/TRK-1", bob), 404, "not_found")
        self.assertError(self.c.patch("/api/issues/TRK-1", {"title": "x"}, bob), 404, "not_found")
        self.assertError(self.c.get("/api/projects/%s/issues" % self.p["id"], bob), 404, "not_found")
        self.assertError(self.c.get("/api/issues/TRK-1"), 401, "unauthorized")

    def test_project_delete_cascades(self):
        self.issue(self.tok, self.p["id"])
        self.c.delete("/api/projects/%s" % self.p["id"], self.tok)
        self.assertError(self.c.get("/api/issues/TRK-1", self.tok), 404, "not_found")
        p2 = self.project(self.tok, "TRK", "Again")
        self.assertEqual(self.issues(self.tok, p2["id"]), [])
