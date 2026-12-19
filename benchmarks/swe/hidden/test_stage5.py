from client import Base


class Stage5(Base):
    def setUp(self):
        super().setUp()
        self.oid, self.owner = self.user("owner")
        self.mid, self.member = self.user("member")
        self.vid, self.viewer = self.user("viewer")
        self.xid, self.outsider = self.user("outsider")
        self.p = self.project(self.owner, "TRK")
        self.pid = self.p["id"]
        self.add("member", "member")
        self.add("viewer", "viewer")
        self.issue(self.owner, self.pid, "seed")

    def add(self, username, role, tok=None, expect=201):
        r = self.c.post("/api/projects/%s/members" % self.pid, {"username": username, "role": role}, tok or self.owner)
        self.assertEqual(r.status, expect, r.text)
        return r

    def test_add_and_list_members(self):
        r = self.c.get("/api/projects/%s/members" % self.pid, self.viewer)
        self.assertEqual(r.status, 200)
        self.assertEqual(r.json, [{"user_id": self.mid, "username": "member", "role": "member"}, {"user_id": self.vid, "username": "viewer", "role": "viewer"}])
        r = self.add("viewer", "member", expect=200)
        self.assertEqual(r.json, {"user_id": self.vid, "username": "viewer", "role": "member"})

    def test_member_management_rules(self):
        url = "/api/projects/%s/members" % self.pid
        self.assertError(self.c.post(url, {"username": "ghost", "role": "member"}, self.owner), 404, "not_found")
        self.assertError(self.c.post(url, {"username": "outsider", "role": "admin"}, self.owner), 400, "validation_error")
        self.assertError(self.c.post(url, {"username": "owner", "role": "member"}, self.owner), 400, "validation_error")
        self.assertError(self.c.post(url, {"username": "outsider", "role": "member"}, self.member), 403, "forbidden")
        self.assertError(self.c.post(url, {"username": "outsider", "role": "member"}, self.viewer), 403, "forbidden")
        self.assertError(self.c.post(url, {"username": "outsider", "role": "member"}, self.outsider), 404, "not_found")
        self.assertError(self.c.delete(url + "/%d" % self.vid, self.member), 403, "forbidden")
        self.assertEqual(self.c.delete(url + "/%d" % self.vid, self.owner).status, 204)
        self.assertError(self.c.get("/api/projects/%s" % self.pid, self.viewer), 404, "not_found")

    def test_visibility(self):
        for tok in (self.owner, self.member, self.viewer):
            self.assertEqual(self.c.get("/api/projects/%s" % self.pid, tok).status, 200)
            self.assertEqual([p["id"] for p in self.c.get("/api/projects", tok).json], [self.pid])
            self.assertEqual(self.c.get("/api/issues/TRK-1", tok).status, 200)
            self.assertEqual(self.c.get("/api/issues/TRK-1/comments", tok).status, 200)
        self.assertEqual(self.c.get("/api/projects", self.outsider).json, [])
        self.assertError(self.c.get("/api/projects/%s" % self.pid, self.outsider), 404, "not_found")
        self.assertError(self.c.get("/api/issues/TRK-1", self.outsider), 404, "not_found")
        self.assertError(self.c.get("/api/projects/%s/members" % self.pid, self.outsider), 404, "not_found")

    def test_member_can_write(self):
        i = self.issue(self.member, self.pid, "by member")
        self.assertEqual(i["reporter_id"], self.mid)
        self.assertEqual(self.c.patch("/api/issues/%s" % i["key"], {"status": "in_progress"}, self.member).status, 200)
        self.assertEqual(self.c.post("/api/issues/TRK-1/comments", {"body": "hi"}, self.member).status, 201)
        self.assertEqual(self.c.delete("/api/issues/%s" % i["key"], self.member).status, 204)

    def test_viewer_is_read_only(self):
        self.assertError(self.c.post("/api/projects/%s/issues" % self.pid, {"title": "x"}, self.viewer), 403, "forbidden")
        self.assertError(self.c.patch("/api/issues/TRK-1", {"title": "x"}, self.viewer), 403, "forbidden")
        self.assertError(self.c.delete("/api/issues/TRK-1", self.viewer), 403, "forbidden")
        self.assertError(self.c.post("/api/issues/TRK-1/comments", {"body": "x"}, self.viewer), 403, "forbidden")

    def test_project_admin_is_owner_only(self):
        for tok in (self.member, self.viewer):
            self.assertError(self.c.patch("/api/projects/%s" % self.pid, {"name": "x"}, tok), 403, "forbidden")
            self.assertError(self.c.delete("/api/projects/%s" % self.pid, tok), 403, "forbidden")
        self.assertEqual(self.c.patch("/api/projects/%s" % self.pid, {"name": "x"}, self.owner).status, 200)

    def test_comment_rights(self):
        c = self.c.post("/api/issues/TRK-1/comments", {"body": "mine"}, self.member).json
        self.assertError(self.c.patch("/api/comments/%s" % c["id"], {"body": "x"}, self.owner), 403, "forbidden")
        self.assertError(self.c.delete("/api/comments/%s" % c["id"], self.viewer), 403, "forbidden")
        self.assertEqual(self.c.delete("/api/comments/%s" % c["id"], self.owner).status, 204)
        c2 = self.c.post("/api/issues/TRK-1/comments", {"body": "owner's"}, self.owner).json
        self.assertError(self.c.delete("/api/comments/%s" % c2["id"], self.member), 403, "forbidden")

    def test_assignee_must_be_owner_or_member(self):
        url = "/api/issues/TRK-1"
        self.assertEqual(self.c.patch(url, {"assignee_id": self.mid}, self.owner).json["assignee_id"], self.mid)
        self.assertEqual(self.c.patch(url, {"assignee_id": self.oid}, self.member).json["assignee_id"], self.oid)
        self.assertError(self.c.patch(url, {"assignee_id": self.vid}, self.owner), 400, "validation_error")
        self.assertError(self.c.patch(url, {"assignee_id": self.xid}, self.owner), 400, "validation_error")
        self.assertError(self.c.post("/api/projects/%s/issues" % self.pid, {"title": "t", "assignee_id": self.xid}, self.owner), 400, "validation_error")

    def test_unassign_on_removal_or_demotion(self):
        a = self.issue(self.owner, self.pid, "a", assignee_id=self.mid)
        self.add("member", "viewer", expect=200)
        self.assertIsNone(self.c.get("/api/issues/%s" % a["key"], self.owner).json["assignee_id"])
        self.add("member", "member", expect=200)
        b = self.issue(self.owner, self.pid, "b", assignee_id=self.mid)
        self.c.delete("/api/projects/%s/members/%d" % (self.pid, self.mid), self.owner)
        self.assertIsNone(self.c.get("/api/issues/%s" % b["key"], self.owner).json["assignee_id"])

    def test_issue_list_is_paginated(self):
        for i in range(24):
            self.issue(self.owner, self.pid, "n%d" % i)
        url = "/api/projects/%s/issues" % self.pid
        r = self.c.get(url, self.owner)
        self.assertEqual(r.status, 200)
        self.assertEqual(sorted(r.json.keys()), ["items", "total"])
        self.assertEqual((len(r.json["items"]), r.json["total"]), (20, 25))
        r = self.c.get(url + "?limit=10&offset=20", self.viewer).json
        self.assertEqual(([i["key"] for i in r["items"]], r["total"]), (["TRK-21", "TRK-22", "TRK-23", "TRK-24", "TRK-25"], 25))
        self.c.patch("/api/issues/TRK-3", {"status": "in_progress"}, self.owner)
        r = self.c.get(url + "?status=in_progress&limit=100", self.owner).json
        self.assertEqual((len(r["items"]), r["total"]), (1, 1))
        for q in ("?limit=0", "?limit=101", "?limit=abc", "?offset=-1", "?offset=x", "?limit=-5"):
            self.assertError(self.c.get(url + q, self.owner), 400, "validation_error")
