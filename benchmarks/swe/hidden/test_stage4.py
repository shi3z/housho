import re
from client import Base


class Stage4(Base):
    def setUp(self):
        super().setUp()
        self.uid, self.tok = self.user("alice")
        self.p = self.project(self.tok, "TRK")
        self.issue(self.tok, self.p["id"])

    def comment(self, body="hello", tok=None):
        r = self.c.post("/api/issues/TRK-1/comments", {"body": body}, tok or self.tok)
        self.assertEqual(r.status, 201, r.text)
        return r.json

    def test_create(self):
        c = self.comment("Looks good")
        self.assertEqual((c["issue_key"], c["author_id"], c["body"], c["edited"]), ("TRK-1", self.uid, "Looks good", False))
        self.assertRegex(c["created_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")

    def test_validation(self):
        self.assertError(self.c.post("/api/issues/TRK-1/comments", {"body": ""}, self.tok), 400, "validation_error")
        self.assertError(self.c.post("/api/issues/TRK-1/comments", {"body": "x" * 5001}, self.tok), 400, "validation_error")
        self.assertError(self.c.post("/api/issues/TRK-1/comments", {}, self.tok), 400, "validation_error")
        self.assertError(self.c.post("/api/issues/TRK-9/comments", {"body": "x"}, self.tok), 404, "not_found")
        self.assertError(self.c.post("/api/issues/TRK-1/comments", {"body": "x"}), 401, "unauthorized")

    def test_list_oldest_first(self):
        ids = [self.comment("c%d" % i)["id"] for i in range(3)]
        r = self.c.get("/api/issues/TRK-1/comments", self.tok)
        self.assertEqual(r.status, 200)
        self.assertEqual([c["id"] for c in r.json], ids)
        self.assertEqual([c["body"] for c in r.json], ["c0", "c1", "c2"])

    def test_edit_marks_edited(self):
        c = self.comment()
        r = self.c.patch("/api/comments/%s" % c["id"], {"body": "changed"}, self.tok)
        self.assertEqual(r.status, 200)
        self.assertEqual((r.json["body"], r.json["edited"]), ("changed", True))
        self.assertError(self.c.patch("/api/comments/%s" % c["id"], {"body": ""}, self.tok), 400, "validation_error")
        self.assertError(self.c.patch("/api/comments/999999", {"body": "x"}, self.tok), 404, "not_found")

    def test_delete(self):
        c = self.comment()
        self.assertEqual(self.c.delete("/api/comments/%s" % c["id"], self.tok).status, 204)
        self.assertEqual(self.c.get("/api/issues/TRK-1/comments", self.tok).json, [])
        self.assertError(self.c.delete("/api/comments/%s" % c["id"], self.tok), 404, "not_found")

    def test_comment_count_everywhere(self):
        self.assertEqual(self.c.get("/api/issues/TRK-1", self.tok).json["comment_count"], 0)
        self.comment()
        c = self.comment()
        self.assertEqual(self.c.get("/api/issues/TRK-1", self.tok).json["comment_count"], 2)
        self.assertEqual(self.issues(self.tok, self.p["id"])[0]["comment_count"], 2)
        self.assertEqual(self.c.patch("/api/issues/TRK-1", {"title": "t2"}, self.tok).json["comment_count"], 2)
        self.c.delete("/api/comments/%s" % c["id"], self.tok)
        self.assertEqual(self.c.get("/api/issues/TRK-1", self.tok).json["comment_count"], 1)
        self.assertEqual(self.issue(self.tok, self.p["id"], "second")["comment_count"], 0)

    def test_outsider_cannot_see_comments(self):
        _, bob = self.user("bob")
        c = self.comment()
        self.assertError(self.c.get("/api/issues/TRK-1/comments", bob), 404, "not_found")
        self.assertError(self.c.post("/api/issues/TRK-1/comments", {"body": "x"}, bob), 404, "not_found")
        self.assertError(self.c.patch("/api/comments/%s" % c["id"], {"body": "x"}, bob), 404, "not_found")

    def test_issue_delete_removes_comments(self):
        c = self.comment()
        self.c.delete("/api/issues/TRK-1", self.tok)
        self.assertError(self.c.patch("/api/comments/%s" % c["id"], {"body": "x"}, self.tok), 404, "not_found")
