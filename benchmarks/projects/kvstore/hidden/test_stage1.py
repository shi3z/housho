import io
import os
import tempfile
import unittest


class KvTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "db.log")

    def store(self):
        from kv.store import Store
        return Store(self.path)

    def test_set_get_persist(self):
        s = self.store()
        s.set("a", "1")
        s.set("b", "two words")
        self.assertEqual(s.get("a"), "1")
        self.assertIsNone(s.get("zz"))
        s2 = self.store()
        self.assertEqual(s2.get("b"), "two words")
        self.assertEqual(s2.keys(), ["a", "b"])

    def test_types_and_ttl_validation(self):
        s = self.store()
        with self.assertRaises(TypeError):
            s.set("a", 1)
        with self.assertRaises(TypeError):
            s.set(1, "a")
        with self.assertRaises(ValueError):
            s.set("a", "b", ttl=0)
        with self.assertRaises(ValueError):
            s.set("a", "b", ttl=-3)

    def test_ttl_expiry(self):
        s = self.store()
        s.set("t", "v", ttl=10, now=1000)
        self.assertEqual(s.get("t", now=1009.5), "v")
        self.assertIsNone(s.get("t", now=1010))
        self.assertEqual(s.keys(now=1011), [])
        s2 = self.store()
        self.assertEqual(s2.get("t", now=1005), "v")
        self.assertIsNone(s2.get("t", now=2000))

    def test_delete_and_prefix(self):
        s = self.store()
        for k in ["user:2", "user:1", "job:9"]:
            s.set(k, "x")
        self.assertEqual(s.keys("user:"), ["user:1", "user:2"])
        self.assertTrue(s.delete("user:1"))
        self.assertFalse(s.delete("user:1"))
        self.assertEqual(self.store().keys(), ["job:9", "user:2"])

    def test_compact(self):
        s = self.store()
        for i in range(5):
            s.set("k", str(i))
        s.set("gone", "x")
        s.delete("gone")
        s.set("other", "y")
        removed = s.compact()
        with open(self.path) as f:
            lines = [l for l in f.read().splitlines() if l.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(removed, 6)
        s2 = self.store()
        self.assertEqual(s2.get("k"), "4")
        self.assertEqual(s2.get("other"), "y")

    def test_query_basic(self):
        from kv.query import execute
        s = self.store()
        self.assertEqual(execute(s, "SET name hosho"), "OK")
        self.assertEqual(execute(s, "get name"), "hosho")
        self.assertEqual(execute(s, "GET nothing"), "(nil)")
        self.assertEqual(execute(s, 'SET greeting "hello world"'), "OK")
        self.assertEqual(execute(s, "GET greeting"), "hello world")
        self.assertEqual(execute(s, "KEYS"), "greeting\nname")
        self.assertEqual(execute(s, "KEYS zz"), "(empty)")
        self.assertEqual(execute(s, "DEL name"), "1")
        self.assertEqual(execute(s, "DEL name"), "0")

    def test_query_errors(self):
        from kv.query import execute
        s = self.store()
        self.assertEqual(execute(s, ""), "ERR empty command")
        self.assertEqual(execute(s, "FLY away"), "ERR unknown command")
        self.assertEqual(execute(s, "GET"), "ERR wrong number of arguments")
        self.assertEqual(execute(s, "SET a"), "ERR wrong number of arguments")
        self.assertEqual(execute(s, "SET a b EX 0"), "ERR invalid expire time")
        self.assertEqual(execute(s, "SET a b EX soon"), "ERR invalid expire time")

    def test_query_expire_and_incr(self):
        from kv.query import execute
        s = self.store()
        self.assertEqual(execute(s, "SET hits 41 EX 100", now=500), "OK")
        self.assertEqual(execute(s, "INCR hits", now=510), "42")
        self.assertEqual(execute(s, "GET hits", now=599), "42")
        self.assertEqual(execute(s, "GET hits", now=600), "(nil)")
        self.assertEqual(execute(s, "INCR fresh"), "1")
        self.assertEqual(execute(s, "INCR fresh"), "2")
        execute(s, "SET word abc")
        self.assertEqual(execute(s, "INCR word"), "ERR not an integer")

    def test_cli(self):
        from kv.cli import main
        out = io.StringIO()
        self.assertEqual(main([self.path, "SET", "title", "flight deck"], out), 0)
        self.assertEqual(out.getvalue(), "OK\n")
        out = io.StringIO()
        self.assertEqual(main([self.path, "GET", "title"], out), 0)
        self.assertEqual(out.getvalue(), "flight deck\n")
        out = io.StringIO()
        self.assertEqual(main([self.path, "NOPE"], out), 1)
        self.assertTrue(out.getvalue().startswith("ERR"))
        out = io.StringIO()
        self.assertEqual(main([self.path], out), 2)
        self.assertEqual(out.getvalue(), "usage: kv <dbpath> <command>\n")


if __name__ == "__main__":
    unittest.main()
