import unittest


class LedgerTest(unittest.TestCase):
    def book(self):
        from ledger.book import Book
        b = Book()
        b.add("2026-03-10", "cash", 10000, "opening")
        b.add("2026-01-05", "cash", -250, "tea, biscuits")
        b.add("2026-03-10", "bank", 99, 'the "deck" fund')
        b.transfer("2026-06-01", "cash", "bank", 4000, "deposit")
        return b

    def test_parse_amount(self):
        from ledger.money import parse_amount
        self.assertEqual(parse_amount("12"), 1200)
        self.assertEqual(parse_amount("12.5"), 1250)
        self.assertEqual(parse_amount(" -0.05 "), -5)
        self.assertEqual(parse_amount("0.99"), 99)
        for bad in ["", "1.234", "1,00", "abc", "--1", ".5", "1.", "+3"]:
            with self.assertRaises(ValueError):
                parse_amount(bad)

    def test_format_amount(self):
        from ledger.money import format_amount
        self.assertEqual(format_amount(1250), "12.50")
        self.assertEqual(format_amount(-5), "-0.05")
        self.assertEqual(format_amount(0), "0.00")
        self.assertEqual(format_amount(-123456), "-1234.56")

    def test_add_validation(self):
        from ledger.book import Book
        b = Book()
        self.assertEqual(b.add("2026-02-28", "cash", 1), 1)
        self.assertEqual(b.add("2026-02-28", "cash", -1), 2)
        for args in [("2026-02-30", "cash", 1), ("26-02-01", "cash", 1), ("2026-02-01", "", 1), ("2026-02-01", "a,b", 1),
                     ("2026-02-01", "cash", 0), ("2026-02-01", "cash", 1.5)]:
            with self.assertRaises(ValueError):
                b.add(*args)
        self.assertEqual(len(b.entries()), 2)

    def test_entries_order_and_balance(self):
        b = self.book()
        self.assertEqual([e["n"] for e in b.entries()], [2, 1, 3, 4, 5])
        self.assertEqual([e["cents"] for e in b.entries("cash")], [-250, 10000, -4000])
        self.assertEqual(b.balance("cash"), 5750)
        self.assertEqual(b.balance("cash", until="2026-03-10"), 9750)
        self.assertEqual(b.balance("cash", until="2026-01-04"), 0)
        self.assertEqual(b.balance("nobody"), 0)
        self.assertEqual(b.accounts(), ["bank", "cash"])

    def test_transfer(self):
        from ledger.book import Book
        b = Book()
        self.assertEqual(b.transfer("2026-04-01", "a", "b", 500, "move"), (1, 2))
        self.assertEqual(b.balance("a"), -500)
        self.assertEqual(b.balance("b"), 500)
        self.assertEqual(b.entries("b")[0]["memo"], "move")
        with self.assertRaises(ValueError):
            b.transfer("2026-04-01", "a", "a", 500)
        with self.assertRaises(ValueError):
            b.transfer("2026-04-01", "a", "b", 0)
        with self.assertRaises(ValueError):
            b.transfer("2026-04-01", "a", "b", -5)
        self.assertEqual(len(b.entries()), 2)

    def test_csv_round_trip(self):
        from ledger.csvio import dump, load
        b = self.book()
        text = dump(b)
        lines = text.split("\n")
        self.assertEqual(lines[0], "date,account,amount,memo")
        self.assertEqual(lines[1], '2026-01-05,cash,-2.50,"tea, biscuits"')
        self.assertTrue(text.endswith("\n"))
        b2 = load(text)
        self.assertEqual([(e["date"], e["account"], e["cents"], e["memo"]) for e in b2.entries()],
                         [(e["date"], e["account"], e["cents"], e["memo"]) for e in b.entries()])
        self.assertEqual(b2.entries("bank")[0]["memo"], 'the "deck" fund')

    def test_csv_errors(self):
        from ledger.csvio import load
        with self.assertRaises(ValueError) as c:
            load("when,account,amount,memo\n")
        self.assertEqual(str(c.exception), "line 1: bad header")
        with self.assertRaises(ValueError) as c:
            load("date,account,amount,memo\n2026-01-01,cash,1.00,ok\n\n2026-01-02,cash,oops,bad\n")
        self.assertTrue(str(c.exception).startswith("line 4:"))
        with self.assertRaises(ValueError) as c:
            load("date,account,amount,memo\n2026-13-01,cash,1.00,x\n")
        self.assertTrue(str(c.exception).startswith("line 2:"))

    def test_monthly(self):
        from ledger.report import monthly, render
        b = self.book()
        self.assertEqual(monthly(b, "cash"), [("2026-01", -250, -250), ("2026-02", 0, -250), ("2026-03", 10000, 9750), ("2026-04", 0, 9750),
                                             ("2026-05", 0, 9750), ("2026-06", -4000, 5750)])
        self.assertEqual(monthly(b, "nobody"), [])
        self.assertEqual(render(b, "bank"), "2026-03 0.99 0.99\n2026-04 0.00 0.99\n2026-05 0.00 0.99\n2026-06 40.00 40.99")
        self.assertEqual(render(b, "nobody"), "(no entries)")

    def test_monthly_across_years(self):
        from ledger.book import Book
        from ledger.report import monthly
        b = Book()
        b.add("2025-11-30", "x", 100)
        b.add("2026-02-01", "x", -30)
        self.assertEqual(monthly(b, "x"), [("2025-11", 100, 100), ("2025-12", 0, 100), ("2026-01", 0, 100), ("2026-02", -30, 70)])


if __name__ == "__main__":
    unittest.main()
