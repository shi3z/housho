import io
import os
import tempfile
import unittest

TEXT = "The deck was wet. The crew didn't mind!  Was the deck\nreally wet?? A well-known deck"


class TsTest(unittest.TestCase):
    def test_words(self):
        from ts.tokens import words
        self.assertEqual(words("Don't stop -- the well-known B-29's crew, OK?"), ["don't", "stop", "the", "well-known", "b-29's", "crew", "ok"])
        self.assertEqual(words("'quoted' -dash- 42"), ["quoted", "dash", "42"])
        self.assertEqual(words(""), [])

    def test_sentences(self):
        from ts.tokens import sentences
        self.assertEqual(sentences(TEXT), ["The deck was wet.", "The crew didn't mind!", "Was the deck really wet??", "A well-known deck"])
        self.assertEqual(sentences("... !!! "), [])
        self.assertEqual(sentences("One.Two"), ["One.", "Two"])

    def test_counts(self):
        from ts.stats import word_count, frequencies
        self.assertEqual(word_count(TEXT), 16)
        f = frequencies(TEXT, stopwords=("The", "a"))
        self.assertEqual(f["deck"], 3)
        self.assertNotIn("the", f)
        self.assertNotIn("a", f)

    def test_top_words(self):
        from ts.stats import top_words
        self.assertEqual(top_words(TEXT, 3), [("deck", 3), ("the", 3), ("was", 2)])
        self.assertEqual(top_words(TEXT, 2, stopwords=("the",)), [("deck", 3), ("was", 2)])
        self.assertEqual(top_words(TEXT, 0), [])
        with self.assertRaises(ValueError):
            top_words(TEXT, -1)
        with self.assertRaises(ValueError):
            top_words(TEXT, "3")

    def test_average_and_longest(self):
        from ts.stats import average_sentence_length, longest_words
        self.assertEqual(average_sentence_length(TEXT), 4.0)
        self.assertEqual(average_sentence_length(""), 0.0)
        self.assertEqual(average_sentence_length("One two three. Four five."), 2.5)
        self.assertEqual(longest_words(TEXT, 3), ["well-known", "didn't", "really"])

    def test_report(self):
        from ts.report import render
        self.assertEqual(render(TEXT, top=2), "words: 16\nsentences: 4\naverage sentence length: 4.00\ntop words:\n  deck: 3\n  the: 3")
        self.assertEqual(render(""), "words: 0\nsentences: 0\naverage sentence length: 0.00\ntop words:\n  (none)")

    def test_cli_file_and_options(self):
        from ts.cli import main
        d = tempfile.mkdtemp()
        p = os.path.join(d, "t.txt")
        with open(p, "w") as f:
            f.write(TEXT)
        out = io.StringIO()
        self.assertEqual(main([p, "--top", "1", "--stop", "the,deck"], io.StringIO(""), out), 0)
        self.assertEqual(out.getvalue(), "words: 16\nsentences: 4\naverage sentence length: 4.00\ntop words:\n  was: 2\n")

    def test_cli_stdin_and_errors(self):
        from ts.cli import main
        out = io.StringIO()
        self.assertEqual(main([], io.StringIO("Go. Go now."), out), 0)
        self.assertEqual(out.getvalue(), "words: 3\nsentences: 2\naverage sentence length: 1.50\ntop words:\n  go: 2\n  now: 1\n")
        out = io.StringIO()
        self.assertEqual(main(["/no/such/file.txt"], io.StringIO(""), out), 1)
        self.assertEqual(out.getvalue(), "error: cannot read /no/such/file.txt\n")
        out = io.StringIO()
        self.assertEqual(main(["--top", "many"], io.StringIO("x"), out), 2)
        self.assertEqual(out.getvalue(), "error: --top needs a non-negative integer\n")


if __name__ == "__main__":
    unittest.main()
