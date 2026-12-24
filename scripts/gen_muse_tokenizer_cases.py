#!/usr/bin/env python3
"""Writes the test cases of the Muse Glimmer (inkling2) tokenizer: tests/data/tokenizer_muse/<name>.txt (exact bytes)
and <name>.ids (expected ids, one per line, with the leading BOS), the ids taken from the reference tokenizer: the
Hugging Face `tokenizers` library reading the model's tokenizer.json. Reference for the check only.

  python3 -I scripts/gen_muse_tokenizer_cases.py <tokenizer.json> <study ref dir> [out dir]
The three reference prompts of the study (<ref>/<name>.prompt.txt) are included; their ids must equal the saved
<ref>/<name>.hf_ids.txt (checked here)."""
import os, sys
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
ref = sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else "tests/data/tokenizer_muse"
os.makedirs(out, exist_ok=True)

cases = {}
for name in ("short", "chat957", "long2675"):
    text = open(os.path.join(ref, name + ".prompt.txt"), encoding="utf-8").read()
    ids = tok.encode(text).ids
    saved = [int(v) for v in open(os.path.join(ref, name + ".hf_ids.txt")).read().split()]
    assert ids == saved, name
    cases[name] = text

cases.update({
    "adv_case": "HTTPServer XMLHttpRequest iPhone McDonald's O'Reilly's DON'T don't I'LL we'Ve they'RE HE'S x'D i'm 'tis rock'n'roll "
                "camelCaseWord PascalCase ALLCAPS lower Mixed_snake_Case ABCdefGHIjkl aB Ab AAb aaB \u01c5emal \u01c8ubav \u02b0\u02b1x A\u0301b\u0302C",
    "adv_longs": "it\u017fs it'\u017f IT'\u017f x'\u212a 'S 's 'T 'RE 'Ve 'LL 'D 'M a'sb A'Sb 1's \u00e9't \u00c9'T \u4e2d's",
    "adv_digits": "0 1 12 123 1234 12345 1234567 3.14159 1,000,000 0x1F 1e-10 2026-12-24 12:34:56 +81-90-1234-5678 \u0661\u0662\u0663\u0664 \u2460\u2461 \u00bd\u00be x86_64 a1b22c333d4444 \uff11\uff12\uff13\uff14 \u4e00\u4e8c\u4e09",
    "adv_space": "a b  c   d    e\tf\t\tg \t h\n\ni\n \nj \n k\r\nl\r\n\r\nm \r n\n\n\n  o  \n  p\u00a0q\u2003r\u3000s \u200b t\x0bu\x0cv   ",
    "adv_space_end": "trailing spaces   ",
    "adv_space_nl_end": "line\n  \n\t\n",
    "adv_only_space": "    ",
    "adv_one_space": " ",
    "adv_punct": "a/b/c //x ///\n/y ... !!! ?! -- --- => <= != == :: -> <- ++ ** %% $$ ## @@ ~~ ^^ || && \\\\ \"quoted\" 'single' `code` (paren) [brack] {brace} <tag/> </end>/\n/next a./\nb,/\r\n/c",
    "adv_unicode": "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3068English\u304c\u6df7\u3056\u308b\u3002\u30ab\u30bf\u30ab\u30ca \u3072\u3089\u304c\u306a \ud55c\uad6d\uc5b4 \u0440\u0443\u0441\u0441\u043a\u0438\u0439 \u0420\u0443\u0441\u0441\u043a\u0438\u0439 \u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u05e2\u05d1\u05e8\u05d9\u05ea \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0939\u093f\u0928\u094d\u0926\u0940 \u0e44\u0e17\u0e22 "
                   "na\u00efve caf\u00e9 CAF\u00c9 \u00dcber stra\u00dfe \u0130stanbul \ufb01n e\u0301 \u0301x \u1e9e \U0001f600\U0001f468\u200d\U0001f469\u200d\U0001f467 \U0001f1ef\U0001f1f5 \u2764\ufe0f \U00020000\U0001d54f \u00a9\u00ae\u2122 \u2026\u2014\u2013 \u201cq\u201d \u2018s\u2019",
    "adv_special": "<|begin_of_text|><|start|>user<|message|>hi<|eot|><|start|>assistant to=self<|message|>x<|eom|><|end_of_text|>"
                   "<|reserved_special_token_5|><|reserved_special_token_1818|> <|not_a_token|> < |eot|> <|eot |> <|eot|<|eot|>|> <|image|><|patch|><|finetune_right_pad|>",
    "adv_code": "def fib(n):\n    if n < 2:\n        return n\n    return fib(n-1) + fib(n-2)\n\n#include <stdio.h>\nint main(void) {\n\tprintf(\"%d\\n\", 1'000);\n\treturn 0;\n}\n"
                "{\"key\": [1, 2.5e3, null, true], \"s\": \"a\\u00e9\"}\nhttps://example.com/a/b?c=d&e=%20#frag\nC:\\Users\\x\\y.txt\n",
    "adv_marks": "\u0301\u0302abc \u0301 \u0301\u0302 1\u0301 a\u0301\u0301\u0301B\u0301 \u0e01\u0e34\u0e19\u0e02\u0e49\u0e32\u0e27 \u093f\u0928 \u3099\u304b",
    # code points assigned in Unicode 16.0 (letters, digits, a mark) next to unassigned ones: the reference classifies by
    # that version (scripts/gen_unicode_tables_o200k.py)
    "adv_unicode16": "a\U000142e0b \U000142e0\U0001264fa\u10df \u1c89\u1c8a x\U00010d40\U00010d41\U00010d42\U00010d43y \u0897a \ua7cb\ua7cd \U00019ddcz \u0378\u0379a",
    "adv_empty": "",
})

for name, text in cases.items():
    with open(os.path.join(out, name + ".txt"), "w", encoding="utf-8", newline="") as f:
        f.write(text)
    with open(os.path.join(out, name + ".ids"), "w") as f:
        f.write("".join("%d\n" % i for i in tok.encode(text).ids))
print(len(cases), "cases written to", out)
