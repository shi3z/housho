#!/usr/bin/env python3
"""Tokenise text files with the Glimmer tokenizer into an int32 token file (test time only).

  glimmer_tokenize.py <checkpoint dir> <out.i32> <max tokens> [--ja-lines] <files...>

--ja-lines keeps only the lines that contain Japanese characters.
"""
import re
import sys

import numpy as np
from transformers import AutoTokenizer


def main():
    ckpt, out, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
    args = sys.argv[4:]
    ja = "--ja-lines" in args
    files = [a for a in args if a != "--ja-lines"]
    text = ""
    for f in files:
        t = open(f, encoding="utf-8", errors="replace").read()
        if ja:
            t = "\n".join(l for l in t.splitlines() if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", l))
        text += t + "\n"
    ids = AutoTokenizer.from_pretrained(ckpt)(text, add_special_tokens=False).input_ids[:limit]
    np.array(ids, dtype=np.int32).tofile(out)
    print(out, len(ids), "tokens")


if __name__ == "__main__":
    main()
