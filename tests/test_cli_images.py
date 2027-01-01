#!/usr/bin/env python3
"""Images in the CLI: @path and read attach them, the wire format, and a server that cannot see."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cli"))
import housho_code as H  # noqa: E402

d = tempfile.mkdtemp()
with open(os.path.join(d, "a.png"), "wb") as f:
    f.write(b"\x89PNG not really")
m = H.user_message("look at @a.png and @missing.png", d, True)
assert len(m["images"]) == 1 and m["images"][0].startswith("data:image/png;base64,")
assert "images" not in H.user_message("look at @a.png", d, False)
w = H.wire([m, {"role": "assistant", "content": "ok"}], True)
assert w[0]["content"][0] == {"type": "text", "text": m["content"]} and w[0]["content"][1]["type"] == "image_url" and "images" not in w[0]
assert "cannot read images" in H.wire([m], False)[0]["content"] and "images" in m          # the history itself is kept
t = H.Tools.__new__(H.Tools)
t._p = lambda p: os.path.join(d, p)
assert t.t_read("a.png").startswith("error")
t.sees = True
assert "attached" in t.t_read("a.png") and len(t.images) == 1
assert H._size(m) > 1300
print("ALL PASSED")
