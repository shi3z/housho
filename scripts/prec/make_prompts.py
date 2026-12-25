#!/usr/bin/env python3
"""Muse Glimmer precision study: the additional evaluation prompts (CPU only; token ids with the Hugging Face tokenizer).

  python3 -I make_prompts.py <model.gguf> <tokenizer.json> <ref_dir> <out_dir> <repo_dir> <japanese_text_file>

Independent of the three reference prompts in content and length:
  code1500    raw text (no chat template): C++/CUDA source of this repository, about 1,500 tokens
  ja3100      chat template, Japanese prose to summarise, about 3,100 tokens (beyond the 2,048 window)
  agent4200   chat template, three tool definitions, a multi-turn agent transcript with JSON and log tool results
  doc8700     chat template, English technical documents to review, more than 8,192 tokens
  genseed     chat template, short question: the prompt whose greedy continuation gives the generation positions
Sanity check: the tokenizer must reproduce <ref_dir>/long2675.hf_ids.txt from long2675.prompt.txt.
Writes <out_dir>/<name>.ids.txt (ids including BOS 200000), <name>.prompt.txt.
"""
import json
import re
import sys

from gguf import GGUFReader
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

gguf_path, tok_path, ref_dir, out_dir, repo, ja_path = sys.argv[1:7]
tok = Tokenizer.from_file(tok_path)
BOS = 200000


def ids_of(text):
    return [BOS] + tok.encode(text, add_special_tokens=False).ids


ref_ids = [int(v) for v in open(ref_dir + "/long2675.hf_ids.txt").read().split()]
assert ids_of(open(ref_dir + "/long2675.prompt.txt", encoding="utf-8").read()) == ref_ids, "tokenizer does not reproduce the reference ids"
r = GGUFReader(gguf_path, "r")
src = bytes(r.fields["tokenizer.chat_template"].parts[-1]).decode("utf-8")
src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)


def raise_exception(msg):
    raise RuntimeError(msg)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals["raise_exception"] = raise_exception
env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
tpl = env.from_string(src)


def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [fn("bash", "Run a shell command and return stdout and stderr.", {"command": {"type": "string"}, "timeout": {"type": "integer"}}, ["command"]),
         fn("read_file", "Read a UTF-8 text file.", {"path": {"type": "string"}, "offset": {"type": "integer"}}, ["path"]),
         fn("search", "Search the repository for a regular expression.", {"pattern": {"type": "string"}, "glob": {"type": "string"}}, ["pattern"])]


def render(messages, tools=None):
    text = tpl.render(messages=messages, tools=tools, add_generation_prompt=True, reasoning_effort="medium", current_date="2026-12-25", bos_token="<|begin_of_text|>")
    assert text.startswith("<|begin_of_text|>")
    return text[len("<|begin_of_text|>"):]


def fit(make, lo, hi, target):
    """largest n in [lo, hi] characters of filler whose prompt has at most target tokens"""
    while hi - lo > 16:
        mid = (lo + hi) // 2
        if len(ids_of(make(mid))) <= target:
            lo = mid
        else:
            hi = mid
    return make(lo)


def read(p):
    return open(p, encoding="utf-8").read()


out = {}
code = read(repo + "/src/native/cuda/kv.cu")
out["code1500"] = fit(lambda n: code[:n], 500, len(code), 1500)
ja = read(ja_path)
out["ja3100"] = fit(lambda n: render([{"role": "system", "content": "あなたは丁寧な技術アシスタントです。"},
                                      {"role": "user", "content": "次の文書を日本語で三点に要約してください。\n\n" + ja[:n]}]), 500, len(ja), 3100)
listing = json.dumps([{"path": f"src/native/cuda/{n}", "bytes": 1000 + 37 * i, "sha": f"{(i * 2654435761) % (1 << 32):08x}", "tracked": i % 3 != 0} for i, n in
                      enumerate(["kv.cu", "layer.cu", "model.cu", "moe.cu", "q4k.cu", "q4k_tc.cu", "muse_attn.cu", "muse_layer.cu", "muse_model.cu", "dense.cu"] * 4)], indent=1)
log = "\n".join(f"[{i:04d}] step {i} rows {1 + (i * 7) % 64} wall {3.1 + (i * 13 % 97) / 10:.1f} ms tok/s {5200 + (i * 53) % 900} temp {71 + i % 12} C" for i in range(400))
arch = read(repo + "/docs/ARCHITECTURE.md")


def agent(n):
    return render([
        {"role": "system", "content": "You are a coding agent working in a repository. Use the tools; answer briefly."},
        {"role": "user", "content": "List the CUDA sources with their sizes, then check the benchmark log for thermal throttling."},
        {"role": "assistant", "reasoning_content": "First the listing, then the log.", "content": "Listing the sources.",
         "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": {"command": "python3 tools/list_sources.py --json src/native/cuda", "timeout": 20}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": listing},
        {"role": "assistant", "content": "The listing has 40 entries. Now the log.",
         "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": {"path": "results/bench.log"}}}]},
        {"role": "tool", "tool_call_id": "call_2", "content": log[:n]},
        {"role": "assistant", "content": "The temperature stays between 71 and 82 C; no throttling line appears in the log."},
        {"role": "user", "content": "Good. Read the architecture notes and tell me which component owns the K/V pages.\n\n" + arch[:2500]},
    ], TOOLS)


out["agent4200"] = fit(agent, 200, len(log), 4200)
docs = "\n\n".join(read(repo + "/docs/" + n) for n in ("native-cuda-engine.md", "benchmark-methodology.md", "native-memory-and-agents.md", "CORRECTNESS.md", "PERFORMANCE.md"))
out["doc8700"] = fit(lambda n: render([{"role": "system", "content": "You are a meticulous technical reviewer."},
                                       {"role": "user", "content": "Review the following engineering notes. List the three weakest claims and what measurement would settle each.\n\n" + docs[:n]}]),
                     2000, len(docs), 8700)
out["genseed"] = render([{"role": "system", "content": "You are a helpful assistant. Answer in full sentences."},
                         {"role": "user", "content": "Explain, step by step, why a hash table lookup is usually O(1) but can degrade to O(n), and give a short C example of an open-addressing table "
                                                     "with linear probing. Then describe one real incident class this causes in production systems."}])
for name, text in out.items():
    ids = ids_of(text)
    open(f"{out_dir}/{name}.prompt.txt", "w", encoding="utf-8").write(text)
    open(f"{out_dir}/{name}.ids.txt", "w").write(" ".join(map(str, ids)) + "\n")
    print(name, len(ids), "tokens", len(text), "chars")
