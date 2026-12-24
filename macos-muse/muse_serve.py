#!/usr/bin/env python3
"""muse-inference に、生成中の生トークンを流す処理を足して起動する (引数は muse-inference と同じ)。

素の muse-inference は、ツールが有効なリクエストでは本文とツール呼び出しを生成し終えてから
まとめて送るので、書いている途中のコードが見えない。ここでは応答生成の関数を実行時に包み、
生のトークンを {"choices": [], "raw": "..."} として追加で送る。インストール済みのファイルは変えず、
元の応答はそのまま流れる。対象は muse-inference 0.1.0rc7 の内部実装。
"""
import asyncio
import inspect
import json
import sys

from muse_inference._vendor.llm_server.serving_chat import ServingChat
from muse_inference.cli import main

_original = ServingChat._stream


async def _stream_with_raw(self, req, preamble, stops, generation, *args, **kwargs):
    if not self._tools_active(req):  # 本文はもともと逐次届く
        async for line in _original(self, req, preamble, stops, generation, *args, **kwargs):
            yield line
        return

    out = asyncio.Queue(maxsize=256)

    async def tee():
        try:
            async for token in generation:
                await out.put((False, f"data: {json.dumps({'choices': [], 'raw': token})}\n\n"))
                yield token
        finally:
            await generation.aclose()

    async def pump():
        try:
            async for line in _original(self, req, preamble, stops, tee(), *args, **kwargs):
                await out.put((False, line))
        except Exception as e:
            await out.put((True, e))
        else:
            await out.put((True, None))

    task = asyncio.create_task(pump())
    try:
        while True:
            end, item = await out.get()
            if end:
                if item:
                    raise item
                return
            yield item
    finally:
        # 切断されたら生成も止めて、後始末が終わるまで待つ
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


if list(inspect.signature(_original).parameters)[:5] == ["self", "req", "preamble", "stops", "generation"]:
    ServingChat._stream = _stream_with_raw
else:
    print("muse_serve: muse-inference の内部が変わったため、生トークン表示なしで起動します", file=sys.stderr)

if __name__ == "__main__":
    sys.exit(main())
