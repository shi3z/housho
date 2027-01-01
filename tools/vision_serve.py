#!/usr/bin/env python3
"""The vision half of Muse Glimmer as a small service for housho-serve (HOUSHO_VISION_URL=http://127.0.0.1:PORT).

POST /encode with an image file's bytes -> int32 n, then n x hidden_size float32: what the text model takes in place of
token embeddings. The modules are transformers' own, loaded with only the vision tensors of the checkpoint.
On a GPU (bfloat16) if CUDA_VISIBLE_DEVICES names one, else on the CPU.
"""
import argparse
import glob
import io
import os
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoImageProcessor
from transformers.models.muse_glimmer.modeling_muse_glimmer import (MuseGlimmerRMSNorm, MuseGlimmerVisionAdapter,
                                                                    MuseGlimmerVisionModel)


class Vision(torch.nn.Module):
    def __init__(self, path: str, device: str, max_tokens: int):
        super().__init__()
        cfg = AutoConfig.from_pretrained(path)
        cfg.vision_config._attn_implementation = "sdpa"
        self.vision_tower = MuseGlimmerVisionModel._from_config(cfg.vision_config)
        self.vision_adapter = MuseGlimmerVisionAdapter(cfg)
        self.vision_projection = torch.nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False)
        state = {}
        for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            with safe_open(f, framework="pt", device="cpu") as h:
                for k in h.keys():
                    if k.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")):
                        state[k[len("model."):]] = h.get_tensor(k)
        self.load_state_dict(state, assign=True)          # strict: every weight comes from the checkpoint
        self.norm = MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)
        self.dtype = torch.bfloat16
        self.to(device, self.dtype).eval()
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(path)
        self.processor.max_image_tokens = max_tokens

    @torch.inference_mode()
    def encode(self, data: bytes) -> torch.Tensor:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        inp = self.processor(images=[img], return_tensors="pt")
        x = self.vision_tower(pixel_values=inp["pixel_values"].to(self.device, self.dtype),
                              grid_thw=inp["image_grid_thw"].to(self.device)).last_hidden_state
        return self.norm(self.vision_projection(self.vision_adapter(x))).float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/raid6/models/Muse-Glimmer-1.5-30B", help="the checkpoint directory")
    ap.add_argument("--port", type=int, default=8479)
    ap.add_argument("--max-image-tokens", type=int, default=2048, help="a larger image is scaled down to this many tokens")
    a = ap.parse_args()
    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    t = time.time()
    model = Vision(a.model, device, a.max_image_tokens)
    print(f"vision: loaded on {device} in {time.time() - t:.0f}s", file=sys.stderr, flush=True)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body):
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self.path != "/encode" or not 0 < n <= 20 << 20:
                return self.send(404, b"POST /encode with an image of at most 20 MB")
            data = self.rfile.read(n)
            try:
                with lock:
                    start = time.time()
                    out = model.encode(data)
            except Exception as e:  # noqa: BLE001 - told to the caller
                return self.send(400, f"{type(e).__name__}: {e}"[:300].encode())
            print(f"vision: {len(out)} tokens in {time.time() - start:.2f}s", file=sys.stderr, flush=True)
            self.send(200, struct.pack("<i", len(out)) + out.numpy().tobytes())

    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
