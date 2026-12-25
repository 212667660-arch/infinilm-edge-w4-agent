"""Fetch a pinned community text inference checkpoint on the private C500 disk."""
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

REV = "7908d42a71077a5e4dc458f273682b12dfe384a0"
BASE = f"https://hf-mirror.com/philbert440/Qwen3.8-27B-W4A16-AWQ/resolve/{REV}/"
SIZE = 18698467264
SHA = "15c5b07049149c73236254d53eca1d2f3274f9fb6803540ca47b1ce657dcf583"
HEADER = "6452b661e8e56c783517326e907068476868466f6bffe63593ca218185771365"
SMALL = {
    "config.json": (20883, "f16400443d47baebaaf4682aa0dcc17928bfc327"),
    "tokenizer_config.json": (17928, "5de744b3fca2129d7186979ae47c06be33903243"),
    "tokenizer.json": (12809320, "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"),
    "chat_template.jinja": (8952, "c0c686f9c38d70d179fb7b5f5aa7530bc913dda3"),
    "generation_config.json": (214, "8a2e2eff36818da35d959e8937fd8025def46ffa"),
}
MS_REV = "687c9f992120467f0b0a1b026697b3588921eee0"
MS_BASE = f"https://www.modelscope.cn/models/bchen61/Qwen3.8-27B-AWQ/resolve/{MS_REV}/"
# The third shard contains only MTP. Text generation uses the first two.
MS_FILES = {
    "config.json": (23698, "7d122aac0d58de8903e59257fd11486d6b908de28e3043472c6973e82ace5ae3"),
    "generation_config.json": (202, "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e"),
    "chat_template.jinja": (8952, "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"),
    "tokenizer_config.json": (1124, "66e427c470fe580fe8c7b5725d857af23d8417e37fae62667ec698306a19987b"),
    "model.safetensors.index.json": (224380, "5affa72bde4dfda4334ecc73ec9b99122d4222df9b4ecc9216d691e618adcb5e"),
    "tokenizer.json": (19989325, "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"),
    "model-00002-of-00003.safetensors": (1057822816, "ae2e138d63147c0851adc22666cc559e80d822258e2374783d30a1dc22110382"),
    "model-00001-of-00003.safetensors": (19945910800, "6eac211c0dae8bbf023e6cd903b5b5bce34add7d6abd19367f90c95ba2a4758a"),
}


def read(name, size, start=None, base=BASE, total=SIZE):
    headers = {"Accept-Encoding": "identity"}
    if start is not None:
        end = start + size - 1
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(5):
        try:
            with requests.get(base + name, stream=True, headers=headers, timeout=(10, 50)) as response:
                response.raise_for_status()
                if start is not None and response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                    raise IOError(f"bad range at {start}: {response.status_code}")
                data = response.raw.read(size + 1)
                if len(data) != size:
                    raise IOError(f"short read at {start}: {len(data)}")
                return data
        except Exception as error:
            if attempt == 4:
                raise IOError(f"read {name} at {start}: {type(error).__name__}") from None
            time.sleep(2 ** attempt)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def _download(model, size, sha, chunk, workers, base):
    if not model.exists():
        folder = model.parent
        prefix = "" if model.name == "model.safetensors" else model.stem + "-"
        parts = folder / f"{prefix}chunks-{chunk}.log"
        done = set(map(int, parts.read_text().split())) if parts.exists() else set()
        partial = folder / f"{model.stem}.{chunk}.part"
        if not partial.exists() or partial.stat().st_size != size:
            if done or partial.exists():
                raise IOError("inconsistent partial file and log")
            with partial.open("xb") as f:
                f.truncate(size)
        with partial.open("r+b", buffering=0) as out, parts.open("a", buffering=1) as log:
            def get(start):
                data = read(model.name, min(chunk, size - start), start, base, size)
                if os.pwrite(out.fileno(), data, start) != len(data):
                    raise IOError("partial disk write")
                return start
            with ThreadPoolExecutor(workers) as pool:
                jobs = [pool.submit(get, i) for i in range(0, size, chunk) if i not in done]
                try:
                    for job in as_completed(jobs):
                        print(job.result(), file=log)
                finally:
                    for job in jobs:
                        job.cancel()
        if digest(partial) != sha:
            raise ValueError("Checkpoint hash mismatch")
        partial.rename(model)
    elif digest(model) != sha:
        raise ValueError("Existing checkpoint hash mismatch")


def fetch(folder, chunk=32 << 20, workers=4, *, modelscope=False):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    base, files = (MS_BASE, MS_FILES) if modelscope else (BASE, SMALL)
    if not modelscope:
        model = folder / "model.safetensors"
        if not model.exists() and hashlib.sha256(read(model.name, 312544, 0)).hexdigest() != HEADER:
            raise ValueError("Wrong safetensors header")
        _download(model, SIZE, SHA, chunk, workers, base)
    for name, (size, expected) in files.items():
        p = folder / name
        if name.endswith(".safetensors"):
            _download(p, size, expected, chunk, workers, base)
            continue
        buf = p.read_bytes() if p.exists() else read(name, size, base=base)
        actual = (hashlib.sha256(buf).hexdigest() if len(expected) == 64
                  else hashlib.sha1(f"blob {len(buf)}\0".encode() + buf).hexdigest())
        if actual != expected:
            raise ValueError(f"Wrong content for {name}")
        if not p.exists():
            with p.open("xb") as f:
                f.write(buf)
    return MS_REV if modelscope else SHA


if __name__ == "__main__":
    import sys
    ms = "--modelscope" in sys.argv[2:]
    print(fetch(sys.argv[1], workers=12 if ms else 4, modelscope=ms))
