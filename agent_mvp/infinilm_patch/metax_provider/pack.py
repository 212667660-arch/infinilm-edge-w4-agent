"""Build a standalone ZIP from an existing pinned InfiniCore checkout."""
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGENT = ROOT.parents[1]
PINS = {
    "InfiniRT": "9efe3996ead72121413e17ea9edc0832a6316e64",
    "InfiniOps": "fee8bdd5db4c6cff61b9e45002edb59a63d38dcc",
}


def closure(repo, seeds):
    todo, found = set(seeds), set()
    while todo:
        path = todo.pop()
        found.add(path)
        text = (repo / "src" / path).read_text(encoding="utf-8")
        todo.update(set(re.findall(r'^\s*#include "([^"]+)"', text, re.M)) - found)
    return {"src/" + path for path in found}


def upstream(checkout, key, files):
    repo = checkout / "submodules" / key
    revision = PINS[key]
    git = ["git", "-C", str(repo)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != revision:
        raise ValueError(f"Unexpected {key} revision")
    # Read tracked bytes without Windows CRLF conversion or uncommitted edits.
    archive = subprocess.check_output(git + ["archive", "--format=tar", revision, "--", *sorted(files)])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        return {key + "/" + f: tar.extractfile(f).read() for f in files}


def pack(checkout, output=None):
    repos = checkout / "submodules"
    rt = closure(repos / "InfiniRT", [
        "tensor_view.cc", "runtime.h", "dispatcher.h", "driver.h",
        "native/cuda/metax/data_type_.h", "native/cuda/metax/device_.h",
        "native/cuda/metax/runtime_.h",
    ])
    ops = closure(repos / "InfiniOps", ["native/cuda/metax/ops/gemm/mcblas.h"])
    data = upstream(checkout, "InfiniRT", rt | {
        "LICENSE", "include/infini/rt.h", "scripts/generate_public_headers.py",
    })
    data.update(upstream(checkout, "InfiniOps", ops | {"LICENSE"}))
    for path in [ROOT / "metax_probe.py", ROOT / "provider.maca", AGENT / "c500_awq.py",
                 AGENT / "raw_awq.py",
                 AGENT / "w4_search.py", AGENT / "agent_loop.py",
                 AGENT / "artifacts/qwen38_k_proj/reference.json",
                 AGENT / "artifacts/generic_awq_layout_result.json"]:
        data[path.name] = path.read_bytes()
    manifest = {"commits": PINS, "sha256": {n: hashlib.sha256(b).hexdigest() for n, b in data.items()}}
    data["manifest.json"] = json.dumps(manifest, sort_keys=True, indent=2).encode()
    dst = Path(output) if output else ROOT / "metax_provider.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name in sorted(data):
            z.writestr(zipfile.ZipInfo(name), data[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    blob = buf.getvalue()
    if len(blob) > 450 * 1024:
        raise ValueError("Probe exceeds the 450 KiB upload budget")
    with dst.open("xb") as f:
        f.write(blob)
    print(dst, len(blob), len(data), hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: pack.py INFINILM_CHECKOUT [OUTPUT_ZIP]")
    output = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else None
    pack(Path(sys.argv[1]).resolve(), output)
