"""Fetch just eight fields from the pinned first shard, or recheck the sample offline.

Run: python -B _review_build/ms-687c9f99/fetch_sample.py
The index, shard header and independent C500 layout report must already be present.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import requests
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
MVP = HERE.parents[1] / "agent_mvp"
sys.path.insert(0, str(MVP))
from fetch_qwen38 import MS_BASE, MS_FILES, MS_REV
from awq_layout import convert, verify

SHARD = "model-00001-of-00003.safetensors"
INDEX = "model.safetensors.index.json"
REPORT = MVP / "artifacts/qwen38_ct_awq_full_verify_20261222.json"
SAMPLE = HERE / "mixed_sample.safetensors"
MANIFEST = HERE / "mixed_sample.json"
LAYERS = "model.language_model.layers."
QKV = LAYERS + "1.linear_attn.in_proj_qkv"
FIELDS = {
    QKV + ".weight_shape": ("I64", [2]),
    QKV + ".weight_packed": ("I32", [10240, 640]),
    QKV + ".weight_zero_point": ("I32", [1280, 40]),
    QKV + ".weight_scale": ("BF16", [10240, 40]),
    LAYERS + "0.input_layernorm.weight": ("BF16", [5120]),
    LAYERS + "1.linear_attn.norm.weight": ("BF16", [128]),
    LAYERS + "3.self_attn.k_proj.weight": ("BF16", [1024, 5120]),
    LAYERS + "3.self_attn.q_norm.weight": ("BF16", [256]),
}
DTYPES = {"I64": torch.int64, "I32": torch.int32, "BF16": torch.bfloat16}
TOTAL = MS_FILES[SHARD][0]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def read_chunk(start, stop):
    """Persist completed chunks across interruptions. Do not accept an entire shard."""
    cache = HERE / ".sample-parts"
    cache.mkdir(exist_ok=True)
    part = cache / f"{start}-{stop}"
    if part.is_file():
        buf = part.read_bytes()
        require(len(buf) == stop - start, f"Short cached range {start}:{stop}")
        return buf, 0
    headers = {"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity"}
    try:
        with requests.get(MS_BASE + SHARD, headers=headers, stream=True, timeout=(10, 40)) as r:
            expected = f"bytes {start}-{stop-1}/{TOTAL}"
            require(r.status_code == 206 and r.headers.get("Content-Range") == expected,
                    f"Expected HTTP 206 {expected}, got {r.status_code} {r.headers.get('Content-Range')}")
            buf = r.raw.read(stop - start + 1)
    except requests.RequestException as exc:
        raise IOError(f"{type(exc).__name__} for {start}:{stop}") from None
    require(len(buf) == stop - start, f"Short or extra response for {start}:{stop}")
    tmp = part.with_suffix(".tmp")
    tmp.write_bytes(buf)
    tmp.replace(part)
    print(f"HTTP 206 verified {start}:{stop} ({len(buf)} bytes)", flush=True)
    return buf, len(buf)


def main():
    torch.set_num_threads(1)
    require(MS_REV == "687c9f992120467f0b0a1b026697b3588921eee0" and MS_REV in MS_BASE,
            "Unexpected model revision")
    index = (HERE / INDEX).read_bytes()
    header = (HERE / (SHARD + ".header")).read_bytes()
    audit = REPORT.read_bytes()
    require((len(index), sha(index)) == MS_FILES[INDEX], "Index hash mismatch")
    require(sha(header) == "fe611673115385782f433d6dd8498e107dd3ee4929b604a6b8f827e52c4384d3"
            and len(header) == 8 + int.from_bytes(header[:8], "little"), "Shard header mismatch")
    require(sha(audit) == "2e5adb6fd5bdc5ef3d170fc0e7081d4ecbff7fd5dc0d7d44dfe6ac1e5bafb078",
            "Unexpected C500 layout report")
    specs = json.loads(header[8:])
    mapping = json.loads(index)["weight_map"]
    fields, payload = {}, 0
    for name, (kind, shape) in FIELDS.items():
        spec = specs[name]
        start, stop = [len(header) + x for x in spec["data_offsets"]]
        size = math.prod(shape) * torch.empty((), dtype=DTYPES[kind]).element_size()
        require(mapping[name] == SHARD and (kind, shape) == (spec["dtype"], spec["shape"])
                and len(header) <= start < stop <= TOTAL and stop - start == size, name)
        fields[name] = dict(dtype=kind, shape=shape, file_range_half_open=[start, stop])
        payload += size
    require(payload == 37_735_184 and payload < 45 << 20, "Unexpected sample size")
    offline = SAMPLE.exists() and MANIFEST.exists()
    downloaded = 0
    if offline:
        prior = json.loads(MANIFEST.read_bytes())
        require(sha(SAMPLE.read_bytes()) == prior["sha256"], "Sample checksum mismatch")
        state = load_file(str(SAMPLE))
    else:
        state = {}
    ranges = []
    for name, field in fields.items():
        start, stop = field["file_range_half_open"]
        raw = bytearray()
        while start < stop:
            end = min(start + (6 << 20), stop)
            ranges.append(f"bytes {start}-{end-1}/{TOTAL}")
            if not offline:
                buf, count = read_chunk(start, end)
                raw.extend(buf)
                downloaded += count
            start = end
        dtype = DTYPES[field["dtype"]]
        if not offline:
            state[name] = torch.frombuffer(raw, dtype=dtype).reshape(field["shape"])
        t = state[name]
        require(t.dtype == dtype and list(t.shape) == field["shape"] and torch.isfinite(t).all(), name)
        field["sha256"] = sha(t.contiguous().view(torch.uint8).numpy())
    require(state.keys() == fields.keys() and state[QKV + ".weight_shape"].tolist() == [10240, 5120],
            "Unexpected sample keys or QKV shape")
    ct = {k.split(".")[-1]: t for k, t in state.items() if k.startswith(QKV + ".")}
    raw_awq = convert(ct, QKV)
    checks = verify(ct, QKV, raw_awq)
    reference = next(m for m in json.loads(audit)["success"] if m["prefix"] == QKV)
    expected = {p["name"] + "." + k: digest for p in reference["parts"]
                for k, digest in p["raw_sha256"].items()}
    observed = {k: sha(v.contiguous().view(torch.uint8).numpy()) for k, v in raw_awq.items()}
    require(len(expected) == 9 and observed == expected, "C500 hash comparison failed")
    if not offline:
        tmp = SAMPLE.with_suffix(".tmp")
        save_file(state, str(tmp), metadata={"format": "pt"})
        saved = load_file(str(tmp))
        require(saved.keys() == state.keys() and all(torch.equal(saved[k], t) for k, t in state.items()),
                "Saved tensors differ")
        del saved
        tmp.replace(SAMPLE)
    manifest = dict(revision=MS_REV, source=MS_BASE + SHARD, shard_bytes=TOTAL,
                    index_sha256=sha(index), header_sha256=sha(header), header_bytes=len(header),
                    payload_bytes=payload, http_206_content_ranges=ranges, fields=fields,
                    layout_report_sha256=sha(audit), c500_raw_sha256_match=observed, ct_check=checks,
                    sha256=sha(SAMPLE.read_bytes()))
    if offline:
        require(prior == manifest, "Sample manifest mismatch")
    else:
        tmp = MANIFEST.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        tmp.replace(MANIFEST)
        for entry in ranges:
            start, end = entry.split()[1].split("/")[0].split("-")
            (HERE / ".sample-parts" / f"{start}-{int(end)+1}").unlink(missing_ok=True)
    print(f"8 fields, 9/9 raw C500 hashes matched, downloaded {downloaded} bytes. SHA256 {manifest['sha256']}")


if __name__ == "__main__":
    main()
