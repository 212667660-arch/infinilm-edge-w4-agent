"""Offline W4 experiment on one real Qwen3.8-27B key projection."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


PROJ = "model.language_model.layers.3.self_attn.k_proj"
OUT = Path(__file__).resolve().parent / "artifacts" / "qwen38_k_proj"
SAMPLE = OUT / "source.safetensors"
NORMS = OUT / "norm.safetensors"
ORIGINAL = "Qwen/Qwen3.8-27B/resolve/37561816e66b5b9153b1b64c10968c18c1e6f4a0/model-00001-of-00018.safetensors"
COMMUNITY = "philbert440/Qwen3.8-27B-W4A16-AWQ/resolve/7908d42a71077a5e4dc458f273682b12dfe384a0/model.safetensors"


def read_range(url, start, size):
    import requests

    if start < 0 or not 0 < size <= 12 * 1024**2:
        raise ValueError("Unexpected tensor range")
    end = start + size - 1
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with requests.get(url, headers=headers, stream=True, timeout=(10, 45)) as response:
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes {start}-{end}/"
        ):
            raise IOError(f"Missing or incorrect byte range (HTTP {response.status_code})")
        data = response.raw.read(size + 1)
        if len(data) != size:
            raise IOError("Incomplete range")
        return data


def fetch():
    """Read only the safetensors headers and the named tensors, never a full shard."""
    tensors, norms = {}, {}
    for path, fields in [
        (ORIGINAL, {"weight": ("BF16", [1024, 5120])}),
        (COMMUNITY, {
            "weight_shape": ("I64", [2]),
            "weight_packed": ("I32", [1024, 640]),
            "weight_zero_point": ("I32", [128, 40]),
            "weight_scale": ("BF16", [1024, 40]),
        }),
    ]:
        url = "https://huggingface.co/" + path
        header = read_range(url, 0, 512 * 1024)
        size = int.from_bytes(header[:8], "little")
        if not 0 < size <= len(header) - 8:
            raise ValueError("Unexpected safetensors header size")
        table = json.loads(header[8:8 + size])
        if SAMPLE.exists():
            fields = {}
        if not NORMS.exists():
            fields["norm"] = ("BF16", [5120])
        for name, (dtype, shape) in fields.items():
            key = PROJ.rsplit(".", 2)[0] + ".input_layernorm.weight" if name == "norm" else f"{PROJ}.{name}"
            spec = table[key]
            if (spec["dtype"], spec["shape"]) != (dtype, shape):
                raise ValueError(f"Layout changed for {name}")
            start, end = spec["data_offsets"]
            data = read_range(url, 8 + size + start, end - start)
            kind = {"I32": torch.int32, "I64": torch.int64, "BF16": torch.bfloat16}[dtype]
            value = torch.frombuffer(bytearray(data), dtype=kind).reshape(shape)
            if name == "norm":
                norms["original_norm" if path == ORIGINAL else "w4_norm"] = value
            else:
                tensors[name] = value
            print(f"{name}: {len(data)} bytes", flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    for dest, state in ((SAMPLE, tensors), (NORMS, norms)):
        if state:
            save_file(state, str(dest.with_suffix(".tmp")))
            dest.with_suffix(".tmp").replace(dest)


def unpack32(words):
    """Low nibble first. Both W and Z have the same +8 packing offset."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    return ((words.unsqueeze(-1) >> shifts) & 15).byte().flatten(1)


def cpu_linear(x, packed, zeros, scales):
    """CT W4 G128 CPU fallback. Only one output block is expanded to BF16 at a time."""
    n, k = packed.shape[0], x.shape[-1]
    if (not n or not k or k % 128 or n % 8 or packed.shape != (n, k // 8) or
            zeros.shape != (n // 8, k // 128) or scales.shape != (n, k // 128) or
            packed.dtype != torch.int32 or zeros.dtype != torch.int32 or
            x.dtype != torch.bfloat16 or scales.dtype != x.dtype or
            any(t.device.type != 'cpu' for t in (x, packed, zeros, scales))):
        raise ValueError('Invalid CPU CT G128 projection')
    z = unpack32(zeros.T).T.contiguous().float()
    out = x.new_empty((*x.shape[:-1], n))
    for i in range(0, n, 512):
        rows = slice(i, i + 512)
        q = unpack32(packed[rows]).view(-1, k // 128, 128).float()
        q.sub_(z[rows, :, None]).mul_(scales[rows, :, None])
        out[..., rows] = torch.nn.functional.linear(x, q.flatten(1).bfloat16())
    return out


def inspect_sample():
    data = load_file(str(SAMPLE))
    if data["weight_shape"].tolist() != [1024, 5120]:
        raise ValueError("Unexpected k_proj shape")
    words, scale = data["weight_packed"], data["weight_scale"]
    # Weight words pack input channels. Zero-point words pack output channels.
    values = unpack32(words)
    zero = unpack32(data["weight_zero_point"].T).T.contiguous()
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid scales")
    reference = ((values.reshape(1024, 40, 128).float() - zero[..., None]) *
                 scale.float()[..., None]).flatten(1)
    original = data["weight"].float()
    # Qwen's RMSNorm uses an offset. AWQ smoothing changes this gain too.
    norms = load_file(str(NORMS))
    a = original * (norms["original_norm"].float() + 1)
    b = reference * (norms["w4_norm"].float() + 1)
    source = {
        "kind": "real_projection_random_activations",
        "projection": PROJ, "original": ORIGINAL, "community_w4": COMMUNITY,
        "sample_sha256": hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
        "norm_sha256": hashlib.sha256(NORMS.read_bytes()).hexdigest(),
        "shape": list(original.shape), "group_size": 128,
        "zero_histogram": torch.bincount(zero.flatten(), minlength=16).tolist(),
        "w4_vs_original_weight_relative_l2": float((reference - original).norm() / original.norm()),
        "with_input_norm_gain_relative_l2": float((b - a).norm() / a.norm()),
        "with_input_norm_gain_cosine": float(torch.nn.functional.cosine_similarity(
            a.flatten(), b.flatten(), dim=0)),
    }
    return words.view(torch.uint8), scale, zero, reference, source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing sample (~14 MB)")
    parser.add_argument("--check", action="store_true", help="Validate data only")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if sys.byteorder != "little":
        raise SystemExit("This sample requires little-endian integers")
    torch.set_num_threads(1)
    if not SAMPLE.exists() or not NORMS.exists():
        if not args.fetch:
            parser.error("Run once with --fetch or copy artifacts/qwen38_k_proj/")
        fetch()
    packed, scales, zeros, ref, info = inspect_sample()
    print(json.dumps(info, indent=2, allow_nan=False), flush=True)
    if not args.check:
        from w4_search import search

        result = search(packed, scales, zeros, reference_weight=ref, source=info,
                        device=args.device, repeats=1 if args.device == "cpu" else 20)
        print(result["winner"], result["result_path"])
