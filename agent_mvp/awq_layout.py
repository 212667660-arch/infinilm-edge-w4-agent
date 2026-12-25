"""Repack one asymmetric compressed-tensors G128 projection into raw InfiniLM AWQ."""

import argparse
import hashlib
import json
import math

import torch
from safetensors.torch import load_file, save_file

from qwen_w4 import COMMUNITY, OUT, PROJ, SAMPLE, inspect_sample, read_range, unpack32


LINEAR = OUT.parent / "qwen38_linear_attn"
HEADER_HASH = "6452b661e8e56c783517326e907068476868466f6bffe63593ca218185771365"
AWQ_SHIFTS = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)


def fetch_linear(sample, prefix, n):
    url = "https://huggingface.co/" + COMMUNITY
    header = OUT / "community-header.bin"
    raw = header.read_bytes() if header.is_file() else read_range(url, 0, 312544)
    if hashlib.sha256(raw).hexdigest() != HEADER_HASH:
        raise ValueError("Unexpected community checkpoint header")
    table = json.loads(raw[8:])
    data = {}
    for field, kind, dtype, shape in (
        ("weight_shape", "I64", torch.int64, [2]),
        ("weight_packed", "I32", torch.int32, [n, 640]),
        ("weight_zero_point", "I32", torch.int32, [n // 8, 40]),
        ("weight_scale", "BF16", torch.bfloat16, [n, 40]),
    ):
        spec = table[f"{prefix}.{field}"]
        a, b = spec["data_offsets"]
        size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if (spec["dtype"], spec["shape"], b - a) != (kind, shape, size):
            raise ValueError(f"Unexpected layout: {prefix}.{field}")
        buf = bytearray()
        while len(buf) < size:
            buf.extend(read_range(url, len(raw) + a + len(buf), min(8_000_000, size - len(buf))))
        data[field] = torch.frombuffer(buf, dtype=dtype).reshape(shape)
        if data["weight_shape"].tolist() != [n, 5120]:
            raise ValueError(f"Unexpected projection size: {prefix}")
        print(f"{prefix}.{field} {len(buf)} B", flush=True)
    tmp = sample.with_suffix(".tmp")
    save_file(data, str(tmp))
    tmp.replace(sample)


def _parts(data, prefix):
    if not prefix or prefix.endswith(".") or data["weight_shape"].shape != (2,):
        raise ValueError("Expected a projection prefix and shape [N, K]")
    n, k = data["weight_shape"].tolist()
    if not isinstance(n, int) or not isinstance(k, int) or n <= 0 or k <= 0 or n % 64 or k % 128:
        raise ValueError("Marlin G128 requires N % 64 == K % 128 == 0")
    for key, shape, dtype in (
        ("weight_packed", (n, k // 8), torch.int32),
        ("weight_zero_point", (n // 8, k // 128), torch.int32),
        ("weight_scale", (n, k // 128), torch.bfloat16),
    ):
        t = data[key]
        if t.device.type != "cpu" or t.shape != shape or t.dtype != dtype:
            raise ValueError(f"Invalid G128 tensor: {key}")
    scale = data["weight_scale"]
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Expected finite, positive scales")
    if prefix.split(".")[-1] == "in_proj_qkv":
        if n != 10240:
            raise ValueError("Qwen3.8-27B requires Q/K/V output widths 2048/2048/6144")
        for suffix, start, end in (("q", 0, 2048), ("k", 2048, 4096), ("v", 4096, n)):
            yield prefix[:-3] + suffix, start, end
    else:
        yield prefix, 0, n


def _pack(values):
    # Both fields carry the same +8 offset, so their raw unsigned nibbles survive.
    words = torch.zeros((values.size(0), values.size(1) // 8), dtype=torch.int32)
    for slot, channel in enumerate((0, 2, 4, 6, 1, 3, 5, 7)):
        words |= values[:, channel::8].int() << (4 * slot)
    return words


def decode_raw_awq(qweight, qzeros, scales, dtype=torch.float32):
    """Decode InfiniLM raw AWQ [K,N/8], [G,N/8], [G,N] into [K,N]."""
    if (qweight.ndim != 2 or qzeros.ndim != 2 or scales.ndim != 2
            or qweight.dtype != torch.int32 or qzeros.dtype != torch.int32
            or scales.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or qweight.device != qzeros.device or qweight.device != scales.device):
        raise ValueError("Invalid raw AWQ tensor dtypes/devices")
    k, packed_n = qweight.shape
    groups, scale_n = scales.shape
    if packed_n * 8 != scale_n or qzeros.shape != (groups, packed_n) or not groups or k % groups:
        raise ValueError("Invalid raw AWQ tensor shapes")
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Expected finite, positive AWQ scales")
    shifts = AWQ_SHIFTS.to(qweight.device)
    q = ((qweight.unsqueeze(-1) >> shifts) & 15).flatten(1)
    z = ((qzeros.unsqueeze(-1) >> shifts) & 15).flatten(1)
    group_size = k // groups
    return ((q.reshape(groups, group_size, scale_n) - z[:, None, :]).to(dtype)
            * scales[:, None, :].to(dtype)).reshape(k, scale_n)


def convert(data, prefix):
    result = {}
    for name, a, b in _parts(data, prefix):
        result[name + ".qweight"] = _pack(unpack32(data["weight_packed"][a:b]).T)
        result[name + ".qzeros"] = _pack(unpack32(data["weight_zero_point"][a//8:b//8].T))
        result[name + ".scales"] = data["weight_scale"][a:b].T.contiguous()
    return result


def verify(data, prefix, awq):
    """Read AWQ with the kernel's inverse order and compare directly to CT words."""
    shapes = {}
    for name, a, b in _parts(data, prefix):
        scale = data["weight_scale"][a:b]
        k = scale.size(1) * 128
        for key, size, dtype in (
            (".qweight", (k, (b-a)//8), torch.int32),
            (".qzeros", (k//128, (b-a)//8), torch.int32),
            (".scales", (k//128, b-a), torch.bfloat16),
        ):
            t = awq.get(name + key)
            if t is None or t.shape != size or t.dtype != dtype or not t.is_contiguous():
                raise ValueError(f"Invalid AWQ tensor: {name + key}")
            shapes[name + key] = list(size)
        if not torch.equal(awq[name + ".scales"].T, scale):
            raise ValueError(f"Scale mismatch: {name}")
        zeros = data["weight_zero_point"][a//8:b//8]
        for channel, slot in enumerate((0, 4, 1, 5, 2, 6, 3, 7)):
            z = (awq[name + ".qzeros"].T >> (4 * slot)) & 15
            if not torch.equal(z, (zeros >> (4 * channel)) & 15):
                raise ValueError(f"Zero point mismatch: {name}")
            q = (awq[name + ".qweight"].T >> (4 * slot)) & 15
            words = data["weight_packed"][a+channel:b:8]
            for i in range(8):
                if not torch.equal(q[:, i::8], (words >> (4 * i)) & 15):
                    raise ValueError(f"Weight mismatch: {name}")
    if set(awq) != set(shapes):
        raise ValueError("Unexpected AWQ fields")
    n, k = data["weight_shape"].tolist()
    return dict(shapes=shapes, weights_matched=n*k, zeros_matched=n*k//128, scales_matched=n*k//128)


def save_reference():
    awq = load_file(str(OUT / "infinilm_awq.safetensors"))
    q, z = [((awq[PROJ + key].unsqueeze(-1) >> torch.IntTensor([0, 16, 4, 20, 8, 24, 12, 28])) & 15).flatten(1)
            for key in (".qweight", ".qzeros")]
    w = (q.reshape(-1, 128, 1024) - z[:, None, :]).float()
    w = w.mul_(awq[PROJ + ".scales"][:, None, :]).flatten(0, 1).contiguous()
    torch.testing.assert_close(w, inspect_sample()[3].T, rtol=0, atol=0)
    gen = torch.Generator().manual_seed(42)
    xs = {m: torch.randn((m, 5120), dtype=torch.float32, generator=gen).bfloat16() for m in (1, 16, 128)}
    report = dict(projection=PROJ, shape=list(w.shape), layout="K,N row-major little-endian", seed=42, ct_exact=True)
    for key, wt in (("bf16", w.bfloat16()), ("fp32", w)):
        report[key] = dict(sha256=hashlib.sha256(wt.view(torch.uint8).numpy()).hexdigest(),
                           output_l2={m: float((x.float() @ wt.float()).norm()) for m, x in xs.items()})
    (OUT / "reference.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export(sample, prefix, target):
    data = load_file(str(sample))
    tmp = target.with_suffix(".tmp")
    save_file(convert(data, prefix), str(tmp))
    report = verify(data, prefix, load_file(str(tmp)))
    tmp.replace(target)
    ops = "https://github.com/InfiniTensor/InfiniOps/blob/fee8bdd5db4c6cff61b9e45002edb59a63d38dcc/"
    report.update(
        scope="CPU layout check, single projection only",
        projection=prefix, shape=data["weight_shape"].tolist(),
        quantization_config=dict(quant_method="awq", version="GEMM", zero_point=True, bits=4, group_size=128),
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (sample, target)},
        sources=[
            "https://huggingface.co/" + COMMUNITY,
            "https://github.com/InfiniTensor/InfiniLM/blob/a9bb25572831ecc299b6f3c8af178f4e62970c8f/csrc/layers/quantization/awq.cpp#L33-L35",
            ops + "tests/test_awq_marlin_repack.py#L116-L134",
            ops + "src/native/cuda/nvidia/ops/w4_marlin/parameters.cu#L22-L34",
        ],
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    target.with_suffix(".json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear", action="store_true", help="Check layer 0 QKV and Z instead of layer 3 K")
    parser.add_argument("--fetch", action="store_true", help="Read missing layer 0 samples (~44 MB)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.linear:
        LINEAR.mkdir(parents=True, exist_ok=True)
        for name, n in (("in_proj_qkv", 10240), ("in_proj_z", 6144)):
            prefix = "model.language_model.layers.0.linear_attn." + name
            sample = LINEAR / (name + "_source.safetensors")
            if not sample.exists():
                if not args.fetch:
                    parser.error("Run once with --linear --fetch to obtain layer 0 samples")
                fetch_linear(sample, prefix, n)
            export(sample, prefix, LINEAR / (name + "_awq.safetensors"))
    else:
        export(SAMPLE, PROJ, OUT / "infinilm_awq.safetensors")
        save_reference()
