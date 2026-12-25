"""Check the first Qwen3.8 MLP layer through InfiniLM's native W4 path."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import statistics
import subprocess

import torch
import torch.nn.functional as F

import edge_w4_probe as probe
from awq_layout import decode_raw_awq
from fetch_qwen38 import digest
from mixed_awq import LAYERS, write_json

K, I, G, ROWS = 5120, 17408, 128, (1, 16, 128)
GATE, UP, DOWN = "1.mlp.gate_proj", "1.mlp.up_proj", "1.mlp.down_proj"
ORDER = (GATE, UP, DOWN)


def fixture_fields(blob, k, n):
    sizes = (k * n // 2, k // G * n // 2, k // G * n * 2)
    if len(blob) != sum(sizes) + 2 * 128 * k:
        raise ValueError("Unexpected source fixture size")
    fields, offset = [], 0
    for size in sizes:
        fields.append(blob[offset:offset + size])
        offset += size
    return fields, blob[offset:]


def decoded(blob, k, n):
    fields, inputs = fixture_fields(blob, k, n)
    qweight = torch.frombuffer(bytearray(fields[0]), dtype=torch.int32).reshape(k, n // 8)
    qzeros = torch.frombuffer(bytearray(fields[1]), dtype=torch.int32).reshape(k // G, n // 8)
    scales = torch.frombuffer(bytearray(fields[2]), dtype=torch.bfloat16).reshape(k // G, n)
    return decode_raw_awq(qweight, qzeros, scales), inputs


def combine(suite, output, seed):
    source = {}
    for label, k, n in ((GATE, K, I), (UP, K, I), (DOWN, I, K)):
        info, blob, _ = probe.checked_fixture(suite / label, LAYERS + label)
        if (info["k"], info["n"], info["seed"]) != (k, n, seed):
            raise ValueError(f"Incompatible fixture: {label}")
        source[label] = fixture_fields(blob, k, n)
    if source[GATE][1] != source[UP][1]:
        raise ValueError("Gate and up fixtures do not share identical inputs")

    def merge_field(index, rows, cols):
        matrices = []
        for label in (GATE, UP):
            dtype = torch.bfloat16 if index == 2 else torch.int32
            width = I if index == 2 else I // 8
            matrices.append(torch.frombuffer(bytearray(source[label][0][index]), dtype=dtype)
                            .reshape(rows, width))
        return probe.raw(torch.cat(matrices, dim=1).contiguous())

    packed = [merge_field(0, K, 2 * I), merge_field(1, K // G, 2 * I),
              merge_field(2, K // G, 2 * I), *source[DOWN][0], source[GATE][1]]
    fixture = b"".join(packed)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("fixture.bin", "reference.f32", "native.bf16", "repeat.bf16",
                 "manifest.json", "result.json"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    path = output / "fixture.bin"
    path.write_bytes(fixture)

    gate, _ = decoded(b"".join(source[GATE][0]) + source[GATE][1], K, I)
    up, _ = decoded(b"".join(source[UP][0]) + source[UP][1], K, I)
    down, _ = decoded(b"".join(source[DOWN][0]) + source[DOWN][1], I, K)
    input_bytes = source[GATE][1]
    x = torch.frombuffer(bytearray(input_bytes), dtype=torch.bfloat16).reshape(128, K).float()
    reference = b"".join(probe.raw((F.silu(x[:m] @ gate) * (x[:m] @ up)) @ down) for m in ROWS)
    (output / "reference.f32").write_bytes(reference)
    manifest = dict(model_revision=probe.MS_REV, seed=seed, hidden_size=K, intermediate_size=I,
                    group_size=G, rows=ROWS, fixture_order=[
                        "gate_up.qweight", "gate_up.qzeros", "gate_up.scales",
                        "down.qweight", "down.qzeros", "down.scales", "input"],
                    source_labels=ORDER, fixture_sha256=sha256(fixture).hexdigest(),
                    reference_sha256=sha256(reference).hexdigest(),
                    input_sha256=sha256(input_bytes).hexdigest())
    write_json(output / "manifest.json", manifest)
    return manifest


def run(exe, suite, output, seed):
    manifest = combine(suite, output, seed)
    runs = []
    for name in ("native.bf16", "repeat.bf16"):
        process = subprocess.run([str(exe.resolve(strict=True)), "fixture.bin", name],
                                 cwd=output, capture_output=True, text=True, timeout=180)
        if process.returncode:
            raise RuntimeError(f"Native MLP failed ({process.returncode}): {process.stderr[-1000:]}")
        timing = json.loads(process.stdout.strip().splitlines()[-1])
        if set(timing) != {str(m) for m in ROWS}:
            raise ValueError("Incomplete MLP timing output")
        runs.append(timing)

    native, repeated = ((output / name).read_bytes() for name in ("native.bf16", "repeat.bf16"))
    if native != repeated:
        raise ValueError("Independent native MLP outputs differ")
    if len(native) != 2 * sum(ROWS) * K:
        raise ValueError("Incorrect native MLP output size")
    checks = probe.score(native, (output / "reference.f32").read_bytes(), K, "1.mlp.gate_silu_up_down")
    result = dict(manifest=manifest, output_sha256=digest(output / "native.bf16"),
                  repeat_sha256=digest(output / "repeat.bf16"), checks=checks,
                  timing_samples_us=runs,
                  median_us={str(m): statistics.median(runs[0][str(m)]) for m in ROWS},
                  native_w4=True, full_model=False, contest_edge_verified=False)
    write_json(output / "result.json", result)
    if not checks["all_passed"]:
        raise ValueError(f"FP32 MLP reference mismatch: {checks}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=46)
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = run(args.exe, args.suite, args.output, args.seed)
    print(json.dumps(report, indent=2, allow_nan=False))
