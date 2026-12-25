"""Run trusted, local W4 kernel edits in one PyTorch process."""
import argparse
import json
import math
import platform
import runpy
import shutil
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import torch

if __package__:
    from .agent_loop import AgentLoop
else:
    from agent_loop import AgentLoop

ROOT = Path(__file__).resolve().parent
MIN_GAIN = 0.03
MAX_L2 = 0.01
WARMUP = 3
# Only built-in edits are executed. Neither input metadata nor weights are code.
EDITS = (
    ("direct", ".to(torch.float32)", ".to(torch.bfloat16)"),
    ("inplace", "(q - zero[..., None]) * scale[..., None]",
     "q.sub_(zero[..., None]).mul_(scale[..., None])"),
    ("interleave", "q = torch.stack((packed & 15, packed >> 4), dim=-1)",
     "q = packed.new_empty((*packed.shape, 2))\n"
     "    torch.bitwise_and(packed, 15, out=q[..., 0])\n"
     "    torch.bitwise_right_shift(packed, 4, out=q[..., 1])"),
)


def _reference(packed, scale, zero):
    if any(t.device.type != "cpu" or t.ndim != 2 or not t.numel() for t in (packed, scale, zero)):
        raise ValueError("expected non-empty 2D CPU tensors")
    if packed.dtype != torch.uint8 or scale.dtype != torch.bfloat16:
        raise ValueError("expected uint8 packed bytes and BF16 scale")
    if zero.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("expected integer zero points")
    n, half_k = packed.shape
    if scale.shape != zero.shape or scale.size(0) != n or 2 * half_k % scale.size(1):
        raise ValueError("scale and zero must group K evenly for every output channel")
    if zero.min() < 0 or zero.max() > 15 or not torch.isfinite(scale).all() or (scale < 0).any():
        raise ValueError("invalid W4 scale or zero point")
    # Independent arithmetic decoder, without the kernel's stack or bitwise ops.
    q = torch.empty((n, 2 * half_k), dtype=torch.float32)
    q[:, 0::2] = packed % 16
    q[:, 1::2] = packed // 16
    grouped = q.reshape(*scale.shape, -1)
    return grouped.sub_(zero[..., None]).mul_(scale[..., None]).flatten(1)


def _time_us(fn, args, repeats):
    device = args[0].device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter_ns()
    for _ in range(repeats):
        fn(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter_ns() - start
    if elapsed <= 0:
        raise RuntimeError("invalid elapsed time")
    return elapsed / (1000 * repeats)


def _block_sizes(n, k):
    # Round down to a power of two for roughly 2/4 MiB of FP32 scratch per block.
    for budget in (2 << 20, 4 << 20):
        channels = budget // (4 * k)
        if channels:
            size = 1 << (channels.bit_length() - 1)
            if size < n:
                yield size


def _profile(parent, weights, inputs, rounds, repeats):
    dequantize = runpy.run_path(str(parent))["dequantize"]
    transposed = dequantize(*weights).T
    measurements = {}
    for m, x in inputs.items():
        row = measurements[m] = {}
        for name, fn, args in (("dequantize", dequantize, weights),
                               ("matmul", torch.matmul, (x, transposed))):
            _time_us(fn, args, WARMUP)
            samples = [_time_us(fn, args, repeats) for _ in range(rounds)]
            row[name + "_us"] = samples
            row[name + "_median_us"] = median(samples)
        row["dominant"] = ("dequantize" if row["dequantize_median_us"] > row["matmul_median_us"]
                           else "matmul")
    return measurements


def _judge(result):
    a, b = result["baseline_us"], result["candidate_us"]
    before = result["baseline_median_us"] = {m: median(v) for m, v in a.items()}
    after = result["candidate_median_us"] = {m: median(v) for m, v in b.items()}
    old, new = mean(before.values()), mean(after.values())
    result["improvement"] = old / new - 1
    result["latency_reduction"] = 1 - new / old
    rounds = len(next(iter(a.values())))
    gains = [sum(a[m][i] for m in a) / sum(b[m][i] for m in b) - 1 for i in range(rounds)]
    result["paired_gain"] = gains
    if any(after[m] > before[m] * (1 + MIN_GAIN) for m in a):
        return "row_regression"
    if result["improvement"] < MIN_GAIN:
        return "below_threshold"
    if sum(g >= MIN_GAIN for g in gains) < math.ceil(rounds * 2 / 3):
        return "unstable"
    return "accepted"


def _compare(parent, candidate, weights, reference, inputs, rounds, repeats):
    result = dict(parent=parent.stem, name=candidate.stem, accepted=False, stage="load")
    # An invalid incumbent invalidates the experiment, not the proposed edit.
    baseline = runpy.run_path(str(parent))
    expected = reference.bfloat16()
    torch.testing.assert_close(baseline["dequantize"](*weights).cpu(), expected, rtol=0, atol=0)
    outputs, errors = {}, {}
    for m, x in inputs.items():
        y = outputs[m] = baseline["linear"](x, *weights)
        target = x.cpu().float() @ reference.T
        err = float((y.cpu().float() - target).norm() / target.norm().clamp_min(1e-12))
        if not math.isfinite(err) or err >= MAX_L2:
            raise ValueError(f"{parent.stem} rows={m} relative L2 {err} exceeds limit")
        errors[m] = err
    try:
        trial = runpy.run_path(str(candidate))
        result["stage"] = "correctness"
        torch.testing.assert_close(trial["dequantize"](*weights).cpu(), expected, rtol=0, atol=0)
        for m, x in inputs.items():
            z = trial["linear"](x, *weights)
            torch.testing.assert_close(z, outputs[m], rtol=0, atol=0)
    except Exception as error:
        return dict(result, reason=f"{result['stage']}_failed", error=str(error))
    result["relative_l2"] = errors  # The candidate's outputs are exactly equal.
    result["stage"] = "performance"
    a = result["baseline_us"] = {}
    b = result["candidate_us"] = {}
    for m, x in inputs.items():
        a[m], b[m] = [], []
        pair = ((baseline["linear"], a[m]), (trial["linear"], b[m]))
        for i in range(-1, rounds):
            for fn, samples in (pair[::-1] if i > 0 and i % 2 else pair):
                try:
                    us = _time_us(fn, (x, *weights), WARMUP if i < 0 else repeats)
                except Exception as error:
                    if fn is baseline["linear"]:
                        raise
                    return dict(result, reason="performance_failed", error=str(error))
                if i >= 0:
                    samples.append(us)
    result["reason"] = _judge(result)
    result["accepted"] = result["reason"] == "accepted"
    return result


@torch.inference_mode()
def search(packed, scale, zero, *, source, device="cpu", artifact_dir=None,
           rows=(1, 16, 128), rounds=9, repeats=5, seed=42, reference_weight=None):
    """Evaluate one normalized W4 slice and retain measurements plus executable kernels."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or rounds < 3 or repeats < 1:
        raise ValueError("expected cpu/cuda, at least 3 rounds and positive repeats")
    if not rows or len(set(rows)) != len(rows) or min(rows) < 1:
        raise ValueError("expected distinct positive row counts")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        reference = _reference(packed, scale, zero)
        if reference_weight is not None:
            torch.testing.assert_close(reference, reference_weight, rtol=0, atol=0)
        weights = tuple(t.to(device) for t in (packed, scale, zero))
        gen = torch.Generator().manual_seed(seed)

        def make_inputs():
            return {str(m): torch.randn((m, reference.size(1)), generator=gen).bfloat16().to(device)
                    for m in rows}

        folder = Path(artifact_dir or ROOT / "artifacts" / "w4_search")
        run = folder / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run.mkdir(parents=True)
        result_path = run / "result.json"
        baseline = winner = run / "baseline.py"
        shutil.copyfile(ROOT / "w4_kernel.py", baseline)
        result = dict(run_id=run.name, result_path=str(result_path), source=source,
                      device=str(device), device_name=platform.processor() if device.type == "cpu"
                      else torch.cuda.get_device_name(device), torch=torch.__version__, threads=1,
                      shape=list(reference.shape), group_size=reference.size(1) // scale.size(1),
                      rows=list(rows), rounds=rounds, repeats=repeats, warmup=WARMUP, seed=seed,
                      external_reference=reference_weight is not None, min_gain=MIN_GAIN,
                      max_relative_l2=MAX_L2, attempts=[], final=None)
        inputs = make_inputs()

        def evaluate(parent, name, old, new):
            candidate = run / f"{name}.py"
            shutil.copyfile(parent, candidate)
            patch = {"path": candidate.name, "old": old, "new": new}
            try:
                AgentLoop._apply_patch(run, {"changes": [patch]})
            except ValueError as exc:
                attempt = dict(parent=parent.stem, name=name, stage="patch", accepted=False,
                               reason="patch_failed", error=str(exc))
            else:
                attempt = _compare(parent, candidate, weights, reference, inputs, rounds, repeats)
            attempt["patch"] = patch
            result["attempts"].append(attempt)
            return candidate if attempt["accepted"] else parent

        for edit in EDITS:
            winner = evaluate(winner, *edit)
        sizes = list(_block_sizes(*reference.shape)) if device.type == "cpu" else []
        if sizes:
            parent = winner
            profile = _profile(parent, weights, inputs, rounds, repeats)
            result["profile"] = {"parent": parent.stem, "rows": profile}
            if any(row["dominant"] == "dequantize" for row in profile.values()):
                best_gain = 0
                for size in sizes:
                    candidate = evaluate(
                        parent, f"block_{size}", "return x @ dequantize(packed, scale, zero).T",
                        f"n = {size}\n"
                        "    return torch.cat([x @ dequantize(packed[i:i+n], scale[i:i+n], zero[i:i+n]).T\n"
                        "                      for i in range(0, packed.size(0), n)], dim=-1)")
                    attempt = result["attempts"][-1]
                    if attempt["accepted"] and attempt["improvement"] > best_gain:
                        winner, best_gain = candidate, attempt["improvement"]
        if winner != baseline:
            result["final"] = _compare(baseline, winner, weights, reference, make_inputs(), rounds, repeats)
            if not result["final"]["accepted"]:
                winner = baseline
        result["winner"] = winner.stem
        result_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        return result
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(42)
    packed = torch.randint(256, (512, 512), generator=generator, dtype=torch.uint8)
    scale = (torch.rand((512, 8), generator=generator) * 0.1 + 0.01).bfloat16()
    zero = torch.randint(16, scale.shape, generator=generator, dtype=torch.uint8)
    report = search(packed, scale, zero, source={"kind": "synthetic", "seed": 42}, device=args.device)
    print(json.dumps({k: report[k] for k in ("winner", "result_path")}))
